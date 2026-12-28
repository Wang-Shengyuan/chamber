"""Any chamber/0.x world task as a rollout worker: `python -m chamber.rollout.task_worker`.

    python -m chamber.rollout.task_worker --task-dir <task> [--num-envs N]
        [--physics auto|native|reference] [--max-steps N] [--bridge] [--gl <backend>]
        [--stop-on-success]

Serves the task's world over the `chamber.rollout.wire` pipe (`serve_worker`), so a
`WarmWorldPool` of `SubprocessWorldWorker`s drives it. Nothing here is engine-specific:

* The task is lowered by `chamber.rollout.task_env.load_task_launch` (the same
  `chamber.spec` lowering a Harbor trial uses); the world process lifecycle is
  `chamber.runtime.world_main`'s (`sys.path` hardening, record secret, GL backends of the
  engine manifest, adapter loading with the manifest's `default_adapter`, `exit_hard`,
  the OSMesa re-exec of `egl_fallback`: `world_main.maybe_egl_fallback`). The hello
  reports the manifest's `capabilities.warm_reset`; with `capabilities.prewarm_jit` the
  world's `prewarm()` runs during boot, before the first reset is served.
* The world is always driven as a `chamber.sdk.BatchedWorldAdapter`: a vectorized
  adapter's `batched_world` (`BatchedToSingleView` entries, e.g. `NativeBatchedView`) is
  built with `num_envs` envs and stepped in lockstep; a single-env control-vector world
  is one env of a `SingleToBatchedBridge` (`--bridge` makes it `num_envs` copies).
* `verify()` / `verify_batch()` sign each env's `EpisodeRecord` with the worker's record
  secret and grade it with `chamber.runtime.verify_runner.grade` (the task's
  `verify/checks.py` or its declarative `success:` / `stages:`).

Observations are compact dicts: one `H x W x 3` uint8 array per camera, `proprio` (a
float32 vector of the world's proprio values, in order), `state` (the same values by
name), `step` and `done`; reset
observations also carry `instruction`, `action_dim`, `action_low` and `action_high`.
A step's `reward` is the increase of the world's `progress` metric (dense shaping when the
world reports one); its `info` carries `success`. An env is `done` at `max_steps`, or (with
`--stop-on-success`) as soon as it succeeds.

Import-light: stdlib + `chamber.spec` / `chamber.sdk` / `chamber.runtime` (no Harbor, no
GPU pool, no host CLI), so it runs inside any engine venv (Python 3.11+).
"""

import argparse
import contextlib
import dataclasses
import os
import secrets
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from chamber.rollout.protocol import VerifyResult, finite_rewards

MODULE = "chamber.rollout.task_worker"
PHYSICS_MODES = ("auto", "native", "reference")


# --------------------------------------------------------------------------- world config


def physics_config(config: Any, physics: str) -> Any:
    """`config` whose scene file reads with `physics: <physics>` (unless `auto`).

    The override reaches every chamber/0.4 native world (`NativeScene.physics`); the task's
    files are never rewritten."""
    if physics == "auto":
        return config
    base = type(config)

    class _PhysicsConfig(base):  # type: ignore[misc, valid-type]
        def scene(self) -> dict[str, Any]:
            return {**base.scene(self), "physics": physics}

    _PhysicsConfig.__name__ = base.__name__
    return _PhysicsConfig(**{f.name: getattr(config, f.name) for f in dataclasses.fields(config)})


def _flat(values: Mapping[str, Any]) -> Any:
    import numpy as np

    parts = [np.asarray(v, dtype=np.float32).ravel() for v in values.values() if _numeric(v)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def _numeric(value: Any) -> bool:
    if isinstance(value, bool | int | float):
        return True
    if hasattr(value, "dtype"):
        return getattr(value.dtype, "kind", "") in "biuf"
    return isinstance(value, list | tuple) and all(_numeric(v) for v in value)


# --------------------------------------------------------------------------- handler


class EnvBatchHandler:
    """`serve_worker` handler over one `BatchedWorldAdapter` (single-env mode = 1 env).

    The handler owns each env's step budget (`max_steps`), the trusted record of the
    episode and its grading; the world only simulates.
    """

    def __init__(
        self,
        world: Any,
        launch: Any,
        *,
        max_steps: int,
        scratch: Path,
        stop_on_success: bool = False,
    ) -> None:
        self.world = world
        self.launch = launch
        self.max_steps = int(max_steps)
        self.stop_on_success = self.default_stop = bool(stop_on_success)
        self.scratch = scratch
        n = world.num_envs
        self.cameras = tuple(world.config.cameras)
        self.seeds: list[int | None] = [None] * n
        self.steps = [0] * n
        self.progress = [0.0] * n
        self.live: list[int] = []
        self._ready: set[int] = set()

    @property
    def num_envs(self) -> int:
        return int(self.world.num_envs)

    # ------------------------------------------------------------------ observations

    def _obs(self, state: Any, env: int, *, reset: bool = False) -> dict[str, Any]:
        import numpy as np

        frames = state.frames
        obs: dict[str, Any] = {
            cam: np.ascontiguousarray(np.asarray(frames[cam], dtype=np.uint8))
            for cam in self.cameras
            if cam in frames
        }
        proprio = dict(state.proprio)
        obs["proprio"] = _flat(proprio)
        obs["state"] = proprio
        obs["step"] = self.steps[env]
        obs["done"] = self.steps[env] >= self.max_steps
        if reset:
            obs |= {
                "instruction": self.world.task_text,
                "action_dim": int(self.world.action_dim),
                "action_low": float(self.world.action_low),
                "action_high": float(self.world.action_high),
            }
        return obs

    def _metrics(self) -> list[dict[str, Any]]:
        return self.world.metrics_batch()

    # ------------------------------------------------------------------ batched ops

    def reset_batch(
        self, seeds: Sequence[int | None], options: Mapping[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Reset the envs given a seed (a shorter list leaves the rest idle)."""
        self.stop_on_success = bool(
            (options or {}).get("_chamber_stop_on_success", self.default_stop)
        )
        if len(seeds) > self.num_envs:
            raise ValueError(f"{len(seeds)} seeds for a worker of {self.num_envs} env(s)")
        padded = list(seeds) + [None] * (self.num_envs - len(seeds))
        self.live = [i for i, s in enumerate(padded) if s is not None]
        if not self.live:
            raise ValueError("reset_batch needs at least one seed")
        # An env that was never reset has no state yet: park it on the first seed (idle).
        first = padded[self.live[0]]
        states = self.world.reset_batch(
            [s if s is not None or i in self._ready else first for i, s in enumerate(padded)]
        )
        self._ready.update(range(self.num_envs))
        metrics = self._metrics()
        for i in self.live:
            self.seeds[i], self.steps[i] = int(padded[i]), 0  # type: ignore[arg-type]
            self.progress[i] = float(metrics[i].get("progress", 0.0) or 0.0)
        return [self._obs(states[i], i, reset=True) for i in self.live]

    def step_batch(self, actions: Sequence[Any]) -> list[dict[str, Any]]:
        """One action vector or action chunk per env (`None` = idle); lockstep ticks."""
        from chamber.rollout.wire import InvalidActionError, WorkerCallError

        try:
            chunks = [self._chunk(a) for a in actions] + [[]] * (self.num_envs - len(actions))
        except (ValueError, TypeError) as exc:
            raise InvalidActionError(str(exc)) from exc
        applied = [0] * self.num_envs
        try:
            return self._advance(chunks, applied, len(actions))
        except Exception as exc:
            raise WorkerCallError(
                str(exc),
                error_kind="env_unstable",
                applied_steps=max(applied, default=0),
                applied_steps_by_env=applied,
            ) from exc

    def _advance(self, chunks: list, applied: list[int], count: int) -> list[dict[str, Any]]:
        rewards = [0.0] * self.num_envs
        states = None
        for tick in range(max((len(c) for c in chunks), default=0)):
            batch: list[Any] = [None] * self.num_envs
            for i, chunk in enumerate(chunks):
                if tick < len(chunk) and self.steps[i] < self.max_steps:
                    batch[i] = chunk[tick]
            if not any(a is not None for a in batch):
                break
            states = self.world.step_batch(batch)
            for i, a in enumerate(batch):
                if a is None:
                    continue
                self.steps[i] += 1
                applied[i] += 1
            metrics = self._metrics()
            for i, a in enumerate(batch):
                if a is None:
                    continue
                progress = float(metrics[i].get("progress", 0.0) or 0.0)
                rewards[i] += progress - self.progress[i]
                self.progress[i] = progress
        if states is None:
            states = self.world.observe_batch()
        success = self.world.is_success_batch()
        return [
            {
                "observation": self._obs(states[i], i),
                "reward": rewards[i],
                "done": self.steps[i] >= self.max_steps
                or (self.stop_on_success and bool(success[i])),
                "terminated": self.stop_on_success and bool(success[i]),
                "truncated": self.steps[i] >= self.max_steps
                and not (self.stop_on_success and bool(success[i])),
                "applied_steps": applied[i],
                "steps": applied[i],
                "info": {"success": bool(success[i])},
            }
            for i in range(count)
        ]

    def verify_batch(self) -> list[dict[str, Any]]:
        metrics = self._metrics()
        return [dict(self._grade(i, metrics[i]), lane=i) for i in self.live]

    # ------------------------------------------------------------------ single-env ops

    def reset(self, seed: int, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self.reset_batch([seed], options)[0]

    def step(self, action: Any) -> dict[str, Any]:
        return self.step_batch([action])[0]

    def step_chunk(self, actions: Sequence[Any]) -> dict[str, Any]:
        return self.step_batch([list(actions)])[0]

    def verify(self) -> dict[str, Any]:
        return self._grade(0, self._metrics()[0])

    def close(self) -> None:
        self.world.close()

    # ------------------------------------------------------------------ grading

    def _chunk(self, action: Any) -> list[list[float]]:
        """An action vector or chunk as a list of vectors (validated against `action_dim`)."""
        if action is None:
            return []
        value = action.tolist() if hasattr(action, "tolist") else action
        chunk = value if value and isinstance(value[0], list | tuple) else [value]
        dim = int(self.world.action_dim)
        for a in chunk:
            if len(a) != dim:
                raise ValueError(f"action must have {dim} values, got {len(a)}")
        return [[float(x) for x in a] for a in chunk]

    def _grade(self, env: int, metrics: Mapping[str, Any]) -> dict[str, Any]:
        """Sign env `env`'s record and grade it with the task's verifier."""
        from chamber.runtime import verify_runner
        from chamber.sdk.world import EpisodeRecord, write_episode_record

        artifacts = self.scratch / f"env{env}" / "artifacts"
        verifier = self.scratch / f"env{env}" / "verifier"
        artifacts.mkdir(parents=True, exist_ok=True)
        steps = self.steps[env]
        sim_time = round(steps * float(self.world.control_dt), 9)
        record = EpisodeRecord(
            world_id=self.world.world_id,
            seed=int(self.seeds[env] or 0),
            total_steps=steps,
            sim_time_s=sim_time,
            finished=True,
            metrics={
                **metrics,
                "steps": steps,
                "max_steps": self.max_steps,
                "sim_time_s": sim_time,
            },
        )
        write_episode_record(artifacts, record)
        env_vars = self.launch.verify_env(artifacts, verifier / "reward.json")
        try:
            ctx = verify_runner.context_from_env(env_vars)
            entry = Path(env_vars["CHAMBER_VERIFY_ENTRY"])
            with _record_secret_env():
                rewards = verify_runner.grade(ctx, entry)
        except Exception as exc:
            return vars(VerifyResult.invalid(type(exc).__name__, self.launch.reward_keys))
        if not ctx.reward_valid:
            return vars(VerifyResult.invalid("InvalidRewardError", ctx.reward_keys))
        return vars(verdict_from_rewards(rewards, ctx.reward_keys))


def verdict_from_rewards(rewards: Mapping[str, float], keys: Sequence[str] = ()) -> VerifyResult:
    """Validate the complete verifier output before reducing world or build rewards."""
    from chamber.runtime.verify_runner import FULL, SUCCESS

    if (
        not isinstance(rewards, Mapping)
        or not rewards
        or not all(k in rewards for k in keys)
        or not finite_rewards(rewards.values())
    ):
        return VerifyResult.invalid("InvalidRewardError", keys)
    success = rewards.get(SUCCESS)
    reward = success if success is not None else sum(rewards.values()) / len(rewards)
    return VerifyResult(
        reward=float(reward),
        success=bool(success is not None and success >= FULL),
        breakdown={k: float(v) for k, v in rewards.items()},
    )


@contextlib.contextmanager
def _record_secret_env() -> Iterator[None]:
    """The claimed record secret where `load_verified_record` reads it, while grading."""
    from chamber.sdk.record import SECRET_ENV, process_secret

    secret = process_secret()
    if secret:
        os.environ[SECRET_ENV] = secret
    try:
        yield
    finally:
        os.environ.pop(SECRET_ENV, None)


# --------------------------------------------------------------------------- world


def build_world(
    cls: type, config: Any, *, num_envs: int, bridge: bool, max_steps: int, artifacts: Path
) -> Any:
    """The adapter class as a `BatchedWorldAdapter` of `num_envs` envs (see the docstring)."""
    from chamber.sdk.batched_world import SingleToBatchedBridge

    batched = getattr(cls, "batched_world", None)
    if batched is not None:
        return batched(config, num_envs=num_envs)
    if num_envs > 1 and not bridge:
        raise ValueError(
            f"{cls.__name__} is a single-env world; pass --bridge to host {num_envs} copies "
            "in one worker (SingleToBatchedBridge), or use --num-envs 1"
        )

    def make() -> Any:
        return cls.from_config(
            config, seed=0, max_steps=max_steps, blind=True, artifacts_dir=str(artifacts)
        )

    return SingleToBatchedBridge.of(make, num_envs)


@contextlib.contextmanager
def _stdout_to_stderr() -> Iterator[int]:
    """Engine boot chatter goes to stderr; yields the saved stdout fd (restored after)."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield saved
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"python -m {MODULE}")
    parser.add_argument("--task-dir", required=True, type=Path)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--physics", choices=PHYSICS_MODES, default="auto")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--bridge", action="store_true", help="N copies of a single-env world")
    parser.add_argument("--gl", action="append", default=None, help="GL backend override")
    parser.add_argument("--capture", action="store_true", help="keep keyframes / rollout mp4")
    parser.add_argument(
        "--stop-on-success", action="store_true", help="end an env's episode once it succeeds"
    )
    return parser


def prewarm(world: Any, capabilities: Any) -> float | None:
    """`world.prewarm()` when the engine declares `prewarm_jit` (seconds taken, else None).

    Runs during boot, so JIT warm-up never lands on the first step (nor trips the
    pool's call timeout). A world without `prewarm()` warms up on its first step."""
    if not capabilities.prewarm_jit:
        return None
    from chamber.sdk.lifecycle import EngineLifecycle, prewarm_engine

    if not isinstance(world, EngineLifecycle):
        print(
            f"chamber: {type(world).__name__} has no prewarm(); it warms up on its first step",
            file=sys.stderr,
            flush=True,
        )
        return None
    return prewarm_engine(world, capabilities)


def serve(argv: Sequence[str] | None = None) -> int:
    boot_started = time.monotonic()
    from chamber.runtime import world_main
    from chamber.sdk.record import SECRET_ENV, claim_process_secret

    raw = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(raw)
    if args.num_envs < 1:
        raise SystemExit("--num-envs must be >= 1")
    world_main.harden_sys_path()
    # Every worker signs its records with its own secret (generated when none is given).
    os.environ.setdefault(SECRET_ENV, secrets.token_hex(32))
    claim_process_secret()
    world_main.check_chamber_origin()

    from chamber.rollout.task_env import load_task_launch
    from chamber.sdk.config import WorldConfig
    from chamber.spec.wire import WorldPreset

    launch = load_task_launch(args.task_dir)
    profile = launch.profile
    os.environ.update({k: v for k, v in launch.world_env().items() if k != "CHAMBER_MAX_STEPS"})
    scratch = Path(os.environ.get("CHAMBER_ARTIFACTS_DIR") or f"/tmp/chamber-rollout/{os.getpid()}")
    scratch.mkdir(parents=True, exist_ok=True)
    gl = tuple(args.gl or (profile.gl_backends if args.physics != "reference" else ()) or ("none",))
    preset = WorldPreset(
        name=launch.engine_id,
        module=MODULE,
        gl_backends=gl,
        main_thread=profile.main_thread,
        exit_hard=profile.exit_hard,
        default_adapter=profile.default_adapter,
        egl_fallback=profile.egl_fallback,
        engine=launch.engine_id,
    )
    config = WorldConfig.from_mapping(launch.world_config)
    if not args.capture:
        config = dataclasses.replace(config, keyframes=0, rollout_mp4=False)
    config = physics_config(config, args.physics)
    max_steps = args.max_steps or launch.max_steps
    caps = launch.capabilities
    num_envs = args.num_envs
    if num_envs > caps.max_envs and not args.bridge:
        raise SystemExit(
            f"{launch.engine_id} hosts at most {caps.max_envs} env(s) per process "
            f"(capabilities.max_envs); pass --bridge for {num_envs} single-env copies"
        )

    with _stdout_to_stderr() as real_stdout:
        notes = world_main.configure_graphics(preset)
        try:
            cls = world_main.load_adapter_class(config.adapter or profile.default_adapter)
            world = build_world(
                cls,
                config,
                num_envs=num_envs,
                bridge=args.bridge,
                max_steps=max_steps,
                artifacts=scratch / "world",
            )
        except Exception:
            # The re-executed worker speaks on the same pipe: restore stdout first.
            world_main.maybe_egl_fallback(
                preset,
                raw,
                log_prefix="chamber: rollout worker",
                before_exec=lambda: os.dup2(real_stdout, 1),
            )
            raise
        prewarm_sec = prewarm(world, launch.capabilities)
    print(
        f"chamber: rollout worker {launch.engine_id} adapter={cls.__name__} envs={num_envs} "
        f"gl={notes} prewarm_sec={prewarm_sec} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        file=sys.stderr,
        flush=True,
    )
    handler = EnvBatchHandler(
        world, launch, max_steps=max_steps, scratch=scratch, stop_on_success=args.stop_on_success
    )
    capabilities = {
        "warm_reset": bool(caps.warm_reset),
        "vectorized": num_envs > 1,
        "num_envs": num_envs,
        "step_chunk": True,
        "vram_gb": launch.vram_gb,
        "engine": launch.engine_id,
        "action_dim": int(world.action_dim),
        "action_low": float(world.action_low),
        "action_high": float(world.action_high),
        "cameras": list(handler.cameras),
        "max_steps": max_steps,
        "physics_backend": str(world.metrics_batch()[0].get("physics_backend", "")),
    }
    from chamber.rollout.wire import serve_worker

    return serve_worker(handler, capabilities=capabilities, boot_started=boot_started)


def main(argv: Sequence[str] | None = None) -> None:
    code = 1
    try:
        code = serve(argv)
    finally:
        # `exit_hard` engines never return into their atexit handlers (see world_main).
        if _exit_hard():
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
    sys.exit(code)


def _exit_hard() -> bool:
    engine = os.environ.get("CHAMBER_ENGINE")
    if not engine:
        return False
    try:
        from chamber.spec.engines import resolve_engine_profile

        return bool(resolve_engine_profile(engine).exit_hard)
    except Exception:  # noqa: BLE001 - an unknown engine never got this far
        return False


__all__ = ["EnvBatchHandler", "build_world", "main", "physics_config", "prewarm", "serve"]


if __name__ == "__main__":
    main()
