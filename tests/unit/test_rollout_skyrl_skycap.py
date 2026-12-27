"""`chamber.rollout.skyrl_adapter`: SkyRL + skycap rollouts on warm Chamber worlds.

Runs without `skyrl` / `skycap`: a stdlib HTTP server stands in for skycap's per-trajectory
OpenAI route, a fake `CapturePool` hands out trajectories on it, and `SkyrlHooks` injects a
`compose` that builds a step-wise `GeneratorOutput` the way SkyRL's does. The worlds are
real: a `WarmWorldPool` of `chamber.rollout.task_worker` subprocesses running
`benchmarks/libero-spatial/spatial-0` on reference physics.
"""

import asyncio
import base64
import contextlib
import json
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chamber.gpu.pool import GpuPool
from chamber.rollout.episode import _action_spec
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.skyrl_adapter import (
    OMITTED_IMAGES_TEXT,
    ChamberSkycapConfig,
    ChamberSkycapGenerator,
    ChamberTaskDataset,
    SkyrlHooks,
    count_images,
    parse_skycap_action,
    run_skycap_episode,
    world_broken,
)
from chamber.rollout.warm_pool import WarmWorldPool, WorkerSpec, subprocess_worker_factory
from chamber.rollout.wire import WorkerCallError, WorkerCrashedError

REPO = Path(__file__).resolve().parents[2]
TASK = REPO / "benchmarks" / "libero-spatial" / "spatial-0"
CAMERAS = 2  # agentview + robot0_eye_in_hand
ACTION = "[0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]"
THINK = "<think>The bowl is left of the plate; a scratch list [9, 9] is not the action.</think>"


# --------------------------------------------------------------------------- mock skycap


Reply = Callable[[str, int, dict[str, Any]], tuple[int, dict[str, Any]]]


def chat(text: str) -> tuple[int, dict[str, Any]]:
    return 200, {"choices": [{"message": {"role": "assistant", "content": text}}]}


def always(text: str) -> Reply:
    return lambda trajectory, call, body: chat(text)


class MockSkycap:
    """skycap's harness route `POST /t/<id>/v1/chat/completions`, recording every call."""

    def __init__(self, reply: Reply) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - http.server's name
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                parts = self.path.strip("/").split("/")
                assert parts[0] == "t" and parts[2:] == ["v1", "chat", "completions"], self.path
                with server._lock:
                    index = sum(c["trajectory"] == parts[1] for c in server.calls)
                    server.calls.append(
                        {"trajectory": parts[1], "headers": dict(self.headers), "body": body}
                    )
                status, payload = server.reply(parts[1], index, body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "MockSkycap":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def base_url(self, trajectory: str) -> str:
        return f"{self.url}/t/{trajectory}/v1"

    def of(self, trajectory: str) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["trajectory"] == trajectory]


# --------------------------------------------------------------------------- fake SkyRL


@dataclass
class FakeMedia:
    modality: str
    data: dict[str, Any]


@dataclass
class FakeSample:
    input_ids: list[int]
    loss_mask: list[int]
    logprobs: list[float]
    media: list[FakeMedia] = field(default_factory=list)
    targets: list[int] = field(default_factory=list)


@dataclass
class FakeFinish:
    status: str
    samples: list[FakeSample]
    unbridged_calls: int = 0


class FakeTrajectory:
    def __init__(self, pool: "FakeCapturePool", tid: str, base_url: str) -> None:
        self.pool, self.id, self.base_url = pool, tid, base_url
        self.api_key = f"key-{tid}"
        self.exposed_base_url = None
        self.result: FakeFinish | None = None

    async def finish(self, annotations: dict[str, Any] | None = None) -> FakeFinish:
        """A sample per trajectory: a prompt token, then 3 sampled tokens per model call."""
        self.pool.finished[self.id] = dict(annotations or {})
        calls = self.pool.server.of(self.id)
        ids, mask = [1], [0]
        for _ in calls:
            ids += [7, 8, 9]
            mask += [1, 1, 1]
        images = sum(count_images(c["body"]["messages"][-1:]) for c in calls)
        media = [
            FakeMedia("image", {"pixel_values": [[0.5] * 4], "image_grid_thw": [[1, 2, 2]]})
            for _ in range(images)
        ]
        sample = FakeSample(ids, mask, [-0.1] * len(ids), media, targets=list(range(len(calls))))
        self.result = FakeFinish("finished", [sample])
        return self.result


class FakeCapturePool:
    """skycap's `CapturePool` contract: `trajectory(meta, paths=...)` and `close()`."""

    instances: list["FakeCapturePool"] = []
    server: MockSkycap

    def __init__(self, urls: list[str]) -> None:
        self.urls, self.closed = urls, False
        self.metas: list[dict[str, Any]] = []
        self.finished: dict[str, dict[str, Any]] = {}
        self._n = 0
        FakeCapturePool.instances.append(self)

    @contextlib.asynccontextmanager
    async def trajectory(self, meta: dict[str, Any], *, paths: str = "all") -> Any:
        self._n += 1
        tid = f"tr{self._n}"
        self.metas.append(meta)
        trajectory = FakeTrajectory(self, tid, self.server.base_url(tid))
        try:
            yield trajectory
        except BaseException:
            if trajectory.result is None:
                await trajectory.finish({"error": True})
            raise

    async def close(self) -> None:
        self.closed = True


@dataclass
class FakeOutcome:
    trajectory_id: Any
    samples: list[Any] = field(default_factory=list)
    reward: float = 0.0
    stop_reason: str = "complete"
    e2e_time: float | None = None
    unbridged_calls: int = 0
    missing_routes: bool = False


class FakeAttempts:
    def __init__(self) -> None:
        self.attempts: list[dict[str, Any]] = []

    def start(self) -> None:
        self.attempts.append({"exception": None})

    def record(self, result: Any) -> None:
        self.attempts[-1]["agent_sec"] = (
            result.agent_execution.finished_at - result.agent_execution.started_at
        ).total_seconds()

    def fail(self, error: BaseException) -> None:
        self.attempts[-1]["exception"] = type(error).__name__


def fake_split(sample: FakeSample) -> Any:
    if 1 not in sample.loss_mask:
        return None
    first = sample.loss_mask.index(1)
    return SimpleNamespace(
        prompt=sample.input_ids[:first],
        response=sample.input_ids[first:],
        loss_mask=sample.loss_mask[first:],
        routes=None,
        media=sample.media,
    )


def fake_compose(outcomes: list[FakeOutcome], **kw: Any) -> dict[str, Any]:
    """SkyRL's `compose` shape: one row per path, a failed instance masked whole."""
    failed = {o.trajectory_id.instance_id for o in outcomes if o.stop_reason == "error"}
    out: dict[str, Any] = {
        k: []
        for k in (
            "prompt_token_ids",
            "response_ids",
            "rewards",
            "loss_masks",
            "stop_reasons",
            "trajectory_ids",
            "is_last_step",
            "pixel_values",
            "image_grid_thw",
        )
    }
    for o in outcomes:
        masked = o.trajectory_id.instance_id in failed
        rows = [] if masked else [r for r in map(fake_split, o.samples) if r is not None]
        rows = rows or [SimpleNamespace(prompt=[0], response=[0], loss_mask=[0], media=[])]
        for i, row in enumerate(rows):
            out["prompt_token_ids"].append(row.prompt)
            out["response_ids"].append(row.response)
            out["rewards"].append(0.0 if masked else o.reward)
            out["loss_masks"].append(row.loss_mask)
            out["stop_reasons"].append("error" if masked else o.stop_reason)
            out["trajectory_ids"].append(o.trajectory_id)
            out["is_last_step"].append(i == len(rows) - 1)
            out["pixel_values"].append([m.data["pixel_values"][0] for m in row.media])
            out["image_grid_thw"].append([m.data["image_grid_thw"][0] for m in row.media])
    out["rollout_metrics"] = {"compose/include_images": kw["include_images"]}
    return out


class PathRuleError(Exception):
    pass


class NoLimit:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: object) -> None:
        return None


def fake_hooks(server: MockSkycap) -> SkyrlHooks:
    FakeCapturePool.server = server
    return SkyrlHooks(
        CapturePool=FakeCapturePool,
        PathRuleError=PathRuleError,
        load_rule=lambda spec: None,
        compose=fake_compose,
        split=fake_split,
        TrialOutcome=FakeOutcome,
        TrialAttempts=FakeAttempts,
        trial_metrics=lambda trials: {
            "generate/harbor/num_attempts": sum(len(t.attempts) for t in trials)
        },
        build_vllm_cache_salt=lambda version, model: f"{version}-{model}",
        create_rate_limiter=lambda cfg: NoLimit(),
    )


def generator_cfg(**overrides: Any) -> Any:
    ie = SimpleNamespace(
        served_model_name="policy",
        enable_return_routed_experts=False,
        enable_return_sample_support_set=False,
    )
    cfg = SimpleNamespace(
        step_wise_trajectories=True,
        merge_stepwise_output=False,
        inference_engine=ie,
        use_cache_salt=True,
        apply_overlong_filtering=True,
        timeout_mask_instance_fraction=0.25,
        sampling_params=SimpleNamespace(top_k=-1),
        rate_limit=None,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


@dataclass
class TrajectoryID:
    instance_id: str
    repetition_id: int


# --------------------------------------------------------------------------- worlds


def libero_pool(size: int = 1) -> WarmWorldPool:
    spec = WorkerSpec.from_task(
        TASK, sandbox="local", engine_python=sys.executable, physics="reference"
    )
    return WarmWorldPool(spec, subprocess_worker_factory(), GpuPool([]), size=size)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


async def episode_on_pool(
    server: MockSkycap, config: ChamberSkycapConfig, *, tid: str = "tr1", **kw: Any
) -> tuple[Any, WarmWorldPool]:
    pool = libero_pool()
    try:
        slot = await pool.acquire()
        try:
            episode = await run_skycap_episode(
                slot.worker,
                RolloutRequest(task_dir=TASK, seed=0),
                base_url=server.base_url(tid),
                model="policy",
                config=config,
                **kw,
            )
        finally:
            await pool.release(slot)
        return episode, pool
    finally:
        await pool.close()


def user_turns(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in messages if m["role"] == "user"]


# --------------------------------------------------------------------------- the episode


def test_multiturn_png_frames_auth_and_cache_salt_reach_the_trajectory_url() -> None:
    with MockSkycap(always(f"{THINK}\n{ACTION}")) as server:
        config = ChamberSkycapConfig(max_turns=3, stop_on_success=False, max_tokens=64)
        episode, pool = run(
            episode_on_pool(server, config, api_key="secret", cache_salt="v3-policy")
        )
    calls = server.of("tr1")
    assert len(calls) == 3 and episode.turns == 3 and episode.sim_steps == 3
    for call in calls:
        assert call["headers"]["Authorization"] == "Bearer secret"
        assert call["body"]["cache_salt"] == "v3-policy"
        assert call["body"]["model"] == "policy"
        assert call["body"]["max_tokens"] == 64 and call["body"]["temperature"] == 1.0
    first = calls[0]["body"]["messages"]
    assert [m["role"] for m in first] == ["system", "user"]
    images = [p for p in first[1]["content"] if p["type"] == "image_url"]
    assert len(images) == CAMERAS
    for part in images:
        url = part["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        assert base64.b64decode(url.split(",", 1)[1])[:8] == b"\x89PNG\r\n\x1a\n"
    assert "Pick up the black bowl" in first[1]["content"][-1]["text"]
    # system -> user(images) -> assistant -> user(next images) -> assistant -> user ...
    third = calls[2]["body"]["messages"]
    assert [m["role"] for m in third] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert all(count_images([m]) == CAMERAS for m in user_turns(third))
    assert pool.counters.boots == 1 and pool.counters.restarts == 0


def test_think_replies_parse_outside_the_scratchpad_and_replay_verbatim() -> None:
    reply = f"{THINK}\n{ACTION}"
    with MockSkycap(always(reply)) as server:
        config = ChamberSkycapConfig(max_turns=2, stop_on_success=False)
        episode, _ = run(episode_on_pool(server, config))
    second = server.of("tr1")[1]["body"]["messages"]
    assistant = [m for m in second if m["role"] == "assistant"]
    assert assistant == [{"role": "assistant", "content": reply}]  # `<think>` kept, raw
    assert episode.texts == [reply, reply] and episode.format_errors == 0
    assert episode.reasoning and "scratch list" in episode.reasoning[0]
    spec = SimpleNamespace(dim=7, low=-1.0, high=1.0)
    assert parse_skycap_action(reply, spec, 1) == [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    chunk = f"{THINK} [[2, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1]]"
    assert parse_skycap_action(chunk, spec, 2)[0] == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        parse_skycap_action("<think>[1, 2]</think> I am not sure.", spec, 1)


def test_max_history_images_bounds_the_frames_in_every_prompt() -> None:
    with MockSkycap(always(ACTION)) as server:
        config = ChamberSkycapConfig(max_turns=6, max_history_images=2, stop_on_success=False)
        episode, _ = run(episode_on_pool(server, config))
    calls = server.of("tr1")
    assert len(calls) == 6
    for call in calls:
        messages = call["body"]["messages"]
        with_images = [m for m in user_turns(messages) if count_images([m])]
        assert len(with_images) <= 2
        assert count_images(messages) <= 2 * CAMERAS
    last = calls[-1]["body"]["messages"]
    turns = user_turns(last)
    assert len(turns) == 6
    stripped = turns[:-2]
    assert all(m["content"][0]["text"] == OMITTED_IMAGES_TEXT for m in stripped)
    assert all("Step" in m["content"][-1]["text"] for m in stripped)  # text summary kept
    assert episode.messages[-1]["role"] == "assistant"


def test_malformed_replies_get_a_format_error_and_keep_the_warm_world() -> None:
    def reply(trajectory: str, call: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return chat("I would rather not." if call % 2 == 0 else ACTION)

    with MockSkycap(reply) as server:
        config = ChamberSkycapConfig(max_turns=4, stop_on_success=False)
        episode, pool = run(episode_on_pool(server, config))
    calls = server.of("tr1")
    assert episode.format_errors == 2 and episode.sim_steps == 2 and episode.turns == 4
    retry = calls[1]["body"]["messages"][-1]
    assert retry["role"] == "user" and "no valid action" in retry["content"]
    assert "JSON list of 7 numbers" in retry["content"]
    assert pool.counters.restarts == 0 and pool.counters.boots == 1

    with MockSkycap(always("no idea")) as server:
        config = ChamberSkycapConfig(max_turns=3, stop_on_success=False, on_malformed="noop")
        episode, pool = run(episode_on_pool(server, config))
    assert episode.format_errors == 3 and episode.sim_steps == 3  # zero actions stepped
    assert pool.counters.restarts == 0


def test_format_penalty_shapes_the_reward_by_the_malformed_fraction() -> None:
    def reply(trajectory: str, call: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return chat("I would rather not." if call % 2 == 0 else ACTION)

    rewards = []
    for penalty in (0.0, 0.5):
        with MockSkycap(reply) as server:
            config = ChamberSkycapConfig(max_turns=4, stop_on_success=False, format_penalty=penalty)
            episode, _ = run(episode_on_pool(server, config))
        assert episode.format_errors == 2 and episode.turns == 4
        rewards.append(episode.reward)
    assert rewards[1] == pytest.approx(rewards[0] - 0.5 * 2 / 4)
    with pytest.raises(ValueError, match="format_penalty"):
        ChamberSkycapConfig(format_penalty=-1.0)


def test_world_reuse_requires_an_explicit_action_rejection() -> None:
    from chamber.rollout.protocol import PolicyError

    assert world_broken(PolicyError("model down"))
    assert world_broken(WorkerCallError("bad action"))
    assert not world_broken(WorkerCallError("bad action", error_kind="invalid_action"))
    assert world_broken(WorkerCrashedError("rc=-9"))
    assert world_broken(TimeoutError())
    assert world_broken(asyncio.CancelledError())


def test_action_spec_comes_from_the_reset_observation() -> None:
    worker = SimpleNamespace(capabilities=SimpleNamespace(extra={"action_dim": 3}))
    spec = _action_spec(worker, {"action_dim": 7, "instruction": "go"})
    assert (spec.dim, spec.low, spec.high, spec.instruction) == (7, -1.0, 1.0, "go")


# --------------------------------------------------------------------------- the generator


def batch(instances: int, reps: int) -> dict[str, Any]:
    ids = [TrajectoryID(f"inst{i}", r) for i in range(instances) for r in range(reps)]
    return {
        "prompts": [str(TASK)] * len(ids),
        "env_classes": ["chamber"] * len(ids),
        "env_extras": [
            {"data_source": "libero-spatial", "extra_info": {"task_dir": str(TASK), "seed": i}}
            for i in range(instances)
            for _ in range(reps)
        ],
        "sampling_params": None,
        "trajectory_ids": ids,
        "batch_metadata": SimpleNamespace(global_step=3, training_phase="train"),
    }


def test_generate_returns_generator_output_and_reuses_one_warm_worker() -> None:
    async def main(server: MockSkycap) -> tuple[Any, ChamberSkycapGenerator, WarmWorldPool]:
        pool = libero_pool(size=1)
        gen = ChamberSkycapGenerator(
            generator_cfg(),
            {"max_turns": 2, "stop_on_success": False},
            [server.url],
            pool,
            inference_engine_client=SimpleNamespace(weight_version=5),
            include_images=True,
            hooks=fake_hooks(server),
        )
        try:
            out = await gen.generate(batch(instances=2, reps=2), disable_tqdm=True)
        finally:
            await gen.close()
        return out, gen, pool

    with MockSkycap(always(f"{THINK}\n{ACTION}")) as server:
        out, gen, pool = run(main(server))

    assert len(out["rewards"]) == 4 and all(r == 0.0 for r in out["rewards"])  # verified
    assert out["stop_reasons"] == ["complete"] * 4 and all(out["is_last_step"])
    assert all(m == [1] * 6 for m in out["loss_masks"])  # 2 model calls x 3 sampled tokens
    assert all(len(p) == 2 * CAMERAS for p in out["pixel_values"])
    assert all(len(g) == 2 * CAMERAS for g in out["image_grid_thw"])
    assert out["rollout_metrics"]["compose/include_images"] is True
    m = out["rollout_metrics"]
    assert m["chamber/worker_boots"] == pool.size == 1
    assert m["chamber/worker_reuses"] == 3 and m["chamber/worker_restarts"] == 0
    assert m["chamber/episodes"] == 4 and m["generate/harbor/num_attempts"] == 4
    assert m["chamber/sim_step_sec_mean"] > 0 and m["chamber/reset_sec_mean"] > 0
    capture = gen.pool
    assert capture.closed and pool._closed  # close() closed both pools
    # Each call carried its trajectory's own key and the weight-versioned cache salt.
    for call in server.calls:
        tid = call["trajectory"]
        assert call["headers"]["Authorization"] == f"Bearer key-{tid}"
        assert call["body"]["cache_salt"] == "5-policy"
    assert sorted(meta["seed"] for meta in capture.metas) == [0, 0, 1, 1]
    assert all(a["reward"] == 0.0 and "breakdown" in a for a in capture.finished.values())
    assert all(a["harness_exit_code"] is None for a in capture.finished.values())


def test_skycap_records_harness_exit_codes(monkeypatch):
    original = ChamberSkycapGenerator._run_episode

    async def with_exit(self, worker, request, *args, **kwargs):
        episode = await original(self, worker, request, *args, **kwargs)
        episode.harness_exit_code = (0, 75)[request.seed]
        episode.harness_log = "private log"
        return episode

    monkeypatch.setattr(ChamberSkycapGenerator, "_run_episode", with_exit)

    async def main(server):
        gen = ChamberSkycapGenerator(
            generator_cfg(),
            {"max_turns": 1},
            [server.url],
            libero_pool(size=1),
            hooks=fake_hooks(server),
        )
        try:
            await gen.generate(batch(instances=2, reps=1), disable_tqdm=True)
            return list(gen.pool.finished.values())
        finally:
            await gen.close()

    with MockSkycap(always(f"{THINK}\n{ACTION}")) as server:
        annotations = run(main(server))
    assert sorted(a["harness_exit_code"] for a in annotations) == [0, 75]
    assert all("harness_log" not in a for a in annotations)


def test_a_failing_model_server_masks_the_rollout_and_retries_with_a_fresh_world() -> None:
    def reply(trajectory: str, call: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return (500, {"error": "engine down"}) if trajectory == "tr1" else chat(ACTION)

    async def main(server: MockSkycap) -> tuple[Any, WarmWorldPool]:
        pool = libero_pool(size=1)
        gen = ChamberSkycapGenerator(
            generator_cfg(),
            ChamberSkycapConfig(max_turns=1),
            [server.url],
            pool,
            hooks=fake_hooks(server),
        )
        try:
            return await gen.generate(batch(1, 1), disable_tqdm=True), pool
        finally:
            await gen.close()

    with MockSkycap(reply) as server:
        out, pool = run(main(server))
    # Attempt 1 hit the 500, attempt 2 trained on a fresh checkout.
    assert out["stop_reasons"] == ["complete"] and out["loss_masks"] == [[1, 1, 1]]
    assert out["rollout_metrics"]["generate/harbor/num_attempts"] == 2
    assert pool.counters.restarts == 1 and pool.counters.boots == 2


def test_context_length_ends_the_episode_with_reward_zero() -> None:
    def reply(trajectory: str, call: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if call == 0:
            return chat(ACTION)
        return 400, {"error": {"code": "context_length_exceeded", "message": "too long"}}

    with MockSkycap(reply) as server:
        config = ChamberSkycapConfig(max_turns=5, stop_on_success=False)
        episode, pool = run(episode_on_pool(server, config))
    assert episode.stop_reason == "context_length" and episode.turns == 1
    assert pool.counters.restarts == 0


def test_generator_rejects_non_stepwise_configs() -> None:
    with MockSkycap(always(ACTION)) as server:
        hooks = fake_hooks(server)
        with pytest.raises(ValueError, match="step_wise_trajectories"):
            ChamberSkycapGenerator(
                generator_cfg(step_wise_trajectories=False), None, [server.url], None, hooks=hooks
            )
        with pytest.raises(ValueError, match="merge_stepwise_output"):
            ChamberSkycapGenerator(
                generator_cfg(merge_stepwise_output=True), None, [server.url], None, hooks=hooks
            )
        with pytest.raises(ValueError, match="unknown ChamberSkycapConfig"):
            ChamberSkycapGenerator(generator_cfg(), {"nope": 1}, [server.url], None, hooks=hooks)


# --------------------------------------------------------------------------- dataset + layering


def test_prepare_script_rows_round_trip_through_the_dataset(tmp_path: Path) -> None:
    script = REPO / "examples" / "rl_skyrl" / "prepare_chamber_dataset.py"
    out = subprocess.run(
        [sys.executable, str(script), "--tasks", str(TASK), "--train-seeds", "3"]
        + ["--val-seeds", "1", "--output_dir", str(tmp_path), "--format", "jsonl"],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert rows[0] == {
        "prompt": str(TASK),
        "data_source": "libero-spatial",
        "env_class": "chamber",
        "extra_info": {"task_dir": str(TASK), "seed": 0},
    }
    dataset = ChamberTaskDataset([str(tmp_path / "train.jsonl")])
    assert len(dataset) == 3
    assert dataset[2] == {
        "prompt": str(TASK),
        "env_class": "chamber",
        "env_extras": {
            "data_source": "libero-spatial",
            "extra_info": {"task_dir": str(TASK), "seed": 2},
        },
        "uid": "2",
    }
    val = ChamberTaskDataset(str(tmp_path / "validation.jsonl"))
    assert val[0]["env_extras"]["extra_info"]["seed"] == 3  # disjoint from train seeds
    assert len(ChamberTaskDataset([str(TASK.parent)])) == 2  # a suite dir: every task


def test_prepare_explicit_registry_beats_local_suite_and_limits_tasks(tmp_path: Path) -> None:
    # A local benchmark with the same name and version exists in this checkout.
    registry = tmp_path / "registry.json"
    entry = {"name": "libero-spatial", "version": "1.0", "path": "nested"}
    registry.write_text(json.dumps([entry]))
    suite = tmp_path / "nested"
    for name in ("c", "b", "a"):
        task = suite / "tasks" / name
        task.mkdir(parents=True)
        (task / "task.toml").touch()
    (suite / "dataset.toml").write_text(
        '[dataset]\nname = "libero-spatial"\nversion = "1.0"\ntasks = ["tasks/*"]\n'
    )
    script = REPO / "examples" / "rl_skyrl" / "prepare_chamber_dataset.py"
    subprocess.run(
        [sys.executable, str(script), "--dataset", "libero-spatial@1.0"]
        + ["--registry", str(registry)]
        + ["--max-tasks", "2", "--train-seeds", "2", "--val-seeds", "1"]
        + ["--output_dir", str(tmp_path), "--format", "jsonl"],
        cwd=REPO,
        check=True,
    )
    train = ChamberTaskDataset(str(tmp_path / "train.jsonl"))
    expected = [str(suite / "tasks" / name) for name in ("a", "b")]
    assert [row["prompt"] for row in train] == expected * 2
    assert all(row["env_extras"]["data_source"] == "libero-spatial" for row in train)
    val = ChamberTaskDataset(str(tmp_path / "validation.jsonl"))
    assert [row["prompt"] for row in val] == expected
    assert all(row["env_extras"]["extra_info"]["seed"] == 2 for row in val)


def test_adapter_imports_no_harbor_skyrl_or_skycap() -> None:
    code = (
        "import sys, chamber.rollout.skyrl_adapter\n"
        "from chamber.rollout import ChamberSkycapConfig, ChamberSkycapGenerator\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('harbor', 'skyrl', 'skycap')]\n"
        "assert not bad, bad\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert out.returncode == 0, out.stderr
