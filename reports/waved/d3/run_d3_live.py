"""Wave D3 live driver (runs on the GPU host): real Genesis / MuJoCo Warp native worlds.

`e2e <task>`: stage the task (`compile_task`), start its world process exactly as the
RuntimeSpec says (`python -m chamber.runtime.world_main ...`, the single-env
`from_config` world entry), run `solution/solve.sh` (oracle) or finish at once (nop) against
it, then grade the signed record with `python -m chamber.runtime.verify_runner`.

`bench <task>`: the batched world (`NativeBatchedWorld`, `num_envs` envs in lockstep):
prewarm, reset, `steps` control steps of a fixed action, env-steps/s, the per-env physics
state and an env-0 camera frame (PNG).

Paths of the sandbox (`/chamber/task/world`, `/tests`, `/logs/...`) are mapped onto an
output dir; `/tmp` stays a trusted root (`CHAMBER_WORLD_UNTRUSTED_ROOTS=/app`) because the
host's venv and the patched source live there.
"""

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _map(value: str, staged: Path, out: Path) -> str:
    return (
        value.replace("/chamber/task/world", str(staged / "world"))
        .replace("/tests", str(staged / "tests"))
        .replace("/logs/artifacts", str(out / "artifacts"))
        .replace("/logs/verifier", str(out / "verifier"))
    )


def stage(task: Path, out: Path) -> tuple[Path, Any]:
    from chamber.format.build import load_runtime_spec
    from chamber.format.stage import compile_task

    staged = out / "staged" / task.name
    if not staged.exists():
        compile_task(task, staged)
    spec, _ = load_runtime_spec(staged)
    return staged, spec


def e2e(
    task: Path, out: Path, policy: str, timeout: float, world_python: str = ""
) -> dict[str, Any]:
    from chamber.format.build import verify_env, world_env, world_python_env

    out.mkdir(parents=True, exist_ok=True)
    staged, spec = stage(task, out)
    secret = secrets.token_hex(32)
    port = _port()
    base = {**os.environ, "CHAMBER_WORLD_UNTRUSTED_ROOTS": "/app"}
    wenv = {k: _map(v, staged, out) for k, v in world_env(spec).items()}
    wenv["CHAMBER_WORLD_PORT"] = str(port)
    wenv["CHAMBER_RECORD_SECRET"] = secret
    python_env = world_python_env(
        os.environ.get("WORLD_PYTHONPATH") or os.environ.get("PYTHONPATH", "")
    )
    command = list(spec.process("world").command)
    command[0] = world_python or sys.executable
    log = (out / "world.log").open("w")
    t0 = time.time()
    world = subprocess.Popen(
        command, env={**base, **python_env, **wenv}, cwd="/", stdout=log, stderr=log
    )
    try:
        agent_env = {
            **base,
            "CHAMBER_WORLD_PORT": str(port),
            "CHAMBER_WORLD_URL": f"http://127.0.0.1:{port}",
            "PATH": f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}",
        }
        if policy == "oracle":
            script = ["bash", str(staged / "solution" / "solve.sh")]
        else:
            script = [
                sys.executable,
                "-c",
                "from chamber.runtime.client import WorldClient\n"
                "c = WorldClient(); c.wait_ready(timeout_s=300)\n"
                "print('finish:', c.finish().model_dump())",
            ]
        agent = subprocess.run(
            script, env=agent_env, capture_output=True, text=True, timeout=timeout
        )
        (out / "agent.log").write_text(agent.stdout + agent.stderr)
        episode_s = time.time() - t0
    finally:
        world.terminate()
        try:
            world.wait(timeout=30)
        except subprocess.TimeoutExpired:
            world.kill()
        log.close()
    venv = {k: _map(v, staged, out) for k, v in verify_env(spec).items()}
    venv["CHAMBER_RECORD_SECRET"] = secret
    (out / "verifier").mkdir(exist_ok=True)
    grade = subprocess.run(
        [sys.executable, "-m", "chamber.runtime.verify_runner"],
        env={**base, **venv},
        capture_output=True,
        text=True,
        cwd="/",
        timeout=300,
    )
    (out / "verify.log").write_text(grade.stdout + grade.stderr)
    reward = json.loads((out / "verifier" / "reward.json").read_text())
    record = json.loads((out / "artifacts" / "episode_record.json").read_text())
    return {
        "task": str(task),
        "policy": policy,
        "agent_rc": agent.returncode,
        "verify_rc": grade.returncode,
        "reward": reward,
        "episode_wall_s": round(episode_s, 2),
        "total_steps": record.get("total_steps"),
        "metrics": record.get("metrics"),
        "keyframes": sorted(p.name for p in (out / "artifacts").rglob("*.png"))[:16],
    }


def _world(task: Path, out: Path, num_envs: int, cls_path: str) -> Any:
    from chamber.format.build import world_env
    from chamber.sdk.config import WorldConfig

    staged, spec = stage(task, out)
    env = world_env(spec)
    os.environ["CHAMBER_TASK_WORLD_DIR"] = str(staged / "world")
    os.environ["CHAMBER_WORLD_UNTRUSTED_ROOTS"] = "/app"
    data = json.loads(env["CHAMBER_WORLD_CONFIG"])
    data["scene_config"] = _map(data["scene_config"], staged, out)
    module, name = cls_path.split(":")
    import importlib

    cls = getattr(importlib.import_module(module), name)
    return cls(WorldConfig.from_mapping(data), num_envs=num_envs)


def bench(task: Path, out: Path, cls_path: str, num_envs: int, steps: int, action: list) -> dict:
    from chamber.sdk.png import encode_png

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    world = _world(task, out, num_envs, cls_path)
    world.prewarm()
    build_s = time.time() - t0
    t0 = time.time()
    world.reset_batch(list(range(num_envs)))
    reset_s = time.time() - t0
    before = [world.backend.state(i) for i in range(num_envs)]
    acts = [list(action)] * num_envs
    world.step_batch(acts)  # First stepped control (warms any remaining kernels).
    t0 = time.time()
    for _ in range(steps):
        world.step_batch(acts)
    loop_s = time.time() - t0
    after = [world.backend.state(i) for i in range(num_envs)]
    frames = {}
    obs = world.observe_batch()[0]
    for cam in world.config.cameras:
        img = np.ascontiguousarray(np.asarray(obs.frames[cam], np.uint8)[..., :3])
        path = out / f"frame_{cam}.png"
        path.write_bytes(encode_png(img.shape[1], img.shape[0], img.tobytes()))
        frames[cam] = {"path": str(path), "shape": list(img.shape), "std": float(img.std())}
    proprio0 = obs.proprio
    result = {
        "task": str(task),
        "world": cls_path,
        "physics_backend": world.backend.name,
        "num_envs": num_envs,
        "control_steps": steps,
        "substeps": int(getattr(world.backend, "substeps", 1)),
        "build_prewarm_s": round(build_s, 2),
        "reset_s": round(reset_s, 3),
        "loop_s": round(loop_s, 3),
        "env_steps_per_s": round(num_envs * steps / loop_s, 1),
        "physics_steps_per_s": round(
            num_envs * steps * int(getattr(world.backend, "substeps", 1)) / loop_s, 1
        ),
        "frames": frames,
        "proprio_env0_keys": sorted(proprio0),
        "metrics_env0": world.metrics_batch()[0],
    }
    result["bodies_before_env0"] = before[0]["bodies"]
    result["bodies_after_env0"] = after[0]["bodies"]
    free = [n for n, b in after[0]["bodies"].items() if "pos" in b and n in before[0]["bodies"]]
    disp = {}
    for name in free:
        moved = [
            float(
                np.linalg.norm(
                    np.subtract(after[i]["bodies"][name]["pos"], before[i]["bodies"][name]["pos"])
                )
            )
            for i in range(num_envs)
        ]
        disp[name] = {"mean": round(float(np.mean(moved)), 4), "min": round(min(moved), 4)}
    result["displacement_m"] = disp
    world.close()
    (out / "bench.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["e2e", "bench"])
    ap.add_argument("task", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--policy", default="oracle", choices=["oracle", "nop"])
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--world", default="")
    ap.add_argument("--world-python", default="")
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--action", default="[1.0, 0.0]")
    args = ap.parse_args()
    if args.stage == "e2e":
        res = e2e(args.task.resolve(), args.out, args.policy, args.timeout, args.world_python)
    else:
        res = bench(
            args.task.resolve(),
            args.out,
            args.world,
            args.num_envs,
            args.steps,
            json.loads(args.action),
        )
    (args.out / f"{args.stage}_{args.policy}.json").write_text(
        json.dumps(res, indent=2, default=str)
    )
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("bodies")}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
