"""EFE (original Docker images + verifier) vs Chamber (warm pool) parity audit and speed runs, on
one Docker host.

    python bench_driver.py audit  --kind mw|lmx --out DIR
    python bench_driver.py layer1 --kind mw|lmx --out DIR [--episodes 16] [--workers 8]
    python bench_driver.py layer2 --kind mw|lmx --out DIR --base-url http://127.0.0.1:8000
    [--episodes 16]
    python bench_driver.py efe-verify --kind mw|lmx --actions A.npy --out DIR

The Chamber side is `chamber.rollout` (`WarmWorldPool` + `AsyncRolloutPool`,
`OpenAICompatVlmPolicy`,
`export_rollout_atif`) driving `efe_world_worker.py` inside the task's own verifier image (`docker
run -i`). The EFE
side is the task's own images: the verifier image runs `/tests/test.sh` (EFE's grader, `grade.py`: a
fresh-process
replay) and the environment image renders frames with the tool's own `render()`.

Image tags (built from the task's own Dockerfiles before any timed run): efe-bench/<kind>-env,
efe-bench/<kind>-verifier.
"""

import argparse
import asyncio
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = Path(os.environ.get("EFE_TASKS", "/opt/efe_bench/tasks"))
CHAMBER_SRC = Path(os.environ.get("CHAMBER_SRC", "/opt/chamber-run/src/src"))
KINDS = {
    "mw": {
        "task": TASKS / "metaworldplus-assembly-i00-privileged",
        "cameras": ("front", "topview"),
        "primary": "front",
        "cpus": 2,
        "memory": "5g",
        "dim": 4,
    },
    "lmx": {
        "task": TASKS
        / "libero-max-goal-akita-black-bowl-in-wooden-cabinet-top-target-relocation-i00-privileged",
        "cameras": ("agentview", "wrist"),
        "primary": "agentview",
        "cpus": 4,
        "memory": "10g",
        "dim": 7,
    },
}


def image(kind: str, role: str) -> str:
    return f"efe-bench/{kind}-{role}"


def oracle_actions(kind: str) -> np.ndarray:
    sol = KINDS[kind]["task"] / "solution"
    if kind == "mw":
        with np.load(sol / "oracle.npz", allow_pickle=False) as d:
            return np.asarray(d["actions"], dtype=np.float64)
    return np.asarray(np.load(sol / "oracle.npy", allow_pickle=False), dtype=np.float64)


def jdump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_default) + "\n")


def _default(o: Any) -> Any:
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "to_dict"):
        return o.to_dict()
    return str(o)


# --------------------------------------------------------------------------- Chamber worker


def worker_command(kind: str, name: str = "{worker_id}") -> list[str]:
    k = KINDS[kind]
    return [
        "docker", "run", "-i", "--rm", "--name", f"chamber-{name}",
        "--network", "none", "--cpus", str(k["cpus"]), "--memory", k["memory"],
        "--pids-limit", "1024",
        "-e", "LP_NUM_THREADS=0", "-e", "CHAMBER_PY=/chamber/py",
        "-v", f"{CHAMBER_SRC}:/chamber/py:ro",
        "-v", f"{HERE / 'efe_world_worker.py'}:/chamber/efe_world_worker.py:ro",
        image(kind, "verifier"),
        "python", "/chamber/efe_world_worker.py", "--kind", kind, "--tests", "/tests",
    ]  # fmt: skip


def worker_spec(kind: str):
    from chamber.rollout import WorkerSpec

    return WorkerSpec(
        name=f"efe-{kind}",
        command=tuple(worker_command(kind)),
        vram_gb=0.0,
        gpus=0,
        startup_timeout_s=600.0,
        task_dir=str(KINDS[kind]["task"]),
        engine="efe-" + kind,
        warm_reset=True,
    )


def remove_containers(prefix: str = "chamber-efe-") -> None:
    ids = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name={prefix}"], capture_output=True, text=True
    ).stdout.split()
    if ids:
        subprocess.run(["docker", "rm", "-f", *ids], capture_output=True)


# --------------------------------------------------------------------------- EFE side


def efe_verify(kind: str, actions: np.ndarray, work: Path) -> dict[str, Any]:
    """EFE's own verifier on `actions`: `/tests/test.sh` in the task's verifier image (fresh-process
    replay)."""
    out, logs = work / "output", work / "logs"
    shutil.rmtree(work, ignore_errors=True)
    out.mkdir(parents=True)
    logs.mkdir(parents=True)
    a = np.asarray(actions, dtype=np.float64)
    np.savez(out / "trajectory.npz", actions=a)
    k = KINDS[kind]
    t0 = time.monotonic()
    p = subprocess.run(
        [
            "docker", "run", "--rm", "--network", "none", "--cpus", str(k["cpus"]),
            "--memory", k["memory"], "-v", f"{out}:/app/output", "-v", f"{logs}:/logs/verifier",
            image(kind, "verifier"), "bash", "/tests/test.sh",
        ],
        capture_output=True, text=True, timeout=1800,
    )  # fmt: skip
    wall = time.monotonic() - t0
    res: dict[str, Any] = {"exit_code": p.returncode, "wall_s": round(wall, 2), "n_actions": len(a)}
    for name in ("reward.json", "replay-0.json"):
        f = logs / name
        if f.is_file():
            res[name.removesuffix(".json").replace("-", "_")] = json.loads(f.read_text())
    if "reward" not in res:
        res["stderr_tail"] = (p.stdout + p.stderr)[-1500:]
    replay = res.get("replay_0") or {}
    res["success"] = bool((res.get("reward") or {}).get("success"))
    res["state_sha"] = replay.get("state_sha")
    return res


EFE_FRAMES = r"""
import json, sys, numpy as np
kind, n_mid, cams = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
A = np.load("/work/actions.npy")
out = {}
if kind == "mw":
    import mw_tool
    s = mw_tool.Session("/app/instance.npz")
    def grab(tag):
        for c in cams:
            out[f"{tag}_{c}"] = s.render(c, (320, 240))
        out[f"{tag}_integration"] = mw_tool.integration(s.env)
        out[f"{tag}_eef"] = s.env.tcp_center.copy()
    grab("t0")
    for a in A[:n_mid]:
        s.step(a)
    grab("mid")
    for a in A[n_mid:]:
        s.step(a)
    grab("final")
    meta = {"success": bool(s.info["success"]), "state_sha": s.state_sha()}
else:
    import lmx_tool, mujoco
    s = lmx_tool.Session("/app/instance.json")
    def integ():
        m, d = s.sim.model._model, s.sim.data._data
        a = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(m, d, a, mujoco.mjtState.mjSTATE_INTEGRATION)
        return a
    def grab(tag):
        for c in cams:
            out[f"{tag}_{c}"] = s.render(c, 256)
        out[f"{tag}_integration"] = integ()
        out[f"{tag}_eef"] = s.eef()["pos"]
    grab("t0")
    for a in A[:n_mid]:
        s.step(a)
    grab("mid")
    for a in A[n_mid:]:
        if s.done:
            break
        s.step(a)
    grab("final")
    meta = {"success": bool(s.success), "state_sha": s.state_sha(), "initial_state_sha":
    s.initial_state_sha}
np.savez("/work/frames.npz", **out)
print(json.dumps(meta))
"""


def efe_frames(kind: str, actions: np.ndarray, n_mid: int, work: Path) -> tuple[dict, dict]:
    """Frames rendered by EFE's own tool in the task's ORIGINAL environment image (no Chamber
    code)."""
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    np.save(work / "actions.npy", np.asarray(actions, dtype=np.float64))
    (work / "frames.py").write_text(EFE_FRAMES)
    k = KINDS[kind]
    p = subprocess.run(
        [
            "docker", "run", "--rm", "--network", "none", "--cpus", str(k["cpus"]),
            "--memory", k["memory"], "-e", "LP_NUM_THREADS=2", "-v", f"{work}:/work",
            image(kind, "env"), "python", "/work/frames.py", kind, str(n_mid),
            ",".join(k["cameras"]),
        ],
        capture_output=True, text=True, timeout=1800,
    )  # fmt: skip
    if p.returncode:
        raise RuntimeError(f"EFE frame render failed: {(p.stdout + p.stderr)[-1500:]}")
    meta = json.loads(p.stdout.strip().splitlines()[-1])
    with np.load(work / "frames.npz") as d:
        frames = {key: d[key].copy() for key in d.files}
    return frames, meta


# --------------------------------------------------------------------------- image metrics


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(255.0**2 / mse)


def save_png(path: Path, frame: np.ndarray) -> None:
    from chamber.sdk.frames import frame_png

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(frame_png(np.ascontiguousarray(frame.astype(np.uint8))))


def strip(rows: list[list[np.ndarray]], step: int = 2) -> np.ndarray:
    """A small grid (rows x cols, every frame downscaled by `step`) separated by 4 px white
    lines."""
    small = [[np.ascontiguousarray(f[::step, ::step, :3]) for f in r] for r in rows]
    h, w = small[0][0].shape[:2]
    pad = 4
    grid = np.full(
        (len(small) * (h + pad) - pad, len(small[0]) * (w + pad) - pad, 3), 255, dtype=np.uint8
    )
    for i, r in enumerate(small):
        for j, f in enumerate(r):
            grid[i * (h + pad) : i * (h + pad) + h, j * (w + pad) : j * (w + pad) + w] = f
    return grid


# --------------------------------------------------------------------------- audit


async def audit(kind: str, out: Path) -> dict[str, Any]:
    from chamber.rollout import SubprocessWorldWorker, WorkerCallError

    k = KINDS[kind]
    cams = k["cameras"]
    A = oracle_actions(kind)
    mid = len(A) // 2
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"kind": kind, "task": k["task"].name, "oracle_len": len(A)}
    remove_containers("chamber-audit")
    w = SubprocessWorldWorker(
        f"audit-{kind}",
        worker_command(kind, f"audit-{kind}"),
        log_path=out / f"worker-{kind}.log",
        startup_timeout_s=600,
        call_timeout_s=600,
    )
    t0 = time.monotonic()
    await w.start()
    report["boot_sec"] = round(time.monotonic() - t0, 3)
    report["capabilities"] = {"warm_reset": w.capabilities.warm_reset, **w.capabilities.extra}
    try:
        # Episode 1: oracle, frames at t=0 / mid / final.
        t = time.monotonic()
        o0 = await w.reset(0)
        reset1 = time.monotonic() - t
        r_mid = await w.step_chunk(A[:mid].tolist())
        r_fin = await w.step_chunk(A[mid:].tolist())
        v1 = await w.verify()
        ch = {"t0": o0, "mid": r_mid.observation, "final": r_fin.observation}
        oracle_ch = {
            "success": v1.success,
            "reward": v1.reward,
            "state_sha": r_fin.info["state_sha"],
            "steps": r_fin.observation["state"]["control_steps"],
        }
        report["action_space"] = {
            "action_dim": o0["action_dim"],
            "expected_dim": k["dim"],
            "low": o0["action_low"],
            "high": o0["action_high"],
            "names": o0.get("action_names"),
            "instruction": o0.get("instruction"),
            "cameras": {c: list(o0[c].shape) for c in cams},
        }
        # Physical response: single-axis pushes from the frozen start.
        resp: dict[str, Any] = {}
        for axis in range(3):
            await w.reset(0)
            a = [0.0] * k["dim"]
            a[axis] = 1.0
            if kind == "lmx":
                a[-1] = -1.0
            r = await w.step_chunk([a] * 10)
            d = np.asarray(r.observation["state"]["eef_pos"]) - np.asarray(o0["state"]["eef_pos"])
            resp[f"axis{axis}_+1_x10"] = {
                "eef_delta_m": [round(float(x), 5) for x in d],
                "qpos_l2_change": float(
                    np.linalg.norm(
                        np.asarray(r.observation["state"]["qpos"]) - np.asarray(o0["state"]["qpos"])
                    )
                ),
            }
        bad: dict[str, str] = {}
        for label, a in (("too_short", [0.0] * (k["dim"] - 1)), ("nan", [float("nan")] * k["dim"])):
            await w.reset(0)
            try:
                await w.step(a)
                bad[label] = "ACCEPTED (silent)"
            except WorkerCallError as exc:
                bad[label] = f"rejected: {str(exc)[-140:]}"
        await w.reset(0)
        r = await w.step([5.0] * k["dim"])  # out of range: EFE clips to [-1, 1]
        await w.reset(0)
        r1 = await w.step([1.0] * k["dim"])
        resp["out_of_range_5.0_clipped_like_1.0"] = r.info["state_sha"] == r1.info["state_sha"]
        resp["malformed_actions"] = bad
        report["physical_response"] = resp

        # Zero-leak: episodes 2..9 scribble random actions, episode 10 resets with the same seed.
        rng = np.random.default_rng(7)
        resets = [reset1]
        for _ in range(2, 10):
            t = time.monotonic()
            await w.reset(0)
            resets.append(time.monotonic() - t)
            await w.step_chunk(rng.uniform(-1, 1, (40, k["dim"])).tolist())
        t = time.monotonic()
        o10 = await w.reset(0)
        resets.append(time.monotonic() - t)
        leak = {
            "integration_max_abs_diff": float(
                np.max(np.abs(o10["state"]["integration"] - o0["state"]["integration"]))
            ),
            "state_sha_ep1": o0["state"]["state_sha"],
            "state_sha_ep10": o10["state"]["state_sha"],
            "proprio_max_abs_diff": float(np.max(np.abs(o10["proprio"] - o0["proprio"]))),
            **{f"pixel_mae_{c}": mae(o10[c], o0[c]) for c in cams},
            "reset_sec": [round(x, 4) for x in resets],
        }
        r10 = await w.step_chunk(A.tolist())
        v10 = await w.verify()
        leak["oracle_after_8_dirty_episodes"] = {
            "success": v10.success,
            "state_sha_equal_ep1": r10.info["state_sha"] == oracle_ch["state_sha"],
        }
        report["warm_reset_zero_leak"] = leak

        # nop (all-zero) actions, same length as the oracle.
        Z = np.zeros_like(A)
        await w.reset(0)
        rz = await w.step_chunk(Z.tolist())
        vz = await w.verify()
        nop_ch = {"success": vz.success, "reward": vz.reward, "state_sha": rz.info["state_sha"]}
    finally:
        await w.close()

    # ---- EFE side: the original verifier and the original env image's renders.
    efe_or = efe_verify(kind, A, out / "efe_verify_oracle")
    efe_nop = efe_verify(kind, Z, out / "efe_verify_nop")
    frames, meta = efe_frames(kind, A, mid, out / "efe_frames")
    report["parity"] = {
        "oracle": {"chamber": oracle_ch, "efe_verifier": _slim(efe_or), "efe_env_image": meta},
        "nop": {"chamber": nop_ch, "efe_verifier": _slim(efe_nop)},
    }
    for case in ("oracle", "nop"):
        p = report["parity"][case]
        p["success_match"] = p["chamber"]["success"] == p["efe_verifier"]["success"]
        p["state_sha_match"] = p["chamber"]["state_sha"] == p["efe_verifier"]["state_sha"]
        p["reward_match"] = float(p["chamber"]["reward"]) == float(p["efe_verifier"]["success"])
    report["parity"]["oracle"]["env_image_state_sha_match"] = (
        meta["state_sha"] == oracle_ch["state_sha"]
    )
    pix: dict[str, Any] = {}
    fdir = out / "frames"
    for tag in ("t0", "mid", "final"):
        for c in cams:
            e, cfr = frames[f"{tag}_{c}"], ch[tag][c]
            pix[f"{tag}_{c}"] = {
                "mae": mae(e, cfr),
                "psnr_db": psnr(e, cfr),
                "shape": list(e.shape),
            }
            save_png(fdir / f"{kind}_{tag}_{c}_efe.png", e)
            save_png(fdir / f"{kind}_{tag}_{c}_chamber.png", cfr)
        pix[f"{tag}_integration_max_abs_diff"] = float(
            np.max(np.abs(frames[f"{tag}_integration"] - ch[tag]["state"]["integration"]))
        )
        pix[f"{tag}_eef_pos_efe"] = [round(float(x), 5) for x in frames[f"{tag}_eef"]]
    report["frames"] = pix
    p = k["primary"]
    grid = strip(
        [
            [frames[f"{t}_{p}"] for t in ("t0", "mid", "final")],
            [ch[t][p] for t in ("t0", "mid", "final")],
            [np.abs(frames[f"{t}_{p}"].astype(int) - ch[t][p].astype(int)).astype(np.uint8) * 8
             for t in ("t0", "mid", "final")],
        ]
    )  # fmt: skip
    save_png(fdir / f"{kind}_strip_efe_vs_chamber.png", grid)
    save_png(fdir / f"{kind}_ep1_vs_ep10_reset.png", strip([[o0[p], o10[p]]]))
    jdump(out / f"audit_{kind}.json", report)
    return report


def _slim(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "success": r.get("success"),
        "state_sha": r.get("state_sha"),
        "exit_code": r.get("exit_code"),
        "wall_s": r.get("wall_s"),
        "reward_json": r.get("reward"),
        **({"stderr_tail": r["stderr_tail"]} if "stderr_tail" in r else {}),
    }


# --------------------------------------------------------------------------- speed runs


class Wave:
    def __init__(self) -> None:
        self.t0 = time.monotonic()
        self.done: list[float] = []


async def run_pool(
    kind: str,
    policy: Any,
    out: Path,
    *,
    episodes: int,
    workers: int | None,
    max_turns: int,
    keep_images: bool = False,
    passes: int = 2,
) -> tuple[dict[str, Any], list[Any]]:
    from chamber.gpu.pool import GpuPool
    from chamber.rollout import (
        AsyncRolloutPool,
        RolloutBenchmarkStats,
        RolloutRequest,
        WarmWorldPool,
        subprocess_worker_factory,
    )

    remove_containers()
    spec = worker_spec(kind)
    factory = subprocess_worker_factory(log_dir=out / "workers")
    gpu_pool = GpuPool([])  # EFE tasks are CPU-only (OSMesa): no VRAM demand, CPU-packed workers
    worlds = WarmWorldPool.auto_size(spec, factory, gpu_pool, mode="rl", max_workers=workers)
    pool = AsyncRolloutPool(worlds, policy, max_turns=max_turns, keep_images=keep_images)
    result: dict[str, Any] = {"kind": kind, "pool_size": worlds.size, "passes": []}
    trajs_all = []
    t_boot = time.monotonic()
    await pool.start()
    result["pool_boot_sec"] = round(time.monotonic() - t_boot, 3)
    try:
        for i in range(passes):
            reqs = [
                RolloutRequest(task_dir=str(KINDS[kind]["task"]), seed=0, prompt_id=f"p{i}-{j}")
                for j in range(episodes)
            ]
            t0 = time.monotonic()
            done_at, trajs = [], []
            async for traj in pool.stream(reqs):
                done_at.append(time.monotonic() - t0)
                trajs.append(traj)
            wall = time.monotonic() - t0
            stats = RolloutBenchmarkStats.from_run(
                f"{kind}-pass{i}", trajs, wall_sec=wall, mode="rl", pool_summary=worlds.summary()
            )
            ok = [t for t in trajs if t.error is None]
            n = worlds.size
            result["passes"].append(
                {
                    "pass": i,
                    "label": "cold boot + first waves" if i == 0 else "pure warm reuse",
                    "episodes": len(trajs),
                    "errors": [t.error for t in trajs if t.error][:3],
                    "n_errors": len(trajs) - len(ok),
                    "wall_sec": round(wall + (result["pool_boot_sec"] if i == 0 else 0.0), 3),
                    "wall_sec_excl_boot": round(wall, 3),
                    "first_wave_done_sec": round(done_at[min(n, len(done_at)) - 1], 3),
                    "mean_episode_sec": round(statistics.mean(t.timing.total_sec for t in ok), 4)
                    if ok
                    else None,
                    "std_episode_sec": round(statistics.pstdev(t.timing.total_sec for t in ok), 4)
                    if ok
                    else None,
                    "episodes_per_min": round(60 * len(ok) / wall, 2) if wall else None,
                    "success_rate": round(sum(t.success for t in ok) / max(1, len(ok)), 3),
                    "reset_sec_mean": _mean(t.timing.reset_sec for t in ok),
                    "step_sec_mean": _mean(t.timing.sim_step_sec for t in ok),
                    "policy_sec_mean": _mean(t.timing.policy_infer_sec for t in ok),
                    "verify_sec_mean": _mean(t.timing.verify_sec for t in ok),
                    "state_shas": sorted(
                        {t.turns[-1].info.get("state_sha") for t in ok if t.turns}, key=str
                    ),
                    "stats": stats.to_dict(),
                }
            )
            trajs_all += trajs
        result["pool"] = worlds.summary()
    finally:
        await pool.close()
        remove_containers()
    return result, trajs_all


def _mean(xs) -> float | None:
    xs = list(xs)
    return round(statistics.mean(xs), 4) if xs else None


async def layer1(kind: str, out: Path, episodes: int, workers: int | None) -> dict[str, Any]:
    from chamber.rollout.policies import CallablePolicy

    A = oracle_actions(kind).tolist()
    # The oracle in chunks of <= 64 steps per turn: one wire call stays well under the worker's 120
    # s call timeout
    # even for slow LIBERO steps on a loaded host (a single 247-step chunk timed out with 8
    # workers).
    chunk = 64
    turns = max(1, -(-len(A) // chunk))
    policy = CallablePolicy(
        lambda req: A[req.turn * chunk : (req.turn + 1) * chunk], version="oracle"
    )
    res, _ = await run_pool(kind, policy, out, episodes=episodes, workers=workers, max_turns=turns)
    jdump(out / f"layer1_chamber_{kind}.json", res)
    return res


# --------------------------------------------------------------------------- layer 2 (VLM)

CHUNK = 8


def vlm_prompt(kind: str):
    from chamber.rollout.policies import images_of, png_data_url

    k = KINDS[kind]
    names = (
        "[dx, dy, dz, grip] (hand-target motion x 1 cm per step; grip +1 closes, -1 opens)"
        if kind == "mw"
        else "[dx, dy, dz, drx, dry, drz, grip] (x 5 cm / 0.5 rad per step; "
        "grip +1 closes, -1 opens)"
    )

    def build(request, info):
        obs = request.observation
        eef = obs.get("state", {}).get("eef_pos")
        pos = [round(float(x), 3) for x in eef] if eef is not None else "n/a"
        content = []
        for cam, frame in images_of(obs).items():
            content.append({"type": "text", "text": f"Camera '{cam}':"})
            content.append({"type": "image_url", "image_url": {"url": png_data_url(frame)}})
        text = (
            f"You control a robot arm in simulation. Task: {info.get('instruction')}\n"
            f"End-effector position (m): {pos}\n"
            f"Each action is {k['dim']} numbers in [-1, 1]: {names}.\n"
            f"Reply with ONLY a JSON list of {CHUNK} actions "
            f"(a list of {CHUNK} lists of {k['dim']} numbers), nothing else."
        )
        content.append({"type": "text", "text": text})
        return {"messages": [{"role": "user", "content": content}]}

    return build


def vlm_parser(kind: str):
    from chamber.rollout.policies import parse_action_text

    dim = KINDS[kind]["dim"]
    stats = {"ok": 0, "fallback": 0}

    def parse(text, request):
        try:
            v = parse_action_text(text, request)
            rows = v if isinstance(v[0], list) else [v]
            rows = [
                [max(-1.0, min(1.0, float(x))) for x in r]
                for r in rows
                if isinstance(r, list) and len(r) == dim
            ]
            if rows:
                stats["ok"] += 1
                return rows[:CHUNK]
        except (ValueError, TypeError, IndexError):
            pass
        stats["fallback"] += 1  # unparseable: hold still for one step (counted, never hidden)
        return [[0.0] * dim]

    return parse, stats


async def red_blue(base_url: str, model: str) -> dict[str, Any]:
    from chamber.rollout.policies import JsonHttp, png_data_url

    key = os.environ.get("OPENAI_API_KEY")
    http = JsonHttp(timeout_s=60, headers={"Authorization": f"Bearer {key}"} if key else None)
    out = {}
    try:
        for name, rgb in (("red", (255, 0, 0)), ("blue", (0, 0, 255))):
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            img[:] = rgb
            t = time.monotonic()
            data = await http.post(
                f"{base_url}/v1/chat/completions",
                {
                    "model": model,
                    "temperature": 0,
                    "max_tokens": 10,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": png_data_url(img)}},
                                {"type": "text", "text": "What colour is this image? One word."},
                            ],
                        }
                    ],
                },
            )
            ans = data["choices"][0]["message"]["content"]
            out[name] = {
                "answer": ans,
                "correct": name in ans.lower(),
                "sec": round(time.monotonic() - t, 3),
            }
    finally:
        await http.aclose()
    return out


async def layer2(
    kind: str, out: Path, base_url: str, model: str, episodes: int, workers: int | None
):
    from chamber.rollout.atif import export_rollout_atif
    from chamber.rollout.policies import OpenAICompatVlmPolicy

    parse, pstats = vlm_parser(kind)
    policy = OpenAICompatVlmPolicy(
        base_url,
        model,
        prompt_builder=vlm_prompt(kind),
        action_parser=parse,
        sampling={
            "temperature": 0.0,
            "max_tokens": 400,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        version=model,
        timeout_s=120,
        api_key=os.environ.get("OPENAI_API_KEY"),
    )
    res = {"red_blue": await red_blue(base_url, model)}
    try:
        run, trajs = await run_pool(
            kind,
            policy,
            out,
            episodes=episodes,
            workers=workers,
            max_turns=6,
            keep_images=True,
            passes=1,
        )
    finally:
        await policy.close()
    res.update(run)
    res["parse_stats"] = pstats
    ok = [t for t in trajs if t.error is None and t.turns]
    paths = export_rollout_atif(ok[:4], out / "atif", model_name=model)
    res["atif_files"] = [str(p) for p in paths]
    # Frames actually sent to the model (turn 0 and the last turn of episode 0) and its action
    # sequence.
    if ok:
        t0 = ok[0]
        fdir = out / "frames"
        cams = KINDS[kind]["cameras"]
        for tr in (t0.turns[0], t0.turns[-1]):
            for c in cams:
                f = tr.multi_modal.get(c)
                if getattr(f, "ndim", 0) == 3:
                    save_png(fdir / f"{kind}_qwen_input_turn{tr.turn}_{c}.png", f)
        seqs = []
        for t in ok:
            rows = []
            for turn in t.turns:
                a = turn.action
                rows += a if a and isinstance(a[0], list) else [a]
            seqs.append((t, np.asarray(rows[: t.turns[-1].info.get("control_steps", len(rows))])))
        tr, acts = seqs[0]
        np.save(out / f"qwen_actions_{kind}.npy", acts)
        ev = efe_verify(kind, acts, out / "efe_verify_qwen")
        ch_sha = tr.turns[-1].info.get("state_sha")
        res["qwen_rollout_parity"] = {
            "n_actions": len(acts),
            "chamber": {"success": tr.success, "reward": tr.episode_reward, "state_sha": ch_sha},
            "efe_verifier": _slim(ev),
            "success_match": tr.success == ev["success"],
            "state_sha_match": ch_sha == ev["state_sha"],
            "distinct_action_sequences": len({a.tobytes() for _, a in seqs}),
            "texts_sample": [t.turns[0].info.get("policy_text", "")[:300] for t, _ in seqs[:2]],
        }
    jdump(out / f"layer2_chamber_{kind}.json", res)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("audit", "layer1", "layer2", "efe-verify"))
    ap.add_argument("--kind", choices=tuple(KINDS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--actions", type=Path)
    a = ap.parse_args()
    a.base_url = a.base_url.rstrip("/").removesuffix("/v1")
    a.out = a.out.resolve()  # docker -v needs absolute host paths
    if a.cmd == "audit":
        r = asyncio.run(audit(a.kind, a.out))
    elif a.cmd == "layer1":
        r = asyncio.run(layer1(a.kind, a.out, a.episodes, a.workers))
    elif a.cmd == "layer2":
        r = asyncio.run(layer2(a.kind, a.out, a.base_url, a.model, a.episodes, a.workers))
    else:
        r = efe_verify(a.kind, np.load(a.actions), a.out)
    print(json.dumps(r, indent=1, default=_default)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
