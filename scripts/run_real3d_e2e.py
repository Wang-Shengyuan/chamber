"""Real 3D asset closed loop: procedural meshes -> MuJoCo + Isaac Sim 5.1 -> validate -> mutate
-> oracle rollouts -> LeRobot v3.

    .venv/bin/python scripts/run_real3d_e2e.py all              # stages A, B, C
    .venv/bin/python scripts/run_real3d_e2e.py mujoco           # A + B only
    .venv/bin/python scripts/run_real3d_e2e.py isaac --host 5090b

Stage A writes the procedural asset bundle (`reports/real3d_e2e/bundle/`: mug .obj,
coaster .glb, stepped L-block .stl, `scene_bundle.yaml`).

Stage B (MuJoCo, local): `chamber generate from-assets --engine mujoco@3.2` ->
`reports/real3d_e2e/tasks/real3d-mug-pick-mujoco/`; `chamber build` + `chamber lint`; `chamber
validate-scene` on the clean task; an injected-bug copy (mug sunk 2 cm into the table, L-block
floating 5 cm) that must FAIL and then pass after `--repair`; `chamber generate mutate` (pose /
yaw / friction / mass) with `validate-scene` on every variant; oracle rollouts through the real
world process (`python -m chamber.engines.mujoco.entrypoint`, `CHAMBER_RECORD_STEPS=1`) and the
task's own `solution/solve.sh` + `verify/checks.py`; `chamber.trajectories` export -> LeRobot v3.

Stage C (Isaac Sim 5.1, remote): `--engine isaacsim@5.1` on the SAME bundle ->
`reports/real3d_e2e/tasks/real3d-mug-pick-isaac/`, synced with Chamber's source to a fresh
dir on the GPU host; there `python -m chamber.engines.isaacsim.entrypoint` serves the world
(headless Kit, RTX), `solution/solve.sh` drives it, `verify/checks.py` grades it, and a
probe process renders every camera after physics settling. Frames + JSON metrics come back to
`reports/real3d_e2e/isaacsim/`.

MuJoCo needs `mujoco` importable: `--mujoco-path` (default `<repo>/../envs/mujoco-overlay`,
a `uv pip install --target` overlay) is put on PYTHONPATH of every MuJoCo subprocess.
Scratch work (jobs, trajectories) goes to `--work` (default `<repo>/../real3d_work`).
The SSH host is only used through the existing ControlMaster socket (plain `ssh` / `rsync`).
"""

import argparse
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "reports" / "real3d_e2e"
# Generated tasks live under reports/, not examples/: the examples/ invariants (registered
# proprio layout, no record_steps, one converter per example) are owned by core.
BUNDLE_DIR = REPORT / "bundle"
MUJOCO_TASK = REPORT / "tasks" / "real3d-mug-pick-mujoco"
ISAAC_TASK = REPORT / "tasks" / "real3d-mug-pick-isaac"
CHAMBER = [sys.executable, "-c", "from chamber.cli.main import app; app()"]
# The dataset exporter (`chamber.trajectories`; no longer a `chamber` subcommand).
PACK = [sys.executable, "-c", "from chamber.trajectories.cli import pack_app; pack_app()"]
REMOTE_PY = "/root/miniconda3/envs/RoboDojo/bin/python"
REMOTE_ROOT = "/mnt/workspace/chamber/scratch"
REMOTE_KIT_CACHE = "/mnt/workspace/chamber/cache/isaacsim51-kit"

MUTATION_SPEC = {
    "format": "chamber.mutation/0.1",
    "name_prefix": "real3d-mug-pick-var",
    "count": 3,
    "seed": 7,
    "scene_params": {
        # mug: xy position, yaw, friction, mass; L-block: xy position, yaw.
        "objects.1.pose": {
            "type": "offset",
            "low": [-0.03, -0.03, 0, 0, 0, 0, 0],
            "high": [0.03, 0.03, 0, 0, 0, 0, 0],
        },
        "objects.1.yaw_deg": {"type": "offset", "low": -30.0, "high": 30.0},
        "objects.1.friction": {"type": "scale", "low": 0.7, "high": 1.3},
        "objects.1.mass_kg": {"type": "scale", "low": 0.6, "high": 1.5},
        "objects.3.pose": {
            "type": "offset",
            "low": [-0.03, -0.02, 0, 0, 0, 0, 0],
            "high": [0.03, 0.02, 0, 0, 0, 0, 0],
        },
        "objects.3.yaw_deg": {"type": "offset", "low": -45.0, "high": 45.0},
    },
}


def log(msg: str) -> None:
    print(f"[real3d] {msg}", flush=True)


def run(
    cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True, **kw: Any
) -> subprocess.CompletedProcess:
    log("$ " + " ".join(str(c) for c in cmd)[:300])
    proc = subprocess.run([str(c) for c in cmd], env=env, capture_output=True, text=True, **kw)
    if check and proc.returncode != 0:
        sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
        raise SystemExit(f"command failed ({proc.returncode}): {cmd[:6]}")
    return proc


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False, default=str) + "\n")


def mujoco_env(args: argparse.Namespace) -> dict[str, str]:
    env = dict(os.environ)
    paths = [str(args.mujoco_path)] if args.mujoco_path else []
    env["PYTHONPATH"] = os.pathsep.join(paths + [str(REPO / "src")])
    env.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # never write __pycache__ into a task's world/
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return env


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def clean_copy(src: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", ".chamber"))


# --------------------------------------------------------------------------- stage A


def stage_a() -> dict[str, Any]:
    from chamber.generate.mesh_collision import load_mesh, mesh_metrics
    from chamber.generate.procedural_assets import write_mug_scene_bundle

    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    manifest = write_mug_scene_bundle(BUNDLE_DIR)
    meshes = {}
    for f in sorted((BUNDLE_DIR / "meshes").iterdir()):
        m = mesh_metrics(load_mesh(f))
        meshes[f.name] = {k: m[k] for k in ("vertices", "faces", "watertight", "volume_m3")} | {
            "extents": m["extents"],
            "components": m["components"],
            "bytes": f.stat().st_size,
        }
    out = {"manifest": str(manifest.relative_to(REPO)), "meshes": meshes}
    write_json(REPORT / "stage_a_assets.json", out)
    log(f"stage A: {len(meshes)} meshes -> {BUNDLE_DIR}")
    return out


# --------------------------------------------------------------------------- stage B


def compile_task(engine: str, dest: Path) -> dict[str, Any]:
    proc = run(
        CHAMBER
        + [
            "generate",
            "from-assets",
            BUNDLE_DIR / "scene_bundle.yaml",
            "--out",
            dest,
            "--engine",
            engine,
            "--force",
            "--json",
        ]
    )
    return json.loads(proc.stdout)


def validate(task: Path, env: dict[str, str], *, repair: bool = False) -> tuple[int, Any]:
    cmd = CHAMBER + ["validate-scene", task, "--steps", "15", "--json"]
    if repair:
        cmd.append("--repair")
    proc = run(cmd, env=env, check=False)
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        payload = {"stdout": proc.stdout[-3000:], "stderr": proc.stderr[-3000:]}
    return proc.returncode, payload


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    out = {"passed": report.get("passed"), "summary": report.get("summary")}
    for c in report.get("checks", []):
        out[c["name"]] = f"{c['status']}: {c['message']}"[:400]
        phys = c.get("details", {}).get("physics_report")
        if phys:
            out["physics_report"] = phys
    return out


def inject_bug(task: Path, dest: Path, env: dict[str, str]) -> dict[str, Any]:
    import yaml

    clean_copy(task, dest)
    scene_path = dest / "world" / "scene.yaml"
    scene = yaml.safe_load(scene_path.read_text())
    by = {o["name"]: o for o in scene["objects"]}
    by["mug"]["pose"][2] = round(by["mug"]["pose"][2] - 0.02, 6)  # sunk 2 cm into the table
    by["l_block"]["pose"][2] = round(by["l_block"]["pose"][2] + 0.05, 6)  # floating 5 cm
    scene_path.write_text(
        "# INJECTED BUG: mug sunk 2 cm into the table, L-block floating 5 cm.\n"
        + yaml.safe_dump(scene, sort_keys=False, default_flow_style=None)
    )
    run(CHAMBER + ["build", dest])
    code_bad, bad = validate(dest, env)
    code_fix, fixed = validate(dest, env, repair=True)
    return {
        "injected": {"mug_z_delta_m": -0.02, "l_block_z_delta_m": 0.05},
        "before_exit_code": code_bad,
        "before": summarize(bad),
        "repair_exit_code": code_fix,
        "repair": fixed.get("repair"),
        "after": summarize(fixed.get("after") or {}),
    }


class WorldProcess:
    """The real Chamber world process for one task (MuJoCo locally)."""

    def __init__(self, task: Path, module: str, artifacts: Path, seed: int, env: dict) -> None:
        from chamber.format.runtime_spec import TASK_WORLD_DIR, load_task, task_world_env

        _, meta, _ = load_task(task)
        cfg = json.loads(task_world_env(meta)["CHAMBER_WORLD_CONFIG"])
        local_world = str(task / "world")
        for key in ("scene_entry", "scene_config"):
            if cfg.get(key):
                cfg[key] = cfg[key].replace(TASK_WORLD_DIR, local_world, 1)
        self.port = free_port()
        self.secret = secrets.token_hex(32)
        artifacts.mkdir(parents=True, exist_ok=True)
        wenv = dict(env) | {
            "CHAMBER_WORLD_CONFIG": json.dumps(cfg),
            "CHAMBER_TASK_WORLD_DIR": local_world,
            "CHAMBER_ENGINE": meta.engine,
            "CHAMBER_RECORD_STEPS": "1",
            "CHAMBER_RECORD_SECRET": self.secret,
            "CHAMBER_ARTIFACTS_DIR": str(artifacts),
        }
        self.log_path = artifacts.parent / "world.log"
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                module,
                "--port",
                str(self.port),
                "--seed",
                str(seed),
                "--max-steps",
                str(meta.world.max_steps),
                "--artifacts-dir",
                str(artifacts),
            ],
            env=wenv,
            stdout=self.log_path.open("w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def stop(self) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)


def rollout(task: Path, trial: Path, seed: int, env: dict[str, str]) -> dict[str, Any]:
    """Serve `task`'s world, run its oracle and verifier; a Harbor-shaped trial dir."""
    if trial.exists():
        shutil.rmtree(trial)
    artifacts = trial / "artifacts"
    world = WorldProcess(task, "chamber.engines.mujoco.entrypoint", artifacts, seed, env)
    (trial / ".chamber_record_secret").write_text(world.secret + "\n")
    os.chmod(trial / ".chamber_record_secret", 0o600)
    t0 = time.monotonic()
    try:
        agent = run(
            ["bash", task / "solution" / "solve.sh"],
            env=env | {"CHAMBER_WORLD_PORT": str(world.port)},
            check=False,
            timeout=600,
        )
    finally:
        world.stop()
    wall = time.monotonic() - t0
    (trial / "agent").mkdir(parents=True, exist_ok=True)
    (trial / "agent" / "solve.log").write_text(agent.stdout + agent.stderr)
    reward_path = trial / "verifier" / "reward.json"
    verify = run(
        [sys.executable, task / "verify" / "checks.py"],
        env=env
        | {
            "CHAMBER_ARTIFACTS_DIR": str(artifacts),
            "CHAMBER_REWARD_PATH": str(reward_path),
            "CHAMBER_RECORD_SECRET": world.secret,
        },
        check=False,
    )
    (trial / "verifier" / "checks.log").write_text(verify.stdout + verify.stderr)
    rewards = json.loads(reward_path.read_text()) if reward_path.is_file() else {}
    record = json.loads((artifacts / "episode_record.json").read_text())
    task_name = record["world_id"]
    write_json(
        trial / "result.json",
        {
            "trial_name": trial.name,
            "task_name": task_name,
            "config": {"task": {"path": str(task)}},
            "agent_info": {"name": "scripted-oracle", "version": "solution/solve.sh"},
            "verifier_result": {"rewards": rewards},
            "exception_info": None
            if agent.returncode == 0
            else {"exception_type": "AgentError", "exception_message": agent.stderr[-500:]},
        },
    )
    m = record["metrics"]
    return {
        "trial": trial.name,
        "task": str(task.relative_to(REPO)) if task.is_relative_to(REPO) else str(task),
        "seed": seed,
        "agent_exit": agent.returncode,
        "rewards": rewards,
        "steps": record["total_steps"],
        "sim_time_s": record["sim_time_s"],
        "wall_s": round(wall, 2),
        "final_distance_m": m.get("final_distance"),
        "start_distance_m": m.get("start_distance"),
        "max_lift_m": m.get("max_lift_m"),
        "goal_upright_cos": m.get("goal_upright_cos"),
        "goal_center_z": m.get("goal_center_z"),
        "goal_rest_center_z": m.get("goal_rest_center_z"),
        "goal_released": m.get("goal_released"),
        "frames_recorded": len(list((artifacts / "trajectory" / "frames").glob("*.png"))),
    }


def save_keyframes(trial: Path, dest: Path) -> list[str]:
    """Keyframes + a few trajectory frames of every camera, as PNG files."""
    dest.mkdir(parents=True, exist_ok=True)
    saved = []
    for png in sorted((trial / "artifacts" / "keyframes").glob("*.png")):
        shutil.copy2(png, dest / png.name)
        saved.append(str((dest / png.name).relative_to(REPO)))
    frames = sorted((trial / "artifacts" / "trajectory" / "frames").glob("step_*_front.png"))
    if frames:
        picks = {frames[0], frames[len(frames) // 3], frames[2 * len(frames) // 3], frames[-1]}
        for f in sorted(picks):
            step = f.name.split("_")[1]
            for cam in ("front", "top", "wrist"):
                src = f.with_name(f"step_{step}_{cam}.png")
                if src.is_file():
                    out = dest / f"traj_{cam}_step_{step}.png"
                    shutil.copy2(src, out)
                    saved.append(str(out.relative_to(REPO)))
    return saved


def stage_b(args: argparse.Namespace) -> dict[str, Any]:
    import yaml

    env = mujoco_env(args)
    work = args.work / "mujoco"
    if (REPORT / "mujoco").exists():
        shutil.rmtree(REPORT / "mujoco")
    (REPORT / "mujoco").mkdir(parents=True)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    out: dict[str, Any] = {}
    t = time.monotonic()
    compiled = compile_task("mujoco@3.2", MUJOCO_TASK)
    out["compile"] = {
        k: compiled[k] for k in ("task_name", "engine", "world_entry", "engine_lock", "lint_ok")
    } | {"seconds": round(time.monotonic() - t, 2)}
    record = json.loads((MUJOCO_TASK / "world" / "scene_bundle.json").read_text())
    out["collision"] = {
        name: {
            k: c[k] for k in ("strategy", "watertight", "volume_m3", "hull_to_mesh_volume_ratio")
        }
        | {"hulls": len(c["hulls"]), "bounds_xyz": c["bounds_xyz"], "pose": c["pose"]}
        for name, c in record["collision"].items()
    }
    build = run(CHAMBER + ["build", MUJOCO_TASK])
    lint = run(CHAMBER + ["lint", MUJOCO_TASK], check=False)
    out["build"] = build.stdout.strip().splitlines()[-1:]
    out["lint"] = {"exit_code": lint.returncode, "output": lint.stdout.strip()[-400:]}
    code, report = validate(MUJOCO_TASK, env)
    out["validate_clean"] = {"exit_code": code} | summarize(report)
    write_json(REPORT / "mujoco" / "validate_clean.json", report)
    log(f"validate-scene clean: exit {code}")

    bug = inject_bug(MUJOCO_TASK, work / "injected-bug", env)
    out["validate_injected_bug"] = bug
    write_json(REPORT / "mujoco" / "validate_injected_bug.json", bug)
    log(
        f"injected bug: before exit {bug['before_exit_code']}, "
        f"after repair {bug['repair_exit_code']}"
    )

    spec = work / "mutation.yaml"
    spec.write_text(yaml.safe_dump(MUTATION_SPEC, sort_keys=False))
    shutil.copy2(spec, REPORT / "mujoco" / "mutation_spec.yaml")
    variants_dir = work / "variants"
    mut = run(
        CHAMBER
        + ["generate", "mutate", MUJOCO_TASK, "--spec", spec, "--out", variants_dir, "--json"]
    )
    batch = json.loads(mut.stdout)
    variants = []
    for v in batch["variants"]:
        vdir = Path(v["path"])
        code, rep = validate(vdir, env)
        variants.append(
            {
                "task_name": v["task_name"],
                "dir": str(vdir),
                "applied_overrides": v["applied_overrides"],
                "lint_ok": v["lint_ok"],
                "validate_exit_code": code,
                "validate": summarize(rep),
            }
        )
    out["mutate"] = {"count": batch["count"], "seed": batch["seed"], "variants": variants}
    log(f"mutate: {len(variants)} variants")

    jobs = work / "jobs" / "real3d-mujoco"
    rollouts = []
    plan = [(MUJOCO_TASK, 0, "base-seed0"), (MUJOCO_TASK, 1, "base-seed1")]
    plan += [(Path(v["dir"]), 0, v["task_name"].split("/")[-1]) for v in variants]
    for task, seed, name in plan:
        r = rollout(task, jobs / name, seed, env)
        rollouts.append(r)
        log(
            f"rollout {name}: rewards {r['rewards']} dist {r['final_distance_m']} "
            f"lift {r['max_lift_m']} ({r['steps']} steps, {r['wall_s']} s)"
        )
    out["rollouts"] = rollouts
    out["keyframes"] = save_keyframes(jobs / "base-seed0", REPORT / "mujoco")

    pack_dir = REPORT / "mujoco" / "lerobot_v3"
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    task_dirs = [MUJOCO_TASK, variants_dir]
    pack = run(
        PACK
        + ["export", jobs, "--out", pack_dir, "--format", "lerobot-v3", "--fps", "25"]
        + sum((["--task-dir", d] for d in task_dirs), []),
        env=env,
    )
    inspect = run(PACK + ["inspect", pack_dir], env=env, check=False)
    out["pack"] = {
        "export": pack.stdout.strip()[-1500:],
        "inspect": inspect.stdout.strip()[-2500:],
        "files": sorted(str(p.relative_to(pack_dir)) for p in pack_dir.rglob("*") if p.is_file()),
        "bytes": sum(p.stat().st_size for p in pack_dir.rglob("*") if p.is_file()),
    }
    info = pack_dir / "lerobot" / "meta" / "info.json"
    if info.is_file():
        meta = json.loads(info.read_text())
        out["pack"]["info"] = {
            k: meta.get(k)
            for k in ("codebase_version", "total_episodes", "total_frames", "fps", "robot_type")
        } | {"features": sorted(meta.get("features", {}))}
    out["pack"]["parquet_check"] = check_parquet(pack_dir / "lerobot")
    write_json(REPORT / "mujoco" / "stage_b_summary.json", out)
    return out


def check_parquet(pack_dir: Path) -> dict[str, Any]:
    """Read the data parquet back with Chamber's own reader (and pyarrow when present)."""
    from chamber.trajectories.lerobot_v3 import read_parquet

    data = sorted((pack_dir / "data").rglob("*.parquet"))
    if not data:
        return {"error": "no data parquet"}
    columns, _ = read_parquet(data[0])
    cols = sorted(columns)
    rows = next(iter(columns.values()), [])
    videos = sorted(str(p.relative_to(pack_dir)) for p in (pack_dir / "videos").rglob("*.mp4"))
    probe = {}
    for v in videos[:3]:
        ff = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,nb_read_frames,codec_name",
                "-of",
                "json",
                str(pack_dir / v),
            ],
            capture_output=True,
            text=True,
        )
        if ff.returncode == 0:
            probe[v] = json.loads(ff.stdout).get("streams", [{}])[0]
    return {"rows": len(rows), "columns": cols, "videos": videos, "ffprobe": probe}


# --------------------------------------------------------------------------- stage C

REMOTE_DRIVER = r"""#!/usr/bin/env bash
# Isaac Sim 5.1 closed loop for one compiled Chamber task (generated by run_real3d_e2e.py).
set -uo pipefail
RUN="$(cd "$(dirname "$0")" && pwd)"
PY=__PY__
TASK="$RUN/task"
TRIAL="$RUN/trial"
mkdir -p "$TRIAL/artifacts" "$TRIAL/verifier" "$TRIAL/agent" "$RUN/kit" "$RUN/home"
if [ -d __KIT_CACHE__ ]; then cp -a __KIT_CACHE__/. "$RUN/kit/"; fi
export HOME="$RUN/home"
export PYTHONPATH="$RUN/src"
export PYTHONDONTWRITEBYTECODE=1
export OMNI_KIT_ACCEPT_EULA=YES
export CHAMBER_KIT_PORTABLE_ROOT="$RUN/kit"
export CUDA_VISIBLE_DEVICES=__GPU__
export PATH="$(dirname "$PY"):$PATH"
SECRET="$(cat "$RUN/secret")"
cp "$RUN/secret" "$TRIAL/.chamber_record_secret"
CFG="$(sed "s#@TASK_WORLD@#$TASK/world#g" "$RUN/world_config.json")"
PORT=__PORT__

probe() {
  CHAMBER_WORLD_CONFIG="$CFG" CHAMBER_TASK_WORLD_DIR="$TASK/world" CHAMBER_ENGINE=isaacsim@5.1 \
    "$PY" -u "$RUN/probe.py" "$RUN/probe" > "$RUN/probe.log" 2>&1
  echo "probe exit $?"
}
probe
T0=$(date +%s.%N)
CHAMBER_WORLD_CONFIG="$CFG" CHAMBER_TASK_WORLD_DIR="$TASK/world" CHAMBER_ENGINE=isaacsim@5.1 \
  CHAMBER_RECORD_STEPS=1 CHAMBER_RECORD_SECRET="$SECRET" CHAMBER_ARTIFACTS_DIR="$TRIAL/artifacts" \
  setsid "$PY" -u -m chamber.engines.isaacsim.entrypoint --port $PORT --seed 0 \
  --max-steps __MAX_STEPS__ --artifacts-dir "$TRIAL/artifacts" > "$TRIAL/world.log" 2>&1 &
WPID=$!
CHAMBER_WORLD_PORT=$PORT bash "$TASK/solution/solve.sh" > "$TRIAL/agent/solve.log" 2>&1
echo "solve exit $?"
T1=$(date +%s.%N)
kill -TERM -$WPID 2>/dev/null || kill -TERM $WPID 2>/dev/null
for i in $(seq 1 30); do kill -0 $WPID 2>/dev/null || break; sleep 1; done
kill -KILL -$WPID 2>/dev/null || true
CHAMBER_ARTIFACTS_DIR="$TRIAL/artifacts" CHAMBER_REWARD_PATH="$TRIAL/verifier/reward.json" \
  CHAMBER_RECORD_SECRET="$SECRET" "$PY" "$TASK/verify/checks.py" > "$TRIAL/verifier/checks.log" 2>&1
echo "verify exit $?"
echo "{\"rollout_wall_s\": $(echo "$T1 - $T0" | bc)}" > "$RUN/timing.json"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i __GPU__ > "$RUN/gpu_after.txt"
pgrep -f "isaacsim.entrypoint --port $PORT|$RUN/probe.py" > "$RUN/orphans.txt" || true
"""

REMOTE_PROBE = r'''"""Settle + render probe: physics_report() + every camera -> PNG."""
import json
import os
import sys
import time
from pathlib import Path

t0 = time.monotonic()
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
result = {}
try:
    from chamber.engines.mujoco.base import WorldConfig, frame_png
    from chamber.runtime.world_main import load_adapter_class

    config = WorldConfig.from_env()
    cls = load_adapter_class(config.adapter)
    world = cls.from_config(config, seed=0, max_steps=400, blind=True, artifacts_dir=str(out))
    result["world_ready_s"] = round(time.monotonic() - t0, 2)
    result["physics_report"] = world.physics_report()
    frames = world._frames()
    stats = {}
    for name, frame in frames.items():
        (out / f"reset_{name}.png").write_bytes(frame_png(frame))
        f = frame.astype("float32")
        stats[name] = {
            "shape": list(frame.shape),
            "mean": round(float(f.mean()), 3),
            "std": round(float(f.std()), 3),
            "nonzero_frac": round(float((frame.sum(-1) > 0).mean()), 4),
        }
    result["camera_stats"] = stats
    result["proprio"] = world.observe().proprio
    from chamber.runtime.world import Action

    lat = []
    for _ in range(20):
        s = time.perf_counter()
        world.act(Action(tool="step", args={"action": [0.0, 0.0, 0.0, 0.0]}))
        lat.append((time.perf_counter() - s) * 1000)
    lat.sort()
    result["control_step_ms"] = {"p50": round(lat[10], 2), "max": round(lat[-1], 2)}
    result["ok"] = True
except BaseException as exc:  # noqa: BLE001
    import traceback
    result["ok"] = False
    result["error"] = traceback.format_exc()[-3000:]
result["total_s"] = round(time.monotonic() - t0, 2)
(out / "probe.json").write_text(json.dumps(result, indent=2, default=str))
sys.stdout.flush()
os._exit(0)
'''


def ssh(host: str, command: str, *, check: bool = True, timeout: float = 1800) -> str:
    proc = run(["ssh", "-o", "BatchMode=yes", host, command], check=check, timeout=timeout)
    return proc.stdout


def pick_gpu(host: str) -> int:
    out = ssh(host, "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits")
    rows = [tuple(int(x) for x in line.split(",")) for line in out.strip().splitlines()]
    return min(rows, key=lambda r: (r[1], -r[0]))[0]


def stage_c(args: argparse.Namespace) -> dict[str, Any]:
    from chamber.format.runtime_spec import load_task, task_world_env

    out: dict[str, Any] = {}
    t = time.monotonic()
    compiled = compile_task("isaacsim@5.1", ISAAC_TASK)
    out["compile"] = {
        k: compiled[k] for k in ("task_name", "engine", "world_entry", "engine_lock", "lint_ok")
    } | {"seconds": round(time.monotonic() - t, 2)}
    lint = run(CHAMBER + ["lint", ISAAC_TASK], check=False)
    out["lint"] = {"exit_code": lint.returncode, "output": lint.stdout.strip()[-400:]}
    code, report = validate(ISAAC_TASK, dict(os.environ))
    out["validate_local"] = {"exit_code": code} | summarize(report)
    usda = (ISAAC_TASK / "world" / "scene.usda").read_text()
    out["usda"] = {
        "bytes": len(usda),
        "rigid_bodies": usda.count('"PhysicsRigidBodyAPI"'),
        "convex_hull_colliders": usda.count('physics:approximation = "convexHull"'),
        "prismatic_joints": usda.count("def PhysicsPrismaticJoint"),
        "cameras": usda.count("def Camera"),
    }
    _, meta, _ = load_task(ISAAC_TASK)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    remote = f"{REMOTE_ROOT}/real3d_e2e_{stamp}"
    stage = args.work / "isaac_stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    clean_copy(ISAAC_TASK, stage / "task")
    shutil.copytree(
        REPO / "src" / "chamber",
        stage / "src" / "chamber",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    from chamber.format.runtime_spec import TASK_WORLD_DIR

    config = task_world_env(meta)["CHAMBER_WORLD_CONFIG"].replace(TASK_WORLD_DIR, "@TASK_WORLD@")
    (stage / "world_config.json").write_text(config)
    (stage / "secret").write_text(secrets.token_hex(32))
    gpu = pick_gpu(args.host)
    driver = (
        REMOTE_DRIVER.replace("__PY__", REMOTE_PY)
        .replace("__KIT_CACHE__", REMOTE_KIT_CACHE)
        .replace("__GPU__", str(gpu))
        .replace("__PORT__", str(28000 + secrets.randbelow(2000)))
        .replace("__MAX_STEPS__", str(meta.world.max_steps))
    )
    (stage / "run.sh").write_text(driver)
    (stage / "probe.py").write_text(REMOTE_PROBE)
    ssh(args.host, f"mkdir -p {remote}")
    run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", f"{stage}/", f"{args.host}:{remote}/"])
    log(f"stage C: running Isaac Sim 5.1 on {args.host} GPU {gpu} in {remote}")
    t = time.monotonic()
    driver_out = ssh(args.host, f"bash {remote}/run.sh", check=False, timeout=3600)
    out["remote"] = {
        "host": args.host,
        "dir": remote,
        "gpu": gpu,
        "python": REMOTE_PY,
        "driver_output": driver_out.strip()[-1500:],
        "wall_s": round(time.monotonic() - t, 2),
    }
    dest = REPORT / "isaacsim"
    if dest.exists():
        shutil.rmtree(dest)
    fetched = args.work / "isaac_fetch"
    if fetched.exists():
        shutil.rmtree(fetched)
    fetched.mkdir(parents=True)
    run(
        [
            "rsync",
            "-a",
            "-e",
            "ssh -o BatchMode=yes",
            "--exclude",
            "kit/",
            "--exclude",
            "src/",
            "--exclude",
            "task/",
            "--exclude",
            "home/",
            f"{args.host}:{remote}/",
            f"{fetched}/",
        ]
    )
    dest.mkdir(parents=True, exist_ok=True)
    probe = (
        json.loads((fetched / "probe" / "probe.json").read_text())
        if (fetched / "probe" / "probe.json").is_file()
        else {"ok": False, "error": "no probe.json"}
    )
    out["probe"] = probe
    for png in sorted((fetched / "probe").glob("reset_*.png")):
        shutil.copy2(png, dest / png.name)
    trial = fetched / "trial"
    rewards_path = trial / "verifier" / "reward.json"
    out["rewards"] = json.loads(rewards_path.read_text()) if rewards_path.is_file() else None
    rec_path = trial / "artifacts" / "episode_record.json"
    if rec_path.is_file():
        rec = json.loads(rec_path.read_text())
        out["episode"] = {
            "steps": rec["total_steps"],
            "sim_time_s": rec["sim_time_s"],
            "metrics": rec["metrics"],
        }
        for png in sorted((trial / "artifacts" / "keyframes").glob("*.png")):
            shutil.copy2(png, dest / png.name)
        frames = sorted((trial / "artifacts" / "trajectory" / "frames").glob("step_*_front.png"))
        if frames:
            for f in sorted({frames[len(frames) // 3], frames[2 * len(frames) // 3]}):
                step = f.name.split("_")[1]
                for cam in ("front", "top", "wrist"):
                    src = f.with_name(f"step_{step}_{cam}.png")
                    if src.is_file():
                        shutil.copy2(src, dest / f"traj_{cam}_step_{step}.png")
    for name in ("solve.log",):
        p = trial / "agent" / name
        if p.is_file():
            (dest / name).write_text(p.read_text()[-6000:])
    for name, p in (
        ("checks.log", trial / "verifier" / "checks.log"),
        ("world.log", trial / "world.log"),
        ("probe.log", fetched / "probe.log"),
    ):
        if p.is_file():
            (dest / name).write_text(p.read_text(errors="replace")[-20000:])
    for name in ("timing.json",):
        p = fetched / name
        if p.is_file():
            out["timing"] = json.loads(p.read_text())
    out["gpu_after"] = (
        (fetched / "gpu_after.txt").read_text().strip()
        if (fetched / "gpu_after.txt").is_file()
        else None
    )
    orphans = (
        (fetched / "orphans.txt").read_text().split() if (fetched / "orphans.txt").is_file() else []
    )
    out["orphan_pids"] = orphans
    out["proof_pngs"] = sorted(str(p.relative_to(REPO)) for p in dest.glob("*.png"))
    write_json(dest / "stage_c_summary.json", out)
    return out


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["all", "assets", "mujoco", "isaac"])
    parser.add_argument("--host", default="5090b")
    parser.add_argument("--work", type=Path, default=REPO.parent / "real3d_work")
    default_mj = REPO.parent / "envs" / "mujoco-overlay"
    parser.add_argument(
        "--mujoco-path", type=Path, default=default_mj if default_mj.is_dir() else None
    )
    args = parser.parse_args()
    args.work = args.work.resolve()
    REPORT.mkdir(parents=True, exist_ok=True)
    summary_path = REPORT / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    summary["stage_a"] = stage_a()
    if args.stage in ("all", "mujoco"):
        summary["stage_b_mujoco"] = stage_b(args)
    if args.stage in ("all", "isaac"):
        summary["stage_c_isaac"] = stage_c(args)
    write_json(summary_path, summary)
    log(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()
