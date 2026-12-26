"""Wave D2: live SAPIEN 3 / ManiSkill3 runs of the zero-pack maniskill3 + robotwin tasks.

Run on a GPU host with SAPIEN 3 + mani_skill installed (5090b: the `maniskill3` venv,
`CUDA_VISIBLE_DEVICES=5`), this checkout's `src/` first on `PYTHONPATH`:

    python reports/waved/d2/run_live.py OUT_DIR

Per task: (1) the official path: `python -m chamber.engines.maniskill3.entrypoint` (Vulkan
ICD) serving the default adapter, the task's own `solution/solve.sh` against it, then
`chamber.runtime.verify_runner` grading the signed `episode_record.json`; (2) an
in-process replay of the same solve.sh (a local `WorldClient` shim) that records every
camera after every step for the gallery and times pure physics stepping. Writes
`summary.json`, `summary.md` and `maniskill3_live_gallery.png` into OUT_DIR.
"""

import base64
import io
import json
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path

from chamber.format.build import load_runtime_spec, verify_env
from chamber.format.stage import stage_task
from chamber.runtime import world_main
from chamber.sdk.config import WorldConfig
from chamber.sdk.record import SECRET_ENV, claim_process_secret, reset_process_secret
from chamber.sdk.world import Action, ObserveRequest
from chamber.spec.wire import TASK_WORLD_DIR

REPO = Path(__file__).resolve().parents[3]
TASKS = [
    t
    for t in os.environ.get(
        "D2_TASKS", "maniskill3/pick-cube,maniskill3/push-cube,robotwin/bimanual-handover"
    ).split(",")
    if t
]
SECRET = "waved-d2-live-secret"


def staged(task: str, tmp: Path) -> tuple[Path, object, dict]:
    path = stage_task(REPO / "benchmarks" / task, tmp / "cache")
    spec, _ = load_runtime_spec(path)
    config = json.loads(spec.process("world").env["CHAMBER_WORLD_CONFIG"])
    config["scene_config"] = config["scene_config"].replace(TASK_WORLD_DIR, str(path / "world"))
    return path, spec, config


def grade(path: Path, spec, artifacts: Path, verifier: Path) -> dict:
    env = {
        k: v.replace("/tests", str(path / "tests")).replace("/logs/verifier", str(verifier))
        for k, v in verify_env(spec).items()
    }
    env |= {"CHAMBER_ARTIFACTS_DIR": str(artifacts), SECRET_ENV: SECRET}
    run = subprocess.run(
        [sys.executable, "-m", "chamber.runtime.verify_runner"],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=120,
    )
    out = {"returncode": run.returncode}
    if (verifier / "reward.json").is_file():
        out["reward"] = json.loads((verifier / "reward.json").read_text())
        details = json.loads((verifier / "details.json").read_text())
        out["graded_by"] = details.get("graded_by")
    else:
        out["stderr"] = run.stderr[-2000:]
    return out


def official(task: str, tmp: Path) -> dict:
    """entrypoint (Vulkan) + solve.sh over HTTP + verify_runner."""
    path, spec, config = staged(task, tmp)
    artifacts, verifier = tmp / "artifacts", tmp / "verifier"
    config.pop("entry")
    env = {
        **os.environ,
        "CHAMBER_WORLD_CONFIG": json.dumps(config),
        "CHAMBER_TASK_WORLD_DIR": str(path / "world"),
        "CHAMBER_ENGINE": spec.engine_id,
        "CHAMBER_MAX_STEPS": str(spec.world.max_steps),
        "CHAMBER_ARTIFACTS_DIR": str(artifacts),
        SECRET_ENV: SECRET,
        # This dev run imports its patched checkout from /tmp (the 5090b scratch dir), which
        # world_main's origin check treats as agent-writable by default.
        "CHAMBER_WORLD_UNTRUSTED_ROOTS": "/app:/logs:/var/tmp:/dev/shm",
    }
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "-m", "chamber.engines.maniskill3.entrypoint", "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd="/",
    )
    try:
        line = proc.stdout.readline()
        if "port=" not in line:
            proc.kill()
            return {"error": "world did not start", "stderr": proc.stderr.read()[-3000:]}
        port = line.strip().split("port=")[1]
        path_env = f"{Path(sys.executable).parent}:{os.environ['PATH']}"
        t1 = time.perf_counter()
        run = subprocess.run(
            ["bash", str(path / "solution" / "solve.sh")],
            env={**os.environ, "CHAMBER_WORLD_PORT": port, "PATH": path_env},
            capture_output=True,
            text=True,
            timeout=600,
        )
        t2 = time.perf_counter()
    finally:
        proc.terminate()
        _, err = proc.communicate(timeout=30)
    out = {
        "solve_returncode": run.returncode,
        "solve_wall_s": round(t2 - t1, 2),
        "startup_s": round(t1 - t0, 2),
        "adapter_line": next((x for x in err.splitlines() if "adapter=" in x), ""),
    }
    if run.returncode:
        out["solve_stderr"] = run.stderr[-2000:]
    record_path = artifacts / "episode_record.json"
    if record_path.is_file():
        record = json.loads(record_path.read_text())
        sig = artifacts / "episode_record.sig"
        out["signed"] = sig.is_file() and sig.stat().st_size > 0
        out["metrics"] = {
            k: record["metrics"].get(k)
            for k in (
                "engine",
                "physics_backend",
                "robot",
                "steps",
                "success",
                "progress",
                "stages",
                "first_success_step",
            )
            if k in record["metrics"]
        }
    out["verify"] = grade(path, spec, artifacts, verifier)
    return out


class _Shim:
    """A local `WorldClient` over an in-process world, recording every camera per step."""

    def __init__(self, world, frames: list, timing: list) -> None:
        self.world, self.frames, self.timing = world, frames, timing

    def wait_ready(self, timeout_s=None):
        return {}

    def observe(self, cameras=None, include_depth=False):
        return self.world.observe(ObserveRequest(cameras=cameras))

    def act(self, tool, args=None, hold_seconds=None):
        repeat = int((args or {}).get("repeat", 1))
        t0 = time.perf_counter()
        obs = self.world.act(Action(tool=tool, args=args or {}))
        self.timing.append((time.perf_counter() - t0, repeat))
        self.frames.append(self.world.observe(ObserveRequest(cameras=None)).images_png_b64)
        if os.environ.get("D2_TRACE"):
            state = self.world.backend.state()
            ee = {
                k: [round(v, 3) for v in b["pos"]] for k, b in state["bodies"].items() if "pos" in b
            }
            print("step", len(self.timing), args, ee, state["grasped"], flush=True)
        return obs

    def finish(self):
        return self.world.finish()


def replay(task: str, tmp: Path) -> dict:
    path, spec, config = staged(task, tmp)
    os.environ["CHAMBER_TASK_WORLD_DIR"] = str(path / "world")
    os.environ[SECRET_ENV] = SECRET
    reset_process_secret()
    claim_process_secret()
    cls = world_main.load_adapter_class(
        config["entry"], {**os.environ, "CHAMBER_ENGINE": spec.engine_id}
    )
    t0 = time.perf_counter()
    world = cls.from_config(
        WorldConfig.from_mapping(config),
        seed=0,
        max_steps=spec.world.max_steps,
        blind=True,
        artifacts_dir=str(tmp / "artifacts"),
    )
    first = world.observe(ObserveRequest(cameras=None)).images_png_b64
    build_s = time.perf_counter() - t0
    # Render timing: every camera, 20 renders.
    t1 = time.perf_counter()
    for _ in range(20):
        world.observe(ObserveRequest(cameras=None))
    render_s = (time.perf_counter() - t1) / 20
    frames, timing = [first], []
    module = types.ModuleType("chamber.runtime.client")
    module.WorldClient = lambda: _Shim(world, frames, timing)
    body = (path / "solution" / "solve.sh").read_text()
    code = re.search(r"<<'PY'\n(.*)\nPY", body, re.S).group(1)
    saved = sys.modules.get("chamber.runtime.client")
    sys.modules["chamber.runtime.client"] = module
    error = None
    try:
        exec(compile(code, f"{task}/solve.sh", "exec"), {"__name__": "__main__"})
    except Exception as exc:  # recorded: the live run is reported as is
        error = f"{type(exc).__name__}: {exc}"
        if os.environ.get("D2_DEBUG"):
            import pdb

            pdb.post_mortem()
    finally:
        if saved is not None:
            sys.modules["chamber.runtime.client"] = saved
    from PIL import Image

    backend = world.backend
    inner = getattr(backend, "batch", backend)
    hw = {}
    for cam, png in first.items():
        img = Image.open(io.BytesIO(base64.b64decode(png)))
        hw[cam] = [img.height, img.width]
    steps = sum(r for _, r in timing)
    wall = sum(t for t, _ in timing)
    out = {
        "physics_backend": getattr(backend, "name", "?"),
        "real_panda_arms": len(getattr(inner, "arms", [])),
        "attach_grasp": not bool(getattr(inner, "arms", [])),
        "build_s": round(build_s, 2),
        "control_steps": steps,
        "physics_substeps": steps * getattr(inner, "substeps", 0),
        "control_fps": round(steps / wall, 1) if wall else None,
        "physics_hz": round(steps * getattr(inner, "substeps", 0) / wall, 1) if wall else None,
        "render_all_cameras_ms": round(render_s * 1000, 2),
        "camera_hw": hw,
        "solve_error": error,
    }
    if not world.finished:
        world.finish()
    out["verify"] = grade(path, spec, tmp / "artifacts", tmp / "verifier")
    out["_frames"] = frames
    return out


def gallery(results: dict, out: Path) -> None:
    from PIL import Image, ImageDraw

    rows = []
    for task, res in results.items():
        frames = res["replay"].pop("_frames")
        picks = [0, len(frames) // 2, len(frames) - 1]
        cams = list(frames[0])
        row = []
        for idx in picks:
            tiles = []
            for cam in cams:
                img = Image.open(io.BytesIO(base64.b64decode(frames[idx][cam]))).convert("RGB")
                scale = 240 / img.height
                tiles.append(img.resize((int(img.width * scale), 240), Image.NEAREST))
            width = sum(t.width for t in tiles) + 4 * (len(tiles) - 1)
            panel = Image.new("RGB", (width, 262), (255, 255, 255))
            x = 0
            for cam, t in zip(cams, tiles, strict=True):
                panel.paste(t, (x, 22))
                ImageDraw.Draw(panel).text((x + 4, 4), cam, fill=(0, 0, 0))
                x += t.width + 4
            label = ["initial", "mid", "final"][picks.index(idx)]
            ImageDraw.Draw(panel).text((width - 120, 4), f"{label} (frame {idx})", fill=(160, 0, 0))
            row.append(panel)
        rows.append((task, res, row))
    width = max(sum(p.width for p in row) + 12 * (len(row) - 1) for _, _, row in rows)
    height = sum(30 + 262 + 10 for _ in rows)
    sheet = Image.new("RGB", (width + 20, height + 10), (240, 240, 240))
    y = 5
    draw = ImageDraw.Draw(sheet)
    for task, res, row in rows:
        reward = res["official"].get("verify", {}).get("reward")
        draw.text(
            (10, y + 8),
            f"{task}  | SAPIEN 3 live, real Panda arms={res['replay']['real_panda_arms']}, "
            f"{res['replay']['control_fps']} ctrl-steps/s | reward {reward}",
            fill=(0, 0, 0),
        )
        y += 30
        x = 10
        for panel in row:
            sheet.paste(panel, (x, y))
            x += panel.width + 12
        y += 272
    sheet.save(out / "maniskill3_live_gallery.png")


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import mani_skill
    import sapien

    results: dict = {}
    for task in TASKS:
        slug = task.replace("/", "_")
        results[task] = {
            "official": official(task, out / "runs" / slug / "official"),
            "replay": replay(task, out / "runs" / slug / "replay"),
        }
        print(
            task,
            json.dumps(
                {
                    k: {kk: vv for kk, vv in v.items() if kk != "_frames"}
                    for k, v in results[task].items()
                },
                default=str,
            ),
            flush=True,
        )
    gallery(results, out)
    summary = {
        "host": os.uname().nodename,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "sapien": sapien.__version__,
        "mani_skill": mani_skill.__version__,
        "tasks": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
