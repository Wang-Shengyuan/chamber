"""Wave D5: run the three upstream 3D/4D tasks' oracles + verifiers through Chamber on a GPU host.

    CHAMBER_ASSETS_DIR=/mnt/oss/chamber-assets/upstream-3d4d/store CUDA_VISIBLE_DEVICES=7 \
    PATH=<blender-4.2.23>:$PATH python reports/waved/d5/run_d5_trials.py WORK_DIR

For each task: `compile_task` stages the chamber/0.4 bundle, `stage_inputs` copies the
store-backed upstream inputs (sha256-checked) into the stand-in read-only `/app/input`,
`solution/solve.sh` runs with the build env vars (Blender 4.2 Cycles OptiX for the renders),
then `python -m chamber.runtime.verify_runner` grades with the staged verifier env. Prints one
JSON line per task with its rewards.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from chamber.environments.assets import stage_inputs
from chamber.format.build import load_runtime_spec, verify_env
from chamber.format.stage import compile_task

REPO = Path(__file__).resolve().parents[3]
TASKS = ["blendergym/upstream-lighting11", "3dcodebench/upstream-armchair", "4dcodebench/upstream-bowling"]


def run(task: str, work: Path) -> dict:
    root = work / task.replace("/", "__")
    shutil.rmtree(root, ignore_errors=True)
    staged, inp, out, logs = root / "staged", root / "input", root / "out", root / "verifier"
    compile_task(REPO / "benchmarks" / task, staged)
    spec, lock = load_runtime_spec(staged)
    names = stage_inputs(spec, staged, inp)
    for d in (out, logs):
        d.mkdir(parents=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CHAMBER_BUILD_OUTPUT_DIR": str(out),
           "CHAMBER_OUTPUT_DIR": str(out), "CHAMBER_INPUT_DIR": str(inp)}
    env["PATH"] = f"{Path(sys.executable).parent}:{env['PATH']}"
    t0 = time.time()
    solve = subprocess.run(["bash", str(staged / "solution" / "solve.sh")], env=env,
                           capture_output=True, text=True, timeout=1800)
    t_solve = time.time() - t0
    (root / "solve.log").write_text(solve.stdout + solve.stderr)
    mapping = {"/app/output": str(out), "/app/input": str(inp), "/logs/verifier": str(logs),
               "/tests": str(staged / "tests")}
    venv = {}
    for k, v in verify_env(spec).items():
        for a, b in mapping.items():
            v = v.replace(a, b)
        venv[k] = v
    ver = subprocess.run([sys.executable, "-m", "chamber.runtime.verify_runner"],
                         env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **venv},
                         capture_output=True, text=True, timeout=600)
    (root / "verify.log").write_text(ver.stdout + ver.stderr)
    reward = json.loads((logs / "reward.json").read_text()) if (logs / "reward.json").exists() else None
    details = json.loads((logs / "details.json").read_text()) if (logs / "details.json").exists() else None
    return {"task": task, "engine_lock": lock, "inputs": names, "solve_rc": solve.returncode,
            "solve_seconds": round(t_solve, 1), "verify_rc": ver.returncode, "reward": reward,
            "notes": (details or {}).get("notes")}


if __name__ == "__main__":
    work = Path(sys.argv[1])
    for task in sys.argv[2:] or TASKS:
        print(json.dumps(run(task, work)), flush=True)
