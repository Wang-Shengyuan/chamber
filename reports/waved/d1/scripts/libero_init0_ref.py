"""Wave D-Final C, step 1 (runs on 5090b in the `mujoco` venv, which has LIBERO + robosuite).

Original LIBERO's frames of `libero_spatial/0` at benchmark init state 0 (what a Chamber
episode with seed 0 starts from: `init_states[0 % 50]`), 256x256, for the bwrap parity
check in `bwrap_libero_proof.py`. Same env and reset sequence as `extract_libero.py`
(`env.seed(0)`, two resets: the exported scene is the second reset's model), then
`set_init_state(init_states[0])`.

    LIBERO_CONFIG_PATH=... MUJOCO_GL=egl python libero_init0_ref.py --store ... --out ...
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

CAMERAS = {"agentview": "agentview", "eye_in_hand": "robot0_eye_in_hand"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(0)
    env.reset()
    env.reset()
    flat = suite.get_task_init_states(0)[0]  # LIBERO's own (unrounded) benchmark state 0.
    stored = json.loads((args.store / "libero_spatial/0/init_states.json").read_text())
    nq = len(stored["init_states"][0]["qpos"])
    assert np.allclose(flat[1 : 1 + nq], stored["init_states"][0]["qpos"], atol=1e-7)
    env.set_init_state(flat)
    args.out.mkdir(parents=True, exist_ok=True)
    for tag, cam in CAMERAS.items():
        frame = np.asarray(env.sim.render(camera_name=cam, height=256, width=256))[::-1]
        Image.fromarray(frame.copy()).save(args.out / f"libero_init0_{tag}.png")
    print("wrote", sorted(p.name for p in args.out.glob("libero_init0_*.png")))
    env.close()


if __name__ == "__main__":
    main()
