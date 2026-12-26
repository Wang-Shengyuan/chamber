# Real 3D asset closed loop: one scene bundle -> MuJoCo 3.2 + Isaac Sim 5.1

Reproduce: `.venv/bin/python scripts/run_real3d_e2e.py all` (MuJoCo runs locally with the `mujoco==3.2.6` overlay at `../envs/mujoco-overlay`; Isaac Sim runs on `5090b`, GPU 6). Raw numbers: `summary.json`, `mujoco/stage_b_summary.json`, `isaacsim/stage_c_summary.json`.

## Verdict

- **Good news: the same `chamber.scene_bundle/0.1` manifest compiles into two runnable 3D physics worlds, and the scripted oracle solves both.** The run was MuJoCo 3.2.6 on macOS (CGL) and Isaac Sim 5.1 headless RTX + PhysX on 5090b. The scene has a hollow mug (.obj), a coaster (.glb) and a stepped L-block (.stl).
- **Good news: `validate-scene` catches injected 3D physics bugs and `--repair` fixes them.** A mug sunk 2 cm into the table was reported as 20.0 mm contact penetration. An L-block floating 5 cm was reported as 50.2 mm settle drift. After repair the task passes 5/5 checks.
- **Caveat: Isaac's physics check measures settle drift only.** It does not read PhysX contact penetration, and the injected-bug test ran on MuJoCo only.

## Stage A: assets

| Mesh | Format | Watertight | Collision | Hull volume / mesh volume |
|---|---|---|---|---|
| mug (body + handle) | .obj | yes | 20 decomposed hulls | 1.34 (a single hull would be 3.20, cavity filled) |
| coaster | .glb | yes | 1 convex hull | 1.00 |
| L-block | .stl | yes | 4 decomposed hulls | 0.99 |

All objects are grounded on the table with `rest_on`. MuJoCo measures 0.0 mm initial penetration and 0.06 mm settle drift.

## Stage B: MuJoCo (`mujoco@3.2`)

- `chamber build` + `lint` pass (the lint inside `from-assets` and `validate-scene` is clean). The standalone `chamber lint` CLI reports one finding, because the Docker CLI is missing on this Mac (the Compose rule).
- `validate-scene`: clean task 5/5 pass. Injected bug: exit 1, then exit 0 after `--repair`.
- `generate mutate`: 3 variants (mug xy ±3 cm, yaw ±30°, friction ×0.7–1.3, mass ×0.6–1.5; L-block xy/yaw). All pass `validate-scene`.
- Oracle rollouts (5 total: base seeds 0 and 1, plus 3 variants): **5/5 success**. Each lifts the mug ~11.8 cm and places it 0.7–1.5 mm from the target (tolerance 30 mm) in 181 control steps (7.2 s of sim, about 3 s wall).
- `chamber pack`: LeRobot v3.0 in `mujoco/lerobot_v3/lerobot`. It holds 5 episodes and 906 frames at 25 fps, action_dim 4, state_dim 18, and 3 H.264 MP4 streams (front/top/wrist), each 906 frames at 320×240 (ffprobe-checked).

## Stage C: Isaac Sim 5.1 (`isaacsim@5.1`, 5090b)

- `scene.usda` contains 25 convexHull colliders, 8 rigid bodies (including the gantry links), 5 prismatic drive joints and 3 cameras.
- Kit is ready in 11.6 s. After settling 1 s, drift is 0.0 mm. The three cameras render 240×320 RTX frames (mean intensity 181/207/189, std 21–32, 100% non-zero pixels).
- The real `chamber.engines.isaacsim.entrypoint` world server, driven by the task's `solve.sh`, scored **success = 1.0** (`verify/checks.py`, signed record). The mug was lifted 11.9 cm and placed 0.14 mm from the target, upright (cos = 1.0) and released. The run took 181 steps (26.4 s wall) at a p50 of 83 ms per control step.
- Teardown: 0 leftover processes, and GPU 6 is back at its 526 MiB baseline.

## Proof renders

- MuJoCo: `mujoco/traj_{front,top,wrist}_step_{0000,0060,0121,0181}.png`, `mujoco/front_step_*.png`
- Isaac Sim: `isaacsim/reset_{front,top,wrist}.png`, `isaacsim/traj_*_step_{0060,0121}.png`, `isaacsim/front_step_*.png`
