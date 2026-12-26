# Wave D3: live Genesis 1.7 / MuJoCo Warp 4.2 native worlds on the 5090b

Host `5090b`, `CUDA_VISIBLE_DEVICES=0` (RTX 5090). Genesis 1.7.0, mujoco 4.2.0 +
mujoco_warp 4.2.0, warp 1.20.1, torch 2.7.1+cu128 (venv `/tmp/chamber-wave2b/venvs/genesis`),
Isaac Sim 5.1 (RoboDojo conda env). Patched `src/` ran from `/tmp/chamber-waved/d3` on
`PYTHONPATH`; nothing was installed. Driver: [`run_d3_live.py`](run_d3_live.py)
(`e2e`: stage, `world_main` + `solve.sh` / nop, `verify_runner`; `bench`: the
`NativeBatchedWorld`). Numbers: [`summary.json`](summary.json). Gallery:
[`genesis_mjwarp_live_gallery.png`](genesis_mjwarp_live_gallery.png).

## Results

| Task | Run | Physics | Reward | Notes |
| --- | --- | --- | --- | --- |
| genesis/deformable-push | oracle, single env (`from_config`) | genesis | contact 1, at_goal 1, success 1 | 126 / 150 steps, block 8.6 mm from the goal centre |
| genesis/deformable-push | nop | genesis | 0 / 0 / 0 | |
| mjwarp/g1-balance | oracle, single env | mjwarp | success 1, ankles 1, hips 1 | 23 steps; pelvis z 0.791 m, tilt 1.9 deg (upright) |
| mjwarp/g1-balance | nop | mjwarp | 0 / 0 / 0 | |
| mind2act/pr1 | oracle | isaacsim (real Kit, 10.6 s cold start) | success 1, carriage_moved 1 | `resistance_ohm` = 28.5 from Tier-2 `world/hooks.py` |
| mind2act/pr1 | nop | isaacsim | 0 / 0 | `resistance_ohm` = 10.0 |
| mind2act/pr1 | oracle / nop | reference (Genesis venv, no Isaac) | 1.0 / 0.0 | 28.5 / 10.0 ohm |

Batched throughput (50 Hz / 20 Hz control, 10 substeps, fixed action, after prewarm):

| World | Envs | env-steps/s | physics steps/s | Build + prewarm |
| --- | --- | --- | --- | --- |
| Genesis deformable-push (push +x) | 8 | 174 | 1,740 | 6.1 s |
| Genesis deformable-push | 64 | 1,234 | 12,335 | 6.2 s |
| MJWarp G1 (hold the lean) | 1 | 27 | 273 | 4.4 s (96 s the first time: kernel compile, then cached) |
| MJWarp G1 | 64 | 1,170 | 11,699 | 4.5 s |
| MJWarp G1 | 256 | 2,245 | 22,452 | 4.7 s |
| MJWarp G1 | 1024 | 3,221 | 32,213 | 4.7 s |

Real physics: the Genesis block moves 0.176 m and yaws about 60 deg under a straight push;
the G1 holding its leaning targets falls (pelvis 0.815 m -> 0.05 m, 1.14 m displacement in
every env), while the oracle's recovered stance stays upright.

## Fixes found live

* **Genesis `gs.init` refuses torch < 2.8 on CUDA.** `GenesisBackend` now shows Genesis's
  version gate 2.8.0 only while `gs.init` runs, and only when `GS_ENABLE_ZEROCOPY=0`
  (`_init_genesis`). This matches `scripts/run_live_engines_5090b.py`.
* **The Genesis scene did not render goal regions.** Visible regions are now thin
  visual-only plates (`collision=False`), so the agent's `top` camera shows the green goal.
* **The open-loop Genesis oracle failed on real contact** (contact 1, at_goal 0). Pushing a
  cube with a disc is rotationally unstable: the block yawed 64 deg and drifted 5 cm
  sideways. `solve.sh` (and `converters/templates/genesis/solve.sh.tmpl`) now closes the
  loop on the `top` image. It finds the red block, calibrates pixels from the known block
  start and goal centre, re-aims behind the block and goes around it when needed. Clients
  without images (the unit tests' fake client) keep the straight open-loop push.
* **MJWarp had no robot for `unitree_g1`.** The scene has no `scene_file`, so the old
  backend built an empty world and the 29-d action had nothing to drive. `MJWarpBackend`
  now loads `$CHAMBER_ROBOT_MODEL_UNITREE_G1` (here the Unitree
  `g1_29dof_rev_1_0.urdf`), adds a free joint on `pelvis`, adds 29 position actuators
  (kp 500, kv 25, armature 0.02) and grafts the robot onto the composed scene (floor,
  light, cameras). Each reset puts the lowest foot vertex on the floor in the start
  posture. The controller's joint targets are written to `ctrl` once per control step.
  The backend reports `joint_pos` / `joint_vel` / `base_pos` / `base_quat` and the
  `pelvis` pose, with one device-to-host copy per step. Rendering is world 0 through EGL.

## Caveats

* The G1 model comes from a host env var, not a task asset. On a host without
  `CHAMBER_ROBOT_MODEL_UNITREE_G1`, the native mjwarp world fails with a clear error. A
  portable fix would declare the G1 model as a read-only task asset.
* Every env in a batch starts from the same layout, so the batched runs show identical
  trajectories (scene randomization is not exercised).
* Genesis proprio has `pusher_pos` but not the `pusher_vel` the instruction promises
  (`RigidBatchBackend.proprio`, outside this wave's scope).
* The closed-loop Genesis oracle uses 126 of 150 steps. It is deterministic here but has
  little slack.
* Single-env MJWarp runs at 27 env-steps/s (kernel launch bound); throughput needs a batch.
