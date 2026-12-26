# Wave D1: LIBERO-Spatial task 0 on Chamber's native MuJoCo world, compared with Original LIBERO

Host `5090b`, GPU 4 (EGL), MuJoCo 3.2.6. The Chamber process blocks `import libero` and `import robosuite` with a `sys.meta_path` guard; no such module was loaded (`[]`).

## What ran

- **Scene**: LIBERO's own MJCF for `libero_spatial/0` (Franka Panda + scanned bowl/plate/ramekin meshes + textures, 79 meshes, 16 textures, 726517 vertices) lives in the host's read-only asset store (`$CHAMBER_ASSET_LIBERO_ASSETS` -> `/mnt/workspace/chamber/assets/libero-assets/8f1084e`). `scene.yaml` names it as `scene_file: libero-assets/libero_spatial/0/scene.xml`. The 50 benchmark init states come from `init_states.json` next to it. Git holds only the reference copies in `libero-assets-ref/`. The 75 MB of meshes and textures stay on the host.
- **Control**: real torque OSC_POSE (kp 150, critically damped, uncoupled pos/ori, nullspace to reset posture), 25 x 2 ms substeps per 20 Hz step. Grasping happens only through real finger contact.
- **Fallback**: on a machine with no asset mount (macOS CI), the same task runs on the reference backend.

## Visual parity (demo_0 initial state, 256x256)

| camera | MAE | max abs | PSNR | SSIM |
|---|---|---|---|---|
| agentview | 0.0 | 1 | 98.057 dB | 1.0 |
| robot0_eye_in_hand | 0.0001 | 1 | 89.306 dB | 1.0 |

The two renders differ by at most 1 grey level per pixel: `libero_visual_parity.png`.

## Physics parity: 10 dataset demos, the recorded actions replayed in both simulators

| comparison | success (ever) C / L | success (final) C / L | EE error mean | EE error first 10 steps | bowl final error (median) |
|---|---|---|---|---|---|
| vs Original LIBERO as-is | 10/10 | 10/9 | 3.45 mm | 3.5 mm | 4.02 mm |
| vs LIBERO, controller cache refreshed | 10/10 | 10/9 | 0.3 mm | 0.008 mm | 0.9 mm |

After `set_init_state`, robosuite's OSC still holds the EE pose it cached at `env.reset()` and uses it for the first goal. That causes the constant 2 to 7 mm offset in the as-is row. With that cache refreshed, Chamber tracks LIBERO to 0.3 mm. Grasp-step agreement is 0.9147; the two simulators define a grasp differently (both finger sides in contact vs robosuite's pad geoms). Per-demo numbers are in `chamber_parity.json`.

## Meta-World on real MuJoCo (composed scenes)

- reach: success 1.0 in 36 oracle steps.
- button-press: **success 1.0 in 51 oracle steps (fixed in Wave D-Final C)**. Before the fix, the button moved only 9.4 mm of the 35 mm needed. Two things caused this. The red cap was a fixed box in front of a hidden handle cube. MuJoCo's parent filter also exempts the world body, so the handle collided with the static yellow box it slides into. Now the cap sticks out of the box like Meta-World's button (front face at y = 0.79, box face at y = 0.86). A fixed box centred on a joint's handle becomes that joint's moving part (`joint_riders`). Composed handles use collision bits that touch only end effectors (`HANDLE_CONTACT` / `EE_CONTACT`). The palm presses the cap 40 mm in before it can reach the box. On the reference backend, the joint's `reach` equals the cap's half depth plus the palm's 0.04 m lead, so it starts moving at first contact. Live output: `metaworld_fixed.png`, `metaworld_fixed.json` (`scripts/metaworld_fixed.py`). The old run is `metaworld_live.png`.

## Bwrap sandbox runs (proven in Wave D-Final C)

`spatial-0/task.toml` now declares `libero-assets@8f1084e` as an **optional** scene asset. When the host has it (`$CHAMBER_ASSET_LIBERO_ASSETS`), bwrap binds it read-only at `/opt/chamber/assets/libero-assets/8f1084e`. On hosts without it, the mount is skipped and the reference backend runs (macOS CI). Live run: `chamber run -e bwrap --gpu-ids 4` on 5090b, results in `bwrap_libero_proof.json` and `bwrap_libero_parity.png`:

- **Real scene inside the sandbox.** The world reports `physics_backend = mujoco`. The agent-visible reset frames (seed 0 = LIBERO init state 0) match Original LIBERO's render of that state at **101.1 dB** (agentview) and **92.0 dB** (eye-in-hand), with at most 1 or 2 grey levels of difference per pixel. Reference frames come from `scripts/libero_init0_ref.py`.
- **Graded success 1.0.** A probe agent (`scripts/bwrap_libero_probe_solve.sh`) grasps the bowl rim at LIBERO's init-state-0 poses. The separate verifier gives `success` 1.0 and `grasped_black_bowl` 1.0 (grasp at step 46, success at step 97 of 120).
- **Resolved later: the committed oracle now solves the real scene.** `scene.yaml`'s layout is LIBERO's init state 0 (bowl (-0.063, 0.202), plate (0.053, 0.205)) and the converter-generated oracle pinches the bowl's -y wall, so one trajectory scores 1.0 on real MuJoCo in bwrap (grasp at step 42, success at step 92 of 115) and on the reference backend. See [bwrap_libero_committed_oracle.json](bwrap_libero_committed_oracle.json). (Before: the oracle followed a simplified layout with the bowl at (0, 0.01) and scored 0 on the real scene.)
- **Host setup for the run, not a code change.** 5090b's `mujoco` and `chamber-dev` venvs hold a stale or unbound Chamber. The run used an overlay engine venv (`CHAMBER_ENGINE_VENV_MUJOCO`, this worktree's `src` plus the mujoco venv via `.pth`, both bound with `CHAMBER_ENGINE_EXTRA_RO_MUJOCO`). The agent and verifier used a copy of `chamber-dev` with this worktree's Chamber package (`--ek venv_path=...`).

## Fixes in `MujocoNativeWorld`

- robosuite names are resolved (`robot0_joint*`, `gripper0_grip_site`, fingers and pads, finger actuators).
- Each gripper actuator gets its own open/closed end.
- Grasp detection groups contacts by finger side.
- Torques use `mj_step1`/`mj_step2`, and the state is fresh after each step (`mj_forward`).
- The gripper ramps over the substeps.
- New robosuite OSC options: `goal_from_ee`, `uncouple`, `null_home`, `gripper_rate`.
- Store-asset `scene_file` with a reference fallback, and `init_states.json`.
- Collision geoms are hidden in renders (robosuite's group-0 convention).
- A scene file's fixed bodies keep their own poses.
- The composed floor sits below the lowest object.

## Reproduce

`scripts/extract_libero.py` (mujoco venv, LIBERO) then `scripts/chamber_parity.py` (Chamber only); see their docstrings.
