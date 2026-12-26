# Wave D2: live SAPIEN 3 / ManiSkill3 runs on 5090b (GPU 5)

**Verdict (good news): all 3 zero-pack tasks score 1.0 on every reward key on real SAPIEN 3
physics, with real articulated Franka Panda arms and contact/friction grasps. No attach grasp
is used.** Each task ran through the official path: `python -m chamber.engines.maniskill3.entrypoint`
(NVIDIA Vulkan ICD), the task's own `solution/solve.sh` over HTTP, a signed
`episode_record.json` + `.sig`, and grading by `chamber.runtime.verify_runner` (`graded_by: scene`).

Environment: 5090b, `CUDA_VISIBLE_DEVICES=5`, the `/mnt/workspace/chamber/envs/maniskill3` venv
(sapien 3.0.3, mani-skill 3.0.1, torch 2.7.1+cu128). Panda URDF: `mani_skill/assets/robots/panda/panda_v2.urdf`.

| task | reward (official run) | steps | stage steps | control steps/s (physics Hz) | render, all cameras | camera H×W |
|---|---|---|---|---|---|---|
| maniskill3/pick-cube | success 1, grasped_cube 1, lifted_cube 1 | 50 / 100 | grasped 28, lifted 35 | 148 (1479) | 1.3 ms | base 128×128, render 128×128 |
| maniskill3/push-cube | success 1 | 27 / 80 | none | 149 (1494) | 1.3 ms | base 128×128, render 128×128 |
| robotwin/bimanual-handover | success 1, left_grasp 1, handover 1, right_place 1 | 71 / 200 | 10 → 48 → 67 | 130 (1304) | 1.5 ms | head 120×160, left_wrist 64×64, right_wrist 64×64 |

How the numbers were measured: control steps/s times only `world.act` (Pinocchio IK, PD drives and
10 PhysX substeps at 5 ms each, no rendering) during an in-process replay of the same solve.sh.
Physics Hz is 10× that. World startup through the entrypoint takes about 4 s. Gallery:
`maniskill3_live_gallery.png` (initial, mid and final frame of every camera, rendered live by SAPIEN).

## What changed in `ManiSkill3NativeWorld` (`src/chamber/engines/maniskill3/native.py`)

- **Real robot.** Each gripper arm is a SAPIEN 3 Panda articulation. The base sits at x = -0.615,
  as in ManiSkill3 PickCube-v1. Each tool-point target goes through `create_pinocchio_model()`
  IK, clipped to the joint limits, into PhysX joint PD drives on gravity-compensated links.
  Arm drives: stiffness 1e5, damping 600, 300 N·m limit. The measured TCP settles within one
  50 ms control step. Finger drives: stiffness 1e3, damping 1e2, 50 N limit.
- **No magnetic grasp.** Objects move only through PhysX contacts (friction 1.0). `grasped`
  means the gripper is ≥ 50 % closed and both fingers squeeze the object with ≥ 0.5 N along
  the closing axis, which is ManiSkill3's `is_grasping` test. Pushing with the finger tips
  does not count as a grasp.
- **Measured state.** The recorded `robotN_eef` and the agent's `robotN_eef_pos/quat` come from
  the measured TCP pose, not the commanded target.
- **SAPIEN 3 API fixes.** `set_linear_velocity` / `set_angular_velocity` now go on the
  `PhysxRigidDynamicComponent`; the old code called them on the `Entity` and crashed at reset.
  Wrist cameras (`follow:`) are now real mounted cameras on `panda_hand`; before, they fell back
  to the projection renderer. Visible regions are drawn as visual-only markers. Shadows and
  lighting were added.
- **Fallback.** Without the URDF, or for pusher robots, the old kinematic-sphere EE with
  attach grasp is still used.

## Task-file changes (converters regenerate them byte for byte; reference-backend tests still pass)

- **bimanual-handover oracle** (`converters/templates/robotwin/solve.sh.tmpl`). Two real Panda
  hands cannot both grasp a 5 cm block top-down: the hands collided in the live run. The new
  oracle does an in-air handover. The left hand holds the block's upper half from above, 3.5 cm
  above the table. The right hand turns its tool axis to +y, takes the lower half from the side,
  carries the block to the target, releases it 2 cm above the target and lifts off.
- **push-cube** (`converters/templates/maniskill3/push-cube/*`). `init_state.ee_quat` turns the
  fingers across the push direction. The oracle pushes with the gripper 59 % closed, just under
  the 60 % grasp threshold, so the two fingers form one pushing face. With the gripper fully
  open, the cube slid off one 2 cm finger in one of the two live runs.

## Caveats (unproven or approximate)

- `aloha_dual` is played by **two Pandas**, because ManiSkill3 ships no ViperX / ALOHA model.
  The recorded robot name is still `aloha_dual`.
- Each task was run with one seed (seed 0) and one oracle. These are not success-rate statistics.
- The run imported the patched checkout from `/tmp/chamber-waved/d2`, so it set
  `CHAMBER_WORLD_UNTRUSTED_ROOTS=/app:/logs:/var/tmp:/dev/shm` (default minus `/tmp`).
  Staging and verify used the chamber-dev `harbor` package, symlinked onto `PYTHONPATH`.
  Nothing was pip-installed.
- Chamber's CI still exercises only the reference backend. `run_live.py` reproduces this run:
  `PYTHONPATH=src:.:<harbor> python reports/waved/d2/run_live.py OUT`.
