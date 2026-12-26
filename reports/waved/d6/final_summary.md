# Wave D-Final B: RoboDojo table UV, lighting in scene.yaml, X5 IK in IsaacSimUsdBackend, real PR1 rheostat USD (5090b GPU 7)

![final parity](final_isaac_parity.png)

Rows 1 to 3: RoboDojo `general_pickup/33`. Rows 4 and 5: Mind2Act PR1. Columns: original | before | Final-B | 2x |difference|.
Row 6: physics evidence.

## Verdicts

- **Good news: the table's wood grain now matches, and the RoboDojo head camera gains 1.9 dB.**
  RoboDojo builds its `Table` with Kit's `CreateMeshPrimCommand` Cube (10 patches per side). That
  mesh is a unit cube with one 0..1 UV square per face, stretched by `xformOp:scale`
  (1.4, 1.1, 0.05). Chamber's box had UVs in metres, so the planks were 1.4x denser and offset.
  The MDL itself was never the cause: EvalEnv authors no `texture_scale` / `translate` / `rotate`
  values, so the Mahogany_Planks defaults apply. `usd_loader.kit_cube_mesh()` ports Kit's
  `CubeEvaluator`. Its 602 points, 600 quads and 2400 UVs match the live probe exactly. The
  ground is now RoboDojo's own cube (7 m wide, z = -0.0025 as probed).
- **Good news: the look lives in `scene.yaml`.** `ROBODOJO_LOOK` is gone. RoboDojo's two lights
  (`lighting.dome` Background, `lighting.lights` RectLight) and its RTX carb settings
  (`rendering.isaacsim`) are task data now. `UsdSceneLoader` reads `scene.lighting` /
  `scene.rendering` for any task: it updates lights by name, else defines them. The converter
  regenerates both tasks byte for byte.
- **Good news: `IsaacSimNativeWorld` drives the real ARX X5 end to end, with contact-only
  grasping.** Every substep, the Tier-0 `bimanual_ee` target goes through the X5 IK
  (`usd_loader.X5Kinematics`) to joint PD targets. The gripper targets are joint7 / joint8. The
  task's own oracle moves (`solve.sh`) lift the pepper **+15.0 cm** in 27 control steps. The
  fingers stop on it at 24.6 / 22.5 mm, so `grasped_pepper` holds and the episode records
  **success = 1**. `attachments()` is empty.
- **Good news: PR1 shows Mind2Act's real rheostat and still reads 28.5 Ω.** Mind2Act's
  `author_geometry` ran once and exported
  `/mnt/workspace/chamber/assets/mind2act-mini/pr1_rheostat.usd`, which contains the numbered
  0..40 scale, the 80-turn winding, the terminals and the carriage. `scene.yaml` references it as
  `rheostat.mesh: "@mind2act-mini/pr1_rheostat.usd"`. `guide_bar` binds to its GuideBar. The
  `carriage` joint is its Carriage, which is now a PhysX prismatic body read back from PhysX. The
  unmodified `hooks.py` reads **28.4999 Ω** (in range from step 14) with **no `mind2act` module
  imported**. Head-camera parity rises from 18.5 to **30.7 dB** (structure correlation 0.89 to
  0.998).
- **Caveat: the RoboDojo wrist cameras did not improve (-0.2 / -0.6 dB).** Their remaining
  difference is in the top band, where the room wall shows behind the table (left wrist: MAE
  37 there). The table band did improve (MAE 9.5 to 6.8). The room's material and reflections
  are still to be matched.

## Scores (PSNR dB / MAE / 80x60 grey correlation, 640x480)

| camera | before | Final-B |
| --- | --- | --- |
| RoboDojo cam_head | 18.52 / 16.62 / 0.8663 | **20.38 / 13.42 / 0.9442** |
| RoboDojo cam_left_wrist | 18.29 / 17.24 / 0.9271 | 18.05 / 17.34 / 0.9229 |
| RoboDojo cam_right_wrist | 22.36 / 12.48 / 0.9578 | 21.72 / 12.44 / 0.9481 |
| Mind2Act cam_head | 18.49 / 10.64 / 0.8924 | **30.68 / 3.94 / 0.9975** |
| Mind2Act cam_left_wrist | 16.60 / 13.35 / 0.8572 | **34.49 / 2.03 / 0.9996** |

The RoboDojo "before" is Polish 2, scored against a fresh EvalEnv run. The Mind2Act "before" is
D6 (box-twin rheostat).

## How the arms are driven

- At reset, the arms keep their initial joints (`robot_joints`, else the USD pose). Their
  position targets start at the measured tool point, and the orientation is `ee_quat` (top-down
  by default).
- The IK is damped least squares over the URDF chain, warm-started each step. It accepts the
  half-turn about the approach axis, because the gripper is symmetric.
- `proprio` reports the commanded targets. `state()` reports the measured tool points.
- An object counts as grasped while the closed fingers are stopped on it (gap of at least
  4 mm, object within 6 cm of the tool point).

## Files

- `final_summary.json`: all numbers, plus the Table / Ground probe.
- `scripts/final_robodojo_original.py`, `scripts/final_export_pr1_rheostat.py`,
  `scripts/final_native.py`, `scripts/final_gallery.py`: the exact runs.
