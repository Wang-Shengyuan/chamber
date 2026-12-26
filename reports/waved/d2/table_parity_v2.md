# Wave D-Final A: ManiSkill3 PickCube-v1 visual parity v2 (5090b, GPU 5)

**Verdict (good news): Chamber's pick-cube world now renders the same image as
`gym.make("PickCube-v1").reset(seed=0)`. The base camera matches the original pixel for
pixel, and the render camera differs only on the rim of the goal sphere. Both oracles
still score 1.0 on real PhysX contact grasps.** No attach grasp is used.

Environment: 5090b, `CUDA_VISIBLE_DEVICES=5`, sapien 3.0.3, mani-skill 3.0.1. Script:
`run_table_parity_v2.py`. Side by side, with `|diff| x 4`: `maniskill3_table_parity_v2.png`.
Raw numbers: `table_parity_v2.json`.

| camera (H×W) | before (Polish 3): MAE / PSNR | now: MAE / PSNR |
|---|---|---|
| render_camera 512×512 | 50.5 / 255, 10.2 dB | 0.03 / 255, 42.0 dB |
| base_camera 128×128 | 6.4 / 255, 21.1 dB | 0.00 / 255, 76.9 dB |

The Polish 3 baseline moved the original's cube to Chamber's old layout. The v2 run compares
against the untouched seed-0 episode, because the Chamber scene now declares that episode.

| oracle (official entrypoint + verify_runner, signed record, SAPIEN physics) | reward | steps |
|---|---|---|
| maniskill3/pick-cube | success 1, grasped_cube 1, lifted_cube 1 | 52 / 100 (grasped 24, lifted 31) |
| maniskill3/push-cube | success 1 | 27 / 80 |

## What closed the gaps

- **Grey sky and colours.** `rendering.shader_pack: minimal` applies ManiSkill3's
  `set_shader_pack("minimal")`, which sets the camera shader dir and the 8-bit picture
  formats. `SapienBackend.render_env` now reads 8-bit colour directly. The old code scaled
  it by 255 again, which is why a Chamber world built after `gym.make` came out white. With
  `rendering.background: [0, 0, 0]`, pixels that hit no geometry (segmentation 0) are
  filled with black.
- **Goal.** `regions.goal` is still graded as a 5 cm box. `rendering.markers.goal` draws it
  as ManiSkill3's `goal_site`, a solid green `[0, 1, 0, 1]` sphere of radius 0.02 m. The
  sphere is hidden from `base_camera`, as in ManiSkill3's `_hidden_objects`.
- **Layout.** `scene.yaml` carries the exact seed-0 values. Robot `qpos` goes in
  `init_state.robot_joints` and is teleported exactly. The tool point is (0.0123, 0.038,
  0.1822). The cube sits at (-0.0007, 0.0536, 0.02), turned 110.7° about z, coloured
  `[1, 0, 0, 1]`. The goal is at (0.0268, -0.002, 0.2889). The render camera FOV is 1 rad,
  and both cameras use clip planes 0.01 to 100 m. A single Panda's base now stays at
  ManiSkill3's y = 0. Before this change it followed the start tool point's y, which put
  the arm 3.8 cm off.
- **Schema cleanup.** The `ManiSkill3Config` wrapper that stripped keys is gone. The table
  mesh is now the shared `objects.table.mesh` field. Its scale and pose go in
  `rendering.meshes.table`, the floor in `rendering.floor`, and the lights use the shared
  `lighting: {ambient, lights: [{type: directional, ...}]}` form.

Remaining difference: the render camera has a 1 to 2 pixel rim on the goal sphere. The
likely cause is a different sphere tessellation (SAPIEN's `add_sphere_visual` against
ManiSkill3's `build_sphere`).
