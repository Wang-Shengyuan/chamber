# Wave D-Polish 3: ManiSkill3 table / floor / lighting parity (5090b, GPU 5)

**Verdict (good news): Chamber's pick-cube world now renders ManiSkill3's own scene, the
walnut `table.glb`, the tiled grid floor and `BaseEnv` lighting, and both oracles still score
1.0 on real PhysX contact grasps.** No attach grasp is used.

Environment: 5090b, `CUDA_VISIBLE_DEVICES=5`, sapien 3.0.3, mani-skill 3.0.1. Script:
`run_table_parity.py`. Side by side: `maniskill3_table_parity.png`.

| camera (H×W) | mean abs pixel diff vs original | PSNR | mean RGB original → Chamber |
|---|---|---|---|
| base_camera 128×128 | 6.4 / 255 | 21.1 dB | (165, 116, 90) → (165, 115, 88) |
| render_camera 512×512 | 50.5 / 255 | 10.2 dB | (121, 90, 73) → (161, 129, 113) |

The base camera, where the table fills most of the view, is close to pixel parity. Most of the
render-camera gap is the sky: ManiSkill3's human render camera has a black background, and
Chamber's camera has SAPIEN's default grey. The robot pose also differs a little, because the
Chamber oracle's start pose is not ManiSkill3's rest pose plus noise.

| oracle (official entrypoint + verify_runner, signed record) | reward | steps |
|---|---|---|
| maniskill3/pick-cube | success 1, grasped_cube 1, lifted_cube 1 | 50 / 100 (grasped 28, lifted 35) |
| maniskill3/push-cube | success 1 | 27 / 80 |

## How it works

- `scene.yaml` declares the table as `objects.table` with a `mesh:`
  (`@maniskill3-table/table.glb`, scale 1.75, rotated π about z). Its box is ManiSkill3's
  collision box (2.418 × 1.209 × 0.92 m, top at z = 0). The scene also declares `lighting:`
  (ambient 0.3 and two white directional lights, no shadow, as in `BaseEnv._load_lighting`)
  and `floor:` (`grid_texture.png`, 4 m squares, z = −0.92, as in `build_ground`).
- `ManiSkill3NativeWorld` wraps its config in `ManiSkill3Config`, whose `scene()` leaves out
  these ManiSkill3-only keys. The shared `native_world.py` parser is unchanged. On the
  reference backend the table is a plain fixed box and there are no lights or floor texture.
- `SapienBackend` resolves `@mani_skill/...` inside the installed package. It loads the mesh
  with `add_visual_from_file` over the box collision and builds the tiled floor mesh. If a file
  is missing it falls back to the box colour and a plain ground.

Caveat: `gym.make("PickCube-v1")` switches SAPIEN's process-wide camera shader. A Chamber
world built after it in the same process renders saturated white, so the script renders
Chamber first. A normal Chamber world process never imports ManiSkill3 envs.
