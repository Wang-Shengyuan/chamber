# Wave D-Polish 2: UsdSceneLoader wired into IsaacSimNativeWorld, RoboDojo look and pose calibration (5090b GPU 7)

![parity v2](robodojo_parity_v2.png)

## Verdicts

- **Good news: `IsaacSimNativeWorld` now loads the original RoboDojo stage by itself.** When the
  task's `scene_file` is `@<asset>/...`, `.usd*` or a RoboDojo layout `.json` and it resolves on the
  host (`WorldConfig.assets`, else `$CHAMBER_ASSET_<NAME>`), `native_backend()` returns
  `IsaacSimUsdBackend` (`UsdSceneLoader` underneath). Otherwise it falls back to the primitive
  `IsaacSimBackend`, and to the reference backend without Isaac Sim. The renders below come from
  `IsaacSimNativeWorld(config)` + `world.reset(0)` (build 18.9 s).
- **Modest gain: PSNR rises by 0.3 to 0.9 dB over D6. Structure correlation is 0.87 / 0.93 / 0.96.**
  The main fix was object placement. D6 put objects at the layout's `default_pos`, while EvalEnv's
  settled USD root poses differ by up to 10 cm (notes_holder) and 7.5 cm (bag height). `scene.yaml`
  now holds the probed poses.
- **False alarm: lighting and tone mapping were already the same.** A live probe of EvalEnv found
  exactly 2 lights: the HDR dome (intensity 1000, exposure 0) and the room RectLight
  (15000, exposure 1). The composed stage already had both. A diff of 1254 carb keys found tone
  mapping and exposure identical. Only AA (DLAA vs DLSS), DLSS quality, the AO denoiser, subpixel
  mode and RTSubframes differed. These are now set (`usd_loader.ROBODOJO_LOOK`).
- **Caveat: the remaining 18 to 22 dB gap is mostly the table's wood grain.** Its texture phase and
  scale do not match, so the per-pixel difference covers the whole table. Smaller causes: the
  palette rests 7 mm high (convex-decomposition collider) and the pen rolls 8 mm while settling.
  Fixing these needs RoboDojo's own table mesh and UVs and its collider settings.
- **Caveat: the Tier-0 EE controller does not drive the X5 joints in `IsaacSimUsdBackend`.** Held
  objects follow the rigid grasp logic, and the arms hold their joint targets.

## Scores (PSNR dB / MAE / 80x60 grey correlation, 640x480)

| camera | D6 published | wired, uncalibrated | after Polish 2 |
| --- | --- | --- | --- |
| cam_head | 18.25 / 18.79 / 0.8645 | 16.71 / 20.66 / 0.8226 | **18.53 / 16.58 / 0.8663** |
| cam_left_wrist | 18.05 / 18.46 / 0.9261 | 15.23 / 24.43 / 0.8238 | **18.3 / 17.22 / 0.9272** |
| cam_right_wrist | 21.44 / 14.03 / 0.9501 | 16.78 / 23.32 / 0.8078 | **22.36 / 12.49 / 0.958** |

"Wired, uncalibrated" is the new backend with D6's `scene.yaml`. Its reset writes the layout poses,
so objects drop onto the table. It is worse than D6, which never reset object poses.

## Where the look lives

`scene.yaml` rejects unknown keys (`native_world._SCENE_KEYS`), and the benchmark test pins the
task's files. So the EvalEnv lights and RTX settings live in `usd_loader.ROBODOJO_LOOK`, applied to
every RoboDojo layout (`UsdSceneLoader(look=...)` overrides it). The exact object `pos` / `quat`
values are in `scene.yaml`. The converter regenerates the task byte for byte.

## Files

`summary_v2.json`, `robodojo_parity_v2.json`, `robodojo_original_probe_v2.json` (lights, object
poses, cameras), `full_res/robodojo_v2_*.png`, `scripts/robodojo_original_v2.py`,
`scripts/native_parity_v2.py`, `scripts/gallery_v2.py`.
