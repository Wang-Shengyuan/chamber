# Wave D5: real upstream 3D/4D assets + Blender 4.2 OptiX parity gallery

![gallery](upstream_3d4d_parity_gallery.png)

All renders: Blender 4.2.23 LTS, Cycles OptiX, RTX 5090 on 5090b (`CUDA_VISIBLE_DEVICES=7`).
Upstream bytes live in the asset store `/mnt/oss/chamber-assets/upstream-3d4d/store`
(`$CHAMBER_ASSETS_DIR/<name>/<version>`, sha256-pinned in `task.toml`, checked by
`stage_inputs`); raw bundles sit next to it under `upstream-3d4d/<bench>/`. Only small
derived ground truth, the MIT-licensed 3DCodeBench factory and instruction, and the camera
JSON are committed.

| Task (new, chamber/0.4) | Upstream source (verbatim) | Oracle reward | Parity vs upstream |
|---|---|---|---|
| `blendergym/upstream-lighting11` | BG_bench_data `lighting_11_20.blend`, `lighting11/{start,goal}.py`, goal `render1.png` | success 1.0 | goal edit 30.8 dB (MAE 5.8/255); start edit 53.2 dB (MAE 0.19) |
| `3dcodebench/upstream-armchair` | 3DCodeBench `ArmChair_seed0.py` GT factory, 4 reference views, instruction | success 1.0 | silhouette IoU 0.83 at upstream view 005 (full-material script) |
| `4dcodebench/upstream-bowling` | Dataset-Synthetic `B_03.mp4` + `worlds/B_03.h5` (bowling_strike_pin_scatter) | success 1.0 | geometry, camera and motion exact; shading approximated (14.8 dB, moving-pixel IoU 0.59) |

Negative checks (same verifiers): the upstream start edit scores 0 (MAE 48), a byte copy of
the target scores 0, the armchair's bounding box as a mesh gets chamfer 0, and a parked ball
with unmoved pins gets 0.

Caveats:

* BlenderGym: the 30.8 dB residual on the goal edit comes from the Blender version. Upstream
  used Blender 3.6, which reproduces the goal render at 68.3 dB (MAE 0.006). Device, denoiser
  and sampling noise do not contribute. See [goal_parity_check.md](goal_parity_check.md).
* 3DCodeBench: the upstream references map to azimuths 270/180/90/0 deg, not the
  45/135/225/315 that `core/render.py` documents. They were rendered from the full-material
  3DCodeData script, which samples a different fabric colour in Blender 4.2. The geometry-only
  GT factory (the verifier's ground truth) differs slightly from the pictured chair (IoU 0.68).
* 4DCodeBench: the upstream world has no materials or lights, so the Chamber look is
  hand-matched. The oracle's `render.mp4` is the reference rescaled to 640x360.
* The three tasks are hand-authored (no converter). Tests that pin the 23-task registry fail:
  `test_converters.py` (11), `test_cli_v04.py` (2) and `test_docs.py` (2). Bumping them is
  outside this wave's scope (`tests/`, `docs/`, `converters/templates/`).

Reproduce: `reports/waved/d5/run_d5_trials.py` (oracle + verifier through Chamber) and
`reports/waved/d5/scripts/` (standalone renderers; `make_gallery.py` reads the scratch dir
`/tmp/d5` it was run from). Numbers: [summary.json](summary.json), [gallery_metrics.json](gallery_metrics.json).
