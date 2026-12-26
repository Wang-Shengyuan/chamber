# Live engines on 5090b (Wave-2B)

Reproduce: `uv run --no-project --with cadquery --with matplotlib python scripts/run_live_engines_5090b.py all --host 5090b --gpu 5`

| Engine | Backend | Version | Key metrics | Render |
|---|---|---|---|---|
| Genesis | genesis-gpu (NVIDIA GeForce RTX 5090) | genesis-world 1.7.0, torch 2.7.1+cu128 | 8 envs × 215 MPM particles, 91.25 batched steps/s = 729.98 env-steps/s, build 2.91 s, block moved 0.0574–0.1562 m | `genesis_render.png` |
| CadQuery | cadquery-occt (local Mac) | cadquery 2.8.0 | B-rep valid True, 13 faces, watertight True, genus 7 (want 7), volume 40000.03 mm³ (mesh rel err 0.000414) | `cadquery_render.png` |
| MuJoCo Warp | mujoco_warp-cuda (NVIDIA GeForce RTX 5090) | mujoco_warp 4.2.0, warp 1.20.1, mujoco 4.2.0 | 4096 worlds × 12 free bodies, 1351.9 steps/s = 5537196 world-steps/s, compile 1.85 s | `mjwarp_render.png` |
| Blender | blender-cycles (OPTIX) | 4.2.23 LTS | CadQuery flange STL, 4812 polys, 128 spp, render 1.21 s | `blender_render.png` |

MuJoCo Warp install: no pip / uv on the host, so the `mujoco_warp 4.2.0`, `warp-lang 1.20.1`, `absl-py` and `etils` wheels were fetched from the internal Aliyun PyPI mirror (14 s) and unpacked to `/tmp/chamber-wave2b/mjwarp/site` (403 MB); `mujoco 4.2.0` comes from the Genesis venv. First kernel compile 57 s, cached afterwards. World 0 is rendered by `mujoco.Renderer` (EGL) after `get_data_into`; all 4096 x 12 bodies end on the table (min z 0.2398 m, 0 below the floor).

## Genesis API notes vs. `packs/chamber-genesis` (written for Genesis 0.2)

- Genesis 1.7 `gs.init` refuses torch < 2.8 on CUDA (zero-copy index writes). The run reuses torch 2.7.1+cu128, sets `GS_ENABLE_ZEROCOPY=0`, and presents torch as 2.8.0 only while `gs.init` runs.
- `MPMOptions(lower_bound=(..., 0.0))` (the pack's table plane at z = 0) fails in 1.7: the solver pads the domain by a few cells, so particles at z ≈ 0 are 'outside the boundary'. The lower z bound has to sit below the table (-0.1 here).
- `surface=Default(vis_mode='particle')` still works but is deprecated in favour of `vis=gs.options.EntityVisOptions(debug=True)`.
- `MPMEntity.get_state().pos` (used by the pack's `particles()`) is gone; use `get_particles_pos()` -> `(n_envs, n_particles, 3)`.
- `SimOptions(substeps=10)` plus an explicit `RigidOptions(dt=...)` now raises (rigid dt implies 1 substep); set only `SimOptions`.
- `gs.tensor(...)` (used by the pack's `step()`) no longer exists; build torch tensors on `gs.device` directly.
- Teleporting the pusher with `set_pos` alone (the pack's `step()`) does not push the MPM block: the rigid->MPM coupler uses the rigid velocity. The run also sets the free joint velocity with `set_dofs_velocity`.
- `substep_dt` 4e-4 s is above the 1.7 suggested 3.1e-4 s for grid_density 64 (warning only; the run stayed stable).

## Cached VLM / VLA / WAM weights on 5090b (shallow, maxdepth 2)

Roots scanned (entries found): `/root/.cache/huggingface/hub` (2), `/mnt/workspace` (513), `/mnt/workspace/models` (0), `/mnt/oss` (177), `/data` (0), `/models` (0)

| Path | Size |
|---|---|
| `/mnt/workspace/qwen9b_choice_20261122` | 19G |
| `/mnt/workspace/szh/vlm_3d_bench_pilot` | 3.7G |
| `/mnt/workspace/vlm_rl_20261118` | 52G |
| `/mnt/workspace/vlm_robotwin_multitask_10h_20261119` | 7.9G |
| `/mnt/oss/embodied_vlm` | ? |

VLM weight directories (`*.safetensors` within depth 4):

| Dir | Files | Kind | Architecture |
|---|---|---|---|
| `/mnt/workspace/jev_night_n24/original/model` | 4 | safetensors | Qwen3_5ForConditionalGeneration |
| `/mnt/workspace/vlm_rl_20261118/Qwen3.8-27B` | 18 | safetensors | Qwen3_5ForConditionalGeneration |
| `/mnt/workspace/qwen9b_choice_20261122/model` | 4 | safetensors | Qwen3_5ForConditionalGeneration |

Plus 39 dirs of small `*.pt` / `*.pth` RL / BC policy checkpoints (449 files; RoboTwin RL, JEV PPO / SFT runs). No OpenVLA, pi0 / pi05, FastWAM or Qwen2.5-VL weights were found under `/mnt/workspace` or the HF cache (depth 4; `/mnt/oss` only listed at depth 2).

Serving / RL / VLA frameworks installed: 
`/root/miniconda3/envs/RoboDojo/lib/python3.11/site-packages/transformers`, `/root/miniconda3/envs/RoboDojo_astra/lib/python3.11/site-packages/transformers`

Not installed in any conda / Chamber env: vllm, verl, sglang, openpi, lerobot.

## PNG checks

| PNG | Size | Mean | Std | Non-blank |
|---|---|---|---|---|
| `reports/live_engines_5090b/blender_render.png` | 960×640 | 175.37 | 16.09 | True |
| `reports/live_engines_5090b/cadquery_render.png` | 960×640 | 212.21 | 64.49 | True |
| `reports/live_engines_5090b/engine_gallery.png` | 2340×1395 | 195.34 | 62.88 | True |
| `reports/live_engines_5090b/genesis_render.png` | 960×640 | 194.05 | 29.61 | True |
| `reports/live_engines_5090b/genesis_step_0000.png` | 960×640 | 193.42 | 30.87 | True |
| `reports/live_engines_5090b/genesis_step_0083.png` | 960×640 | 193.55 | 30.77 | True |
| `reports/live_engines_5090b/genesis_step_0166.png` | 960×640 | 194.01 | 29.76 | True |
| `reports/live_engines_5090b/genesis_step_0250.png` | 960×640 | 194.05 | 29.61 | True |
| `reports/live_engines_5090b/mjwarp_render.png` | 960×640 | 128.04 | 47.38 | True |
| `reports/real3d_e2e/mujoco/traj_front_step_0060.png` | 320×240 | 114.04 | 64.46 | True |
| `reports/real3d_e2e/isaacsim/traj_front_step_0060.png` | 320×240 | 180.98 | 31.91 | True |

## GPU / disk after the run

```
0, 656 MiB, 0 %
1, 9234 MiB, 0 %
2, 3009 MiB, 1 %
3, 2249 MiB, 1 %
4, 535 MiB, 0 %
5, 528 MiB, 0 %
6, 526 MiB, 0 %
7, 528 MiB, 0 %
/dev/vda         30G   27G  1.1G  97% /tmp
```
