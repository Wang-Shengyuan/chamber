# BlenderGym lighting11: why the goal edit is 5.8/255 off and the start edit only 0.19/255

**Verdict: root cause found. The gap comes from the Blender version, not from any render setting.** The upstream renders were made with Blender 3.6 (the `.blend` is saved by 3.6.11). Blender 3.6.11 reproduces the upstream goal render to **MAE 0.006/255 (68.3 dB)**, down from 5.79/255 (30.8 dB) with Chamber's Blender 4.2.23. No setting inside Blender 4.2 closes the gap, so the task's `blender@4.2` oracle is unchanged.

Host 5090b, GPU 4 (RTX 5090). Every run uses upstream `single_render_script.py` settings (Cycles GPU, 512 samples, 512x512, Camera1) and the `.blend`'s own settings (OIDN denoiser, adaptive sampling 0.01, Filmic).

## Goal edit vs upstream `renders/goal/render1.png`

| Blender | device | variant | MAE /255 | PSNR |
|---|---|---|---|---|
| 4.2.23 | OptiX | Chamber oracle (`render_edit.py`), before | 5.79 | 30.78 dB |
| 4.2.23 | CUDA | upstream's device | 5.79 | 30.78 dB |
| 4.2.23 | CUDA / OptiX | CPU denoiser (`denoising_use_gpu = false`) | 5.79 | 30.78 dB |
| 4.2.23 | OptiX | denoiser off | 5.85 | 30.72 dB |
| 4.2.23 | OptiX | area light `spread = pi` | 5.79 | 30.78 dB |
| 4.5.17 | OptiX | newer LTS | 5.62 | 31.15 dB |
| **3.6.11** | **CUDA** | **the `.blend`'s own version, upstream device** | **0.006** | **68.29 dB** |
| 3.6.11 | OptiX | | 0.009 | 66.85 dB |

The start edit shows the same pattern: 0.187 (53.2 dB) on 4.2.23 and 0.003 (73.0 dB) on 3.6.11.

## What differs between 3.6 and 4.x

- **Compute device, denoiser and sampling noise are not the cause.** CUDA and OptiX give byte-identical PNGs, and so does the CPU denoiser. Turning the denoiser off moves MAE by only 0.06.
- **The error is a uniform brightness offset.** Blender 4.2 renders the 400 W `top_area` light 20.7 % brighter in linear radiance (mean 0.160 vs 0.132, no denoiser, before the view transform). The mean 8-bit pixel rises from 107.4 to 113.1.
- **Materials, the view transform and the light tree are not the cause.** With every mesh set to one plain diffuse BSDF, 3.6 vs 4.2 still differ by 6.2/255. Switching to the Standard view transform or turning the light tree off leaves the offset in place.
- **Why the start edit looked fine:** `start.py` sets all six lights to 0 W. That render is lit only by the world background, which both versions render the same way. The light-emission change never shows up in it.

## Why nothing was changed in the task

The one 4.2 knob that narrows the gap is the light energy itself: `top_area` at 300 W gives 1.39/255 (42.5 dB). That would change the verbatim upstream goal edit (400 W), so it was not applied. The verifier's photometric tolerance (full score at MAE ≤ 8) already accepts the 4.2 oracle at 5.79, and the oracle still scores 1.0. Exact upstream parity needs a `blender@3.6` engine, which this wave does not add.

Reproduce: [scripts/goal_parity/](scripts/goal_parity/) (`var_render.py` for the device, denoiser and override variants, `diffuse_goal.py`, `exr.py`, `metric.py`). Blender 3.6.11 came from `https://mirrors.tuna.tsinghua.edu.cn/blender/release/Blender3.6/blender-3.6.11-linux-x64.tar.xz` and was deleted afterwards because the 5090b disk is full. Numbers: [goal_parity_check.json](goal_parity_check.json).

## Follow-up: `blender@3.6` engine

The task now runs on a `blender@3.6` engine (manifest `src/chamber/engines/manifests/blender@3.6.toml`, same `chamber.engines.blender` code as `blender@4.2`), and its oracle renders on CUDA like upstream. Live on 5090b GPU 4, `chamber run -p benchmarks/blendergym/upstream-lighting11 -e bwrap -a oracle --gpu-ids 4`: `success` 1.0, Blender 3.6.11 inside the sandbox, photometric MAE **0.0056/255 (68.29 dB)** vs the upstream goal render (was 5.79/255 on 4.2). `-a nop` scores 0. Side by side: [blendergym_36_bwrap_parity.png](blendergym_36_bwrap_parity.png), numbers: [blendergym_36_bwrap_parity.json](blendergym_36_bwrap_parity.json).
