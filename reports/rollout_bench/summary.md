# Chamber rollout benchmark on 5090b (live)

## Track A: MuJoCo reach (GPU 7)

| run | episodes | wall s | episodes/GPU-h | x naive | steady-state episodes/GPU-h | steps/s | boot % | sim % | policy % | boot s (mean) | mean batch | peak VRAM delta MiB | CNY / 1k episodes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| naive_cold_sequential | 24 | 9.7 | 8,900 | 1.0 | 99 | 90.2 | 2.4 | 6.3 | 0.30 | 1.0 | 206 | 0.2247 |
| chamber_warm_1worker | 128 | 2.2 | 207,326 | 23.3 | 2,304 | 13.1 | 34.7 | 48.4 | 0.29 | 1.0 | 84 | 0.0096 |
| chamber_warm_packed_8 | 1024 | 5.8 | 639,663 | 71.9 | 7,107 | 14.8 | 53.5 | 29.7 | 0.85 | 2.9 | 674 | 0.0031 |
| chamber_warm_packed_16 | 1024 | 4.6 | 807,831 | 90.8 | 8,976 | 28.1 | 42.1 | 28.1 | 1.25 | 6.5 | 1344 | 0.0025 |

## Track B: Isaac Sim 5.1 (GPU 7)

| run | episodes | wall s | episodes/GPU-h | x naive | steady-state episodes/GPU-h | steps/s | boot % | sim % | policy % | boot s (mean) | mean batch | peak VRAM delta MiB | CNY / 1k episodes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| naive_cold_sequential | 3 | 34.6 | 312 | 1.0 | 3 | 94.9 | 3.9 | 1.0 | 10.31 | 1.0 | 3304 | 6.41 |
| chamber_warm_1worker | 20 | 14.1 | 5,096 | 16.3 | 57 | 72.1 | 24.4 | 2.0 | 10.19 | 1.0 | 3182 | 0.3925 |
| chamber_warm_packed_2 | 20 | 13.3 | 5,409 | 17.3 | 60 | 83.0 | 14.7 | 1.5 | 10.96 | 1.0 | 6360 | 0.3697 |

## Experiment 2: live GRPO (GPU 7, group_size 8)

- updates: 25, physics episodes: 200, Chamber wall: 2.9s (incl. 1.3s warm-pool boot)
- train reward first 3 updates -0.210 -> last 3 0.654; success 0.04 -> 0.21
- held-out eval (sampled; fresh `eval`-mode worlds, 64 seeds): reward -0.163 -> 0.661, success 0.02 -> 0.22, final distance 0.222 m -> 0.101 m
- held-out eval (greedy; fresh `eval`-mode worlds, 64 seeds): reward -0.163 -> 0.915, success 0.02 -> 0.31, final distance 0.222 m -> 0.074 m
- simulator boots 16, restarts 0, weight reloads 25 (0.007s total), same worker PIDs before/after: True, max policy staleness 2
- naive cold-start GRPO: measured 2 updates in 6.4s -> projected 79s for 25 updates (27.27x Chamber's wall clock)

## Caveats

- Episodes/GPU-hour and cost use wall clock *including* worker boot; steady-state excludes the one-time warm-pool boot. Cost = 1000 / (episodes/GPU-h) x CNY 2.0/GPU-h.
- The naive baseline is Chamber's own `eval` mode with 1 lane and batch 1: a fresh bubblewrap-sandboxed worker process per episode, sequential, unbatched. A real Harbor/EFE trial also starts a container and an agent, so its cold start is longer; the measured gap is a lower bound.
- Steps are control steps (MuJoCo: 10 physics substeps each, Isaac: 2 PhysX steps); one camera frame (64x64) is rendered per turn of 4 control steps (`step_chunk`).
- Peak VRAM delta is `nvidia-smi` used memory (sampled every 0.2 s) minus the reading after the driver's CUDA context and policy were already resident.
- The GRPO policy is a small CNN+MLP emitting 2 action-bin tokens per turn (7 bins); the task is a 2-D point-mass reach, chosen so 200 episodes give a visible learning signal. The naive GRPO wall clock is projected from 2 measured cold-start updates.
