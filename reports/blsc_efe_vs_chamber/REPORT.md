# EFE + Harbor vs Chamber warm pool on a BLSC 2x RTX 5090 VM (metaworldplus, libero-max)

Run on 2026-12-22. All numbers come from `summary.json` (raw: `raw/`, nvidia-smi samples at 1 s: `telemetry/`).

## Setup

- **VM:** BLSC `cn-zhongwei-e` `ecs.sl-gpu.rtx5090.28c240g.2c64g`, which has 2x RTX 5090 (32 GB each), 28 vCPU (Xeon Gold 6530, AVX-512) and 235 GB RAM. It ran Ubuntu-22.04-CMD on a 200 GB disk, PostPaid, at 11.2 CNY/h (Flow EIP). It was provisioned through Chamber's `BlscEcsHost`, with a ledger entry in `~/.chamber/blsc_active.json`. It lived 4682 s (78 min), about 14.6 CNY. Eleven earlier attempts were sold out or broken (apt lock, dead sshd) and were each deleted; together they are estimated at about 4.7 CNY. After teardown, `chamber cloud blsc list` printed `0 instance(s)`.
- **Tasks:** EFE commit d468b209, using `metaworldplus-assembly-i00-privileged` and `libero-max-goal-akita-black-bowl-in-wooden-cabinet-top-target-relocation-i00-privileged`. The task dirs are copies stamped with `stamp_mtimes.py stage`.
- **EFE side:** `harbor==0.23.0`, installed from EFE's own `pyproject.toml` (`uv pip install -e efe_repo`), running the original `harbor run -e docker -p <task> -a oracle`. The images are built from the tasks' own Dockerfiles. GHCR was unreachable from the VM, and the DaoCloud mirror refuses these images (not allowlisted). So the five `ghcr.io/mll-lab-nu/efe` images were fetched on 5090b and sent to `docker load` as OCI layouts, keeping their digests: metaworld-0.1.0 is 1.12 GB and libero-max-0.1.1 is 1.2 GB.
- **Chamber side:** `chamber.rollout.WarmWorldPool.auto_size` + `AsyncRolloutPool` drive `scripts/efe_bench/efe_world_worker.py` through `docker run -i` inside the task's own verifier image. Each world is EFE's `mw_tool.Session` / `lmx_tool.Session`, unchanged, using the same frozen `instance.*`. Chamber core is not edited. MetaWorld+ warm reset is `Session.reset()`. LIBERO-MAX allows only one simulator per process, so its warm reset is a fork of the process after the Session is built. `chamber run --mode rl` itself was not used because it needs chamber/0.x task metadata. These runs use the same library calls it makes.
- **Model:** `Qwen/Qwen3.5-2B` runs on 5090b (vLLM, GPU 4) and is reached on the VM at `127.0.0.1:18080` through an SSH reverse tunnel. HTTP RTT for `/v1/models` was 58 to 133 ms. The red/blue PNG check returned `red` and `blue` correctly. The VM holds no model weights and runs no vLLM.
- **GPU:** both EFE tasks are CPU-only (OSMesa rendering, "no GPU" in their README). Neither side touched a GPU: every nvidia-smi sample shows 2 MiB on GPU 0 and GPU 1. Chamber's packing decision was "CPU-only worker: 8 worker(s), not GPU-bound". The comparison is a CPU comparison with the same CPU caps on both sides: MetaWorld+ 2 CPUs and 5 GB, LIBERO-MAX 4 CPUs and 10 GB.

## Correctness parity (5 points): all pass on both tasks

| Check | metaworldplus | libero-max |
|---|---|---|
| 1. Frames t0 / mid / final, 2 cameras each, EFE env image `render()` vs Chamber | MAE 0.0, PSNR inf (6/6) | MAE 0.0, PSNR inf (6/6) |
| Sim state at the same 3 points (`mjSTATE_INTEGRATION`) | max abs diff 0.0 | max abs diff 0.0 |
| 2. Action dim and range | 4, [-1, 1] | 7, [-1, 1] |
| End effector after 10 steps of +1 on x / y / z | +6.5 / +6.3 / +6.6 cm | +10.1 / +11.7 / +11.5 cm |
| Short action / NaN action | rejected / rejected | rejected / rejected |
| 5.0 clipped exactly like 1.0 | yes (same sha) | yes |
| 3. Episode 1 vs episode 10 reset (8 random-action episodes in between, same worker) | state diff 0.0, pixel MAE 0.0, sha equal | state diff 0.0, pixel MAE 0.0, sha equal |
| Oracle after those 8 dirty episodes | success, sha equal to episode 1 | success, sha equal to episode 1 |
| 4. Oracle: success and `state_sha`, Chamber vs EFE `test.sh` | True/True, `4a1be77a…` = | True/True, `10545324…` = |
| nop (all zeros, oracle length) | False/False, `05b9e3ab…` = | False/False, `0938d416…` = |
| Qwen rollout (temperature 0, 6 turns) replayed by EFE `test.sh` | False/False, `b0dcc259…` = | False/False, `67c64b77…` = |
| Harbor `-a oracle` trials (`verifier/replay-0.json`) | 21/21 trials `4a1be77a…` | 1/1 trial `10545324…` |
| 5. ATIF v1.6: `harbor.models.trajectories.Trajectory.model_validate` | 4/4 valid, 12 image refs each, files exist, cameras front+topview | 4/4 valid, 12 image refs each, files exist, cameras agentview+wrist |

Reasoning fields: `reasoning_content` is empty, because thinking was disabled (`enable_thinking: false`). Every agent step does carry the `act` tool call plus the model's text.

Frames (row 1 is EFE, row 2 is Chamber, row 3 is |diff| x8, all black) are in `frames/`: `mw_strip_efe_vs_chamber.png`, `lmx_strip_efe_vs_chamber.png`, `*_ep1_vs_ep10_reset.png`, and `*_qwen_input_turn0_cameras.png` (the actual frames sent to Qwen, half resolution).

## Layer 1: oracle, pure infrastructure

| metaworldplus | Wall | Episodes | s/episode (latency) | Episodes/min | Breakdown |
|---|---|---|---|---|---|
| EFE + Harbor `-n 1 -k 4` | 299.4 s | 4/4 ok | 73.1 ± 1.0 | 0.8 | env setup 8.4, agent 5.3, verifier 38.5 (+ about 20 s compose teardown/collect) |
| EFE + Harbor `-n 8 -k 16` | 203.8 s | 16/16 ok | 92.1 ± 6.4 | 4.7 | env setup 16.3, agent 6.4, verifier 48.1 |
| Chamber warm pool, 8 workers, pass 1 (cold boot + 16) | 9.6 s (pool boot 2.7 s) | 16/16 ok | 2.98 ± 0.96 | 99.6 | reset 2.39, step 0.59, verify 0.002 |
| Chamber pass 2 (pure warm reuse, 16) | 5.2 s | 16/16 ok | 2.06 ± 0.37 | 183.5 | reset 1.43, step 0.62, verify 0.002 |

Chamber pool counters: 8 boots, 24 reuses, 0 restarts. MetaWorld+ warm reset costs about 1.2 to 1.4 s because EFE's own `Session.reset()` rebuilds the Meta-World env.

| libero-max | Wall | Episodes | s/episode | Episodes/min | Breakdown |
|---|---|---|---|---|---|
| EFE + Harbor `-n 1 -k 1` | 835 s | 1/1 ok | 835 | 0.07 | env setup 9.8, agent (oracle replay) 242, verifier 563 (grader replay plus video replay) |
| Chamber warm pool, 8 workers, pass 1 (cold, 8) | 252.7 s (pool boot 53 s) | 8/8 ok | 148.8 ± 29.7 | 2.4 | reset 0.98, step 147.8 |
| Chamber pass 2 (warm, 8) | 161.7 s | 8/8 ok | 137.1 ± 14.7 | 3.0 | reset 0.91 (fork), step 136.2 |

LIBERO-MAX costs about 0.5 to 1 s per control step on this host on both sides (247 oracle steps). Harbor's serial `-k 4` and `-n 8 -k 16` LIBERO runs were cut for the VM time budget, so only one Harbor trial exists. That trial also overlapped the LIBERO audit and the Harbor Layer 2 run. On LIBERO, both sides spend their time stepping physics, not on infrastructure.

## Layer 2: real `Qwen/Qwen3.5-2B` (temperature 0)

| | Result | Wall | s/episode | Episodes/min |
|---|---|---|---|---|
| MW: EFE + Harbor `terminus-2` (`-m openai/Qwen/Qwen3.5-2B`, max_turns 6, `-k 4 -n 4`) | 4/4 trials failed in agent setup: `Command timed out after 120 seconds` while installing tmux (apt under the egress allowlist from China). No LLM call was made. | 165.7 s | 155 (trial) | 0 completed |
| MW: Chamber, 8 workers, 16 rollouts x 6 turns, 2 cameras | 16/16 ran, 0 success, 96/96 replies parsed | 20.0 s pass (17.5 s without boot) | 8.1 ± 1.4 (policy 2.6) | 54.9 |
| LMX: Chamber, 8 workers, 16 rollouts x 6 turns | 16/16 ran, 0 success, 96/96 parsed | 72.0 s (26.5 s without boot) | 11.9 ± 1.0 (policy 2.1) | 36.3 |
| LMX: EFE + Harbor terminus-2 | not run (VM time budget; same setup failure expected) | | | |

## Issues and caveats

- **2-GPU stock:** stock ran out repeatedly. Primary zhongwei-e 2x5090, fallback zhongwei-b 2x4090, Shandong 2x5090 / 2x4090 and 4x4090 were all sold out. One zhongwei-e 2x5090 booted but its sshd closed every connection, so I deleted it. The VM that was finally used is exactly the primary spec.
- **LIBERO first try failed:** Chamber's first LIBERO Layer 1 run failed 16/16. One 247-step `step_chunk` per call exceeded the default 120 s wire call timeout. That was my driver's mistake, and the rerun used 64-step chunks. The failed run is kept at `raw/layer1_chamber_lmx_try1_timeout.json`.
- **Qwen does nothing useful:** Qwen3.5-2B returns `[0,0,0,1]`-style "do nothing, close the gripper" actions, one action per turn, so 6 sim steps per episode and 0 successes. On LIBERO, 16 rollouts at temperature 0 produced 6 distinct action sequences, so vLLM batching is not bit-deterministic. On MetaWorld+ all 16 were identical.
- **Harbor Layer 2 is not a fair LLM comparison:** terminus-2 never reached an LLM call, so the Harbor wall time there measures setup failure.
- **Concurrent runs:** the MetaWorld+ Harbor serial run overlapped part of a LIBERO audit, which held 1 to 4 cores of 28. The LIBERO Harbor trial overlapped other jobs too. Chamber's LIBERO workers (8 x 4 CPUs) oversubscribe the 28 vCPUs.
- **LIBERO bit-exactness:** the frozen start rebuilt bit-exactly on this Intel AVX-512 host (OPENBLAS_CORETYPE=Zen from the image), with initial sha `1acda498…` on both sides.
