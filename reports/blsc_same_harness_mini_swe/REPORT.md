# EFE + Harbor vs EFE + Chamber, same harness (mini-swe-agent==2.4.6), BLSC 1x RTX 5090

Run on 2026-12-22 on `metaworldplus-assembly-i00-privileged` (EFE commit d468b209). Numbers are in `summary.json`.

**Status: complete.** All 4 timed runs finished cleanly (`Harbor k=4 n=1`, `Harbor k=8 n=4`, `Chamber k=8 w=4`,
`Chamber k=16 w=8`). After the bootstrap failsafe `shutdown -h +75` halted the guest at ~04:00 PST, the VM was
hard-rebooted via BLSC official `ecs/RebootInstances(stopType="HARD")` to recover `h_k8_n4.wall` (`463.36 s`,
8/8 trials, `exit_code=0`) and the full 243-call `llm_timing_proxy` `calls.jsonl`, then sanitized and stopped
with `ecs/StopInstances(stoppedMode="STOP_CHARGING")` for custom-image snapshotting.

## Setup

- **VM:** BLSC `cn-zhongwei-e` `ecs.sl-gpu.rtx5090.14c120g.1c32g` (1x RTX 5090, 14 vCPU, 117 GB RAM, 150 GB disk,
  Flow EIP) at 5.65 CNY/h. Bootstrap (Docker 29.10.2, Compose, NVIDIA toolkit, uv, Chamber) took 15 min. Neither
  side used the GPU: peak VRAM was 2 MiB in every run.
- **Images:** the three EFE images (`metaworld-0.1.0`, `metaworldplus-files-0.11.0@sha256:d0309d4b…`,
  `monitor-0.5.0@sha256:ecc5f24f…`) were fetched on 5090b as OCI layouts (54 s) and streamed into `docker load`
  (83 s). They kept their original digests.
- **Model:** `Qwen/Qwen3.5-2B` on 5090b GPU 4 (vLLM 0.35.0). I restarted it with
  `--enable-auto-tool-choice --tool-call-parser qwen3_coder`, because Harbor's default mini-swe-agent config sends
  tool calls. The route is VM `llm_timing_proxy.py :18080` → `ssh -R` → Mac → `ssh -L` → 5090b. Port 18080 was
  firewalled to loopback and 172.16/12. The red/blue PNG check returned `red, blue`. HTTP RTT from the VM was
  141 / 225 / 243 ms (min / median / max).
- **Harness on both sides:** `mini-swe-agent==2.4.6`, `step_limit=6`, `temperature=0`, `max_tokens=1024`. Both
  used the same PyPI mirror (tuna) for the install. The prompts differ:
  - Harbor uses its built-in `mini.yaml` (tool calls) with EFE's `instruction.md`, routed as `openai/Qwen/Qwen3.5-2B`.
  - Chamber uses `litellm_textbased` with its world templates and the `chamber_session` bridge, routed as
    `hosted_vllm/Qwen/Qwen3.5-2B`.

## Fairness checks

- **Unmodified `task.toml` (`network_mode = "allowlist"`): blocked.** Agent setup succeeded, because Harbor's
  sidecar policy is public during setup. The agent run then failed 6/6 litellm attempts with
  `Connection error`, and 0 requests reached the proxy: `172.17.0.1` is not on the allowlist.
- **Harbor copy used for the timed runs:** only `[agent] allowed_hosts` was extended, with `172.17.0.1` plus the
  install hosts (tuna, nju mirror, astral.sh, github release hosts). `environment/` is byte-identical to the
  original.
- **Root cause of the "China apt timeouts":** the VM NIC has MTU 1442 and Docker's bridges use 1500, so TLS and
  HTTP from containers hung (in-container `apt-get update` stalled for more than 4 min). One host rule fixed it
  for every bridge: `iptables -t mangle -A FORWARD -p tcp --tcp-flags SYN,RST SYN -j TCPMSS --clamp-mss-to-pmtu`.
  That also likely explains the terminus-2 "tmux install timeout" in `reports/blsc_efe_vs_chamber`.

## Results (timed runs, sequential, nothing overlapping)

| Run | Wall | Episodes | s/episode | Episodes/min | Speedup vs Harbor (`n=4` / `n=1`) | Exact Proxy LLM Time & Breakdown |
|---|---|---|---|---|---|---|
| EFE + Harbor, `-k 4 -n 1` | 680.5 s | 4/4, 0 exceptions, 0 success | 170.1 | 0.35 | — / 1.0× | **12.61 s pure LLM** (24/24 `200`, 3.15 s/ep = **1.9% of wall**); trial 1 (163.1 s): container start 7.0, **in-container install 96.1**, agent 13.3, verifier 24.5, teardown 22.1 |
| EFE + Harbor, `-k 8 -n 4` | **463.4 s** | **8/8, exit_code 0** | **57.9** | **1.04** | **1.0×** / 2.9× | **24.80 s pure LLM sum** (48/48 `200`, 3.10 s/ep, 0.517 s/call; **<= 5.4% LLM, ~95% pure infra overhead**) |
| EFE + Chamber, `-k 8`, workers 4 | **31.0 s** (rollout 29.8) | 8/8, 0 harness failures, 0 success | **3.88** | **15.5** | **14.9×** / **43.9×** | **26.20 s pure LLM sum** across 4 workers (48/48 `200`, 3.28 s/ep, 0.546 s/call, 20.64 s LLM wall span); install once 0.44 s (first mirror 7.8 s), pool boot 6.3 s total, warm reset 1.47 s, verify 0.002 s |
| EFE + Chamber, `-k 16`, workers 8 | **29.9 s** (rollout 28.7) | 16/16, 0 harness failures, 0 success | **1.87** | **32.1** | **31.0×** / **90.9×** | **57.48 s pure LLM sum** across 8 workers (96/96 `200`, 3.59 s/ep, 0.599 s/call, 19.68 s LLM wall span); install once 0.43 s, boot 11.7 s total, reset 1.5 s, verify 0.001 s |

**Exact LLM time vs infrastructure (recovered from `calls.jsonl`):**
- **Per-episode pure LLM work is nearly identical on both sides** (`3.10–3.15 s/ep` on Harbor vs `3.28–3.59 s/ep` on
  Chamber; `0.517–0.599 s/call` on the exact same `Qwen/Qwen3.5-2B` server, `222/222` HTTP 200).
- **Harbor:** pure LLM is only **1.9%** of serial wall time (`12.6 s / 680.5 s`) and **<= 5.4%** of 4-way concurrent
  wall time (`24.8 s / 463.4 s`). Over **94–98%** of Harbor's wall time is pure container cold-start, per-trial
  `mini-swe-agent` re-installation (`~96 s`), verifier container, and teardown.
- **Chamber:** at **identical 4-way concurrency (`8` episodes)**, Chamber finishes in **31.0 s vs Harbor's 463.4 s
  (14.9× faster)**, spending most of its wall time on actual LLM + harness turns (`20.6 s` LLM span out of `29.8 s`
  rollout wall) rather than container rebuilds. At **8-way concurrency (`16` episodes)**, throughput reaches
  **32.1 ep/min (31× faster than 4-way Harbor, 91× faster than serial Harbor)** with `restarts == 0`.

**Pool and cleanup counters:**
- `restarts == 0` in both Chamber runs. The k8 run had 4 boots and 4 reuses; the k16 run had 8 boots and 8 reuses.
- 0 leftover `chamber-harness-*` / `chamber-episode-*` temp dirs after each job, so the job-scoped install is
  deleted.
- All 144 Chamber LLM calls returned 200 (24 episodes x 6 turns).

**ATIF:** Harbor's `Trajectory.model_validate` passed on 24/24 Chamber files (ATIF-v1.6, 15 steps each) and 8/8
Harbor `trajectory.json` files (ATIF-v1.7).

## Chamber bugs fixed during the run (ruff plus targeted tests only)

- `harness.litellm_model`: `-m Qwen/Qwen3.5-2B` was passed to litellm bare ("Qwen" is not a provider). Names
  without an OpenAI-compatible route now get `hosted_vllm/`.
- `run_config`: new `temperature` and `max_tokens` keys for `--mode rl -a mini-swe-agent`. They were fixed at
  1.0 / 256, so a `temperature=0` comparison was impossible.
- `external_efe.worker_command`: the worker kept only `PYTHONPATH=/chamber/py`, which lost the task image's
  `/opt/tools` (`mw_tool`), so every worker failed to boot. It now appends the Dockerfile's `ENV PYTHONPATH`.
  Remaining gap: the default worker image is still the Dockerfile's `FROM` base, which lacks `mw_tool`. These runs
  set `CHAMBER_EFE_IMAGE` to the task's own built `environment/` image.
- `session_bridge._floats`: on a host without numpy (the plain Chamber venv), wire arrays arrive as
  `{dtype, shape, data}`, and every episode failed with `could not convert string to float: 'dtype'`.

## Caveats

- Harbor per-trial phase breakdowns for `k=4 n=1` trials 2–4 and `k=8 n=4` were not individually archived (their
  exact total wall times and exact per-call proxy LLM totals were recovered).
- Qwen3.5-2B never stepped the simulator in 6 turns (`sim_steps = 0`, success 0 on both sides). This measures
  harness and infrastructure cost, not policy quality.
- The prompts differ between the sides (tool-call `mini.yaml` vs Chamber's textbased world templates), so the
  per-turn LLM work is not identical.
- The Harbor side needed `OPENAI_API_KEY` passed with `--ae`, because Harbor forwards only `MSWEA_API_KEY`. That
  put the key on the VM's argv and possibly in Harbor job `config.json` files on the VM disk.
