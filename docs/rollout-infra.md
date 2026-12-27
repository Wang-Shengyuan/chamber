# Chamber Rollout & RL Acceleration Infrastructure

Chamber provides a **single, capability-driven rollout kernel** (`chamber.rollout`) shared by
both isolated leaderboard evaluation (`mode="eval"`) and high-throughput embodied RL
post-training (`mode="rl"`). Researchers write against one API and run any `chamber/0.4`
task across MuJoCo, ManiSkill3 (SAPIEN 3), Genesis, Isaac Sim 5.1, MuJoCo Warp, Newton, or
MotrixSim with **zero engine-specific branches**.

---

## 1. Architecture

```
                     task.toml (chamber/0.4)
                               │
                 WorkerSpec.from_task(task_dir)
                 (chamber.spec lowering — zero Harbor)
                               │
          ┌────────────────────┴────────────────────┐
          ▼                                         ▼
  auto_pack_plan(GpuPool)                   worker_launch(...)
  collocated | disaggregated                local | bwrap (pinned /dev/nvidiaN)
  target_vram_utilization (default 85%)     python -m chamber.rollout.task_worker
          │                                         │
          ▼                                         ▼
  WarmWorldPool / MultiTaskWorldPool ◄──binary pipe──► Simulator Worker(s)
  (warm reset in rl; fresh sandbox in eval)            (single-env or GPU-vectorized)
          │
          ▼
  AsyncRolloutPool (streaming, no batch barrier)
   ├─ MicroBatcher (KV-cache sticky routing_key + dynamic flush)
   ├─ PolicyClient (OpenAI/vLLM/SGLang, LocalTorchVlmPolicy, VlaPolicyClient)
   ├─ Bounded staleness (AReaL max_head_offpolicyness) + hot reload_weights()
   ├─ SleepablePolicy offload (veRL / RLinf collocated sleep/wake)
   └─ VramMonitor (live per-GPU VRAM + SM utilization telemetry)
          │
          ▼
  AsyncGrpoPipeline ──► veRL AgentLoopOutput (JSONL / Parquet) + LeRobot v3
```

### Key Design Properties (Zero Hacks, Zero Core Coupling)

1. **Task-native workers (`chamber.rollout.task_worker`):** Any `chamber/0.4` world task
   boots directly as a rollout worker via the exact same `chamber.spec` lowering used by
   Harbor trials, reuses `world_main`'s path hardening / record signing / graphics setup, and
   grades episodes via `verify_runner.grade`. Vectorized adapters (`Genesis`, `MJWarp`, ...)
   automatically run lockstep `reset_batch`/`step_batch`.
2. **VRAM-first GPU auto-packing (`chamber.rollout.packing`):** `auto_pack_plan` packs
   workers onto GPUs up to `target_vram_utilization` (default `85%`) using live `GpuPool`
   free-VRAM leases (`collocated` reserves policy VRAM with a real job lease; `disaggregated`
   dedicates separate simulator and policy/trainer GPUs).
3. **Async streaming & overlapped GRPO (`AsyncRolloutPool` + `AsyncGrpoPipeline`):** No
   generation batch barrier; GRPO groups stream out as soon as all siblings finish; rollout
   collection of step `k+1` overlaps with training on step `k` under a strict staleness bound
   (`max_staleness`); `reload_weights()` hot-swaps weights in milliseconds without restarting
   any simulator worker.
4. **Minimal-venv safe:** `chamber.spec`, `chamber.sdk`, `chamber.runtime`, and
   `chamber.rollout` are strictly Harbor-free (enforced by `tests/unit/test_layering.py`) and
   run inside any engine's isolated Python 3.11/3.12 environment (`bwrap` or `local`).

---

## 2. Live Verified Benchmarks on `5090b` (RTX 5090 32 GB)

All runs below executed **native GPU physics** on real `chamber/0.4` tasks (`--physics native`),
measured with live `VramMonitor` telemetry and zero simulator restarts during normal operation.

### 2.1 Multi-Engine Throughput & VRAM Packing (1× RTX 5090)

![Multi-Engine Live Throughput and RTX 5090 VRAM Utilization](assets/v04_multiengine_throughput.png)

| Engine & Real `chamber/0.4` Task | Naive Cold (`eval`, 1w) | Chamber Warm / Vectorized (`rl`) | Speedup | Peak VRAM (`VramMonitor`) | Faults / Leaks |
|---|---:|---:|---:|---:|---|
| **MuJoCo 3.2** (`libero-spatial/spatial-0`, 101 dB mesh) | 1,279 ep/GPU-h | **27,674 ep/GPU-h** (`12w × 1env`) | **21.6×** | 6.87 GB (21.6%) | Mid-flight `kill -9` self-healed (`restarts=1`, 0 leaked leases) |
| **ManiSkill3 SAPIEN 3** (`maniskill3/pick-cube`) | 724 ep/GPU-h | **10,449 ep/GPU-h** (`8w × 1env`) | **14.4×** | 2.21 GB (6.9%) | `restarts=0`, `failed=0`, 0 leaks |
| **Genesis 1.7** (`genesis/deformable-push`, Taichi/CUDA) | 286 ep/GPU-h | **23,690 ep/GPU-h** (`1w × 64env`) | **82.8×** | 2.01 GB (6.3%) | `restarts=0`, `failed=0`, 0 leaks |
| **Isaac Sim 5.1** (`mind2act/pr1`, Kit + RTX camera) | 106 ep/GPU-h | **1,026 ep/GPU-h** (`6w × 1env`) | **9.7×** | **24.73 GB (77.7%)** | `restarts=0`, `failed=0`, 0 leaks |

Live `chamber rollout --run --sandbox bwrap --physics native` was also verified end-to-end
on `libero-spatial/spatial-0` (GPU 6) inside hardened Linux bubblewrap (`--unshare-user
--unshare-pid --unshare-ipc`, auto-probed `/proc` mount/bind, hidden `/home` & `/root`,
pinned `/dev/nvidia6`, `--unshare-net` in `eval`), confirming live GPU EGL rendering
(`gl=['egl']`, 4/4 episodes, 0 failed, `peak_vram=6.14 GB`) and exporting `stats.json` and
`verl.jsonl`. Note: in K8s pods where mounting a fresh `/proc` returns `EPERM`, Chamber
falls back to read-only host `/proc` (`bind` mode) for trusted `rl` workers only; `eval`
mode refuses `bind` mode by default because same-UID `/proc/<pid>/root` and
`/proc/<pid>/environ` can reach hidden host files and environment tokens (use `--env
docker` or a host/pod allowing fresh `/proc` for untrusted evaluation).

### 2.2 Real `π0.5` VLA × Real LIBERO (Disaggregated Multi-GPU)

Running `lerobot/pi05_libero_finetuned` on GPU 5 against 8 warm native-MuJoCo
`libero-spatial/spatial-0` workers on GPU 7 (zero `import libero`, zero `import robosuite`):

- **Zero-shot task success rate:** **75.0%** (12 / 16 episodes solved; 0 failed workers)
- **Throughput:** 16 episodes (3,200 sim steps) in **27.8 s** (115.1 steps/s, `mean_batch=4.0`, `max_batch=8`, GPU 5 peak SM util **92.0%**, combined peak VRAM **15.13 GB**)
- **Data export:** 320 action-chunk transitions exported to **LeRobot v3 Parquet** and verified via `pyarrow` read-back.

![Real pi0.5 VLA solving Chamber LIBERO spatial-0](assets/pi05_libero_filmstrip.png)

### 2.3 Real `Qwen3.5-9B` (9.4B Multimodal VLM) Online GRPO

Running `Qwen3_5ForConditionalGeneration` (9.4B bf16) + PEFT LoRA (`r=8`) on GPU 5 with 8 warm
native-MuJoCo `metaworld/reach` workers on GPU 6 via `AsyncGrpoPipeline(prefetch_steps=1, max_staleness=2)`:

![Live Qwen3.5-9B Multimodal GRPO and Hot Weight Sync](assets/v04_qwen35_grpo.png)

- **Reward & real parameter updates:** Dense physical reach progress rose from **`-0.247`** (step 0) to **`+0.101`** (step 4) / **`+0.091`** (step 5) across 6 real clipped-GRPO updates (peak training VRAM `22.89 GB`, non-zero LoRA `grad_norm` `1.08–1.27`).
- **Zero-restart hot weight sync:** Mean `reload_weights()` pause was **18.8 ms** across 6 updates (`v0` → `v6`), with **`worker_restarts = 0`** and identical simulator PIDs before and after training (`overlap_fraction = 77.4%`).
- **Collocated memory offload (`SleepablePolicy`):** `sleep()` dropped live Qwen3.5-9B VRAM from **`18.83 GB` → `0.00 GB`** in `4.68 s`; `wake_up()` restored **`18.84 GB`** in `2.24 s`.
- **veRL contract:** All 48 trajectories passed `RolloutTrajectory.validate()` (strict 0/1 `assistant_loss_mask` and aligned token logprobs) and exported cleanly to `verl.parquet` (48 rows verified by `pyarrow`).

---

## 3. Quickstart

### CLI: Plan or Run a Rollout

```bash
# Plan VRAM packing across GPUs without starting simulators
uv run chamber rollout -p benchmarks/libero-spatial/spatial-0 --gpu-vram-gb 32 --gpus 2

# Run live warm-pool GRPO rollouts with auto VRAM packing and veRL export
uv run chamber rollout -p benchmarks/libero-spatial/spatial-0 \
  --run --groups 4 --group-size 8 --workers auto --topology collocated \
  --policy-reserved-gb 10 --max-staleness 2 --export-verl --out rollouts/libero-grpo
```

### Private policy endpoint across clouds (optional)

Use a dedicated, unprivileged simulator account with modern OpenSSH. Before granting
access, verify its effective [sshd settings](https://man.openbsd.org/sshd_config.5)
include `AllowTcpForwarding remote`, `AllowStreamLocalForwarding no`, `GatewayPorts no`,
`PermitTunnel no` and `MaxSessions 0`. Set `PermitOpen none` there for defense in depth.
[Authorized keys](https://man.openbsd.org/sshd.8) only accept `permitopen="host:port"`.
Re-enabling forwarding on a key alone also allows local and Unix socket forwarding.
`--confirm-sshd` acknowledges these prerequisites. Chamber never checks or changes sshd.

1. The model operator sends only a fresh public key (`.pub`), keeping the private key
   on the model host. As the dedicated account on the simulator, run

   ```bash
   uv run --extra tunnel chamber tunnel grant --confirm-sshd --pubkey-file model.pub \
     --public-host sim.example.org --ssh-user tunnel --ssh-port 22 \
     --port 18000 --local-port 8000 --ttl 6h
   ```

2. Share the JSON handoff over a trusted channel. The operator verifies the host
   fingerprint and runs `ssh_command` (the generated `ssh -N -T ... -R ...`), using
   the dedicated key via the agent or adding `-i /path/to/key` before the destination.
   Pass `--policy-url http://127.0.0.1:18000/v1` on the simulator. After evaluation,
   run `chamber tunnel revoke 18000` and close the SSH connection on the model host.

Repeat `--port` to forward several simulator ports to the same model port. Revoke by
ID or port and `grant --replace` affect whole matching grants. Inspect with
`chamber tunnel list` and remove expired records with `chamber tunnel revoke --expired`.
For OpenSSH 8.9 compatibility, Chamber writes `expiry-time` in server local time.
Run grant, list and revoke in the same time zone as sshd. The JSON and grant comment
remain in UTC. Older UTC-suffixed grants can still be listed and revoked.
Expiry (default 24h) and revocation prevent new logins. They do **not** close live
connections. Other simulator users can reach loopback, and the model operator controls
the forwarded destination. Use a trusted host and authenticate the policy API.

### Remote worlds for SkyRL and veRL

On each simulator node, set `CHAMBER_ROLLOUT_TOKEN` and bind a trusted interface.
Use the same token on the trainer. Both directions must be reachable. The trainer
posts to a rollout node and that node calls the trainer's policy or capture URL.

```bash
chamber serve-rollout --registry "$REGISTRY" --host "$SIM_IP" --gpu-ids 0,1 \
  --workers auto --per-episode-ram-gb 4 --lease-timeout-s 900
```

Add `--shards 2` to run independent servers on ports 8765 and 8766. The default
is one server. `--sim-gpus` aliases `--gpu-ids`. Omit both for discovery, bounded
by `CHAMBER_GPU_IDS`. The supervisor prints a JSON `remote_rollout_urls` list at
launch. Check each node's `/healthz` before submitting work and replace wildcard
bind addresses with a reachable host. SIGINT, SIGTERM or one shard exiting
shuts down the group.

Each shard gets a disjoint contiguous slice of the selected devices. Worker caps
(including the auto CPU/RAM ceiling), queue slots, reset limits and harness start
limits are host totals split evenly, with remainders assigned to earlier shards.
Each shard needs at least one GPU and one worker. A specified reset or harness
limit must allow at least one permit per shard. The boot limit is split with a
minimum of one boot per shard. Device admission and calibration stay local.

For unequal shard capacities, `--shards 4 --workers 144 --shard-weights 24,39,41,40
--max-parallel-resets 73` gives worker caps of 24/39/41/40 and reset limits
of 12/20/21/20. Weights affect worker and reset budgets only. A smaller reset
total remains a hard cap. Use `--max-parallel-boots-per-gpu 1` to serialize
cold starts sharing a card across tasks, in addition to the host boot limit.

Use the same ordered URL list and identical task selectors on all clients.
`RemoteClient` hashes the dataset and task ID, or the legacy path, independently
of seed. Prefetch and rollout then share a home shard. A 429 with
`admitted: false` allows a different available shard during cooldown. A hot task
can fill its home queue while another shard is idle. A small `--max-queue` allows
earlier spillover.

Each episode uses one `policy_base_url` for every turn and cleanup. Stateful
policies need a sticky route behind any proxy. `RemoteClient(..., max_active_sessions=N)`
limits concurrent rollout calls per policy base URL on that client (trailing
slashes ignored, unlimited by default). A disconnect releases the client permit
while server cleanup may still be running. Enforce hard slot limits on the policy.

For a fixed evaluation batch, pass `placement` to `RemoteClient`. A mapping
from `(dataset, task_id)` or task directory string to URL index pins those
tasks. Alternatively, use `chamber.rollout.placement.plan_slots` with a mapping
from the same keys to `(estimated_seconds, remaining_episodes)`, total capacity,
`floor` and `shard_weights` in URL order. Pass the returned plan as `placement`.
Each client enforces its own concurrency limits, so use one client per batch.
The planner prefers whole tasks and uses seed modulo the task's slot count
for split tasks. Supply the same plan to retries. No episode is reordered or
selected by duration in the default online scheduler.

`client.warmup` takes selector/count records and `client.prefetch` takes
selector/seed records. Both honor the plan. `prefetch(..., node=i)` pins
the supplied selectors on that client by default. Conflicting pins raise
an error. Pinned rollouts surface overload to the caller for retry on the
same node. SkyRL uses `pin_prefetch=False` for its grouped hash requests.

- `--sandbox local` is the default. Set `--sandbox oci` or `CHAMBER_SANDBOX=oci`
  on the simulator node to run native adapters in their declared images with
  bubblewrap and no network. Policy callbacks stay on the host. Use a registry
  containing only compatible worlds. Missing images, required assets or working
  namespaces prevent startup. Shared procfs requires explicit opt-in on trusted
  hosts (`CHAMBER_ALLOW_SHARED_PROC=1`) and exposes same-UID processes.
  Clients cannot select the sandbox, image or mounts.
- For agent sessions, add `--scalar` to keep one environment per worker while auto
  sizing the number of workers. Agents can reset and replay independently. A pool
  configured for lockstep batches accepts only direct control for those tasks.
- Auto uses half the host cores and 85% of available RAM, bounded by cgroup v1/v2.
  An integer `--workers` sets an upper bound. Both modes recheck RAM and NVML
  before each boot. Allow RAM for both the simulator and agent. The node retains
  1 GiB per card and subtracts each worker's still-unallocated budget from live
  free memory, counting compute and graphics PIDs once. Unknown usage receives no
  credit. A missing or stale sample blocks new boots while warm workers remain
  available. Eviction requires enough reclaimable capacity across fully idle
  workers to fit the request. Warmup reports partial
  capacity and the limiting dimension. Check `resident_workers` in `/v1/stats`
  for actual occupancy and `effective_workers` for the configured ceiling.
- With `--calibrate-vram`, warm one worker per task and prefetch the first real
  seed before requesting more. The node samples worker trees during boot, reset
  and execution. A successful single-GPU reset with at least 256 MiB attributed
  permits lowering that task's budget to the observed peak plus the larger of
  15% or 256 MiB. Later peaks raise the budget. RSS can only raise the RAM
  reservation. Sampling can miss transient spikes.
- Check `worker_budgets` in `/v1/stats` for `calibration_status` and `boot_vram_gb`.
  Exact PID accounting requires host PID visibility. With host procfs in a
  container, the node matches `NSpid` and the launcher's PID namespace.
  A container-local PID alone earns no credit. An `isolated_device_bound` uses
  **all** occupied memory on a single leased GPU, only after an idle baseline
  and one stable NVML PID explaining the entire change. Sharing, PID churn
  or unexplained memory invalidates the probe (`unmapped_*`). Without exact
  attribution, admission still reserves at least the declared size for new
  workers and gives no credit for guessed allocations.
- `--private-shm` gives each local process a fresh tmpfs using bubblewrap and
  user namespaces. Installation directories under `/dev/shm` remain mounted.
  The rest of the host filesystem remains visible. Use OCI for isolation.
  Missing bubblewrap or failed namespace setup prevents launch.
- `--max-queue` defaults to twice that capacity. Set it to zero for immediate
  rejection when busy. HTTP 429 carries `Retry-After`. The client can try another
  configured node before retrying the busy one. See `/v1/stats` for queue and exit counts.
- The lease limit bounds queue waits, worker acquisition and execution. The trainer's
  `episode_timeout_s` can shorten execution. Disconnecting cancels queued or running work.
  For Open-RUA, set `stop_on_length=True` on the trainer to end with `max_tokens` before
  running a truncated tool call. The default passes truncated replies through.

#### HTTP v1

The [wire models](../src/chamber/rollout/v1.py) provide JSON Schema through
`model_json_schema()`. Requests use JSON with Content-Length up to 1 MiB, one
request per connection. Set a bearer token for every deployment. Warmup and prefetch
are disabled without it. Keep credentials in headers and use opaque request IDs.

| Endpoint | Input | Output |
|---|---|---|
| GET /healthz | — | HealthResult |
| GET /v1/stats | — | StatsResult with aggregate pool counters |
| POST /v1/rollout | RolloutInput | RolloutOutput or ErrorResult |
| POST /v1/warmup | WarmInput | WarmResult with the number started |
| POST /v1/prefetch | PrefetchInput | PrefetchResult with scheduled, queued, skipped, expired and hits |

Send `dataset` (optionally with `@version`), `task_id`, integer `seed`,
`policy_base_url` and `model_name`. Optional fields include `config`, `api_key`,
`cache_salt`, `request_id` and zero-based `attempt`. The legacy selector is
`task_dir`. With `--strict`, use only one selector and an exact registered path
or a matching version. Ambiguous unversioned identities are rejected. Without
strict mode a unique entry can resolve a different version. Check
`resolved_dataset_version` in the reply.

Repeat `--callback-allowlist http://127.0.0.1:18766` for each permitted origin.
The origin includes scheme, hostname and port. Trajectory paths remain intact.
Without an allowlist, trusted clients can select any HTTP(S) origin. The direct
client ignores proxy environment variables and redirects.

Warmup accepts e.g. `{"tasks":[{"dataset":"libero@1.0","task_id":"libero-goal-0","count":4}]}`.
Counts are target resident workers, including existing ones. Warmup skips cold-only
tasks, never evicts or waits for capacity, and yields to rollouts. Both paths share
`--max-parallel-boots` (default 4). Workers share no agent workspace between episodes.

For a known first wave, `await client.prefetch(targets, warmup=True)` queues
one reset per seed before requesting the matching worker counts. A worker can
reset as soon as it boots. This awaits warmup, with the prefetch reply reporting
the initial admission counts. Resets can still be running. Check `prefetch_ready`
and `prefetch_failures` in each node's stats. Size the TTL to cover boot and reset.
Limit the batch to the desired first wave because queued work is capacity bounded.
For a shard with 41 workers, a reset limit of 20 requires three waves and 21
requires two. Check peak memory before increasing concurrency.

Open-RUA disables Codex subagents by default. Set `codex_multi_agent: true` in the
job or v1 episode config, or use `chamber run --codex-multi-agent`, to keep Codex's
upstream behavior. Older rollout nodes retain their own defaults and may reject
the opt-in field. Skycap annotations include `harness_exit_code` (integer or
`null` when no exit code is available).

After warmup, send `{"tasks":[{"dataset":"libero@1.0","task_id":"libero-goal-0","seed":2}],"config":{"harness":"open-rua","harness_runtime":"codex"}}`
to prefetch. Use the same episode config for rollout. The server schedules one
reset per available replayable slot and returns immediately. Busy or unavailable
slots count as skipped. A matching rollout consumes the observation once. Another
request can displace it. Stats show outstanding work in `prefetch_pending`, errors
in `prefetch_failures` and consumed hits in `prefetched_resets`.

Set `queue: true` to retain overflow up to one pool of intents across all tasks.
Each entry specifies an exact seed or seed sequence and options. Duplicate entries
request separate resets. Foreground checkout consumes one matching intent even
when it performs the reset itself. A healthy release schedules remaining
work through the same reset limiter. `ttl_s` defaults to 300 (maximum 3600).
`replace: true` replaces waiting intents for the listed tasks, leaving started
resets alone. Reuse a `request_id` for retries within the TTL (last 1024 IDs).
A changed payload with the same ID returns 400. The reply counts scheduled,
queued and skipped entries for this request and reports cumulative expired
and hits. Stats expose `prefetch_queued` depth and cumulative `prefetch_scheduled`,
`prefetch_consumed`, `prefetch_superseded`, `prefetch_displaced`, `prefetch_expired`
and `prefetch_hits`. Only reused speculative resets count as hits.

`--max-parallel-resets` or `CHAMBER_MAX_PARALLEL_RESETS` sets one positive limit
across tasks, including speculative and replay resets. The default is unlimited.
`timings_ms.reset_wait_ms` is the part of initial `reset_ms` spent waiting for
that limit. Stats accumulate wait across all physical resets, including prefetch.

Set `EpisodeConfig(profile_steps=True)` for direct scalar or chunk calls.
`format_turn_ms` measures host plugin formatting outside HTTP and simulation.
Inside `sim_step_ms`, `worker_roundtrip_ms` covers framing through reply decode.
For instrumented calls it splits into `worker_ipc_ms` (transport, scheduling
and serialization) and `worker_ms`. The latter includes disjoint handler spans
for `adapter_step_ms` (including inline rendering), `adapter_render_ms`
(explicit render calls) and `adapter_observe_ms` (remaining observation work).
Avoid summing parent and child spans. Older workers provide round-trip only.

`timings_ms` uses the node's monotonic clock. `total_ms` covers reading through worker
release, excluding response serialization. `admission_ms` includes validation and
the server queue. `lock_wait_ms` is zero on the scalar fast path. `slot_wait_ms`
**includes** `boot_ms`. Reused workers have zero boot time. Open-RUA's
`harness_ready_ms` sums installation checks and post-reset preparation through
gateway readiness, before agent launch. `--max-parallel-harness-starts` or
`CHAMBER_MAX_PARALLEL_HARNESS_STARTS` limits startup only (default unlimited).
`harness_start_wait_ms` measures permit wait. `harness_launch_ms` measures spawn.
Open-RUA and Agent2Act release before forwarding their first policy request
(`harness_first_req_ms` from launch), or on exit, cancellation or timeout.
Mini calls the provider directly, so its permit covers process creation only.
`policy_http_ms` sums upstream round trips,
which can overlap other work. The legacy `policy_sec` also covers agent and tool
time in harness runs. `sim_step_ms` measures simulator calls. `verify_ms` includes
submission-state restoration when needed. `cleanup_ms` covers worker release and,
for Open-RUA, gateway and workspace teardown. Spans are not additive. Missing
measurements are null. UTC timestamps support correlation only.
`bytes.control_request` counts JSON body bytes, excluding policy images and traffic.

Errors carry a fixed diagnostic, stage, retryability, admission state, acknowledged
step count (null when uncertain) and request ID. HTTP 400 means invalid input,
401 authentication failure, 404 unknown route, 429 overload, 500 simulator or
harness failure, 502 callback failure and 504 deadline expiry. Only pre-admission
overload permits transparently switching nodes with the same capture. Use a new
capture for a fresh attempt. On HTTP 200 inspect success, stop reason, submitted
and harness exit code separately.

Use `remote_rollout_urls` in the SkyRL generator config and set `skycap_public_base_url`
when the capture listener needs a different address from the simulator node. For veRL,
delegate from the trainer's agent loop to the following adapter.

```python
from chamber.rollout import ChamberRemoteVerlAgentLoop

loop = ChamberRemoteVerlAgentLoop(
    {"remote_rollout_urls": rollout_urls}, model_name=model, capture=finish_capture
)
output = await loop.run(
    sampling_params, dataset=dataset, task_id=task_id, seed=seed, policy_base_url=route
)
```

Use a unique capture route per concurrent trajectory. The trainer's sync or async
`finish_capture(route)` returns `prompt_ids`, `response_ids`, `response_mask` and
optional `response_logprobs` and `multi_modal_data`. Omit capture for scoring only.
The node resolves the registry pair or a registered `task_dir` and returns only
episode metrics. Policy messages and token data stay off the rollout control plane.

### Direct VLM motion

An installed adapter can implement `async close(self, episode, *, post)`.
After adapter creation the loop calls it once on every exit, including reset
failure and cancellation. Use `self.request.session_id` (generated on the node
for remote episodes) and `await post("finalize", payload)` for an authenticated
request relative to the policy base URL. Check the returned `(status, body)`.
The result may be partial. Cleanup is shielded for up to five seconds, then
cancelled. Failures are logged and the original outcome propagates. Make
finalization idempotent and expire abandoned sessions server-side.

Select `harness="direct-vlm"` and `harness_runtime="pear"` on a scalar native
world with the Hub LIBERO or LIBERO-Pro robot and camera interface. Set options
in `harness_options` or override them in `RolloutRequest.metadata["harness_options"]`.
The model sees robot-base position and finger gap in centimeters and fixed-axis
roll, pitch and yaw in radians. Set both world camera dimensions to 512 for the
reference resolution. The adapter preserves the world's actual resolution.

* The default `protocol="delta"` uses the handoff's lib600 state-first prompt
  and labelled agentview and wrist frames. Supply all seven finite fields
  `dx, dy, dz, droll, dpitch, dyaw, dwidth`. Optional `schema` and `type` must be
  `pear-deltas-cm-rad-v2` and `ee_delta`. A chunk wraps objects in `action_chunk`
  with an optional matching `k`. Execution uses the first `max_chunk` entries
  (default 4, or the configured `chunk` when greater than one).
* `protocol="pear"` uses the PEAR system and environment prompt and a final
  fenced JSON block with complete nested `arm` and `gripper` changes.
* `protocol="fair"` uses the handoff's image-first chat prompt. `protocol="uniagent"`
  uses the corresponding RUA dialogue with separate thinking and acting turns.
  Its inference endpoint must support the supplied multimodal `chat_template`.
  Thinking consumes a model call without stepping the world. Both modes require
  one complete seven-field action and use the reference history cost window.
  Set `max_history_images` to at least 11 to avoid an earlier Chamber image cap.
  Supply the verified expert text via `instruction` when it differs from the task.

Both Hub worlds return `raw[::-1]` to correct bottom-up OpenGL rows. With
`rot180=true` (default), the harness reverses columns only, yielding the reference
`raw[::-1, ::-1]` for **both** cameras. With `rot180=false`, it keeps the Hub frames.
PEAR and the older rotated-camera evaluator swap only lowercase whole words
`left` and `right`. This is the rotated default for `delta` and `pear`. The fair
protocols preserve expert text. Set `mirror_instruction=false` for an already
adjusted instruction, including the original lib600 text. No action axis changes.

Malformed replies terminate the episode without applying the malformed chunk.
The world worker executes each change in closed loop for up to 100 native steps,
respecting termination and the world step budget. Positive width opens the
gripper, negative closes it and zero holds. Intermediate steps skip rendering.
One refreshed snapshot ends the entire chunk. Metrics count native steps.

### Python: Minimal Online GRPO Loop

See [`examples/rl_grpo/train_grpo.py`](../examples/rl_grpo/train_grpo.py) (78 lines, runnable
out of the box on any `chamber/0.4` world task):

```python
spec = WorkerSpec.from_task("benchmarks/maniskill3/push-cube")
worlds = WarmWorldPool.auto_size(spec, subprocess_worker_factory(), GpuPool.discover())
policy = OpenAICompatVlmPolicy("http://localhost:8000", model="Qwen/Qwen3.5-9B")
pool = AsyncRolloutPool(worlds, policy, topology="disaggregated", max_staleness=2)

async with pool:
    report = await AsyncGrpoPipeline(pool, groups, prefetch_steps=1).run(train_step, steps=100)
```

When earlier timings are available, pass `duration_hint` to `AsyncRolloutPool`.
The callable receives a request and returns its estimated duration. The scheduler
queues each `group_id` as a contiguous block in input order, ranked by its
longest sibling. Ungrouped requests rank individually. Task clusters rank by
their longest group (a mixed group follows its first task). Ties are stable.
This orders the queue only. Lanes finish independently and `run()` returns request order.
Without hints, multi-task dispatch keeps its existing VRAM priority.

---

## 4. Two Rollout Tracks: VLM Physical Coding and VLA Direct Visuomotor

Both tracks run on the same warm worlds (`WarmWorldPool`, warm `reset(seed)`, no cold boots)
and grade with the same `worker.verify()`. They differ in what the policy emits.

| | **VLM physical coding** | **VLA / VLM direct visuomotor** |
|---|---|---|
| Selected by | `ChamberSkycapConfig(harness="mini-swe-agent")` | `harness="direct"` (default); `VlaPolicyClient` / `--policy vla-http\|vla-lerobot` outside SkyRL |
| Policy output | bash commands that write and run Python against the world | one action (chunk) per model reply |
| Agent loop | upstream `mini-swe-agent==2.4.6` (`harness_version`), never vendored | `run_skycap_episode` (SkyRL) or `AsyncRolloutPool` (veRL / CLI) |
| World access | `chamber_session` over a per-episode `WarmWorldBridge` | direct worker calls |
| Code | `rollout/harness.py`, `rollout/session_bridge.py`, `rollout/chamber_session.py` | `rollout/skyrl_adapter.py`, `rollout/policies.py` |

### 4.1 VLM physical coding (`harness="mini-swe-agent"`)

The job never assumes a persistent shared disk, so it runs on Modal, BLSC or any ephemeral
node:

- **Install once per job.** `EphemeralHarnessInstall` uses `harness_bin` if set, else a
  `mini` on `PATH` that reports exactly `harness_version`, else it installs
  `mini-swe-agent==<version>` (`uv venv` + `uv pip install`, `venv` + `pip` without uv) into
  `tempfile.mkdtemp(prefix="chamber-harness-")`. Episodes 2..N reuse that binary, and
  `ChamberSkycapGenerator.close()` deletes the dir. Set `CHAMBER_HARNESS_CACHE_DIR` to keep
  the install across jobs instead. A failed install fails the job once; it is not retried
  per episode.
- **Per-episode isolation.** Each episode gets:
  - a fresh `mini` process in its own process group, killed with everything it spawned when
    the episode ends;
  - a fresh empty workspace (`chamber-episode-*`), which is also the agent's `HOME`,
    `TMPDIR` and `pip install` target (`PIP_TARGET`), deleted in `finally`;
  - its own skycap route (`trajectory.base_url`, `trajectory.api_key`), so every model call
    is captured with exact tokens, loss masks and images;
  - a warm `reset(seed)`, then a fresh loopback `WarmWorldBridge` (`127.0.0.1:0`, random
    bearer token) stopped in `finally`.
- **Tamper-proof reward.** `save_trajectory()` locks the world. After `mini` exits, the
  bridge replays the submitted actions if the state drifted, then `worker.verify()` grades
  it. Whatever the agent prints (for example "reward: 999") is never read.
- **Failure isolation.** A harness that fails, exits non-zero, emits malformed replies or
  times out (`episode_timeout_s`, which yields `stop_reason="agent_timeout"` and gets masked
  as in SkyRL's Harbor generator) never restarts the warm world (`restarts == 0`). Only a
  world failure behind the bridge (`WorkerCrashedError`, a failed reset, a hung step)
  replaces the worker.
- **Config.** This follows SkyRL's `mini_swe_agent_textbased.yaml`: `model_class:
  litellm_textbased`, `cost_limit: 0`, `step_limit: max_turns`, mini-swe-agent's default
  `multimodal_regex`, and a `</think>`-aware `action_regex`. Two details come from upstream
  behavior:
  - litellm moves a leading, closed `<think>…</think>` into `reasoning_content`, so a reply
    with no think tag left also counts. An unclosed `<think>`, or a command inside the
    thinking, is still a format error.
  - `render()` emits
    `<MSWEA_MULTIMODAL_CONTENT><CONTENT_TYPE>image_url</CONTENT_TYPE>data:image/png;base64,…</MSWEA_MULTIMODAL_CONTENT>`.
    mini-swe-agent 2.4.6 turns a tag into an image part only when its content type is
    `image_url`; the PNG MIME type is carried in the data URL.

The agent's API, from its workspace:

```python
import chamber_session

s = chamber_session.connect()  # CHAMBER_SESSION_URL / CHAMBER_SESSION_TOKEN
s.state()  # instruction, proprio, action_dim/low/high, step, max_steps, cameras, done, success
s.render()  # camera PNGs -> renders/ and inline images for the VLM
s.step(action_or_chunk)  # clipped to the bounds, validated against action_dim
s.reset()  # back to this episode's seed, warm
s.save_trajectory(actions=None)  # submit: replayed from the seed, then graded by verify()
```

### 4.2 VLA / direct visuomotor (`harness="direct"`)

The model replies with the next action (chunk) every turn. Under SkyRL this is
`run_skycap_episode`. Outside SkyRL, `VlaPolicyClient` (`--policy vla-http` or
`--policy vla-lerobot`) drives `AsyncRolloutPool` directly. The default is unchanged.

### 4.3 Usage

```bash
# VLA / direct visuomotor (default)
SKYRL_DIR=~/SkyRL bash examples/rl_skyrl/run_libero_qwen35_8gpu.sh

# VLM physical coding: upstream mini-swe-agent 2.4.6, installed into a job-scoped temp dir
HARNESS=mini-swe-agent HARNESS_VERSION=2.4.6 EPISODE_TIMEOUT_S=300 \
  SKYRL_DIR=~/SkyRL bash examples/rl_skyrl/run_libero_qwen35_8gpu.sh
#   optional: HARNESS_BIN=/path/to/mini, or CHAMBER_HARNESS_CACHE_DIR=/persistent/dir

# Outside SkyRL: a VLA server on the warm pool
uv run chamber rollout -p benchmarks/libero-spatial/spatial-0 --run \
  --policy vla-http --policy-url http://localhost:8000
```

The launcher's variables map to `chamber.harness`, `chamber.harness_version`,
`chamber.harness_bin` and `chamber.episode_timeout_s` (`ChamberSkycapConfig`;
`harness_command_timeout_s` bounds a single shell command and defaults to 60 s). The tracks
report `chamber/harness_failures` and `chamber/submit_rate` next to the existing
`chamber/*` rollout metrics.

### 4.4 Build tasks (`kind = "build"`: 3D / 4D / CAD artifacts)

`load_task_launch` lowers build tasks through the same `chamber.spec.runtime_spec.lower`
as world tasks, so all 23 benchmark tasks (15 world + 8 build) run in `--mode rl` and in
`ChamberSkycapGenerator(harness="mini-swe-agent")`. A build task has no warm world: each
episode (`chamber.rollout.harness.run_build_episode`) gets a fresh temp workspace with a
copy of the agent-visible inputs (`input/` plus the resolved store-backed `build.inputs`;
never `verify/` or `solution/`), `task.md` and `mini_config.yaml`, and
`$CHAMBER_ENGINE_VENV_<SLUG>/bin` first on `PATH` when that venv is configured. The input
images (`*.png`, `*.jpg`, `*.jpeg`, `*.webp`, sorted, at most 8) open the first message as
the same `<MSWEA_MULTIMODAL_CONTENT>` tags a world's camera views use. After mini-swe-agent
exits, `python -m chamber.runtime.verify_runner` grades the deliverables in the engine
interpreter, against a pristine input copy made after the agent is gone; then the
workspace is deleted.

```bash
# mini-swe-agent uses the OpenAI-compatible API base, including /v1.
# Set harness_bin, harness_version and episode_timeout_s in a -c job config.
uv run chamber run -p benchmarks/cadquery/flange-mount --mode rl -k 4 \
  --agent mini-swe-agent --policy-url http://localhost:8000/v1 --model qwen
```

### 4.5 `--mode rl --env blsc` and upstream EFE task dirs

`chamber run --mode rl --env blsc` runs the same rollout on one PostPaid BLSC GPU VM,
with the same `BlscEcsHost` lifecycle as `--env blsc` eval jobs (price cap, ledger, SSH
bootstrap, teardown in `finally`). The VM gets the task dirs and the resolved
`RolloutJobConfig` as JSON, runs `chamber run --mode rl -c <job>.rollout.json`, and its
rollout dir (`stats.json`, `trajectories/*.atif.json`) is pulled back to
`<jobs-dir>/<job-name>`. `--print-config` and `--blsc-dry-run` never create a VM.
`--mode rl --env blsc-ackcs` is refused (not wired yet). The VM needs the task's engines
installed (`CHAMBER_ENGINE_VENV_*`, or engines in Chamber's own venv).

`chamber.rollout.external_efe` recognizes an upstream EFE task dir (`schema_version =
"1.3"` with `[metadata] task_type = "trajectory"`, or an `embodied-first-exam/` task
name) and lowers it to a `kind = "world"` launch: `chamber.rollout.workers.efe` (EFE's own
`mw_tool` / `lmx_tool`, picked by the frozen `tests/instance.npz|json`) in a
`docker run -i --network none` of the task's image (`$CHAMBER_EFE_IMAGE` >
`[environment] docker_image` > the `FROM` of `environment/Dockerfile`).

`openai-vlm` appends `/v1/chat/completions` to the server root. Set `POLICY_HOST`
to a hostname or IP address reachable from the VM.

```bash
uv run chamber run -p benchmarks/libero-spatial/spatial-0 --mode rl --env blsc \
  --agent openai-vlm --policy-url "http://$POLICY_HOST:8000" --model qwen -k 8 \
  --blsc-model 5090 --blsc-max-minutes 60
uv run chamber run -p /path/to/efe/tasks/metaworldplus-assembly-i00-privileged \
  --mode rl --print-config
```
