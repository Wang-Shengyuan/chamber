# Chamber

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](pyproject.toml)
[![Release](https://img.shields.io/github/v/release/tsinghua-fib-lab/chamber?label=release)](https://github.com/tsinghua-fib-lab/chamber/releases)
[![Changelog](https://img.shields.io/badge/changelog-CHANGELOG.md-informational.svg)](CHANGELOG.md)

**Harbor for digital agents, Chamber for physical agents.** Chamber evaluates
embodied agents in live simulators, runs high-throughput RL rollouts, and grades
3D build tasks. Built on [Harbor](https://github.com/laude-institute/harbor)
under Apache-2.0.

> **Active Development (`v0.1.x`) — Issues & Feedback Very Welcome!**
> Chamber is under active development. If you run into any simulator friction,
> GPU/VRAM scheduling edge cases, missing CLI workflows, or want a new benchmark
> or cloud sandbox backend, please [open an issue](https://github.com/tsinghua-fib-lab/chamber/issues)
> (or a [Chamber Hub issue](https://github.com/tsinghua-fib-lab/chamber-hub/issues)
> for benchmark adapters). Your issues directly shape the roadmap.

## Key Capabilities

- **Zero-clone Harbor-style workflow**: install the CLI once, browse the public
  [Chamber Hub](https://github.com/tsinghua-fib-lab/chamber-hub) (13 embodied
  benchmarks / 2,433 tasks), and auto-cache only the suites you run (or use a
  local clone offline with zero copy).
- **Three deployment topologies**: run **colocated** on the same GPU node as
  your model, **disaggregated** across separate model GPUs and simulator GPUs
  (e.g., A800 + RTX 5090), or on **elastic cloud GPU containers** (Preview).
- **Automatic GPU/VRAM & CPU resource protection**: live single-worker VRAM
  calibration (`--calibrate-vram`), automatic worker sizing (`--workers auto`),
  Harbor scheduler VRAM headroom (`--vram-headroom-gb`), startup/reset throttling, warm pool
  reuse, and cross-batch background prefetch (`/v1/prefetch`).
- **Model- and framework-neutral**: built-in harnesses (`open-rua`, `agent2act`,
  `pear`, `mini-swe-agent`, OpenPI/HTTP VLA, Harbor coding agents) plus a
  zero-invasive **`chamber.direct_vlm`** plugin hook for custom prompts and
  action schemas.
- **Unified Eval & RL kernel**: cold isolated evaluation (`--mode eval`),
  warm-pool RL rollouts (`--mode rl`), ATIF v1.6 / veRL / LeRobot trajectory
  export, and tamper-proof HMAC-signed verification.

## How Chamber and Chamber Hub work together

**Chamber** runs workers, schedules GPUs and records scores and trajectories.
**[Chamber Hub](https://github.com/tsinghua-fib-lab/chamber-hub#choose-a-benchmark)**
maintains the catalog, task definitions, simulator adapters and setup guides for
13 benchmarks. You provide the simulator runtime, assets and policy.

### Option A — Zero-clone quickstart (recommended)

Use Git and Python 3.12 or newer. Install from any directory. Browsing the catalog
and inspecting tasks require no simulator or GPU.

**Platforms** — Linux supports simulators, GPUs and sandboxes. macOS supports the CLI, planning, scoring and remote runs. Native Windows is unsupported. Use WSL2.

```bash
uv tool install git+https://github.com/tsinghua-fib-lab/chamber.git
# Or in an active Python environment
# pip install git+https://github.com/tsinghua-fib-lab/chamber.git
chamber datasets list
chamber datasets show libero-spatial@1.0
```

Follow the [LIBERO setup guide](https://github.com/tsinghua-fib-lab/chamber-hub/blob/main/libero/README.md)
to set `WORLD_PYTHON` to your simulator's Python executable. Run two random
episodes per task to check that the simulator and grading work.

```bash
chamber run -d libero-spatial@1.0 --mode eval --env local \
  --world-python "$WORLD_PYTHON" -a random -k 2
```

This selects 10 tasks and runs 20 episodes. Add `-t libero-spatial-0` to try
just one task or `--print-config` to check the plan without booting a simulator.
Look in `jobs/<job-name>/summary.json` for scores, `stats.json` for failures and
`trajectories/` in the same job directory for episode records.

Neither Chamber repository needs a manual clone. `list` fetches only the catalog.
On first use, `show`, `pull` and `run` use Git sparse checkout to cache the
requested benchmark and shared files under `~/.cache/chamber/` (override with
`CHAMBER_CACHE_DIR`). The catalog falls back to its cached copy during outages.
A dataset version selects a manifest. New downloads follow the Hub's default
branch unless the registry pins `git_commit_id`.

Overlapping Hub suites run each task once. Chamber uses the first selected
copy and sorts by repository, checked-out commit, repository-relative path
and effective settings before sharding. Reordering suites or moving the cache
keeps shard membership unchanged. Conflicting settings for the same task at
the same commit stop the run. Use `-k` or GRPO groups for repeated samples.

Inspect `plan.task_sources` in `chamber run --print-config` or `task_sources`
in a native rollout's `manifest.json` and `stats.json`. For a cached Hub task,
`selected_by` lists the matching suites, `dataset` identifies the effective
dataset, and `checkout` names the suite that supplied the copy. `path` is
relative to the checkout. `requested_revision` records a registry pin and
`commit` records the observed revision, if known. `task_variant` keeps
same-named tasks distinct across shards without changing `task_id`.

### Resuming and scoring runs

For native evaluation and warm-pool jobs, choose `--out DIR` or
`--job-name NAME` under `--jobs-dir` (default `jobs/`). Generated names
include the shard, when set, and a unique suffix. An empty directory is fine.
Chamber refuses to start a new run over a manifest, an empty or populated
journal, reports, worker logs or exported trajectories.

Chamber writes `manifest.json` before launch and appends results to
`episodes.jsonl`. Repeat the command with `--resume` and the original `--out`
or `--job-name` to run missing trials and retry `CancelledError`. To select
other errors, pass `-f TimeoutError -f WorkerCrashedError` (long form
`--filter-error-type`). This list replaces the default. Job files accept
`resume: true` and `filter_error_types: [TimeoutError, WorkerCrashedError]`.
Use `-f legacy_unknown` for old untyped errors. Verified trials (`status: ok`)
stay complete, including losses and `agent_timeout`. Retries increment the
zero-based `attempt_index`. The latest record wins per task variant, requested
seed and GRPO sibling.

Resume checks the plan, score-affecting settings and per-task `task_digest`
and `grader_digest`. Local changes to instructions, inherited configuration,
scene or adapter code, verifiers or the dataset metric can block resume even
at the same Git commit. Older runs are checked against the fields they recorded.
Chamber validates the journal before repairing a short final write.
It keeps a complete last record even without a newline. Invalid
records and episodes outside the plan stop the resume without changing the file.

If retries would overwrite an existing LeRobot or veRL export, disable
`export_lerobot` or `export_verl` for the retry. A retry only has trajectories
from the new batch. With no pending trials, existing exports are left untouched.

`summary.json` counts failed and missing trials as zero and reports
coverage, duplicate counts and the completed-only success rate.
`metric.json` contains the summary's `official_score`. To merge shards
offline, use `chamber score DIR1 DIR2 --dataset PATH --out merged.json --json`.
Each shard must follow its own plan. Later directories take precedence for
overlapping trials. Score different dataset commits or experiment settings separately.
Use a trusted local dataset directory, manifest or installed name with
an optional version.
Declaring `metric_script = "metric.py"` in `[dataset]` runs that file
with the host Python interpreter and `-i INPUT.jsonl -o OUTPUT.json`.
The input contains one normalized record per trial. The script must write
a JSON object within 120 seconds (override with `--metric-timeout-s`).
Scoring warns if the local metric or its imported helpers changed.
Without a script, Chamber uses success rate, mean reward and per-tag results.

For counts from the latest batch, use `total_episodes`, `completed`,
`failed_count` and `successful_episodes` in the `stats`, `world` or `build`
sections of `stats.json`.
With six wins, two completed losses and two errors, `success_rate` is 6/10
and `completed_success_rate` is 6/8 (reported as 0 if none completed).
The legacy `episodes` counts completions for policies and attempts for harnesses.
In `by_tag`, `episodes` always equals `total_episodes`. Each attempt counts once
per distinct tag, including errors, which contribute zero reward. A tag with
only errors still appears. `failed_episodes` and `mean_reward` are aliases for
`failed_count` and `reward_mean`.

Native eval details report errors with `success: false` and `reward: 0`.
Any nonzero partial reward is kept in `raw_reward`. Harnesses list errors
separately in `failed`, with `session_id` and `group_index` to identify siblings.
Only `episodes_detail` rows with `status: "ok"` count toward the completed
denominator. These include both wins and completed losses. Use `summary.json`
for the entire run after retries, including missing trials.

### Upgrading Chamber & cached benchmarks

Upgrading only pulls the new Python package or updated benchmark adapter—your
cached dependencies and large simulator assets are **never re-downloaded**:

```bash
# Upgrade the Chamber CLI (reuses local wheel cache)
uv tool upgrade chamber-framework
# Or in a pip environment:
# pip install -U git+https://github.com/tsinghua-fib-lab/chamber.git

# Refresh a single cached benchmark from Chamber Hub (seconds, keeps simulator assets intact)
chamber datasets pull libero-spatial@1.0 --force
```

*(Chamber checks GitHub Releases at most once per 24 hours on interactive
terminals and prints a 1-line notice when a newer version is available. Set
`CHAMBER_NO_UPDATE_CHECK=1` to disable.)*

### Option B — Offline use and contributions

Clone while connected. For an air-gapped machine, transfer the tree with
symlinks preserved and stage the CLI, simulator and assets ahead of time.

```bash
git clone https://github.com/tsinghua-fib-lab/chamber-hub.git
export CHAMBER_REGISTRY="$PWD/chamber-hub"
```

Chamber reads existing dataset directories in place, without copying or
contacting Git. A missing directory can still trigger its configured Git fetch.
For local task development, matching datasets under `CHAMBER_DATASETS_DIR`
or `./benchmarks` take priority over the Hub. Run the quickstart outside the
Chamber source checkout to avoid selecting its small example suites.

| To change catalog lookup | Use |
| --- | --- |
| Override for one command | `chamber datasets list --registry ./chamber-hub` |
| Override for the shell | Set `CHAMBER_REGISTRY` to a directory, a JSON file or an HTTP(S) URL |
| Use only local dataset roots | `export CHAMBER_REGISTRY=""` |
| Restore the public Hub | `unset CHAMBER_REGISTRY` |

## Where does the simulator run?

> **Local Python** runs trusted adapter code on this host. Use `--env local`
> for eval or `--sandbox local` for RL, plus `--world-python "$WORLD_PYTHON"`.
> Both cold and warm bubblewrap eval require a private `/proc`. If the host
> cannot mount it, evaluation stops unless you explicitly select a trusted local run.
> Keep simulator dependencies in a separate environment. See the
> [LIBERO Dockerfile](https://github.com/tsinghua-fib-lab/chamber-hub/blob/main/libero/Dockerfile),
> [RoboCasa guide](https://github.com/tsinghua-fib-lab/chamber-hub/blob/main/robocasa/README.md)
> and [RoboTwin guide](https://github.com/tsinghua-fib-lab/chamber-hub/blob/main/robotwin/README.md).
>
> **Daemonless OCI** runs the task's worker image on the same Linux host.
> Use `--sandbox oci` with bubblewrap, working user namespaces and compatible
> GPU drivers. For [Genie Sim 4](https://github.com/tsinghua-fib-lab/chamber-hub/blob/main/geniesim/README.md),
> prepare its assets and use the pinned Isaac Sim image. Omit `--env local`
> and `--world-python` in this mode.

## How to evaluate your own model

### 1. Use an OpenAI-compatible model server

Start a vision model that accepts images at `/v1/chat/completions`. Substitute
its base URL and served model name. Set `OPENAI_API_KEY` if required. This
example uses the bundled PEAR plugin on LIBERO with up to two workers.

```bash
export POLICY_URL=http://127.0.0.1:8000/v1
export MODEL=Qwen/Qwen3.5-2B
chamber run -d libero-spatial@1.0 --mode eval --env local \
  --world-python "$WORLD_PYTHON" -a direct-vlm --harness-runtime pear \
  --policy-url "$POLICY_URL" -m "$MODEL" --n-concurrent 2 -k 1
```

Choose a harness compatible with the robot. For example, after the Genie Sim
setup, use Agent2Act on a G2 Omnipicker task. The harness can provision its
upstream package on first use.

```bash
chamber run -d geniesim@4.0 -t g2op_if_pick_block_color --mode eval \
  --sandbox oci -a agent2act --policy-url "$POLICY_URL" -m "$MODEL" --n-concurrent 1
```

Other native world harnesses include `-a open-rua` and `-a mini-swe-agent`.
For an unauthenticated local `-a vlm-tools` endpoint, leave `CHAMBER_POLICY_API_KEY`
and `OPENAI_API_KEY` unset and omit `--api-key-file`. Chamber sends no authorization
header in this case. A placeholder such as `dummy` counts as a credential and
will cause a model reply containing that word to be rejected.

For `-a vlm-tools`, `--provider-concurrency` limits concurrent Responses requests
only with `--harness-runtime responses` or `--harness-runtime responses-sync`.
The Chat Completions path uses the worker count to bound concurrent episodes.
Use `chamber run --help` for agent and resource options.

### 2. Plug in a custom prompt and action schema

Create two files in an empty directory. This LIBERO plugin keeps Chamber's
image handling and conversation history. It asks for a JSON object with one
seven-number action and passes that vector to the simulator.

**`pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "my-libero-policy"
version = "0.1.0"

[tool.setuptools]
py-modules = ["my_policy"]

[project.entry-points."chamber.direct_vlm"]
my-policy = "my_policy:MyPolicy"
```

**`my_policy.py`**

```python
from chamber.rollout.harnesses.direct_vlm import DirectVLM


class MyPolicy(DirectVLM):
    def format_turn(self, observation, turn, history):
        messages, options = super().format_turn(observation, turn, history)
        messages[-1]["content"][-1]["text"] += (
            '\nReturn {"action":[dx,dy,dz,rx,ry,rz,grip]} with values in [-1,1].'
            ' Use -1 to open the gripper and 1 to close it.'
        )
        return messages, options

    def parse_action(self, text, reasoning):
        action = super().parse_action(text, reasoning).get("action")
        if not isinstance(action, list) or len(action) != 7:
            raise ValueError("Expected seven action values")
        if any(type(x) not in (int, float) or not -1 <= x <= 1 for x in action):
            raise ValueError("Invalid action value")
        return action
```

Install the plugin alongside the **CLI**. For a pip installation, run
`pip install -e .` in the same environment. For a uv tool installation, run
the following from the plugin directory, then reuse the model settings above.

```bash
uv tool install --force --with "$PWD" git+https://github.com/tsinghua-fib-lab/chamber.git
chamber run -d libero-spatial@1.0 -t libero-spatial-0 --mode eval --env local \
  --world-python "$WORLD_PYTHON" -a direct-vlm --harness-runtime my-policy \
  --policy-url "$POLICY_URL" -m "$MODEL" --n-concurrent 1 -k 1
```

The inherited `execute` calls `worker.step(action)`. Override it for action
chunks. See [DirectVLM](src/chamber/rollout/harnesses/direct_vlm.py) for the
per-episode lifecycle and cleanup hook.

### 3. Serve distributed RL rollouts

For a single host, switch to `--mode rl --sandbox local` to reuse warm workers.
For distributed training, `serve-rollout` needs a **local registry** pointing
at materialized tasks. On the simulator host, build one for just LIBERO from
the downloaded files. Use a private interface reachable from the trainer and
supply the same secret through `CHAMBER_ROLLOUT_TOKEN` on both hosts.

```bash
export CHAMBER_WORLD_PYTHON="$WORLD_PYTHON"
export CHAMBER_ROLLOUT_TOKEN="${CHAMBER_ROLLOUT_TOKEN:?Set a shared bearer token}"
LIBERO_DIR=$(chamber datasets pull libero@1.0 | cut -f2)
chamber datasets registry "$LIBERO_DIR"
chamber serve-rollout --registry "$LIBERO_DIR" --sandbox local \
  --host "${SIM_IP:?Set the simulator host private IP}" --gpu-ids 0 --workers 2
```

On the trainer, set `SIM_IP` to the same address and check connectivity.

```bash
curl -fsS -H "Authorization: Bearer $CHAMBER_ROLLOUT_TOKEN" "http://$SIM_IP:8765/healthz"
```

The trainer posts episodes to `/v1/rollout`. The node must be able to reach
the trainer's policy endpoint. Use a trusted network. For image-backed tasks
prepare their local registry and assets and select `--sandbox oci`. See the
[SkyRL and veRL guide](docs/rollout-infra.md#remote-worlds-for-skyrl-and-verl)
for request fields, sharding and capacity.

### 4. Drive a scalar world from your own RL loop

Both `WarmWorldPool` and `MultiTaskWorldPool` expose a local session. Camera
arrays travel over the binary worker pipe without Base64 encoding. With a
running pool, a task directory and your own `policy`, a turn looks like this.

```python
from chamber.rollout import RolloutRequest

request = RolloutRequest(task_dir, seed=7, reset_options={})
await pool.prefetch(task_dir, request.seed, request.physical_options)  # optional
async with pool.lease_session(request) as env:
    obs = env.initial_observation
    while True:
        result = await env.step(policy(obs))
        if result.done:
            break
        obs = result.observation
    verdict = await env.verify()
```

A completed prefetch supplies the initial observation immediately. Pass only
world parameters in `reset_options`. Omitting it preserves legacy resets from
`metadata`, excluding sibling order (`group_index`). Use `step_chunk(actions)`
for several actions per turn. Verification finalizes the session and caches
the verdict. If your policy stops between operations, the pool can reuse the
idle worker. A failed motion is safe to retry only when the worker reports
`invalid_action` and confirms that every lane advanced zero physics steps.

For structured actions, a native adapter can omit `dim` and `fields` from
`action_space_info()` and implement `commands(action)`. For example, in a
custom copy of the Hub's LIBERO adapter, select this subclass as the factory.

```python
class MyLiberoWorld(LiberoWorld):
    def action_space_info(self):
        return {"observation_spec": super().action_space_info()["observation_spec"]}

    def commands(self, action):
        yield from action["deltas"]
```

The worker counts each yielded tick, stops at termination or the step limit,
and refreshes cameras once for adapters with render control. A nested
`info["receipt"]` from the last tick is available in `result.info`.

Run `chamber verify-warm-reset TASK_DIR --actions actions.json --sandbox local`
on the simulator host. Supply a JSON array of actions whose first turn leaves
the episode open. The check compares exact observations, outcomes, receipts
and grades against a cold process after reuse, reordered resets, prefetch
hits and misses, and a caller abort. It exits nonzero on drift.

If a probe fails after creating worker logs, it retains them and prints
their directory to stderr.
Use `--log-dir DIR` to keep logs even on success. Each run creates a private
subdirectory under `DIR` with separate `cold/` and `warm/` logs. Review raw
worker output for sensitive values before sharing it.

## Deployment Topologies & Resource Management

Choosing between **colocated** and **disaggregated** deployment depends on two
hardware constraints—**GPU rendering architecture (RT Cores)** and **VRAM footprint**:

> **Important GPU Hardware Note (A100 / A800 / H100 vs. RTX GPUs):**
> **Isaac Sim requires NVIDIA RTX GPUs with hardware RT Cores** (e.g., RTX 4090,
> RTX 5090, L40/L40S, RTX 6000 Ada / PRO 6000). Data-center training GPUs without
> RT Cores (**A100 / A800 / H100 / H800 / H200**) **cannot run Isaac Sim
> benchmarks** (`geniesim`, `robodojo`, `ruabench`, `mind2act`, `robowild`,
> `robolab120`, `instructmove`).
>
> - **Colocated eval/RL on A100/A800/H100** works for **non-Isaac raster/EGL
>   simulators** such as **MuJoCo** (`libero`, `libero-plus`, `libero-pro`,
>   `robocasa`, ~0.5–1.5 GiB/worker) and raster **SAPIEN** (`robotwin`,
>   `maniskill3`).
> - **Isaac Sim benchmarks** require **Disaggregated mode** (`chamber serve-rollout`
>   on RTX GPUs paired with your A100/A800/H100 model node) or running directly on
>   an RTX host (each Isaac worker also takes ~7–10 GiB VRAM).

| Topology | Supported Simulators & GPUs | How to Run | Status |
| --- | --- | --- | --- |
| **1. Colocated (same node / same GPUs)** | **Non-Isaac lightweight simulators** (LIBERO, RoboCasa, MuJoCo, raster SAPIEN) sharing A100/A800/H100 or RTX GPUs with your model server for zero network overhead | Set `--gpu-ids 0,1 --workers 16` for native evaluation (or Mode 2 `--policy-share-gpu` / `--policy-exclusive-gpu`) | Production |
| **2. Disaggregated (separate model & sim GPUs)** | **Required for all Isaac Sim benchmarks** (Genie Sim 4, RoboDojo, RUA-Bench, Mind2Act, RoboWild, RoboLab120, InstructMove) when serving models on A100/A800/H100—and recommended for SAPIEN/RoboTwin or large RL clusters to avoid model OOM | Simulator node (**RTX GPU**, e.g. RTX 5090 / 4090 / L40S): `chamber serve-rollout --registry ... --sandbox local\|oci --workers auto --calibrate-vram`; cross-cloud optional: `chamber tunnel grant` | Production |
| **3. Elastic Cloud Containers / vGPU** | Harbor-style per-concurrency isolated containers sized to exact CPU/RAM/VRAM quotas on demand (pick RTX vGPU flavors for Isaac Sim) | `chamber run --env blsc-ackcs` (vGPU containers) / `--env blsc` (GPU VMs) / `--env docker` | Preview (expanding cloud backends) |

### 1. Colocated evaluation (same GPU node as your model — non-Isaac simulators)

For **MuJoCo / LIBERO / RoboCasa** (which use standard NVIDIA EGL without RT
Cores), you can run evaluation or RL directly on your A100/A800/H100 model node.
Choose a cap that leaves enough VRAM for the model server. In native runs,
`--workers` takes precedence over `--n-concurrent`, including when set to `auto`.
This example caps the pool at 16 workers across four GPUs. Only the Harbor
scheduler applies `--vram-headroom-gb`.

```bash
chamber run -d libero-spatial@1.0 --mode eval --env local \
  --world-python "$WORLD_PYTHON" --eval-lifecycle warm \
  --gpu-ids 0,1,2,3 --workers 16 \
  -a direct-vlm --harness-runtime pear \
  --policy-url http://127.0.0.1:8000/v1 -m my-vlm --all-episodes
```

If Chamber launches the policy server for you (Mode 2, `--policy-model`), use
`--policy-share-gpu` to share GPUs with lightweight worlds or
`--policy-exclusive-gpu` to isolate policy GPUs from simulation GPUs.

### 2. Disaggregated evaluation & RL (separate model GPUs + simulator GPUs)

When running heavy simulators (Isaac Sim / Genie Sim 4 / RoboTwin) or feeding a
dedicated training cluster, run Chamber's rollout server on separate simulator
GPUs so simulation VRAM never competes with model weights or KV cache:

```bash
# On the simulator GPU host (e.g., 8x RTX 5090 or L40S):
export CHAMBER_ROLLOUT_TOKEN="${CHAMBER_ROLLOUT_TOKEN:?Set a shared bearer token}"
chamber serve-rollout --registry "$HUB_DIR" --sandbox oci \
  --host 0.0.0.0 --port 8765 --gpu-ids 0,1,2,3,4,5,6,7 \
  --workers auto --calibrate-vram \
  --max-parallel-boots 8 --max-parallel-resets 16 \
  --max-parallel-harness-starts 16
```

- **Cross-cloud / restricted networks**: when your model host and simulator host
  are in different clouds without a shared VPC, use `chamber tunnel grant` on
  the simulator host to authorize a time-limited, port-restricted SSH reverse
  tunnel (`list` / `revoke` manage active grants).
- **Hide reset latency between training steps**: trainers can call
  `POST /v1/prefetch` at the start of policy gradient updates so simulators reset
  in the background while GPUs train.

### 3. Automatic resource adaptation (no manual VRAM guessing)

- **`--calibrate-vram`**: boots one probe worker, measures its actual post-reset
  VRAM peak on the live GPU (keeping it as worker #1), and computes safe packing
  density automatically—preventing both GPU under-utilization on MuJoCo and OOM
  crashes on Isaac Sim.
- **`--workers auto` + `--per-episode-ram-gb`**: sizes concurrency jointly
  against live GPU VRAM, host RAM, and CPU cores (preventing silent host-RAM
  OOM when running 64–128 lightweight environments).
- **Spike throttling (`--max-parallel-boots`, `--max-parallel-resets`,
  `--max-parallel-harness-starts`)**: flattens simultaneous cold-start and
  batch-reset CPU spikes without hurting steady-state throughput.
- **Warm reuse (`--eval-lifecycle warm` / `--mode rl`)**: keeps verified
  simulators hot across seeds of the same task, eliminating repeated 30–60s cold
  starts.
- **Preview — Elastic container clouds**: `--env blsc-ackcs` / `--env blsc`
  demonstrate Harbor-style isolated per-job vGPU containers and PostPaid GPU
  VMs (currently gated on upstream cloud OpenAPI availability; broader
  container-cloud and Kubernetes backends are actively on the roadmap—let us
  know your target platform in an Issue!).

## CLI Command Reference

Run `chamber <command> --help` for full option lists.

| Command | Purpose & Common Examples |
| --- | --- |
| **`chamber datasets`** | Browse and cache benchmarks: `datasets list`, `datasets show <name>@<ver>`, `datasets pull <name>@<ver> [--force]`, `datasets registry [hub_root] [--check]` |
| **`chamber run`** | Run evaluation (`--mode eval`, default) or warm-pool RL (`--mode rl`): supports `-d <dataset>@<ver>`, `-t <glob>`, `-k <attempts>` or `--all-episodes`, `-n/--n-concurrent`, `--workers auto\|<N>`, `--calibrate-vram`, `--gpu-ids`, `--vram-headroom-gb` (Harbor scheduler only), `--provider-concurrency` (Responses only), `--eval-lifecycle cold\|warm`, `--sandbox local\|oci\|bwrap\|docker`, `-a <agent>`, `--harness-runtime <plugin>`, `--policy-url`, `-m <model>`, `-c <job.yaml>`, `--print-config` |
| **`chamber serve-rollout`** | Host a multi-GPU rollout HTTP server (`/v1/rollout`, `/v1/prefetch`, `/healthz`): `--registry`, `--sandbox local\|oci`, `--gpu-ids`, `--shards`, `--workers auto\|<N>`, `--calibrate-vram`, `--max-parallel-boots`, `--max-parallel-resets`, `--max-parallel-harness-starts`, `--per-episode-ram-gb`, `--private-shm`, `--callback-allowlist` |
| **`chamber tunnel`** | Manage restricted SSH reverse tunnels for cross-cloud eval: `tunnel grant`, `tunnel list`, `tunnel revoke` |
| **`chamber tasks` / `lint` / `init`** | Author and validate Chamber tasks: `tasks init <name>`, `tasks check <dir>` (alias `chamber lint`), `build`, `validate-scene` |
| **`chamber engines`** | List and inspect built-in simulator engines (`engines list`) |
| **`chamber assets`** | Pull and verify pinned benchmark assets (`assets pull`) |
| **`chamber view` / `export`** | Inspect recorded jobs (`view jobs/`) or export standalone Harbor bundles (`export -d <suite> --harbor --out <dir>`) |
| **`chamber cloud`** | Preview cloud GPU provisioning helpers (`cloud blsc`, `cloud ackcs`) for `--env blsc` / `--env blsc-ackcs` |

## FAQ and where to open issues

We are in active early development and **genuinely welcome GitHub Issues**—whether
it's a simulator quirk, a resource-packing edge case, a confusing CLI flag, or a
request for a new benchmark or cloud sandbox backend.

| Symptom / Request | First check or issue tracker |
| --- | --- |
| Wrong prompt, malformed actions or unexpected model decoding | Check your model server, action schema, and `chamber.direct_vlm` plugin's prompt/parser. |
| Isaac Sim fails to boot or render on A100 / A800 / H100 / H800 | Isaac Sim requires hardware RT Cores (RTX 4090 / 5090 / L40S / RTX PRO 6000). Use **Disaggregated mode** (`chamber serve-rollout` on an RTX sim host paired with your A800/H100 model node). |
| OOM when colocating a simulator with a model | Lower the native `--workers` cap, reserve VRAM with `--vram-headroom-gb <GB>` on the Harbor scheduler, or use **Disaggregated mode** (`chamber serve-rollout`). |
| Unknown dataset or missing task | Check `chamber datasets list`, dataset `@version`, local overrides (`CHAMBER_REGISTRY`), and `chamber datasets show NAME@VERSION`. |
| CLI, worker scheduling, VRAM/RAM admission, sandbox, tunnel, or cloud backend | [Open a Chamber Issue](https://github.com/tsinghua-fib-lab/chamber/issues) |
| Benchmark adapter, assets, simulator setup, or native verifier grading | [Open a Chamber Hub Issue](https://github.com/tsinghua-fib-lab/chamber-hub/issues) |

Include the smallest failing command, versions, task name, seed and relevant
logs. Remove credentials before sharing.

## Development and further reading

Explore the [task format](docs/chamber-v04-spec.md), [authoring guide](docs/authoring-guide.md),
[benchmark results](docs/benchmarks.md), [rollout architecture](docs/rollout-infra.md)
and [live model evaluations](reports/live_model_eval.md). The local
[example suites](benchmarks) include world and 3D build tasks.

From a Chamber checkout, install the Docker CLI with its Compose plugin for
Harbor lint checks. These checks do not require a running Docker daemon.

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check src tests converters
```
