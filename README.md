# Chamber

Chamber evaluates embodied agents in live simulators and grades 3D build tasks.
It builds on [Harbor](https://github.com/laude-institute/harbor) and supports
both evaluation and reinforcement learning rollouts.

## How Chamber and Chamber Hub work together

**Chamber** runs workers, schedules GPUs and records scores and trajectories.
**[Chamber Hub](https://github.com/tsinghua-fib-lab/chamber-hub#choose-a-benchmark)**
maintains the catalog, task definitions, simulator adapters and setup guides for
13 benchmarks. You provide the simulator runtime, assets and policy.

### Option A — Zero-clone quickstart (recommended)

Use Git and Python 3.12 or newer. Install from any directory. Browsing the catalog
and inspecting tasks require no simulator or GPU.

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
Look in `jobs/<job-name>/stats.json` for scores and failures and
`trajectories/` in the same job directory for episode records.

Neither Chamber repository needs a manual clone. `list` fetches only the catalog.
On first use, `show`, `pull` and `run` use Git sparse checkout to cache the
requested benchmark and shared files under `~/.cache/chamber/` (override with
`CHAMBER_CACHE_DIR`). The catalog falls back to its cached copy during outages.
A dataset version selects a manifest. New downloads follow the Hub's default
branch unless the registry pins `git_commit_id`. Use
`chamber datasets pull libero-spatial@1.0 --force` to refresh a cached checkout.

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

## FAQ and where to open issues

| Symptom | First check or issue tracker |
| --- | --- |
| Wrong prompt, malformed actions or unexpected decoding | Check the model server, action schema and your plugin's prompt and parser. |
| Unknown dataset or missing task | Check `chamber datasets list`, the version, local overrides and `chamber datasets show NAME@VERSION`. |
| CLI, worker scheduling, sandbox or runtime failure | [Chamber issues](https://github.com/tsinghua-fib-lab/chamber/issues) |
| Benchmark adapter, assets, simulator setup or grading problem | [Chamber Hub issues](https://github.com/tsinghua-fib-lab/chamber-hub/issues) |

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
