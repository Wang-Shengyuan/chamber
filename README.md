# Chamber

**Harbor for digital agents, Chamber for physical agents.** Chamber provides test chambers for
embodied and 3D physical AI.

Chamber is a task format and runtime built on [Harbor](https://github.com/laude-institute/harbor),
used as a library dependency with no fork and no monkey-patching. A Chamber task is a valid Harbor
task with one extra table, `[metadata.chamber]`. It either puts an agent in a live simulated
world (`kind = "world"`) or asks it to build 3D artifacts (`kind = "build"`). A separate,
tamper-proof verifier grades the result. Authors write the task. Chamber generates all the
container plumbing, schedules GPUs, and signs what the world saw.

| | |
|---|---|
| Format | Chamber Format **v0.4** ([spec](docs/chamber-v04-spec.md)): native, zero-pack tasks with safe implicit defaults, no generated files in the source and a boilerplate-free `verify(ctx)`; v0.1 to v0.3 still accepted, their locks unchanged |
| Engines | 13 built in: `dummy@0.1`, `mujoco@3.2`, `mjwarp@0.1`, `maniskill3@3.0`, `isaacsim@5.1`, `genesis@0.2`, `newton@1.0`, `motrixsim@1.0`, `blender@3.6`, `blender@4.2`, `bob@0.1`, `cadquery@2.4`, `sculta@0.1` |
| Datasets | 18 zero-pack `chamber/0.4` suites in [`benchmarks/`](benchmarks) (`dataset.toml` each). World: genesis, libero-spatial, maniskill3, metaworld, mind2act, mjwarp, motrixsim, newton, robocasa, robodojo, robotwin. Build: 3dcodebench, 4dcodebench, blendergym, bob, cadquery, chamber-blender, sculta |
| Tasks | 23 benchmark tasks (`chamber tasks check benchmarks/*/*`: 0 findings), no runtime packs, 0 generated lines in the source; plus 2 `chamber/0.3` examples in [`examples/`](examples) (`dummy-reach`, task-local `custom-box-push`) |
| Agent paradigms | 4: **Coding** (Harbor agents, `ChamberBuildAgent`), **VLM** (`EmbodiedVLMAgent`, pixels + MCP tools), **VLA** (`PolicyServerAgent`, action chunks), **WAM** (world-action models: predicted frames logged untrusted) |
| Policy hosting | Mode 1 (`--policy-url`: your server, HTTP or OpenPI WebSocket) and Mode 2 (`--policy-model replay:/torch:/hf:`: Chamber starts one job-scoped server on a leased GPU) |
| Rollout & RL Infra | Unified `eval` (cold by default) + `rl` (warm VRAM-packed & GPU-vectorized pools) kernel (`chamber.rollout`), `AsyncGrpoPipeline` + `SleepablePolicy` + veRL `AgentLoopOutput` export ([guide](docs/rollout-infra.md)) |
| Sandboxes | `--env docker` (release) and `--env bwrap` (dev-only, no Docker daemon needed) |

One engine serves several benchmarks: every world task is a declarative `world/scene.yaml` that
its engine's built-in native world serves, so `mujoco@3.2` runs LIBERO, Meta-World and RoboCasa,
and `isaacsim@5.1` runs RoboDojo and Mind2Act World (whose PR1 task grades a virtual circuit
through a task-local `world/hooks.py`). The live results in
[docs/benchmarks.md](docs/benchmarks.md)
were measured on the chamber/0.3 predecessors of these tasks.

## Showcase

These frames come from real runs on an RTX 5090 host under `--env bwrap`. The 3D renders were made by
the separate verifier's own Blender from the deliverables that gpt-6-astra wrote.

| LIBERO (MuJoCo), oracle | Meta-World reach, gpt-6-astra (success) | ManiSkill3 pick-cube, gpt-6-astra |
|---|---|---|
| ![LIBERO spatial task, oracle at step 98](docs/assets/libero_step98.png) | ![Meta-World reach solved by gpt-6-astra](docs/assets/metaworld_reach_live.png) | ![ManiSkill3 pick-cube attempt by gpt-6-astra](docs/assets/maniskill3_pick_live.png) |

| RoboDojo pickup (Isaac Sim 5.1), oracle | Mind2Act PR1 rheostat at 28.48 ohm (Isaac Sim 5.1), `move_eef` oracle |
|---|---|
| ![RoboDojo general_pickup, oracle final frame](docs/assets/robodojo_pickup_oracle.png) | ![Mind2Act PR1, oracle final frame](docs/assets/mind2act_pr1_oracle.png) |

| Blender bracket, built by gpt-6-astra (7/7 checks) | Blender block tower, built by gpt-6-astra (9/9 checks) |
|---|---|
| ![L-bracket rendered by the verifier](docs/assets/gpt6astra_bracket_iso.png) | ![Block tower rendered by the verifier](docs/assets/gpt6astra_stack_iso.png) |

### Rollout & RL Acceleration Showcase (RTX 5090 32 GB)

| Multi-engine VRAM packing & vectorization (**9.7×–82.8×**, up to **77.7% VRAM**) | Live `Qwen3.5-9B` multimodal GRPO (**18.8 ms** hot reload, **0** sim restarts) |
|---|---|
| ![Multi-engine live throughput and VRAM utilization](docs/assets/v04_multiengine_throughput.png) | ![Qwen3.5-9B multimodal GRPO learning curve](docs/assets/v04_qwen35_grpo.png) |

| Real `π0.5` VLA solving Chamber LIBERO `spatial-0` (**75.0%** zero-shot success, 0 `import libero`, disaggregated multi-GPU) |
|---|
| ![Real pi0.5 VLA solving Chamber LIBERO spatial-0](docs/assets/pi05_libero_filmstrip.png) |

## Chamber vs. Harbor vs. EFE

| | Harbor | EFE (`embodied-first-exam`) | Chamber |
|---|---|---|---|
| what it is | evaluation platform for digital agents | one embodied benchmark monorepo on Harbor | platform and open task format for physical agents, on Harbor |
| task format | `task.toml` + Dockerfile/Compose + tests | per-task hand-written Docker glue | `task.toml` + `[metadata.chamber]`; plumbing generated |
| hand-written plumbing per task | task-dependent | ~268 lines (69% of compose files byte-duplicates) | **0** lines ([measured](docs/benchmarks.md)) |
| live simulated worlds | no | yes (own wire protocol) | yes: `WorldAdapter` with 5 methods, HTTP + MCP + Python client |
| 3D build tasks | no | no | yes (`blender@4.2`, verifier re-measures meshes and renders) |
| new suite on an existing simulator | n/a | new images + glue | a converter spec and a `world/scene.yaml`: 0 core, engine or pack lines; or a task-local `world/world.py` |
| GPU / VRAM scheduling | GPU count | none | VRAM admission + hard device pinning per trial |
| tamper-proof grading | separate verifier | in-image | separate verifier + HMAC-signed episode records |
| runs without a Docker daemon | no | no | yes (`--env bwrap`, dev-only) |
| multimodal VLM agent | no | images banned from context | `EmbodiedVLMAgent` with a bounded image context |
| VLA policies | no | no | `PolicyServerAgent`: Mode 1 (bring a server) or Mode 2 (Chamber hosts it), per-track tool allowlists |

EFE numbers are from the project's source audit; see [docs/benchmarks.md](docs/benchmarks.md#3-comparison-with-efe-embodied-first-exam).

## 30-second quickstart

```bash
uv sync
export PATH="$PWD/.tools/bin:$PATH" DOCKER_CONFIG="$PWD/.tools/docker-config"  # lint-only docker CLI

uv run chamber tasks init my-reach --out /tmp/tasks                                 # embodied task
uv run chamber tasks init my-box --kind build --engine blender@4.2 --out /tmp/tasks # 3D coding task
uv run chamber tasks check benchmarks/*/*     # Harbor + Chamber rules: 0 finding(s)
uv run chamber datasets list                  # the benchmark suites under benchmarks/
uv run chamber run -d sculta -a oracle -e bwrap -o jobs          # staged on the fly: 1.0
uv run chamber run -p examples/dummy-reach -a oracle -e bwrap    # chamber/0.3 tasks still run
uv run chamber export -d 3dcodebench --harbor --out /tmp/harbor  # standalone Harbor bundles
uv run chamber view  jobs                     # Harbor viewer: rewards, keyframes, renders
uv run chamber engines list                   # the 13 built-in engines
```

`chamber/0.4` tasks hold only author files; `chamber run` compiles their Harbor bundle
(`environment/`, `tests/`, `.chamber/`) into `$CHAMBER_CACHE_DIR/staged/` and their verifier
runs `chamber.runtime.verify_runner`, which authenticates the signed record and writes the
reward. Engine environments for bwrap come from `scripts/provision_*_venv.sh`, or, without a
venv, from the engine's OCI image (pulled daemonlessly with `chamber.environments.oci_rootfs`).

Native evaluation starts a new worker for each episode by default. For verified
adapters, `--eval-lifecycle warm` reuses workers while keeping the policy frozen
and the same seed schedule. Datasets with `[runtime] warm_reset = false` stay
cold. Use `--tag atomic` to select tagged tasks and repeat `--tag` to require
multiple tags. Set `CHAMBER_SCRATCH_DIR` to a writable volume for worker files
(default `TMPDIR`). The local coding harness masks `pkill`, `killall` and
`pgrep` on PATH unless `guard_host_processes: false` is configured. Generated
code can bypass PATH, so run only trusted local jobs.

For native evaluation or RL, `--all-episodes` (config key `all_episodes: true`)
runs each task's finite episode count starting at the configured seed. It
requires a finite space on every selected task and excludes `-k` and GRPO groups.
In `stats.json`, the rollout (`stats`) or harness (`world` or `build`) summary
counts each completed episode once per distinct task tag. `by_tag` reports
episode counts, success rates and mean rewards. `tag_macro_success_rate` averages
all represented tags equally, including suite tags when present.

Install `chamber-framework[open-rua]` for host-side controller use. The Open-RUA
harness also provisions SciPy in its separate agent environment.

## Install v0.1.0 (wheel)

`chamber-framework==0.1.0` behaves the same installed from a wheel as from PyPI: no checkout
is needed at runtime.

```bash
uv build --wheel                                            # -> dist/chamber_framework-0.1.0-py3-none-any.whl
uv tool install dist/chamber_framework-0.1.0-py3-none-any.whl    # a global `chamber` CLI
uv pip install dist/chamber_framework-0.1.0-py3-none-any.whl     # or into another project's venv

chamber --version                                           # 0.1.0
chamber run -p my-task --mode eval -a oracle -e bwrap       # Harbor trials
chamber run -p my-task --mode rl -a mini-swe-agent -m Qwen/Qwen3.5-2B \
  --policy-url http://127.0.0.1:8000/v1 -k 16 --calibrate-vram  # warm-pool rollouts, ATIF v1.6
chamber run -p my-task --mode rl --env blsc --blsc-dry-run        # one BLSC GPU VM (quote only)
chamber run -p my-task --mode rl --env blsc-ackcs --ackcs-dry-run # one ACKCS vGPU container
```

`--env blsc` / `--env blsc-ackcs` install Chamber on the remote host from `--blsc-wheel` /
`--ackcs-wheel` / `$CHAMBER_WHEEL` when given, else from this checkout, else by re-zipping the
installed wheel; both are PostPaid with a price cap and always delete the host afterwards
(`chamber cloud blsc stop` stops a VM with `STOP_CHARGING` by default). Datasets live outside
the wheel: pair Chamber with [Chamber Hub](https://github.com/tsinghua-fib-lab/chamber-hub)
(13 embodied benchmarks / 2,433 tasks), run inside a checkout with `benchmarks/`, or set
`$CHAMBER_DATASETS_DIR` / `$CHAMBER_REGISTRY`.

## Bring Your Own Model (`chamber.direct_vlm` Plugins)

Chamber stays **model-, prompt-, and training-framework-neutral**—just like Harbor. Built-in
harnesses cover common OpenAI-compatible interfaces (`-a open-rua`, `-a agent2act`, `-a pear`,
plus Harbor coding agents and `--policy-url` / OpenPI WebSocket servers), and concurrency is
caller-controlled (`--n-concurrent <N>` / `chamber serve-rollout`).

If your model uses a **custom multi-turn prompt, waypoint/action schema, camera preprocessing,
or stateful session**, keep it out of Chamber core and ship a small external Python package
registering a `chamber.direct_vlm` entry point:

```toml
# pyproject.toml (in your own model/eval package)
[project.entry-points."chamber.direct_vlm"]
my-policy = "my_pkg.plugin:MyPolicy"
```

```python
from chamber.rollout.harnesses.direct_vlm import DirectVLM

class MyPolicy(DirectVLM):
    def format_turn(self, observation, turn, history): ...  # -> (messages, request_options)
    def parse_action(self, text, reasoning): ...            # -> action chunk or None
    async def execute(self, worker, action): ...            # -> StepResult
    async def close(self, episode, *, post): ...            # optional: release stateful session
```

Install your package into the same Python environment (`pip install -e .`), then invoke it
directly against any benchmark in [Chamber Hub](https://github.com/tsinghua-fib-lab/chamber-hub):

```bash
chamber run -d libero-spatial@1.0 --mode eval --env local --world-python "$WORLD_PYTHON" \
  -a direct-vlm --harness-runtime my-policy --policy-url http://127.0.0.1:8000/v1 \
  -m my-model --n-concurrent 16
```

If you hit a **simulator, sandbox, adapter, or Chamber runtime issue**, please open a
[GitHub Issue](https://github.com/tsinghua-fib-lab/chamber/issues) (or a
[Chamber Hub Issue](https://github.com/tsinghua-fib-lab/chamber-hub/issues) for benchmark-specific
adapters).

## Architecture

```
 task.toml [metadata.chamber] ──lower──▶ RuntimeSpec (backend-neutral IR) ──sha256──▶ engine_lock
        │                                      │
   chamber build                    ┌──────────┴──────────┐
        ▼                           ▼                     ▼
 environment/ tests/ .chamber/   --env docker          --env bwrap
 (committed Harbor files)        Compose: main +       one bubblewrap sandbox per env:
                                 world sidecar         world on its loopback, read-only
                                                       engine venv, pinned /dev/nvidiaN
        agent ──MCP / HTTP / WorldClient──▶ world (WorldAdapter) ──finish──▶ signed episode_record
        separate verifier: verify_runner (scene.yaml / verify(ctx)) ──▶ reward.json   (GpuSlotPlugin leases GPUs)
```

* **Engines are paid once.** A declarative TOML manifest (`src/chamber/engines/manifests/`, or
  any dir on `$CHAMBER_ENGINE_PATH`; ids may carry a `+flavor`) says how to start the world
  (image or venv); every world runs the generic `chamber.runtime.world_main` lifecycle. A
  chamber/0.4 world task names no entry: it gets its engine's `default_adapter`, the built-in
  native world that serves `world/scene.yaml`. chamber/0.3 tasks name one `world.entry`:
  `kit:<engine>/<Class>` (a class the engine ships), `world/world.py:<Class>` (the task's own
  read-only module, imported without touching `sys.path`) or `pack:<bench>/<Class>` (a
  third-party runtime pack; none ships with Chamber). LIBERO, Meta-World and RoboCasa share
  `mujoco@3.2`; RoboDojo and Mind2Act share `isaacsim@5.1`.
* **Repository layout (Harbor-style).**

  ```
  src/chamber/   benchmark-agnostic core: format, runtime, sandboxes, GPU scheduling, agents,
                 engines and their native worlds; 0 lines of benchmark code, only dummy.* /
                 chamber.* conventions
  benchmarks/    18 zero-pack chamber/0.4 suites / 23 tasks (`chamber datasets list`), author
                 files only (no environment/, tests/ or .chamber/)
  converters/    concise per-benchmark task specs -> task dirs (`python -m converters all`),
                 checked byte-for-byte against benchmarks/ (and examples/dummy-reach)
  examples/      2 chamber/0.3 tasks: dummy-reach and the task-local custom-box-push
  ```
* **No host paths in tasks.** Benchmark checkouts and datasets are versioned read-only scene
  assets mounted at `/opt/chamber/assets/<name>/<version>`; each machine maps them with
  `$CHAMBER_ASSET_<NAME>` (or `$CHAMBER_ASSETS_DIR`), and `chamber/no-host-paths` rejects
  anything else in a scene config.
* **Tracks and controls.** A task declares named control surfaces
  (`[metadata.chamber.world.controls.<name>]`: `joint_pos`, `ee_delta_pose`, `primitive`, ...)
  and selects them per track (`tracks.policy.controls = ["joint"]`). The host picks a track from
  the agent (`coding`, `vlm`, `policy`, `oracle`) and gives it only to the world. The world
  enforces the expanded per-track tool allowlist (HTTP 403) and step budget, and signs
  `track` + `used_tools` into the episode record.
* **Dual sandbox.** `--env docker` (`chamber.environments.docker:ChamberDockerEnvironment`) is
  the release and leaderboard track. `--env bwrap` (`chamber.environments.bwrap:BwrapEnvironment`)
  runs on Docker-less GPU clusters, such as K8s pods without a daemon. It uses user/net/ipc
  namespaces, a read-only system, `--clearenv`, a per-trial unprivileged uid, and no network.
  Every bwrap trial is stamped `"dev_only": true`.
* **Anti-cheat.** The verifier is always separate. The world signs its record with a per-trial
  HMAC-SHA256 key that only the world and the verifier hold. The world is `PR_SET_DUMPABLE=0`.
  The host wipes the verifier dir before grading. No `/solution` exists unless the oracle uploads
  one. Six live exploits score 0.
* **GPU scheduling.** Trials wait until their VRAM fits on the pool (`--gpu-ids`,
  `--vram-headroom-gb`). The sandbox sees only its leased GPUs. Each job writes
  `chamber-gpu-scheduler.json`, which records leaks.

## Documentation

* [docs/format-spec.md](docs/format-spec.md): Chamber Format v0.3 (v0.1 / v0.2 still accepted), the normative schema,
  RuntimeSpec and lock contract, lint rules, `WorldAdapter` contract, security model and
  sandbox contract.
* [docs/authoring-guide.md](docs/authoring-guide.md): step-by-step walkthroughs for a new
  embodied task (pack or task-local `world/world.py`), a new 3D task, a new engine, and model
  agents with auditing.
* [docs/benchmarks.md](docs/benchmarks.md): the verified task matrix, measured amortization of
  all 23 benchmark tasks (`scripts/measure_amortization.py`), the EFE comparison and the parity
  roadmap.
* [docs/rollout-infra.md](docs/rollout-infra.md): the unified `eval` / `rl` rollout kernel,
  VRAM auto-packing, `AsyncGrpoPipeline`, veRL / vLLM / SGLang / LeRobot integration, and live
  multi-engine + `π0.5` + `Qwen3.5-9B` benchmarks.
* [reports/live_model_eval.md](reports/live_model_eval.md): live gpt-6-astra /
  deepseek-v4.1-flash / kimi-k3 runs (75 of 120 requests, 0 leakage findings).

## Development

```bash
uv run pytest                                 # unit tests; live suites skip without bwrap/GPUs
uv run ruff check .
uv run ruff format --check src tests converters
```

Live suites (`tests/integration/`) run on a Linux GPU host with bubblewrap and the provisioned
engine venvs, e.g. `source /mnt/workspace/chamber/env.sh && CHAMBER_TEST_GPU=4
CHAMBER_LIVE_GPU_IDS=4,5 pytest`. The Isaac suites (`test_mind2act_live.py`) also need
`$CHAMBER_ENGINE_VENV_ISAACSIM` and, for the chamber/0.3 Isaac tasks they exercise, their
scene assets on the host (`$CHAMBER_ASSET_ROBODOJO_REPO`, `$CHAMBER_ASSET_MIND2ACT_MINI`,
`$CHAMBER_ASSET_MIND2ACT_DEV`).

## Scope and caveats

* **The Docker track is unit-tested only.** `ChamberDockerEnvironment` and the generated
  Compose files are tested against Harbor's Docker backend, but engine images
  (`ghcr.io/chamber-framework/engine-*`) are not published yet. Every live number so far comes
  from `--env bwrap`, which is dev-only: it shares the host kernel and has no PID namespace.
* **Live model runs are single-run baselines** (n = 1 per configuration). They are not
  multi-seed leaderboard scores. Parity runs (`parity_experiment.json`, ≥ 3 runs, mean ± SEM)
  will follow once Docker or cloud sandboxes are provisioned.
* `clock = "realtime"`, depth capture in the shipped engines, and egress allowlists under bwrap
  are reserved for later versions.
