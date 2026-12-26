# Authoring guide: new Chamber tasks in about 25 lines

> New tasks should use **chamber/0.4** ([spec](chamber-v04-spec.md)): `chamber tasks init`
> scaffolds one with no generated files, `chamber tasks check` lints it (and its staged Harbor
> bundle), `chamber run -p <task>` stages and runs it, and `verify/checks.py` is just
> `def verify(ctx) -> dict[str, float]`. See `benchmarks/` for complete examples. The v0.3
> walkthrough below still applies to the committed `examples/`.

This guide shows how to write a new embodied task (on a benchmark pack or as a task-local
`world/world.py`), a new 3D coding task, a new simulator engine, and how to run model agents on
them. Everything here is Chamber Format v0.3 (`format = "chamber/0.3"`); the normative rules are
in [format-spec.md](format-spec.md).

You write five things: `task.toml`, `instruction.md`, `world/`, `verify/checks.py` and,
optionally, `solution/`. `chamber build` writes the rest (Dockerfiles, Compose file, `test.sh`,
`.chamber/runtime_spec.json`). You never write container plumbing.

Setup (once):

```bash
uv sync
export PATH="$PWD/.tools/bin:$PATH"                 # a docker CLI for lint (no daemon needed)
export DOCKER_CONFIG="$PWD/.tools/docker-config"    # ... and its compose plugin
```

`chamber lint` validates the Compose file with `docker compose config`, which needs the Docker
CLI but not a daemon. Without one, lint reports `chamber/lint-error`.

The loop is always the same:

```bash
uv run chamber init  my-task [--kind world|build] [--engine E] --out examples
#   ... edit the author files ...
uv run chamber build examples/my-task       # re-render generated files + engine_lock
uv run chamber lint  examples/my-task       # must say: 0 finding(s)
uv run chamber run   examples/my-task --env bwrap --agent oracle --jobs-dir jobs   # expect 1.0
uv run chamber run   examples/my-task --env bwrap --agent nop    --jobs-dir jobs   # expect 0.0
uv run chamber view  jobs
```

Re-run `chamber build` after every edit to `task.toml`, `verify/` or `world/`. Lint fails with
`chamber/build-fresh` or `chamber/engine-lock-fresh` otherwise.

---

## Walkthrough 1: a new embodied task (`kind = "world"`) on `mujoco@3.2`

Goal: Meta-World `push-v3` (Sawyer pushes a puck to a goal) on the existing engine. No engine
code is needed, because `MetaWorldAdapter` already handles any Meta-World v3 env.

```bash
uv run chamber init metaworld-push --engine mujoco@3.2 --out examples --no-build
```

`init` scaffolds a DummyWorld-style task with `engine = "mujoco@3.2"`. Then edit four files.

**`task.toml`**: name the world class through its pack, ask for a GPU (EGL rendering), declare
the control surface, set cameras. These are the lines that differ from the scaffold:

```toml
[metadata.chamber.source]
benchmark = "metaworld"
upstream_ref = "metaworld==3.0.0"
task = "MT1/push-v3/0"

[metadata.chamber.embodiment]
robot = "sawyer"
gripper = "parallel_jaw"
arms = 1

[metadata.chamber.resources]
gpus = 1
vram_gb = 2.0
cpus = 4
memory_mb = 8192

[metadata.chamber.verify]
entry = "verify/checks.py"
reward_keys = ["success"]

[metadata.chamber.world]
entry = "pack:metaworld/MetaWorldAdapter"
packs = [{ name = "metaworld", version = "0.1.0" }]   # converters also pin the sha256
max_steps = 500
blind = true
proprio_layout = "metaworld.hand_pos_grip/1"

[metadata.chamber.world.seeds]
allowed = [0]
default = 0

[metadata.chamber.world.observe]
cameras = ["corner", "topview"]
image_hw = [256, 256]

[metadata.chamber.world.controls.ee]     # Meta-World's native action via step / step_chunk
interface = "ee_delta_pose"
convention = "metaworld.xyz_grip.delta/1"

[metadata.chamber.world.tracks.policy]   # policy agents may only send that action
controls = ["ee"]
```

Delete the scaffold's `grid` control (a DummyWorld surface). The convention ids come from the
pack's `pack.toml`; `chamber lint` lists the registered ones when an id is wrong.

**`world/scene.yaml`** (3 lines):

```yaml
env_name: push-v3
benchmark_seed: 0
instruction: "push the puck to the goal marker on the table."
```

**`instruction.md`**: tell the agent what it controls and how. Copy
`examples/metaworld-reach/instruction.md` and change the task sentence. Keep the honest parts:
the step budget, the action format, and that it is not told the score.

**`verify/checks.py`**: grade only the signed record. The Meta-World grader in
`examples/metaworld-reach/verify/checks.py` works unchanged; its core is:

```python
def grade(artifacts: Path) -> tuple[float, str]:
    record, reason = load_verified_record(artifacts)  # HMAC-checked; None if forged
    if record is None:
        return 0.0, reason
    if not record.get("finished"):
        return 0.0, "episode not finished"
    return (1.0 if record["metrics"].get("success") == 1.0 else 0.0), "ok"
```

**Oracle (optional, recommended).** Record a scripted demo with
`scripts/extract_metaworld_demo.py` into `solution/demo_actions.json`, and replay it with the
17-line `solution/solve.sh` from `metaworld-reach`. A replay-verified oracle proves the task can
be solved before any model sees it.

Then build, lint and run:

```bash
uv run chamber build examples/metaworld-push && uv run chamber lint examples/metaworld-push
uv run chamber run examples/metaworld-push --env bwrap --agent oracle --gpu-ids 0
```

For **ManiSkill3**, use `--engine maniskill3@3.0`,
`entry = "pack:maniskill3/ManiSkill3WorldAdapter"` (+ `packs`), and a scene such as
`examples/maniskill3-pick-cube/world/scene.yaml` (any ManiSkill3 env id; `pd_ee_delta_pos`
control). Oracle demos come from `scripts/extract_maniskill3_demo.py`.

If the benchmark needs a checkout or a dataset that lives on the host, never write its host
path into `world/scene.yaml`. Declare it as a scene asset and use its standard mount; the host
says where the bytes are (`$CHAMBER_ASSET_<NAME>` or `$CHAMBER_ASSETS_DIR/<name>/<version>`):

```toml
[[metadata.chamber.world.scene.assets]]
name = "robodojo-repo"
version = "2424484"
format = "repo"
```

```yaml
robodojo_root: /opt/chamber/assets/robodojo-repo/2424484
```

`chamber/no-host-paths` flags any other absolute path in the scene config.

Rules that matter:

* Put success only in the trusted record (`metrics`), never in observation `info` when
  `blind = true`. The agent should not be able to read its score.
* Do not trust anything in `/logs/artifacts` except through `load_verified_record`.
* Keep `[verifier].environment_mode = "separate"` (lint enforces it).

## Walkthrough 1b: a self-contained world in `world/world.py` (no pack, no engine code)

A one-off world does not need a pack. `examples/custom-box-push` is a complete task whose world
class lives in the task itself: a pure-Python planar pusher that must shove a box onto a goal,
on `dummy@0.1`, with zero Chamber changes.

```toml
[metadata.chamber]
format = "chamber/0.3"
kind = "world"
engine = "dummy@0.1"

[metadata.chamber.world]
entry = "world/world.py:BoxPushWorld"     # task-local module, read-only at run time
max_steps = 200
proprio_layout = "chamber.planar.state/1"

[metadata.chamber.world.scene]
config = "world/scene.yaml"               # read by BoxPushWorld.from_config

[metadata.chamber.world.controls.push]    # a core convention: no pack needed
interface = "ee_delta_pose"
convention = "chamber.planar.delta/1"

[metadata.chamber.world.tracks.policy]
controls = ["push"]
```

`world/world.py` implements the five `WorldAdapter` methods (Walkthrough 3, step 1) plus a
`from_config(config, *, seed, max_steps, blind, artifacts_dir)` classmethod, using only
`chamber.runtime.world` and `chamber.runtime.png`. The world imports it as
`chamber_task_world.world` from the read-only `world/` mount without touching `sys.path`; helper
modules next to it import relatively (`from . import physics`). `chamber/entry-valid` checks
that the file defines the class. The oracle (`solution/solve.sh`) reads the camera image, routes
the pusher around the box and pushes it onto the goal; it scores 1.0 on every seed and nop 0.0.

## Walkthrough 2: a new 3D physical coding task (`kind = "build"`) on `blender@4.2`

```bash
uv run chamber init box-build --kind build --engine blender@4.2 --out examples
```

This produces a working task out of the box: the agent must model a coloured box and save
`box.blend` + `box.stl` in `/app/output`. The scaffold passes lint with 0 findings, and on 5090b
the oracle scores 1.0 on all 7 reward keys while nop scores 0.0
(`tests/integration/test_blender_live.py::test_fresh_init_build_task_runs_oracle_and_nop`).

To turn it into your own task, edit:

* **`world/spec.yaml`**: the numbers the agent must meet and the tolerances. The agent reads it
  read-only at `$CHAMBER_TASK_WORLD_DIR/spec.yaml`; the verifier reads the same file.
* **`task.toml`**: `deliverables = [...]` and `reward_keys = [...]`. Keep
  `artifacts = ["/app/output/"]` so Harbor carries the deliverables to the separate verifier.
* **`verify/checks.py`**: re-measure the deliverables with `BuildVerifier`:

```python
from chamber.engines.blender import geometry as g
from chamber.engines.blender.verify import BuildVerifier, dumped_meshes, tol_score


def main() -> None:
    with BuildVerifier() as v:  # always writes a complete reward.json
        spec = v.spec()  # world/spec.yaml
        dump = v.blend("box.blend")  # opened in the verifier's own Blender, scripts off
        mesh = dumped_meshes(dump)["Box"]
        rep = g.inspect_mesh(mesh)  # watertight, extents, volume, bbox
        v.score(
            "dims_score",
            min(
                tol_score(e, spec["tolerance"]["size"])
                for e in [a - b for a, b in zip(rep["extents"], spec["box"]["size"])]
            ),
        )
        v.render(v.deliverable("box.blend"), views=6, turntable_mp4=False)  # -> render_score
```

* **`solution/solve.sh`**: a parametric oracle that reads the spec and builds the object with
  `blender -b --factory-startup --python ...`.

Bigger examples: `benchmarks/chamber-blender/bracket-build` (an L-bracket with holes: watertightness,
wall thickness, volume, hole clearance) and `benchmarks/chamber-blender/scene-stack` (a 3-tier block
tower: contacts, interpenetration, centre-of-mass stability).

Rules that matter:

* Grade from the deliverables only. The verifier ignores any `reward.json` or renders the agent
  wrote, and the host wipes `/logs/verifier` before the verifier starts.
* Treat `.blend` files as untrusted input. `BuildVerifier.blend()` loads them with auto-run
  scripts disabled.
* Make every sub-score continuous where possible (`tol_score`), and let `success` be "all
  sub-scores are 1.0".

## Walkthrough 3: onboard a new simulator engine

You need an engine only for a new simulator. A new benchmark on an existing simulator only needs
an adapter class: Meta-World on `mujoco@3.2` changed 0 lines of Chamber core
([benchmarks.md](benchmarks.md)).

**1. Write a `WorldAdapter`** (5 methods; `src/chamber/runtime/world.py`):

```python
from chamber.runtime.world import (
    Action,
    EpisodeRecord,
    Observation,
    ObserveRequest,
    WorldSpec,
    resolve_artifacts_dir,
    write_episode_record,
)


class MySimAdapter:
    def spec(self) -> WorldSpec: ...  # world_id, task_text, cameras, tools, max_steps, blind
    def reset(self, seed: int) -> Observation: ...
    def observe(
        self, req: ObserveRequest | None = None
    ) -> Observation: ...  # MUST NOT advance time
    def act(self, action: Action) -> Observation: ...  # apply, then step += 1
    def finish(self) -> EpisodeRecord:  # idempotent
        record = EpisodeRecord(
            world_id=...,
            seed=...,
            total_steps=...,
            sim_time_s=...,
            finished=True,
            metrics={"success": 1.0 if ok else 0.0},
        )
        write_episode_record(resolve_artifacts_dir(), record)  # signs it automatically
        return record
```

Images go in `Observation.images_png_b64` as base64 PNG (`chamber.sdk.png` has a stdlib
encoder). Declare action tools in `WorldSpec.tools` with JSON Schemas. They become MCP tools for
VLM agents. For any control-vector simulator (MuJoCo, SAPIEN, Isaac Sim, ...), subclass
`chamber.sdk.VectorControlWorld` instead (the engine-neutral base; `MujocoWorldAdapter` is its
chamber/0.2 name; it implements the five methods; you provide `_setup`, `_load`, `_control`, `_frames`,
`_proprio`, `_metrics`, `world_id`, `task_text` and `control_dt`; see `packs/chamber-metaworld/src/chamber_metaworld/adapter.py`, 171 lines).

**2. Put the adapter in a runtime pack** (`packs/chamber-mysim/`): `pyproject.toml`
(`name = "chamber-mysim"`, `version = "0.1.0"`, entry point
`[project.entry-points."chamber.packs"] mysim = "chamber_mysim"`), the adapter in
`src/chamber_mysim/adapter.py` and a declarative `src/chamber_mysim/pack.toml`
(`name`, `version`, `package` = `chamber_<name>`, `engine`, `[adapters]`, and the pack's
conventions as `[[conventions.action_spaces]]` / `[[conventions.proprio_layouts]]` records with
`id`, `interface`, `tool` and `description`). Packs import only simulator-generic core code
(`chamber.engines.mujoco.base`, `chamber.runtime.*`). The task names the adapter as
`entry = "pack:mysim/MySimAdapter"` with `packs = [{ name = "mysim", version = "0.1.0" }]`.
`packs/chamber-maniskill3` is a complete reference.

**3. Describe the engine in a TOML manifest** (no Chamber change): put `mysim@1.0.toml` in a dir
on `$CHAMBER_ENGINE_PATH` (or in `src/chamber/engines/manifests/` for a built-in engine):

```toml
id = "mysim@1.0"                  # or "mysim@1.0+cuda12" for a build flavor
kinds = ["world"]

[locked]                          # enters every task's engine_lock
image = "ghcr.io/chamber-framework/engine-mysim:1.0"   # Docker track
task_world = true                 # mount world/ read-only and pass CHAMBER_WORLD_CONFIG
gl_backends = ["vulkan"]          # chamber.runtime.gl: mujoco | vulkan | kit | none | module:function
main_thread = false               # true: the adapter stays on the main thread (Kit)
python = "3.12"

[host]                            # bwrap launch knobs, never locked
venv = "mysim"                    # <Chamber venv parent>/mysim or $CHAMBER_ENGINE_VENV_MYSIM
```

Without `world_command`, the world runs `python -m chamber.runtime.world_main --gl vulkan`
(the generic lifecycle: claim the record secret, set up headless rendering, load the adapter,
serve it, close it). `chamber engines list --sources` shows where each engine came from.

**4. Provision the bwrap venv** (Python + simulator + `pip install --no-deps` Chamber and the
pack); see `scripts/provision_maniskill3_venv.sh`. Engine venvs install Chamber without dependencies and
never import Harbor.

An existing interpreter you may not modify (for example Isaac Sim's Python 3.11 conda env
under a `0700` `/root`) works too: set `chamber_pythonpath=True` (Chamber's pure-Python source
and the task's pack go on the world's `PYTHONPATH`), and if the app must own the main thread, set
`main_thread = true` (served with `chamber.runtime.server.serve_main_thread`). `isaacsim@5.1` on 5090b is configured like this:

```bash
export CHAMBER_ENGINE_VENV_ISAACSIM=/root/miniconda3/envs/RoboDojo
# Engine env dependencies: the conda env's editable IsaacLab / cuRobo installs live in the
# RoboDojo checkout, plus Kit's registry cache (both staged by root under the 0700 /root).
export CHAMBER_ENGINE_EXTRA_RO_ISAACSIM=/root/robodojo_xjb/RoboDojo:/root/.local/share/ov/data/exts
export CHAMBER_ENGINE_OVERLAYS_ISAACSIM=/opt/chamber/assets/robodojo-repo/2424484/eval_result
export CHAMBER_ENGINE_CACHE_ISAACSIM=/mnt/workspace/chamber/cache/isaacsim51-kit  # prewarmed Kit cache
# The tasks' read-only scene assets (host side only; task configs name /opt/chamber/assets/...).
export CHAMBER_ASSET_ROBODOJO_REPO=/root/robodojo_xjb/RoboDojo
export CHAMBER_ASSET_MIND2ACT_MINI=/mnt/workspace/chamber/assets/mind2act-mini
export CHAMBER_ASSET_MIND2ACT_DEV=/mnt/workspace/chamber/envs/isaacsim51-overlay/site-packages
```

**A second benchmark on the same engine** needs no new engine. Mind2Act World joined
`isaacsim@5.1` (already serving RoboDojo) with one adapter file (since M9.1 its own pack) and
two convention entries:

1. Install the benchmark's pure-Python package without dependencies into a read-only overlay
   instead of the engine env (`uv pip install --no-deps --target
   /mnt/workspace/chamber/envs/isaacsim51-overlay/site-packages mind2act_dev-1.0.7-py3-none-any.whl`)
   and download only the assets the task needs (`shared-common` + `mini-PR1`, 0.58 GB on disk).
2. Write the adapter (now `packs/chamber-mind2act/src/chamber_mind2act/adapter.py`): subclass
   `VectorControlWorld` (then named `MujocoWorldAdapter`), build the benchmark's own episode objects in `_setup`, map one control
   step to one benchmark control row, and grade with the benchmark's own scorer in `_metrics`.
   Extra tools (Mind2Act's `move_eef` / `wait_steps` / `give_up`) are more `ToolSpec`s plus a
   `_controls` override that expands each call into control rows, so they share the step
   budget and the signed record with `step_chunk`.
3. Define the action/proprio conventions in the pack's `pack.toml`; the raw `PolicyIO` that
   lets `--agent policy` drive the task is derived from the action space (no core change).
4. Declare the tool surfaces as `world.controls` (a `primitive` one for `move_eef` & co. and a
   `joint_pos` one for joint chunks), select them per track with `tracks.<track>.controls`,
   declare the wheel overlay and the assets as scene assets, and record a
   low-level demo from the high-level oracle (`scripts/extract_mind2act_demo.py` turns the
   world's `applied_actions.json` into `solution/demo_actions.json` for
   `--policy-model replay:`).

**5. Add tests and two example tasks**: unit tests for the adapter's time invariants
(`tests/unit/test_maniskill3_engine.py` is a template), then an oracle 1.0 / nop 0.0 run under
`--env bwrap`.

## Walkthrough 4: run model agents and audit the trajectories

**Embodied (`kind = "world"`)**: `chamber.agents.vlm:EmbodiedVLMAgent` runs a multimodal tool
loop over the world's MCP tools, with a bounded image context.

```bash
export MY_KEY=...   # never commit or print it
uv run chamber run examples/metaworld-reach --env bwrap \
  --agent chamber.agents.vlm:EmbodiedVLMAgent --model gpt-6-astra \
  --ak backend=openai --ak api_key_env=MY_KEY --ak base_url=https://.../v1 \
  --ak max_turns=8 --ak max_images_in_context=4 --jobs-dir jobs/vlm
```

**VLA / WAM policy servers (`kind = "world"`)**: `--agent policy`
(`chamber.agents.policy_agent:PolicyServerAgent`) runs on the host and calls a policy server
once per action chunk; each chunk is one `environment.exec()` that steps the world and returns
the new observation. The sandbox stays `no-network`, and the URL and API key stay on the host.
The trial runs on the `policy` track (the world enforces `[metadata.chamber.world.tracks.policy]`
and signs `track = "policy"` into the record). `PolicyIO` is picked by the task's
`action_space` plus `--policy-family` (`raw`, or `openpi_libero` for OpenPI's LIBERO models).

```bash
export POLICY_KEY=...   # optional; sent as `Authorization: Bearer` (http) / `Api-Key` (openpi)
uv run chamber run examples/libero-spatial-0 --env bwrap --agent policy \
  --policy-url ws://gpu-host:8000 --policy-protocol openpi --policy-family openpi_libero \
  --policy-api-key-env POLICY_KEY --policy-max-chunks 60 --jobs-dir jobs/policy
```

The generic `http` protocol POSTs `{"protocol": "chamber.policy/1", "observation": ...,
"instruction": ..., "action_space": ...}` and expects `{"actions": [[...]],
"predicted_frames"?: [...]}`. Predicted frames (WAM) land in the trial's
`agent/policy_trajectory.json` and `agent/policy_frames/`, marked `graded: false,
trusted: false`: they are a visualization and never used for scoring.

**Managed policy hosting (Mode 2)**: instead of `--policy-url`, pass `--policy-model` (built-in
server) or `--policy-serve-cmd` (any server) and Chamber starts the policy server itself, once
per `chamber run`, and stops it after the last trial. All trials of the job share it, so the
model loads once. It runs on the host (never in a trial sandbox), binds `127.0.0.1:<ephemeral
port>`, and requires a per-job random bearer token that stays in the Chamber process and the
server's environment: it is not in the job config, any sandbox, or the job dir. The task format
does not change; Mode 2 is a `chamber run` option only.

```bash
# Replay demos (no GPU). A manifest maps each task's instruction to its demo, so one server
# covers several tasks: {"episodes": {"<instruction>": "<demo_actions.json>", ...}}
uv run chamber run examples/libero-spatial-0 examples/libero-spatial-1 --agent policy \
  --policy-model replay:libero_replay.json --gpu-ids 0,7 --n-concurrent 2

# A PyTorch policy factory in its own venv, sharing one GPU with the simulation.
uv run chamber run examples/libero-spatial-0 --agent policy --gpu-ids 0 \
  --policy-model torch:scripts/torch_replay_policy.py:make_policy \
  --policy-python /path/to/torch-venv/bin/python --policy-vram-gb 4.0 \
  --policy-model-arg demo=$PWD/examples/libero-spatial-0/solution/demo_actions.json

# Any server (here OpenPI's, run from an openpi checkout): {host} {port} {token}
# placeholders, or $CHAMBER_POLICY_HOST/PORT/TOKEN in its environment.
uv run chamber run examples/libero-spatial-0 --agent policy --policy-protocol openpi \
  --policy-family openpi_libero --policy-serve-cmd 'uv run scripts/serve_policy.py --port {port}'
```

* `--policy-model`: `replay:<file>`, `torch:<module:callable>` / `torch:<file.py:callable>`
  (called as `factory(device=..., **model_args)`; the result needs `act(body)`), or
  `hf:<repo_id>` (LeRobot pretrained policies; needs `lerobot` + `huggingface_hub` in the policy
  python, honors `HF_HOME` and `HF_HUB_OFFLINE=1`). The built-in server
  (`python -m chamber.agents.policy_server_runner`, stdlib-only) serves `GET /health`, and
  `POST /act` / `POST /reset` with `Authorization: Bearer <token>` (401 otherwise). With
  `--policy-python` it runs by file path in that interpreter, without Chamber's site-packages.
* `--policy-serve-cmd`: the command must serve the policy on `{port}` and answer
  `GET /health` (`--policy-health-path`; `/healthz` for `openpi`) once it is ready. For `http`
  the agent POSTs to `/act`. `{token}` puts the token on the command line, where other local
  users can see it in `ps`; prefer reading `$CHAMBER_POLICY_TOKEN`.
* GPUs: `--policy-gpus` (default 1; 0 for `replay:`) and `--policy-vram-gb` (default 8.0) are
  leased from the job's GPU pool before the server starts (`role = "policy"`, a job-scoped
  lease). Shared placement deducts that VRAM right away, so trials admitted while the model is
  still loading already see it as used; a trial that fits on what is left runs on the same GPU.
  `--policy-exclusive-gpu` gives the policy whole GPUs and trials use the others; the default
  picks shared when policy + largest trial VRAM fit on one GPU, else exclusive if the pool has
  spare GPUs. The server sees only its leased GPUs (`CUDA_VISIBLE_DEVICES` by UUID).
* Readiness: Chamber polls the health URL for up to `--policy-ready-timeout` seconds (default
  180) and fails at once, with the end of the server log, if the server exits first.
* Teardown: SIGTERM to the server's process group, SIGKILL after 10 s, a check that no process
  of the group is left, then the GPU lease is released (before `chamber-gpu-scheduler.json` is
  written). `<job_dir>/chamber-policy-host.json` records the command (token redacted), pid,
  GPU lease, startup / teardown time and exit code; the server log is
  `<job_dir>/chamber-policy-host.log`.
* `--policy-url` together with `--policy-model` / `--policy-serve-cmd` is an error.

**3D coding (`kind = "build"`)**: `chamber.agents.build_agent:ChamberBuildAgent` gives the model
`read_file`, `write_file`, `run_command` and `finish`, all executed inside the sandbox through
`environment.exec()`. It writes `build_trajectory.json`.

```bash
uv run chamber run -p benchmarks/chamber-blender/scene-stack --env bwrap \
  --agent chamber.agents.build_agent:ChamberBuildAgent --model deepseek-v4.1-flash \
  --ak api_key_env=MY_KEY --ak base_url=https://.../v1 --ak max_turns=10 --jobs-dir jobs/build
```

Reasoning models that accept tools only on `/responses` need
`--ak 'backend_kwargs={"api": "responses", "reasoning_effort": "medium"}'`.

**Cap spending.** Set `CHAMBER_VLM_REQUEST_LEDGER=/path/ledger.jsonl` and
`CHAMBER_VLM_REQUEST_CAP=120`. Every HTTP request, retries included, is counted across processes
and jobs. Once the cap is reached, the next request raises `VLMBudgetExceededError` instead of
being sent.

**Audit.** Before you publish numbers, check that no secret, oracle material or hidden metric
reached the model:

```bash
uv run python scripts/audit_trajectories.py jobs/vlm jobs/build \
  --secret-env MY_KEY --ledger /path/ledger.jsonl --max-api-calls 120 --strict
```

The auditor checks for the key value, oracle files, and hidden metrics in model context. It also
checks the image budget, PNG validity, signed records and the request count. See
[../reports/live_model_eval.md](../reports/live_model_eval.md) for a full audited run.

### Running on a BLSC cloud GPU VM (`--env blsc`)

When you have no local Docker daemon or GPU, `--env blsc` provisions one **PostPaid** GPU ECS VM
on Beijing Supercomputing Center AI Cloud (`ai.blsc.cn`, OpenAPI 3.0), bootstraps Docker +
Chamber, runs the entire job under `--env docker`, pulls `jobs/<job_name>` back locally, and
deletes the VM in `finally` / `SIGINT` / `atexit`.

```bash
export BLSC_ACCESS_KEY="..."
export BLSC_SECRET_KEY="..."

# Read-only discovery & dry-run quote (0 cost, creates nothing)
uv run chamber cloud blsc zones
uv run chamber cloud blsc gpus --zone cn-zhongwei-b
uv run chamber cloud blsc price --zone cn-zhongwei-b --model ecs.sl-gpu.rtx4090.10c32g.1c24g
uv run chamber run examples/dummy-reach --env blsc --blsc-model 4090 --blsc-dry-run

# Full run (guarded by --blsc-max-hourly-cny and --blsc-max-minutes; deletes VM on exit)
uv run chamber run examples/dummy-reach --env blsc --agent oracle --blsc-model 4090 \
  --blsc-max-hourly-cny 10.0 --blsc-max-minutes 60

# Inspect / clean up any orphaned chamber-* instances
uv run chamber cloud blsc list
uv run chamber cloud blsc cleanup          # dry-run preview; add --yes to delete
```

Billing guards: `PrePaid` is refused by default; `InquiryPriceRunInstances` runs before creation
and aborts above `--blsc-max-hourly-cny`; active VM UUIDs are written to
`~/.chamber/blsc_active.json` immediately on creation and cleared on confirmed deletion; AK, SK
and ephemeral SSH passwords are never written to `chamber-blsc-host.json` or logs.

## Checklist before you open a PR

- [ ] `chamber build` then `chamber lint` reports 0 findings.
- [ ] Oracle scores 1.0 and nop scores 0.0 under `--env bwrap`.
- [ ] `blind = true` for world tasks, and the grader reads only signed records or re-measured
      deliverables.
- [ ] `instruction.md` states the budget and the interface, and says the score is hidden.
- [ ] No secrets, absolute host paths or large binaries in the task directory: host data is a
      scene asset at `/opt/chamber/assets/<name>/<version>` (`chamber/no-host-paths`).
- [ ] Packs are pinned in `world.packs` (with `sha256` when generated by a converter).
