# Wave-1A: capability-driven engines, and four engines onboarded as external packs

Wave-1A added one declarative capability table (`EngineCapabilities`), three additive schema
refinements, and four small `chamber.sdk` protocols. Four new engines then went in as
standalone packs that each ship their own engine manifest: Genesis, MuJoCo Warp, Sculta and
Bob. Chamber core names none of them. All 16 existing `engine_lock`s are byte-identical.

## 1. What changed in `src/chamber/{spec,sdk}`

### `chamber.spec.engines.EngineCapabilities` (the `[capabilities]` manifest table)

Modelled on Harbor's `EnvironmentCapabilities` / `EnvironmentResourceCapabilities`: a frozen
pydantic model of typed flags, read by consumers instead of engine ids.

| field | values (default) | consumer |
|---|---|---|
| `paradigm` | `interactive_world` / `artifact_build` / `hybrid` (derived from `kinds`) | preflight, lint, kind routing |
| `parallelism`, `max_envs` | `single_env` / `vectorized`, `max_envs >= 1` (`single_env`, 1) | RL pool packing (`envs_per_process`) |
| `warm_reset` | bool (False) | RL pool: reuse a warm process across episodes |
| `prewarm_jit` | bool (False) | `chamber.sdk.prewarm_engine` |
| `headless_gl` | `none` / `egl` / `vulkan` / `rtx` / `osmesa` (`none`) | host GL provisioning |
| `transport` | `http` / `unix_socket` / `cli` / `mcp_native` (`http`) | how Chamber reaches the engine |
| `typical_vram_gb` | float >= 0 (0.0) | VRAM-aware packing |
| `deterministic_seed` | bool (True) | reproducibility checks |

Validation: `max_envs > 1` needs `vectorized`, and `paradigm` must serve exactly the
manifest's `kinds`. The table is optional and lives outside `[locked]`, so it never reaches
the `RuntimeSpec`. A unit test lowers a task with two profiles that differ only in
capabilities and gets the same canonical JSON. The five built-in manifests gained a
`[capabilities]` table; their locks did not move.

### Additive schema refinements (`chamber.spec.schema`)

A small `_Additive` base class drops "added later" fields from every pydantic dump while
they hold their default. Unused fields are therefore absent from the canonical JSON, the
world config and the lock, and `runtime_spec.py` needed no special cases.

* `EmbodimentSpec.base` / `torso` / `dof` (mobile manipulators, humanoids).
* `ObserveSpec.camera_hw = {camera: (h, w)}` with `ObserveSpec.hw(camera)`. Unknown cameras
  and non-positive sizes are rejected. `WorldConfig.hw()` and `VectorControlWorld.spec()`
  honour it.
* `VerifySpec.stages`: ordered subgoal keys. They must be unique and each must be one of
  `reward_keys` (enforced by the schema, so `chamber/meta-valid` reports violations).
  `chamber build` exports them to the verifier as `$CHAMBER_VERIFY_STAGES`
  (`chamber.spec.wire.STAGES_ENV`), so graders read the list instead of hard-coding it. This
  addresses RoboCasa feedback #2: the stage list appeared in three places.
* All three are chamber/0.3-only, through the existing `uses_v03_fields` checks.

### `chamber.sdk` protocols (Harbor-free, import only `chamber.spec`)

* `batched_world.BatchedWorldAdapter`: `num_envs`, `reset_batch(seeds)` (`None` = keep
  that env), `step_batch(actions)` (`None` = not driven), `observe_batch()`,
  `is_success_batch()`, `metrics_batch()`, `close()`. The static description reuses the
  `VectorControlWorld` vocabulary (`action_dim`, `control_dt`, ...).
  * `BatchedToSingleView(VectorControlWorld)`: env `i` of a batch as a full `WorldAdapter`
    (step budget, `step_chunk`, keyframes, signed record). A pack's eval world entry is a
    two-line subclass (`batched_world = MyBatchedAdapter`).
  * `SingleToBatchedBridge`: N single-env `VectorControlWorld`s behind the batched API.
* `lifecycle.EngineLifecycle.prewarm()` plus `prewarm_engine(engine, capabilities)`. It runs
  only when the manifest declares `prewarm_jit`, and raises if the manifest declares
  `prewarm_jit` but the engine has no `prewarm()`.
* `build_tool.BuildEngineTool` (`engine_id`, `transport`, `available()`, `build(request)`),
  with `BuildRequest` / `BuildResult` and the `ExternalBuildTool` base class. The base
  handles timing, output collection, mesh re-checks and an explicit pure-Python `reference`
  stand-in (`backend = "reference"`). `run_cli` covers `cli` engines. `call_mcp_tool` is a
  minimal stdio JSON-RPC client (`initialize`, `initialized`, `tools/call`) for
  `mcp_native` engines.
* `mesh`: stdlib-only STL read/write, plus checks for watertightness, winding consistency,
  components, genus and volume. Build verifiers vendor it verbatim, so a `python:3.12-slim`
  verifier image needs nothing else.

`format/build.py` gained 2 lines (the stages env var). `format/lint.py` is unchanged. No
new lint rule was added, because `test_lint.py` pins the exact rule set.

## 2. Four engines, zero core references

| pack | engine (manifest in the pack) | capabilities | protocol | example |
|---|---|---|---|---|
| `packs/chamber-genesis` | `genesis@0.2` | world, vectorized ×64, warm_reset, prewarm_jit, vulkan, 6 GB | `GenesisBatchedWorldAdapter` + `GenesisPushWorld` view | `genesis-deformable-push` (`verify.stages = ["contact", "at_goal"]`) |
| `packs/chamber-mjwarp` | `mjwarp@0.1` | world, vectorized ×128, warm_reset, prewarm_jit, egl, 4 GB | `MJWarpHumanoidAdapter` (+ `prewarm()`) + `MJWarpG1BalanceWorld` | `mjwarp-g1-balance` (`base = "biped"`, `dof = 29`, `camera_hw`) |
| `packs/chamber-sculta` | `sculta@0.1` | artifact_build, `mcp_native`, no GL, 0 GB | `ScultaBuildTool` (MCP `eval` or `sculta eval --strict`) | `sculta-mcp-gear` (`build.inputs` gear spec, watertight / genus / dimension / tooth-count verifier) |
| `packs/chamber-bob` | `bob@0.1` | artifact_build, `cli`, no GL, 0 GB | `BobBuildTool` (`bob eval --json --out --render`) | `bob-rattle-scene` (`build.inputs` brief, `build.media` render, mesh + image verifier) |

Each pack declares `[project.entry-points."chamber.engines"] <name> = "chamber_<name>.engine"`
and `[project.entry-points."chamber.packs"] <name> = "chamber_<name>"`. Each pack imports
only `chamber.sdk.*` from Chamber (tested). Each example has a converter
(`converters/<name>.py`, its own `python -m converters.<name>` entry point) and templates
under `converters/templates/<name>/`. Re-running a converter reproduces the committed
example byte for byte. All four examples report `chamber build`: up to date, and
`chamber lint`: 0 findings, with Docker compose checks included.

Grep proof (case-sensitive, as requested; a case-insensitive scan of `*.py` / `*.toml` is
also a unit test):

```
$ grep -rnE "genesis|mjwarp|sculta|\bbob\b" src/chamber/
$ echo $?
1
```

The five pre-existing `genesis@0.2` mentions in the `chamber.spec.engines` docstring
(hypothetical manifest examples) were renamed to `newsim@0.2`.

## 3. Why Wave-2 needs 0 lines of core edits

Every axis along which Newton, MotrixSim, CadQuery, BlenderGym and RoboTwin 2.0 differ is now
a typed field or a protocol, never a branch:

* **Newton** (GPU, Warp-based, vectorized): a pack with `newton@x.toml` declaring
  `vectorized` / `max_envs` / `prewarm_jit` / `headless_gl`, and a `BatchedWorldAdapter`
  plus a two-line `BatchedToSingleView` subclass. This is the same shape as `chamber-mjwarp`.
* **MotrixSim** (single-env or batched CPU/GPU sim): same as Genesis or MuJoCo Warp, or a
  plain `VectorControlWorld` with `single_env`. `SingleToBatchedBridge` still feeds it to a
  batched RL pool.
* **CadQuery** (Python CAD, `artifact_build`): a `BuildEngineTool` (`transport = "cli"`,
  running the venv's Python) and a verifier that vendors `chamber.sdk.mesh`. This is the
  same shape as `chamber-bob`.
* **BlenderGym** (Blender scene-editing benchmark): a build pack on the existing
  `blender@4.2` engine, or its own flavor manifest, using `build.inputs` / `build.media` /
  `verify.judge` (already in the format).
* **RoboTwin 2.0** (bimanual, SAPIEN): a world pack. `embodiment.arms = 2`, per-camera
  `camera_hw`, and `verify.stages` for its multi-step tasks are all expressible now.

What core still owns, and what a new engine therefore never touches: lowering, locks,
signing, the world server, compose rendering and lint. None of them read an engine id.

## 4. Verification

* `ruff check` and `ruff format --check` on every touched or new path: clean.
* `pytest tests/unit/test_layering.py tests/unit/test_harbor_contract.py
  tests/unit/test_capabilities_and_wave1.py tests/unit/test_packs.py
  tests/unit/test_format_v02.py tests/unit/test_format_v03.py tests/unit/test_lint.py`:
  all pass (297 tests, 71 of them new).
* All 16 existing examples: canonical `RuntimeSpec` JSON compared before and after the
  change, byte-identical, and every `engine_lock` equals the committed one.
* End-to-end without a GPU:
  * Genesis: scripted oracle → signed record → stdlib verifier (`python -S`) gives
    `{contact, at_goal, success} = 1.0`. A do-nothing episode scores 0.0.
  * MuJoCo Warp: a PD oracle gives `success = 1.0`. A tampered record scores 0.0.
  * Sculta and Bob: `solve.sh` then the verifier gives every key 1.0. Missing deliverables
    score 0.0, and a 16-tooth gear fails `teeth_score`.
  * The Sculta MCP path and the Bob CLI path ran against stub binaries.

## 5. Not verified, and known follow-ups

* **No real engine ran.** `genesis`, `mujoco_warp`, `sculta` and `bob` are not installed on
  this macOS host. The real backends (`GenesisPhysics`, `WarpHumanoidPhysics`) are written
  against the published APIs but were never executed. The CI path runs the deterministic
  reference physics, and each signed record names its backend (`physics_backend`).
* **Assumed CLI and MCP shapes.** The Sculta and Bob argv / MCP shapes come from their
  public documentation (Sculta 0.4.x, current Bob README), not from running the tools. The
  engine ids keep the requested `sculta@0.1` / `bob@0.1`, and the images
  (`ghcr.io/chamber-framework/engine-{genesis,mjwarp,sculta,bob}`) are not published.
* **Unpinned store asset.** `mjwarp-g1-balance` declares the store asset `mujoco-menagerie`
  at version `unitree_g1-29dof`. Pin a real Menagerie commit when the image is built.
* **Closed-world tests outside this boundary now fail.** They assert fixed sets, and adding
  examples or engine entry points breaks them (RoboCasa feedback #4):
  * `test_converters.py`: 15 failures (example count, `REGISTRY` parity).
  * `test_docs.py::test_benchmarks_doc_matches_measured_amortization`: `docs/benchmarks.md`
    lacks the four new tasks.
  * `test_engine_manifests.py::test_builtin_manifests_are_the_registry` and
    `::test_engine_path_adds_engines_and_never_redefines`: both assert that the live
    registry is exactly the five built-ins, which is false once any pack installs a
    `chamber.engines` entry point.

  The fix belongs to the owners of `converters/__init__.py`, `docs/benchmarks.md` and that
  test: filter to `MANIFEST_DIR` sources, or discover examples instead of counting them.
