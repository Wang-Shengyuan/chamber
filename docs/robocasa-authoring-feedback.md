# RoboCasa as an external pack: authoring feedback on Chamber Format v0.3

What happened when RoboCasa (robosuite / MuJoCo, PandaOmron mobile manipulator, long-horizon
composite kitchen tasks with articulated fixtures) was onboarded with the external author
workflow, without changing any file under `src/chamber/`, `converters/__init__.py`,
`converters/__main__.py`, `pyproject.toml` or `scripts/`.

## What was built

| piece | path |
|---|---|
| runtime pack | `packs/chamber-robocasa/` (`RoboCasaWorldAdapter`, 2 conventions) |
| converter | `converters/robocasa.py` + `converters/templates/robocasa/` (4 templates) |
| tasks | `examples/robocasa-microwave-thawing` (5 stages), `examples/robocasa-prepare-coffee` (3 stages) |
| tests | `tests/unit/test_robocasa_pack.py` (fake kitchen; one live test skipped without `robocasa`) |

Both tasks pass `chamber build` and `chamber lint` with 0 findings. Upstream names were taken
from RoboCasa's source at commit `8471065` (robocasa 1.0.1): `create_env`, `env.fixture_refs`,
`OU.check_obj_grasped`, `OU.obj_inside_of`, `OU.gripper_obj_far`,
`Fixture.get_joint_state` / `door_joint_names`, `Microwave.get_state()["turned_on"]`,
`CoffeeMachine.check_receptacle_placement_for_pouring`, and the 12-d action order of
`env_utils.convert_action`.

**Not verified:** nothing ran against a real RoboCasa env. macOS has no RoboCasa install and no
kitchen assets. The live test (`test_live_robocasa_env`) is written but skipped. The
`robot0_base_*` proprio keys and the meaning of the `control_mode` dim come from robosuite
1.5 conventions and were not checked here.

The brief suggested a `PnPCounterToCab` task with a `cabinet_opened` stage. RoboCasa's own
cabinet tasks open the door at reset (`PrepareCoffee._setup_scene` calls `cab.open_door`), so
a `cabinet_opened` stage would be free credit. `MicrowaveThawing` was chosen instead because
its door starts closed (`microwave.close_door`), which makes the articulation a real stage
(open, place, close, press start).

## Friction points, by severity

### 1. Engine version: the lock names a stack that cannot run RoboCasa (blocker for real runs)

RoboCasa 1.0.1 asserts `mujoco.__version__ == "3.3.1"` at import and needs robosuite >= 1.5.
The only MuJoCo engine is `mujoco@3.2` (image `engine-mujoco:3.2`, LIBERO's robosuite 1.4.0
venv). There are two ways to get a `mujoco@3.3` engine without touching core, and both are worse:

* **An out-of-tree manifest on `$CHAMBER_ENGINE_PATH`.** `chamber build` / `lint` would then
  depend on an environment variable, and every repo test that lowers all examples would fail
  without it.
* **Keeping the pack's `engine = "mujoco@3.2"`.** `pack.toml` holds one scalar `engine`, and
  `test_every_example_adapter_belongs_to_a_pack_or_core` requires `pack.engine ==
  task.engine`.

The pack therefore declares `mujoco@3.2`, and real runs swap the venv with the unlocked host
knob `CHAMBER_ENGINE_VENV_MUJOCO`. **The `engine_lock` claims an image and Python stack that
differ from the ones that actually run.** This is the largest reproducibility hole found.

*Proposal:* pack-declared engine flavors (`mujoco@3.3+robocasa`) shipped with the pack, or a
`[requirements]` table in `pack.toml` (e.g. `mujoco = "==3.3.1"`, `robosuite = ">=1.5"`). The
table would enter the lock and the world would check it at start-up. `pack.toml` should also
allow a list of engines.

### 2. No schema for multi-stage / subgoal rewards

`verify.reward_keys` is a flat list. Nothing declares the following:

* which keys are ordered subgoals and which is the final verdict;
* how `progress` aggregates the subgoals;
* which key is the headline score.

The stages therefore live in the pack-private `world/scene.yaml` (`stages:`). The same key list
then appears in 3 places: `task.toml` `reward_keys`, scene `stages`, and `verify/checks.py`
`STAGE_KEYS`. Only the converter and a pack test keep them consistent. Lint cannot catch a
drift, and the generated `test.sh` zero-fill only knows the flat list.

*Proposal:* `[[metadata.chamber.verify.stages]]` (`key`, `order`, `description`) plus
`primary = "success"` and `aggregate = "ordered_prefix"`. Add a lint rule that every stage key
is in `reward_keys` and that the grader writes all of them.

### 3. The shared grader template is hard-wired to `{"success": ...}`

`common/record_checks.py.tmpl` writes only `success`. A multi-key grader had to fork the whole
100-line template, including the stdlib HMAC fallback copy of `load_verified_record`. That
makes a third copy of security-relevant code (core, the common template, this template).

*Proposal:* give the common template a `reward_keys` / `rewards_expr` parameter, or always
ship `chamber.runtime.signing` into verifier images so graders never inline HMAC code.

### 4. Converters and examples are a closed world (10 existing tests break)

* `converters.REGISTRY` is a hard-coded dict in `converters/__init__.py`, with no
  entry-point discovery. `python -m converters robocasa` is impossible, so the converter
  ships its own `python -m converters.robocasa`.
* The repo-wide tests enumerate `examples/` and assert closed counts, so adding any
  external example fails 10 tests that the author cannot fix without editing core-owned
  files:
  * `test_converters.py`: `len(ALL_EXAMPLES) == 12`, `converters.ALL == EXAMPLE_TASKS`,
    golden parity via `REGISTRY`, and `test_cli_all`.
  * `test_docs.py::test_benchmarks_doc_matches_measured_amortization`, which compares
    against a table in `docs/benchmarks.md`.

  With the two RoboCasa examples moved out, both files pass again (44 passed), so these
  10 failures are caused only by the new examples.
* `HAND_AUTHORED` in `converters/base.py` is a closed list (`demo_actions.json`,
  `init_states.json`). A RoboCasa-native asset, such as an `ep_meta` + MuJoCo state
  snapshot, could not be added without editing core-owned `base.py`.

*Proposal:* a `chamber.converters` entry-point group, or converters shipped inside packs.
Repo tests should discover examples and converters instead of counting them, and should let
pack tests own their examples.

### 5. Pack installation fights the uv workspace

`packs/*` is a workspace-member glob, so a new `packs/chamber-robocasa/` immediately joins the
workspace. It is not in the `dev` group, though:

* `uv sync` would uninstall it.
* `uv run chamber ...`, as the authoring guide suggests, re-locks and rewrites `uv.lock`, a
  core file.

The pack was installed with
`uv pip install --python .venv/bin/python --no-deps -e packs/chamber-robocasa` and the
commands ran through `.venv/bin/...`. Pack discovery itself (`chamber.packs` entry point,
`find_pack`) then worked with no changes.

*Proposal:* document the `uv pip install -e` path for external packs, or have the dev group
include all workspace packs automatically.

### 6. Large external assets: mount path vs. package-relative asset roots

RoboCasa reads its kitchen assets only from `<robocasa package>/models/assets`. The location
is hard-coded via `robocasa.__path__[0]` in `robocasa.models.assets_root` and in
`download_kitchen_assets.py`. Chamber mounts store assets at
`/opt/chamber/assets/<name>/<version>` and has no way to bind an asset into a package path
inside the engine venv. The workaround is to provision the engine venv's `models/assets` as a
symlink that only resolves inside the sandbox. The adapter's `check_kitchen_assets` fails fast
with a clear message otherwise.

Further gaps:

* **No integrity pin for a large store asset.** `sha256` = `content_sha256` hashes every file,
  which is impractical for tens of GB, so the asset is unpinned.
* **No partial or subset declaration.** For example, "textures + fixtures + objaverse, no
  generative textures" cannot be expressed.
* **No provisioning hook** (`chamber assets fetch <task>`). The download is a README step.

*Proposal:* an asset `bind_into = "python:robocasa/models/assets"` target, sampled or
manifest-based digests for large stores, and an asset fetch/provision command.

### 7. Embodiment and control interfaces cannot describe a mobile manipulator

* `[metadata.chamber.embodiment]` is strict: `robot`, `gripper`, `arms`. It has no field for
  the holonomic base, the torso lift or DoF counts, so PandaOmron is just
  `robot = "panda_omron"` with a TOML comment.
* `controls.<name>.interface` is a closed enum. The 12-d action is labelled
  `ee_delta_pose`, but 5 of its dims are base velocity, torso and a discrete
  `control_mode` switch.
* Per-dimension semantics and bounds (a discrete dim inside a continuous `[-1, 1]` vector)
  exist only in the convention's free-text description. A policy server has to parse prose.

*Proposal:* add `mobile_base` / `torso` to the embodiment table, a `composite` interface (or a
list of interfaces per control), and structured per-dim fields on action-space conventions
(`dims = [{name, low, high, kind}]`).

### 8. Cameras: one `image_hw` for all cameras, no mounting info

`observe.image_hw` applies to every camera. RoboCasa's wrist and base-mounted agentview
cameras could reasonably use different resolutions or aspect ratios, but the format cannot
express that. Nothing says that `robot0_agentview_left/right` move with the base, which
matters for policies trained on RoboCasa's own datasets.

*Proposal:* `observe.cameras` entries as tables (`{name, hw, mount = "base"|"wrist"|"world"}`).

### 9. Per-seed language vs. a static `instruction.md`

RoboCasa samples the object per seed, and `ep_meta["lang"]` names it (e.g. "Pick the
frozen fish ..."). `instruction.md` is static, so it generalizes ("the food") and points at
`world_spec.task_text` for the exact object. There is no per-seed metadata in
`world.seeds`.

### 10. Seeding needs an env rebuild per reset; start-up time is unknown

RoboCasa samples the scene from `env.rng`, and robosuite's `reset()` continues that stream.
The only way to get the same scene for the same seed is to rebuild the env on every
`reset(seed)`. `mujoco@3.2` sets no `ready_timeout_sec` (`isaacsim@5.1` sets 300). Whether
building a RoboCasa kitchen with full assets fits the default world readiness timeout is
untested. If it does not, the fix needs a core manifest change.

### 11. No oracle is possible offline

RoboCasa demos are per-episode datasets for sampled scenes. Replaying one needs the real
simulator to restore `ep_meta` plus MuJoCo states (`set_ep_meta` + `reset_to`). Neither task
ships `solution/`, so the checklist item "oracle 1.0 / nop 0.0 under bwrap" cannot be met
here. Lint does not require an oracle, so this gap is silent.

### 12. "Blind" has no schema: the adapter decides what counts as leakage

`_info` exposes door openness, which is physical state visible in the cameras. It withholds
the fixture's `turned_on` flag because that flag is also a stage. This is a judgement call
written in adapter code. The format has no declaration of the allowed `info` keys that
`audit_trajectories.py` or lint could check.

### 13. Per-step fixture recording needs base-class internals

The base `act()` builds `EpisodeStepRecord.info` itself, so an adapter cannot attach
per-step fixture state without overriding `act()`. Stage transitions are therefore recorded
as first-latch steps in `metrics` (`stage_first_step`) plus `fixture_state_at_finish`, not as
a per-step trace.

### Minor

* Convention ids are one global namespace, and defining an id twice is an error. RoboCasa
  shares robosuite's OSC controller with LIBERO, but the `robosuite.*` ids belong to the
  LIBERO pack. A new `robocasa.*` id is right here anyway (12-d vs 7-d), but a shared
  robosuite convention has no neutral owner.
* `chamber lint` needs the repo-local Docker CLI (`.tools/bin`, `DOCKER_CONFIG`). Without it
  every task gets `chamber/lint-error`.

## What worked without friction

* Pack discovery (`chamber.packs` entry point), `pack:robocasa/RoboCasaWorldAdapter`
  resolution, pack conventions loaded into the registry, and `world.packs` sha256 pinning.
* `MujocoWorldAdapter` fits a 12-d mobile manipulator unchanged. The hooks are `_setup`,
  `_load`, `_control`, `_after_control` (stage tracking), `_frames`, `_proprio`, `_info` and
  `_metrics`. `step`, `step_chunk`, `hold`, the budget, keyframes and the signed record come
  for free.
* Store assets via `[[...scene.assets]]` with no host path. The generated compose file mounts
  an external volume, and `chamber/no-host-paths` stays clean.
* `converters.base.Converter` / `TaskSpec` / `pack_params` work for an out-of-registry
  converter, including byte-for-byte golden parity.
