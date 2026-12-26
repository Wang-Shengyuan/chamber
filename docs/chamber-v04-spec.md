# Chamber 0.4 Architecture & Native Task Specification

> **Design North Star (Harbor-Grade Elegance):**
> Benchmark authors only author **tasks** (instruction + 3D scene/assets + grading).
> **Chamber provides all simulation/3D engines, standard controllers, anti-cheat sandboxing, GPU scheduling, and RL rollout infrastructure.**
> **Zero benchmark runtime packs. Zero generated files in task source trees. Zero HMAC boilerplate in task verifiers.**

---

## 1. Three-Layer Clean Architecture

```text
Layer 1: src/chamber/engines/            # Official physics & 3D engine drivers (ONLY by engine, NEVER by benchmark)
  ├─ manifests/                          # Engine capability TOMLs (mujoco, mjwarp, maniskill3, isaacsim, genesis,
  │                                      #   newton, motrixsim, blender, bob, cadquery, sculta, dummy)
  ├─ native_world.py                     # Shared NativeWorld runtime: scene.yaml loader, standard controllers,
  │                                      #   Tier-1 declarative triggers, Tier-2 local hooks, spatial predicates
  ├─ mujoco/  mjwarp/  maniskill3/       # Engine backends implementing WorldBackend / BuildEngineTool
  ├─ isaacsim/ genesis/ newton/ motrixsim/
  └─ blender/ bob/ cadquery/ sculta/

Layer 2: Chamber 0.4 Native Task Format  # Self-contained, zero-pack, zero-generated-junk task directory
  └─ <task>/
     ├── task.toml                       # ~15–25 lines (convention over configuration; safe defaults implicit)
     ├── instruction.md                  # Natural-language task prompt
     ├── world/  (or input/ for build)   # scene.yaml + standard 3D scene (MJCF/URDF/USD/.blend) + optional assets/
     ├── verify/ (optional!)             # 5–25 line pure checks.py (ZERO HMAC/signing boilerplate!)
     └── solution/ (optional)            # Reference oracle solution

Layer 3: benchmarks/<suite>/             # Harbor-style Dataset / Benchmark Suites (external evaluation unit)
  └─ benchmarks/<suite>/
     ├── dataset.toml                    # Suite metadata, task glob/list, default protocol, score aggregation
     └── <task-1>/ ... <task-N>/         # Pure Layer 2 task directories
```

Offline conversion scripts live in `converters/` and emit pure Layer 2 + Layer 3 directories under `benchmarks/<suite>/`.

---

## 2. Minimal `chamber/0.4` `task.toml` (Convention over Configuration)

Implicit defaults for `format = "chamber/0.4"` (authors omit them unless overriding):
* Security: `[environment] network_mode = "no-network"`, `[agent] network_mode = "no-network"`, `[verifier] environment_mode = "separate"`, `[verifier] network_mode = "no-network"`.
* Resources: inherited from the engine manifest's `[capabilities]` / defaults (`gpus`, `vram_gb`, `cpus`, `memory_mb`) unless explicitly overridden in `[metadata.chamber.resources]`.
* World defaults: `clock = "step"`, `blind = true`, `scene.config = "world/scene.yaml"`, `engine_lock` computed on-the-fly during staging (never hand-committed into `task.toml`).
* Verify defaults: if `verify/checks.py` exists, use it; otherwise evaluate declarative `success:` / `stages:` from `world/scene.yaml`.
* `packs` field: **DEPRECATED & FORBIDDEN** in `chamber/0.4` tasks!

### Positive Example (`kind = "world"`, ~20 lines)
```toml
schema_version = "1.4"

[task]
name = "libero-spatial/pick-black-bowl"
description = "Pick up the black bowl between the plate and the ramekin and place it on the plate."

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
engine = "mujoco@3.2"
robot = "franka_panda"
controller = "osc_pose"
max_steps = 220

[metadata.chamber.observe]
cameras = ["agentview", "robot0_eye_in_hand"]
image_hw = [256, 256]
```

### Positive Example (`kind = "build"`, ~18 lines)
```toml
schema_version = "1.4"

[task]
name = "3dcodebench/upstream-armchair"
description = "Reconstruct the wooden armchair shown in the reference views."

[metadata.chamber]
format = "chamber/0.4"
kind = "build"
engine = "blender@4.2"

[metadata.chamber.build]
inputs = ["input/front.png", "input/iso.png"]
deliverables = ["output/model.stl", "output/render.png"]
```

### Negative Examples (STRICTLY FORBIDDEN in `chamber/0.4`)
* `entry = "pack:libero/LiberoWorldAdapter"` or `packs = [...]`
* Repeating 12 lines of `network_mode = "no-network"` or duplicating `cpus`/`memory_mb` across two tables
* Checking `environment/`, `tests/`, or `.chamber/` generated directories into `benchmarks/`
* Copy-pasting `hmac` / `load_verified_record` / `REWARD_PATH.write_text` into `verify/checks.py`

---

## 3. Zero-Boilerplate Verification & Three-Tier Mechanics

### 3.1 Chamber Verifier Runner (`chamber.runtime.verify_runner`)
Chamber's verifier shell ALWAYS handles:
1. Authenticating `episode_record.json` against `episode_record.sig` (`CHAMBER_RECORD_SECRET`) and rejecting unsigned/tampered records.
2. Enforcing agent track / allowed tool constraints (`CHAMBER_TRACKS`).
3. Loading verified final state, stage history, and build deliverables into a clean `VerifyContext`.
4. Evaluating declarative `world/scene.yaml` `success:` / `stages:` OR calling the task's `verify(ctx) -> dict[str, float]`.
5. Clamping/validating reward keys and writing `reward.json`.

As a result, task `verify/checks.py` files contain **ONLY** task-specific grading logic (typically 5–30 lines):
```python
def verify(ctx) -> dict[str, float]:
    return {"success": float(ctx.world.is_on("black_bowl", "plate"))}
```
Or for build tasks:
```python
def verify(ctx) -> dict[str, float]:
    mesh = ctx.mesh("output/model.stl")
    return {
        "watertight": float(mesh.watertight),
        "success": float(mesh.watertight and mesh.genus == 0),
    }
```

### 3.2 Three-Tier World Mechanics (Measured across 23 real industry tasks)
* **Tier 0 (~87%): Pure Declarative** — `world/scene.yaml` + standard 3D scene (`scene.xml` / `scene.urdf` / `scene.usd`) + standard robot & controller + declarative `success:` predicates (`on`, `inside`, `grasped`, `lifted`, `joint_open`, `joint_closed`, `distance_lt`, `upright`, `flag_true`). Zero custom Python runtime code.
* **Tier 1 (~9%): Declarative Triggers in `world/scene.yaml`** — common appliance/switch state machines (e.g. RoboCasa microwave/coffee machine, LIBERO stove knob):
  ```yaml
  triggers:
    - name: microwave_on
      when:
        all:
          - joint_lt: [microwave_door, 0.05]
          - joint_gt: [start_button, 0.01]
      set_flag: { microwave_on: true }
  stages:
    - name: microwave_opened
      when: { joint_gt: [microwave_door, 0.5] }
    - name: food_in_microwave
      when: { inside: [food, microwave_interior] }
    - name: microwave_on
      when: { flag_true: microwave_on }
  success:
    all: [inside(food, microwave_interior), joint_lt(microwave_door, 0.05), flag_true(microwave_on)]
  ```
* **Tier 2 (<5%): Optional Task-Local `world/hooks.py`** — only for truly non-physical task logic (e.g. `mind2act-pr1` virtual circuit resistance computation). Exports `on_reset(sim)` and/or `on_step(sim)`, calling ONLY Chamber's standard `WorldState` API (never importing external benchmark repos).

---

## 4. On-Demand Staging (No Source-Tree Pollution)

* `chamber run` compiles Harbor's `environment/`, `tests/`, and `.chamber/` artifacts on-the-fly into a cache/staging directory (`$CHAMBER_CACHE_DIR/staged/<task-hash>/` or `/tmp/chamber-stage/`), leaving the task source tree 100% untouched.
* `chamber export <path_or_-d> --harbor --out <dir>` explicitly materializes standalone Harbor task bundles when needed for external publishing.
* Legacy `chamber build` remains only as a thin deprecated wrapper around `export --harbor` for `chamber/0.3` tasks until migration finishes.

---

## 5. Harbor-Aligned CLI & Benchmark Datasets (`benchmarks/<suite>/dataset.toml`)

### `dataset.toml` Format
```toml
[dataset]
name = "3dcodebench"
version = "1.0"
description = "Image-to-3D parametric CAD/Blender reconstruction benchmark."
kind = "build"
engines = ["blender@4.2"]
default_agent = "build"
primary_metric = "success"
tasks = ["*"]   # glob relative to this directory, or explicit ordered list
```

### Harbor-Aligned CLI Surface
```bash
chamber run -d libero-spatial -a policy -m ... -e bwrap -n 4 -k 1
chamber run -p benchmarks/libero-spatial/pick-black-bowl -a oracle
chamber run -d 3dcodebench -t "*table*" -a oracle
chamber datasets list
chamber datasets show libero-spatial
chamber tasks init <name> --kind world|build --engine mujoco@3.2
chamber tasks check <path_or_-d>      # (`chamber lint` kept as short alias)
chamber engines list [--sources]
chamber engines show <engine_id>
chamber export -d libero-spatial --harbor --out /tmp/harbor-export
chamber rollout -d libero-spatial ...
```
* Flag short forms mirror Harbor 1:1: `-d / --dataset`, `-p / --path`, `-t / --task-name`, `-a / --agent`, `-m / --model`, `-e / --env`, `-n / --n-concurrent`, `-k / --n-attempts`, `-o / --jobs-dir`.
* `chamber pack` CLI is **removed**.

---

## 6. Unified Runtime Image Strategy (`oci_rootfs` in `bwrap`)

* Every engine manifest declares a single canonical `image = "..."` under `[locked]`.
* `--env docker` runs it via Docker; `--env bwrap` and `--env blsc-ackcs` resolve standard OCI images transparently via `chamber.environments.oci_rootfs` (with local fallback when a host venv is explicitly configured).

---

## 7. Migration & Backward-Compatibility Boundary

* During **Wave A & Wave B**, `chamber/0.3` tasks in `examples/` remain parseable so existing integration tests do not break mid-flight while `benchmarks/` is built out.
* By the end of **Wave C**, all 18 benchmarks live cleanly under `benchmarks/<suite>/` in `chamber/0.4` format, `packs/` is completely deleted (`0` packs), and `chamber/0.3` legacy pack plumbing is retired.
