# Chamber vs. Harbor: Architecture & Module-Boundary Audit

Scope: `src/chamber/` (30.2k lines, 87 modules), `packs/`, `converters/`, `examples/`,
`pyproject.toml`, `docs/`, compared with the installed Harbor source
(`.venv/lib/python3.12/site-packages/harbor/`, 212k lines, pinned `harbor>=0.30.0,<0.31`).
Read-only audit at commit `4e85a35` plus the uncommitted `cloud/oci_rootfs.py` work.
Every claim cites a file and symbol. The import graph and the import-isolation checks were
measured with scripts (method in the appendix).

---

## 0. Verdict

**Good news: the Harbor seam is mostly clean, and the two main extension points (packs and
engine manifests) are already designed correctly.** Chamber plugs into Harbor through public
mechanisms: `import_path` environments and agents, the `harbor.plugins` entry point, the
`BaseJobPlugin` and `Job.on_*` hooks, `harbor.lint.rules`, and `harbor.models.trajectories`.
It does not fork Harbor's Trial, Job or Verifier.

**Bad news: the core package has no layer that is a pure contract.** The schema and IR
(`chamber.format`) import Harbor, engines, runtime and packs. There are two import cycles. The
generic world-adapter SDK is named and placed as a MuJoCo detail. The CLI holds business logic
and the cloud dispatch. The three image paths (Docker compose render, bwrap's Dockerfile
re-parse, OCI rootfs) are not one abstraction. All of this can be fixed by moving modules
without rewriting them. Most of the code is sound; the problem is where it lives.

| # | Finding | Verdict |
|---|---|---|
| F1 | `chamber.format` is not a pure contract layer: it imports Harbor on import and depends on `engines`, `runtime`, `packs` | Bad news, P0 |
| F2 | Two import cycles: `engines` ↔ `runtime`, and `generate` ↔ `cli` | Bad news, P0 |
| F3 | The adapter SDK is `chamber.engines.mujoco.base.MujocoWorldAdapter`. The Isaac Sim and SAPIEN packs inherit it, and core holds `sys.modules` shims that import the pack distributions | Bad news, P0 |
| F4 | `ChamberDockerEnvironment` overrides 3 private Harbor template methods and relies on their call order, although Harbor offers a public `extra_docker_compose` overlay | Fragile, P0 |
| F5 | `cli/main.py` (1,496 lines) is a god module: env registry, agent and track tables, JobConfig assembly, the GPU policy, the policy-host lifecycle and 20 cloud-only flags on `run` | Bad news, P1 |
| F6 | Image strategy: Docker is the de facto IR; bwrap re-parses the rendered Dockerfile and ignores `FROM` / `RUN` / `deps.docker_image`; `oci_rootfs` sits in `cloud/` and is not wired in; lint needs the docker CLI, which the ACKCS runner works around with `--skip-lint` | Bad news, P1 |
| F7 | Benchmark authoring: packs and engines open, converters closed (repo-root package, hardcoded `REGISTRY`, not shipped in the wheel) | Mixed, P1 |

---

## 1. Directory layout and layering

### 1.1 Side by side

| Concern | Harbor | Chamber | Comment |
|---|---|---|---|
| Schemas / IR | `harbor/models/{task,trial,job,trajectories,...}` (pydantic only) | `chamber/format/{schema,runtime_spec,conventions}.py` **mixed with** `lint.py`, `build.py` | Harbor keeps `models/` free of behaviour. Chamber's `format/__init__.py` eagerly imports `lint` (which imports Harbor). |
| Sandbox backends | `harbor/environments/<backend>.py` + `factory.py` + `base.py` | `chamber/environments/{docker.py, bwrap/}` | Same shape, good. |
| Agents | `harbor/agents/{base,factory,installed/,terminus_2/}` | `chamber/agents/{vlm,policy_agent,build_agent,...}` | Subclasses of `BaseAgent`, good. `backends.py` is a second LLM client (see 2.3). |
| Job / trial orchestration | `harbor/job.py`, `harbor/trial/` | none (reused), plus `cli/main.py::_run_job` | Good: Chamber does not fork Trial. |
| Plugins | `harbor/cli/plugin_registry.py` (`harbor.plugins` group), `models/job/plugin.py` | `chamber/plugins/gpu.py` | Good. |
| Lint | `harbor/lint/{rules,builtin,runner,compose}` | `chamber/format/lint.py`, `format/build.py::build_fresh` | Good reuse of `rule`, `RuleSpec`, `lint_task`. |
| In-sandbox server | `environments/singularity/server.py` (FastAPI) | `environments/bwrap/server.py` (stdlib, Unix socket) | Parallel design, justified (no deps on host Python). |
| Domain runtime | — | `chamber/runtime/` (world server, MCP proxy, signing, recording) | Chamber-only, the right size. |
| Engines | — | `chamber/engines/{registry.py, manifests/*.toml, mujoco/, isaacsim/, maniskill3/, blender/}` | Registry is good. The subpackages mix SDK, entrypoints, legacy shims and Blender verifier helpers. |
| Dataset adapters | Harbor keeps `adapters/` in its repo, outside the wheel | `converters/` at the repo root | Same idea, but Chamber's is a top-level importable package named `converters`. |
| Registry / publish | `harbor/registry/`, `harbor/models/dataset/` | none | Chamber tasks are not published as Harbor datasets yet (P2). |
| Extra Chamber concerns | — | `gpu/`, `cloud/`, `generate/`, `pack/`, `packs.py` | See section 4. |

### 1.2 Measured subpackage dependency graph

Cross-subpackage edges, counting deferred (function-level) imports:

```
agents       -> format, gpu, runtime
cli          -> agents, cloud, engines, format, generate, gpu, pack, runtime
cloud        -> format
engines      -> runtime                       ┐ cycle
runtime      -> engines, packs                ┘
environments -> engines, format, gpu, packs, runtime
format       -> engines, packs, runtime       (+ harbor)
generate     -> cli, engines, format, packs, runtime   ┐ cycle
cli          -> generate                               ┘
gpu          -> format
pack         -> runtime
plugins      -> gpu
packs        -> (stdlib only)
```

Strongly connected components (Tarjan): `{engines, runtime}` and `{generate, cli}`.

### 1.3 Layering violations (evidence)

| Violation | Evidence | Why it matters |
|---|---|---|
| **Cycle: runtime ↔ engines** | `runtime/world_main.py:181` imports `chamber.engines.mujoco.base.SingleThreadAdapter`; `runtime/world_main.py:312` imports `WorldConfig`; `runtime/gl.py:87` imports `chamber.engines.isaacsim.kit`. In the other direction, `engines/mujoco/entrypoint.py:8-11` and `engines/maniskill3/entrypoint.py:8-10` import `chamber.runtime.world_main`, and `engines/registry.py:193` imports `WorldPreset`. | The generic world lifecycle depends on engine-specific modules. A new engine cannot be added purely by manifest if `gl.py` has to know about Kit. |
| **Cycle: generate ↔ cli** | `generate/real2sim.py:933` `from chamber.cli.templates import VERIFIED_RECORD_LOADER` | Code generation templates live in the CLI. A library module depends on its presentation layer. |
| **The contract layer imports Harbor** | `format/__init__.py` eagerly imports `format.lint`, which imports `harbor.lint.*`. Measured: `import chamber.format.schema` loads 36 `harbor.*` modules, and so does `chamber.gpu.pool` (via `gpu/__init__` → `demand` → `format.schema`). | `docs/oci-ackcs-spike-report.md` probe 4: inside the OCI rootfs, `chamber.format` and `chamber.environments.bwrap.layout` fail with `No module named 'harbor'`. Engine-side code cannot read the schema. |
| **The contract layer depends on runtime and engines** | `format/schema.py:36` (`ENGINE_PATTERN` from `engines.registry`), `format/schema.py:43` (`ENTRY_PATTERN` from `runtime.entry`), `format/runtime_spec.py:63` (`MCP_PROXY_CMD`, `WORLD_HOST` from `runtime.world`), `format/conventions.py:22` (`runtime.track`). | The IR should be the bottom layer. Today it sits above runtime. |
| **Agents read wire constants from the format layer** | `agents/vlm.py:25` and `agents/mcp_bridge.py:25` import `MCP_PROXY_CMD` from `format.runtime_spec`, which re-exports it from `runtime.world`. | Importing an agent pulls in the whole format and lint stack. Constants should come from one leaf module. |
| **Docker rendering lives in the format layer** | `format/build.py::render_compose`, `render_agent_dockerfile`, `render_world_dockerfile`, `render_verifier_dockerfile` | The Docker backend's output format is the IR that bwrap re-parses (`bwrap/environment.py:636` `parse_dockerfile`). See F6. |
| **Code generation templates in the CLI** | `cli/templates.py` (487 lines of task, checks and solve templates; imports `numpy` and `chamber.engines.blender` inside template strings) | Shared by `chamber init` and `generate.real2sim`. Belongs in an authoring module. |
| **Naming collision** | `chamber/pack/` (trajectory export to LeRobot / ATIF), `chamber/packs.py` (benchmark runtime packs), top-level `packs/` (pack distributions) | Three meanings of "pack". New contributors will import the wrong one. |
| **Undeclared dependencies** | `engines/blender/geometry.py:26` imports `numpy` at the top level; `format/lint.py:464` and `generate/*` import `yaml`. `pyproject.toml` declares neither (PyYAML comes in through Harbor; numpy only in the dev group). | Works by accident. |

---

## 2. Harbor integration seam

### 2.1 Clean reuse (keep)

| Chamber | Harbor API used | Assessment |
|---|---|---|
| `cli/main.py::build_job_config` | `JobConfig`, `EnvironmentConfig(import_path=...)`, `AgentConfig(import_path=...)` | Public, documented. A Chamber task also runs under plain `harbor run` (`docs/format-spec.md:29`). |
| `pyproject.toml` `[project.entry-points."harbor.plugins"] gpu` | `harbor/cli/plugin_registry.py::PLUGIN_ENTRY_POINT_GROUP` | Correct use of Harbor's only entry-point group. |
| `plugins/gpu.py::GpuSlotPlugin` | `BaseJobPlugin`, `Job.on_environment_started` / `on_trial_ended` / `on_trial_cancelled` (`harbor/job.py:244-273`) | Public hooks. Good. |
| `cli/main.py::_run_job` | `harbor.cli.job_plugins.attach_job_plugins` / `finalize_job_plugins` | Lives in `harbor.cli`, so it is semi-public. Acceptable. |
| `environments/bwrap/environment.py::BwrapEnvironment(BaseEnvironment)` | `type()`, `capabilities`, `_validate_definition`, `start/stop/exec/upload_*`, `EnvironmentOptions` | The abstract methods are the contract. It also calls protected helpers (`_merge_env`, `_resolve_user`, `_mount_targets`, `_network_is_public`, `_effective_gpus`). Base-class helpers for subclasses, low risk. |
| `format/lint.py` | `harbor.lint.rules.rule/once/rules_in`, `lint_task`, `DEFAULT_RULES` | Extends Harbor lint instead of forking it. Good. |
| `pack/atif.py` | `harbor.models.trajectories` | Good. |
| `agents/{vlm,policy_agent,build_agent}.py` | `BaseAgent`, `BaseEnvironment.exec`, `AgentContext` | Good. |

### 2.2 Fragile couplings (fix)

1. **Private template-method overrides in `environments/docker.py`.**
   `ChamberDockerEnvironment` overrides `_write_env_compose_file`, `_write_mounts_compose_file`
   and `_write_resources_compose_file` (`docker.py:250-295`), each re-reading and re-writing
   Harbor's JSON. It also relies on Harbor's call order (`docker.py:262-263` comment: "rides on
   the mounts override (written right before the env override)", matching
   `harbor/environments/docker/docker.py:1083-1099`). Any Harbor refactor of these private
   methods silently drops the record secret, the world hardening or the GPU pin. That is a
   security property breaking without any error.
   **Clean replacement:** Harbor already has a public overlay: `BaseEnvironment(...,
   extra_docker_compose=...)` → `self.extra_docker_compose_paths`
   (`harbor/environments/base.py:219,285`), merged after the resources override and before
   Harbor's own env and mounts overrides (`docker/docker.py:452-468`). Harbor's own overrides
   only touch `services.main` (`docker/__init__.py:20-33`). Chamber can write one overlay per
   trial (mode 0600, holding the `world` secret, track, `PYTHONSAFEPATH`, the artifacts volume
   and `device_ids`) in `start()` before `super().start()`, append it to
   `extra_docker_compose_paths`, and drop all three overrides. Verify one thing first: a
   `services.main.volumes` entry in the Chamber overlay must survive Harbor's later mounts
   override (Compose merges volumes by target, so it should).
2. **Agent/verifier role found by path heuristic, written twice.** `docker.py:76::chamber_role`
   and `bwrap/environment.py:304-309` both compare `environment_dir` with
   `TaskPaths.environment_dir` / `tests_dir`. Both depend on how Harbor builds the separate
   verifier environment. Move this into one function (`chamber.environments.roles`) and pin
   it with a contract test against Harbor's `Trial`.
3. **GPU hand-off through a process-global singleton.** `gpu/broker.py:88 _BROKER`, keyed by
   `trial_paths.trial_dir.name`. It works because Harbor runs every trial in one process
   (`broker.py` docstring). It breaks the moment Harbor runs trials out of process, and it
   couples two layers through hidden state. Acceptable for now (P2). Document it as an
   invariant and assert it in a contract test.
4. **Agent track decided by a CLI lookup table.** `cli/main.py:65 AGENT_TRACKS` maps three
   import paths to tracks. Every third-party agent becomes `"coding"`, and `harbor run` (no
   Chamber CLI) never sets `track`. **Replacement:** a `ClassVar[Track]` on the agent class
   (`chamber_track = "vlm"`), read by the environment from the agent config. A table keyed by
   import string does not let a new agent declare its own track.

### 2.3 Duplication of Harbor

| Duplicate | Harbor equivalent | Justified? |
|---|---|---|
| `agents/backends.py::OpenAICompatibleVLMBackend` (urllib client) | `harbor/llms/{lite_llm,chat}.py` | Partly: it needs image parts, MCP-schema tools and deterministic mocks. Long term, wrap Harbor's `LiteLLM` behind the `VLMBackend` protocol so provider auth and routing match Harbor's. P2. |
| `environments/bwrap/server.py` | `environments/singularity/server.py` | Yes. A stdlib-only server that owns `waitpid` (see its docstring). |
| `pack/collector.py` parses `result.json` as raw dicts | `harbor.models.trial.result` | No. Use Harbor's pydantic models on the host side; keep the raw-dict fallback only for local runs without a `result.json`. P2. |
| `cloud/blsc_host.py::OpenSshRunner` | `harbor/environments/ssh.py` transport | Different goal (whole-job remote runner versus per-trial sandbox). Acceptable. |

---

## 3. External benchmark author: the "5-minute new benchmark" test

### 3.1 Trace: adding a `RoboCasa`-style pack (MuJoCo-based)

| Step | What the author does | Core change needed? | Friction |
|---|---|---|---|
| 1 | Write the adapter, subclassing `chamber.engines.mujoco.base.MujocoWorldAdapter` (`docs/authoring-guide.md:279`) | No | Fine for MuJoCo. Misleading for anything else (see 3.2). |
| 2 | Create `packs/chamber-robocasa/` with `pyproject.toml`, the entry point `chamber.packs: robocasa = "chamber_robocasa"`, and `pack.toml` | No | `packs.py::load_pack` forces `package == "chamber_" + name`. That is fine, but it is a naming constraint on third parties. |
| 3 | Pick `engine = "mujoco@3.2"` | No | — |
| 4 | Write task dirs: either by hand (`chamber init`) or with a converter | **Yes, for converters**: `converters/__init__.py::REGISTRY` is a hardcoded dict, and `converters/` is a repo-root package that is not in the wheel (`[tool.uv.build-backend] module-name = "chamber"`) | An external pack cannot ship a converter that `python -m converters` finds. |
| 5 | Develop inside the Chamber repo | **Yes**: `pyproject.toml` `[tool.uv.sources]` and `[dependency-groups].dev` list every pack by name | Out-of-tree packs work through pip, but the dev workflow assumes the monorepo. |
| 6 | Provision the bwrap engine venv (`scripts/provision_*_venv.sh`) | No | Manual, one script per engine. |
| 7 | `chamber build` + `chamber lint` + `chamber run` | No | `chamber/packs-valid` pins the content sha256. Good. |

**Verdict: about 30–60 minutes for a MuJoCo pack with hand-written tasks.** The
pack and adapter path is open. Task generation is not.

### 3.2 Trace: adding a new simulator engine (`genesis@0.2`)

| Step | Change | Core change needed? | Friction |
|---|---|---|---|
| 1 | Write `genesis@0.2.toml` | No, but only through `$CHAMBER_ENGINE_PATH` (`engines/registry.py:62`) | A pack cannot ship its engine manifest. There is no `chamber.engines` entry point. Every user must export an env var. |
| 2 | Adapter base class | Effectively yes | The only reusable base is `MujocoWorldAdapter`. It contains no MuJoCo calls, but its name, location (`engines/mujoco/base.py`) and error text (`"a MuJoCo world needs at least one camera"`, line 168) say otherwise. ManiSkill3 (SAPIEN), RoboDojo and Mind2Act (Isaac Sim) all inherit it (`packs/*/adapter.py`), and `chamber_mind2act/adapter.py:46` imports the private helper `_number`. |
| 3 | Rendering setup | Only if the backend is new | `gl_backends` accepts `module:function` (good), but `runtime/gl.py:87` hardcodes the Kit path. |
| 4 | Graphics, `main_thread`, `exit_hard` knobs | No | The manifest covers them. Good. |
| 5 | `chamber init --engine genesis@0.2` | Yes for `build` kind | `cli/main.py:120` hardcodes the scaffolds (`dummy@0.1`, `blender@4.2`) and line 133 rejects every non-Blender build engine. |

### 3.3 Hidden hardcoding inventory

| Location | Hardcoded | Replace with |
|---|---|---|
| `converters/__init__.py:14 REGISTRY` | 7 converter names | A `chamber.converters` entry-point group; converters move into their pack (`chamber_<bench>.converter`). |
| `converters/__init__.py:50 ALL = list(task_index())` | Instantiates every converter at import | A lazy function. |
| `engines/mujoco/{libero,metaworld}.py`, `engines/isaacsim/{robodojo,mind2act}.py`, `engines/maniskill3/adapter.py` | `sys.modules[__name__] = chamber_<bench>.adapter` shims, so core imports the optional packs | `pack.toml [legacy_adapters]` already exists. Teach `runtime/entry.py` / `packs.py::pack_for_adapter` to rewrite legacy strings, and delete the shims. This removes the cross-distribution cycle `chamber-framework ↔ chamber-<bench>`. |
| `engines/registry.py:381-385` `MUJOCO_ENGINE`, `ISAACSIM_ENGINE`, ... | Module-level constants that index built-in engines | Keep them for tests only, or drop them. |
| `cli/main.py:48 ENVIRONMENTS`, `:54 CLOUD_ENVIRONMENTS`, `:59 AGENT_ALIASES`, `:65 AGENT_TRACKS` | Backend and agent registries in the CLI | A `chamber.registry` module (or entry points) that the CLI reads. |
| `cli/main.py:120` scaffolds | `dummy@0.1` / `blender@4.2` | Scaffold templates declared by the engine manifest or the pack (`[scaffold]`). |
| `pyproject.toml [tool.uv.sources]` and the dev group | 5 pack names | `members = ["packs/*"]` is enough for the workspace; install with `uv sync --all-packages`. |
| `cloud/oci_rootfs.py:44 DEFAULT_HUB_MIRRORS` | China mirrors as the default for everyone | Opt in through config (`CHAMBER_OCI_MIRRORS`), with the upstream registry as the default. |

---

## 4. `generate/`, `pack/`, `cloud/` and the image strategy

### 4.1 Do they belong in core?

| Subpackage | Lines | Depends on | Who needs it | Recommendation |
|---|---|---|---|---|
| `generate/` (`mutate`, `real2sim`, `validate`) | 3.0k | `format`, `engines`, `runtime`, `packs`, **`cli`** | Task authors and data generation | **Authoring tool.** Move to `chamber.authoring.generate` next to `build` / `lint` / scaffolds. Fix the `cli.templates` import. Keep it in the main distribution, because it has only pydantic deps. |
| `converters/` (repo root) | ~1.2k | `chamber.packs` | Benchmark maintainers | Split: `converters/base.py` → `chamber.authoring.convert` (the SDK, shipped); per-benchmark converters → their pack. |
| `pack/` (`collector`, `lerobot_v3`, `atif`) | 2.4k | `runtime` (plus Harbor ATIF models) | Downstream training (VLA / RL / DPO) | **Separate concern, after the run.** Rename to `chamber.datasets` (ends the pack/packs collision). Make it an optional extra (`chamber-framework[datasets]`) once `lerobot_v3` needs pyarrow or av. |
| `cloud/` (`blsc`, `blsc_host`, `blsc_ackcs`) | 4.2k | `format` (one deferred import) | Lab users on BLSC | **Provider plugin.** Move to a separate distribution `chamber-cloud-blsc` (or the extra `[blsc]`) that registers a "job runner" through an entry point. Vendor-specific (CNY price caps, TUNA mirror rewriting in `blsc_host.py:976-979`). |
| `cloud/oci_rootfs.py` | 0.9k | stdlib | Any Docker-less host | **Not cloud code.** It is an image provider for sandbox backends. Move to `chamber.environments.images.oci`. |
| `gpu/` | 0.9k | `format.schema` | Environments and plugin | Core. Depend on a Harbor-free `spec` layer only. |

### 4.2 Image strategy: three paths, no abstraction

What `docs/cloud-and-images.md` promises: one published OCI image runs identically on Docker, BLSC ECS and ACKCS. What the code does today:

1. **Docker track.** `format/build.py::render_*_dockerfile` and `render_compose` write
   Dockerfiles and compose into the task dir. Harbor's `DockerEnvironment` builds them.
   `[metadata.chamber.*.deps].docker_image` replaces `FROM` (`build.py::_base`).
2. **bwrap track.** `BwrapEnvironment.plan` (`bwrap/environment.py:634`) re-parses the
   rendered Dockerfile with `layout.py::parse_dockerfile` (`DockerfileLite`) and keeps only
   `WORKDIR`, `ENV` and `COPY`. `FROM`, `RUN` and `deps.docker_image` are ignored and logged
   (`_apply_copies`, `lite.ignored`). The root filesystem is the host OS plus an engine venv
   named in the manifest's `[host].venv`. **The same task runs on a different software stack
   on each track.**
3. **OCI rootfs.** `cloud/oci_rootfs.py::pull_image` / `build_oci_bwrap_argv` work (spike
   probes 1–5 PASS), but they are only used by `scripts/probe_ackcs_oci_bwrap.py`.
   `BwrapEnvironment` does not call them.

Related patch: the ACKCS runner auto-appends `--skip-lint` (`cloud/blsc_ackcs.py:1572`)
because Harbor's compose lint needs the docker CLI. The lint gate is coupled to the Docker
backend instead of being backend-aware.

**Clean unification:**

```
RuntimeSpec (spec layer, per role: image ref | engine venv, workdir, env, copies, mounts)
        │
        ├── environments/images/            ImageProvider protocol
        │     ├── docker.py   (compose render: today's format/build render_* functions)
        │     ├── oci.py      (today's cloud/oci_rootfs.py: pull + unpack + cache)
        │     └── hostvenv.py (today's bwrap venv / engine venv discovery)
        │
        ├── environments/docker.py   consumes images.docker  (+ public extra_docker_compose overlay)
        └── environments/bwrap/      consumes images.oci when the role has an image ref,
                                     else images.hostvenv; reads workdir/env/copies from the
                                     RuntimeSpec, never from the rendered Dockerfile
```

* The rendered `environment/Dockerfile` + compose stay in the task dir (Harbor's `harbor run`
  needs them), but they become one output of the IR, not an input to other backends.
* `cloud/` runners only pick a host and forward `--env docker|bwrap`. They never decide
  image semantics.
* Lint rules declare the backend they need: compose rules run only when the selected
  backend is Docker, so `--skip-lint` is no longer needed.

### 4.3 Cloud dispatch

`--env blsc` and `--env blsc-ackcs` are not Harbor environments (`cli/main.py:52-54`). They are
whole-job remote runners: copy the source, run `uv sync`, run `chamber run` remotely, pull the
results back. That is a valid design, and it is different from Harbor's per-trial remote
environments (`environments/ec2.py`, `ack.py`). It should be explicit:

* A `JobRunner` protocol (`plan()`, `run(job_args) -> RunResult`, `cleanup()`), with `local`
  as the default implementation and BLSC ECS / ACKCS as plugins. `chamber run` calls
  `runner.run(...)` instead of the `if env == "blsc-ackcs"` / `if env == "blsc"` branches
  (`cli/main.py:883,904`).
* The runner owns its options through a pydantic model (`--runner-opt key=value`, like
  Harbor's `--ek`) instead of 20 `--blsc-*` / `--ackcs-*` Typer flags on `run`.
* Check this risk: `blsc_host.py:980` runs `uv sync --frozen --no-dev`, but the packs are
  only in the **dev** dependency group (`pyproject.toml` `[dependency-groups].dev`). A remote
  host would then lack `chamber-<bench>`, and the host-side `chamber/packs-valid` lint could
  fail for pack tasks. ACKCS currently skips lint, which would hide this. Not reproduced.
* `chamber_source_root()` (`blsc_host.py:508`) only works from a source checkout. A
  pip-installed Chamber falls back to a version string, so the runner's behaviour depends on
  how Chamber was installed.

---

## 5. Target architecture and roadmap

### 5.1 Target tree

```
src/chamber/
  spec/                    # LAYER 0: stdlib + pydantic, NO harbor. Importable in engine venvs / OCI rootfs.
    schema.py              #   ← format/schema.py
    runtime_spec.py        #   ← format/runtime_spec.py (lowering only)
    conventions.py         #   ← format/conventions.py
    entry.py               #   ← runtime/entry.py (parsing + patterns)
    wire.py                #   ← constants: WORLD_HOST, MCP_PROXY_CMD, RECORD_STEPS_ENV, TRACKS ...
    packs.py               #   ← chamber/packs.py (+ legacy_adapters rewrite, replaces core shims)
    engines.py             #   ← engines/registry.py (+ `chamber.engines` entry-point group)
  sdk/                     # LAYER 1: what pack and engine authors import. No harbor.
    world.py               #   ← runtime/world.py (WorldAdapter protocol + wire models)
    vector_world.py        #   ← engines/mujoco/base.py (MujocoWorldAdapter → VectorControlWorld; alias kept)
    record.py, png.py, frames.py
  runtime/                 # LAYER 2: in-sandbox processes. Depends on spec + sdk only.
    world_main.py, server.py, gl.py (plugin hook, no Kit import), mcp.py, signing.py, recording.py, client.py
  engines/                 # LAYER 2: built-in manifests + optional engine helpers only.
    manifests/*.toml
    blender/  (build-kind verifier helpers: depends on sdk)
  authoring/               # LAYER 3: host-side task tooling. May import harbor.
    build.py, lint.py      #   ← format/build.py, format/lint.py
    scaffold/              #   ← cli/templates.py
    generate/              #   ← generate/*
    convert.py             #   ← converters/base.py (+ `chamber.converters` entry points)
  environments/            # LAYER 3: Harbor BaseEnvironment backends.
    roles.py               #   one agent/verifier role resolver
    images/{docker,oci,hostvenv}.py
    docker.py, bwrap/
    assets.py
  gpu/                     # LAYER 3: pool, broker, demand (depends on spec only)
  agents/                  # LAYER 3: Harbor BaseAgent subclasses (declare `chamber_track`)
  plugins/                 # LAYER 4: Harbor job plugins
  datasets/                # LAYER 4: ← pack/* (trajectory export), optional extra
  runners/                 # LAYER 4: JobRunner protocol + local runner; cloud runners are plugins
  cli/                     # LAYER 5: Typer wiring only, no business logic
packs/chamber-<bench>/     # adapter + pack.toml + converter.py + (optional) engine manifest
plugins/chamber-cloud-blsc/  # ← cloud/blsc*.py, registers a `chamber.runners` entry point
```

### 5.2 Dependency DAG (enforced)

```
spec  ←  sdk  ←  runtime
  ↑       ↑         ↑
  │       └── engines (manifests, blender helpers)
  │
  ├── gpu ─────────┐
  ├── authoring ───┤   (harbor allowed from here up)
  ├── environments ┤
  ├── agents ──────┤
  │                ▼
  └── plugins, datasets, runners  ←  cli
```

Enforce it with `import-linter` contracts in CI (`layers = cli | runners,plugins,datasets |
authoring,environments,agents,gpu | runtime,engines | sdk | spec`, plus
`forbidden: spec, sdk, runtime -> harbor, pydantic-free check for packs.py`). Add a test that
imports `chamber.spec`, `chamber.sdk` and `chamber.runtime` and asserts that no `harbor`
module was loaded. That is the exact failure in spike probe 4.

### 5.3 Roadmap

#### P0: layering and the Harbor seam (do before more features land)

| ID | Change | Files | Why | Effort |
|---|---|---|---|---|
| P0-1 | **Create `chamber.spec`.** Move schema, runtime_spec, conventions, entry parsing, wire constants, packs and engine registry. Re-export from old paths with a deprecation warning for one release. Make `format/__init__.py` lazy (PEP 562 `__getattr__`, as `agents/__init__.py` already does). | `format/{schema,runtime_spec,conventions,__init__}.py`, `runtime/{entry,world,track}.py`, `packs.py`, `engines/registry.py` | Ends F1. Engine venvs and the OCI rootfs can validate tasks. Removes the 36-module Harbor import from `gpu` and `agents`. | 2–3 d |
| P0-2 | **Break both cycles.** Move `WorldConfig`, `SingleThreadAdapter`, `load_scene_file` out of `engines/mujoco/base.py` into `sdk/`. Turn `runtime/gl.py`'s Kit branch into a `module:function` backend declared in the isaacsim manifest. Move `VERIFIED_RECORD_LOADER` and the other templates from `cli/templates.py` to `authoring/scaffold/`. | `runtime/world_main.py`, `runtime/gl.py`, `engines/mujoco/base.py`, `engines/isaacsim/kit.py`, `cli/templates.py`, `generate/real2sim.py` | Ends F2. A new engine really becomes a manifest. | 1–2 d |
| P0-3 | **Neutral adapter SDK and no core→pack imports.** Rename `MujocoWorldAdapter` → `chamber.sdk.VectorControlWorld` (keep the old name as an alias), make `_number` public, and fix the MuJoCo-specific error text. Delete the 5 `sys.modules` shims and resolve legacy adapter strings through `pack.toml [legacy_adapters]` in `spec/packs.py`. Keep the old strings in `engine_lock` byte-identical: the lock hashes the string, not the resolved module. | `engines/mujoco/{base,libero,metaworld}.py`, `engines/isaacsim/{robodojo,mind2act}.py`, `engines/maniskill3/adapter.py`, `packs/*/adapter.py`, `runtime/entry.py`, `packs.py` | Ends F3 and the cross-distribution cycle. Isaac Sim and SAPIEN packs stop depending on a "MuJoCo" module. | 1–1.5 d |
| P0-4 | **Use Harbor's public compose overlay.** Replace the 3 private overrides with one per-trial overlay in `extra_docker_compose_paths` (0600, world secret + track + hardening + artifacts volume + GPU `device_ids`). Extract `environments/roles.py`. Add contract tests that run against the pinned Harbor: overlay order, role resolution for the separate verifier, `Job.on_*` hooks firing in-process. | `environments/docker.py`, `environments/bwrap/environment.py:300-310`, new `environments/roles.py`, `tests/contract/` | Ends F4. A Harbor bump can no longer silently drop the record secret or world hardening. | 1–2 d |
| P0-5 | **Lock the layering in CI.** `import-linter` contracts and the "no Harbor in spec/sdk/runtime" test. Declare `numpy` / `pyyaml` where they are imported (extras `[blender]`, `[generate]`). | `pyproject.toml`, `tests/unit/test_layering.py` | Keeps P0-1…P0-3 from regressing while parallel workers keep adding code. | 0.5 d |

#### P1: extension surface and image unification

| ID | Change | Files | Why | Effort |
|---|---|---|---|---|
| P1-1 | **Thin CLI.** Move `build_job_config`, `agent_config`, `managed_policy_config`, `gpu_plugin_configs`, `tasks_need_gpus`, `max_trial_vram_gb`, `_run_job` and `summarize` to `chamber/runners/local.py` and `chamber/registry.py`. Agents declare `chamber_track: ClassVar`. | `cli/main.py`, `agents/*.py` | Ends F5. The same job can be built from Python, `harbor run` or tests without Typer. | 2 d |
| P1-2 | **`JobRunner` protocol and cloud as a plugin.** Entry-point group `chamber.runners`; `--runner blsc-ecs|blsc-ackcs` plus `--runner-opt k=v` (pydantic options model per runner). Move `cloud/blsc*.py` to `plugins/chamber-cloud-blsc/`. Install packs remotely with `uv sync --all-packages` (or a wheelhouse) instead of `--no-dev`. | `cli/main.py` run command, `cloud/blsc*.py`, `pyproject.toml` | Core no longer carries 4.2k lines of one vendor. Cloud options no longer fill `chamber run --help`. Closes the remote-pack risk. | 2–3 d |
| P1-3 | **ImageProvider and OCI in bwrap.** `environments/images/{docker,oci,hostvenv}.py`. `RuntimeSpec` carries per-role `workdir/env/copies/image`. bwrap reads them from the spec, not from `parse_dockerfile`, and mounts an OCI rootfs when the role names `deps.docker_image` or an engine image. | `format/build.py` render functions, `environments/bwrap/{environment,layout}.py`, `cloud/oci_rootfs.py`, `format/runtime_spec.py` | Ends F6. The same artifact runs on both tracks, as `docs/cloud-and-images.md` promises. | 3–5 d |
| P1-4 | **Backend-aware lint.** Tag compose rules `requires_backend="docker"`. `chamber run --env bwrap` skips them; then delete the `--skip-lint` injection. | `format/lint.py`, `cloud/blsc_ackcs.py:1572` | Removes a patch; the lint gate stays on for ACKCS. | 0.5 d |
| P1-5 | **Open converters and engines.** Entry-point groups `chamber.converters` and `chamber.engines` (a pack can ship `engines/*.toml`). Move per-benchmark converters into their packs; `converters/base.py` → `chamber.authoring.convert`. Lazy `ALL`. Scaffolds declared by the manifest or pack. | `converters/*`, `engines/registry.py`, `cli/main.py:103-145`, `packs/*` | Passes the 5-minute test without touching core or setting env vars. | 2 d |

#### P2: hygiene and longer-term alignment

| ID | Change | Files | Effort |
|---|---|---|---|
| P2-1 | Rename `chamber/pack/` → `chamber/datasets/` and make it an optional extra | `pack/*`, `cli/main.py` | 0.5 d |
| P2-2 | `pack/collector.py`: read trials through `harbor.models.trial.result`, keeping the raw-dict fallback for local runs | `pack/collector.py` | 0.5 d |
| P2-3 | `VLMBackend` adapter over `harbor.llms.LiteLLM`, keeping the scripted and dummy mocks | `agents/backends.py` | 1 d |
| P2-4 | Make the GPU broker's single-process invariant explicit (assert or document); later move to a file-lock or IPC broker if Harbor runs trials out of process | `gpu/broker.py`, `plugins/gpu.py` | 0.5 d now |
| P2-5 | Publish Chamber tasks as Harbor datasets (`harbor/models/dataset`, `harbor/registry`) so `harbor run -d chamber/<bench>` works | new `authoring/publish.py` | 2 d |
| P2-6 | Split the large modules by responsibility once they have moved: `cloud/blsc_ackcs.py` (1,916 lines: client / plan / bootstrap / host / cleanup are already marked by section comments), `environments/bwrap/environment.py` (1,237), `generate/real2sim.py` (1,326) | as listed | 1–2 d |
| P2-7 | Make Docker Hub mirrors opt-in (`oci_rootfs.DEFAULT_HUB_MIRRORS`) | `cloud/oci_rootfs.py:44` | 0.1 d |

**Order:** P0-5 (guard rails) → P0-1 → P0-2 → P0-3 → P0-4, then P1-1 → P1-2 and P1-3 in
parallel. Total is about 7–9 days for P0 and 10–13 days for P1. Every P0 step is a move or a
rename with re-export shims at the old import paths for one release. `engine_lock` strings and
task files do not change, so no existing task needs to be rebuilt.

---

## Appendix: method

* Chamber→Harbor imports: `grep -rn "from harbor\|import harbor" --include='*.py' src packs converters examples` (44 sites in 13 files).
* Subpackage graph and cycles: a regex over `from chamber.X import` / `import chamber.X`, including function-level imports, then Tarjan SCC over the cross-subpackage edges.
* Harbor import isolation: `python -c "import sys, <mod>; print('harbor' in sys.modules)"` for each module. Harbor is loaded by `chamber.format.schema`, `chamber.gpu.pool` and `chamber.generate.mutate`. It is not loaded by `chamber.packs`, `chamber.engines.registry`, `chamber.runtime.world`, `chamber.pack.lerobot_v3` or `chamber.cloud.oci_rootfs`.
* Harbor APIs checked: `cli/plugin_registry.py`, `cli/job_plugins.py`, `models/job/plugin.py`, `job.py:244-273`, `environments/factory.py:283-295`, `environments/base.py:200-305`, `environments/docker/docker.py:440-495,561-618,1083-1099`, `environments/docker/__init__.py:20-33`, `environments/singularity/`.
* Not verified live: the remote `--no-dev` pack-installation risk (4.3), and the Compose volume-merge assumption in P0-4. Both are marked to be checked before relying on them.
