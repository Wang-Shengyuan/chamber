# Chamber Design Principles (The Elegance Constitution)

This document is Chamber's architectural north star. Re-read it before adding any new
simulator engine, task format field, rollout scheduler feature, or Harbor integration.
When an implementation feels hacky, stop and refactor the abstraction instead of bolting
on a patch.

---

## 1. What We Learn from Harbor (and Where We Must Surpass It)

### Adopt from Harbor
1. **Pure, side-effect-free contract models (`harbor/models/` → `chamber/spec/`):**
   Schemas, intermediate representations, conventions, and manifests must be pure data
   models (stdlib + Pydantic only). Never import orchestration, Docker, or Harbor into
   the contract layer.
2. **Declarative Capability Tables (`harbor/environments/capabilities.py` → `EngineCapabilities`):**
   Every backend declares *what it can do* via typed capability fields rather than having
   core code branch on backend names. Preflight, lint, GPU packing, and scheduling read
   capabilities, never engine IDs.
3. **Minimal core protocols + event/entry-point plugins:**
   External authors extend Chamber through small, orthogonal protocols (`WorldAdapter`,
   `BatchedWorldAdapter`, `BaseJobPlugin`) and standard Python entry points
   (`chamber.engines`, `chamber.packs`, `chamber.converters`, `harbor.plugins`), never
   by editing Chamber core.

### Surpass Harbor
1. **Keep the kernel small and sharp:**
   Harbor carries 212k LoC across 35+ subpackages (hub, db, viewer, hosted, telemetry).
   Chamber's core (`spec` + `sdk` + `runtime`) must remain tiny, auditable, and strictly
   Harbor-free so it runs effortlessly inside lightweight engine venvs and OCI rootfs.
2. **First-class physical-world & GPU capabilities:**
   Harbor's `EnvironmentResourceCapabilities` stops at `fractional_cpus`. Chamber extends
   the same capability-driven elegance to physical simulation and GPU compute:
   - `paradigm`: `interactive_world` vs. `artifact_build`
   - `parallelism`: `single_env` vs. `vectorized` (`max_envs`)
   - `lifecycle`: `cold_sandbox` vs. `warm_reset` + optional `prewarm_jit`
   - `resources` & `transport`: `vram_gb`, `headless_gl`, `http` / `unix_socket` / `mcp_native`

---

## 2. The Five Iron Rules of Chamber Elegance

1. **Zero engine-name `if` branches in core:**
   If onboarding a new simulator (`Genesis`, `MuJoCo Warp`, `Newton`, `MotrixSim`, `Bob`,
   `Sculta`, `CadQuery`, ...) tempts you to write `if engine == "..."` inside `src/chamber/`,
   STOP. Extract the missing orthogonal capability into `chamber.spec` + `chamber.sdk`.
2. **Zero circular dependencies & strict bottom-up DAG:**
   `spec` → nothing; `sdk` → `spec`; `runtime` → `spec` + `sdk`; Harbor is only allowed
   in upper host layers (`format`, `environments`, `plugins`, `runners`, `cli`). Enforced
   by `tests/unit/test_layering.py` in CI.
3. **Zero private upstream overrides:**
   Integrate with Harbor exclusively via public APIs (`extra_docker_compose_paths`,
   `BaseEnvironment`, `BaseAgent`, `BaseJobPlugin`), backed by contract tests in
   `tests/unit/test_harbor_contract.py`.
4. **One Rollout Engine, Dual Mode (`eval` vs. `rl`), Zero Compromise:**
   Leaderboard evaluation (`eval`: cold isolated sandbox, `no-network` verifier, signed
   record) and VLM/VLA post-training (`rl`: VRAM-packed `WarmWorldPool`, GPU vectorized
   envs, shared batched inference with KV-cache affinity, `veRL AgentLoop` token/image/mask
   output) share one unified scheduling kernel configured by explicit mode flags.
5. **Prove extensibility by convergence to zero core diff:**
   Early wave onboarding may refine `spec` and `sdk` cleanly (never with patches). Once
   converged, onboarding subsequent new simulators and benchmarks must require **0 lines
   of Chamber core edits** and **0 lines of hand-written container plumbing**.
