# Chamber core-diff convergence (Waves 0 to 2)

**Verdict (good news): five new engines and benchmarks went in with 0 lines of Chamber core
edits.** `git diff src/chamber/` is 0 lines and no file under
`src/chamber/` names Newton, MotrixSim, CadQuery, BlenderGym or RoboTwin.

![core diff convergence](core_diff_convergence.png)

## What the curve shows

* **Wave 0 (foundation)**: 6,156 core lines for 6 benchmarks
  (1,026 per benchmark). Each engine's adapter and world
  entrypoint lived in `src/chamber/engines/` (5,083 of those lines).
* **Wave 1 (capability forging)**: 2,852 core lines for 7 benchmarks
  (407 per benchmark), 1,712 of them in
  the contract layers (`build.inputs` / `verify.judge` / media, then `EngineCapabilities`,
  `BatchedWorldAdapter`, `BuildEngineTool`, mesh checks) and 36 in
  `src/chamber/engines/` (manifest `[capabilities]` tables). The engines themselves moved
  into packs.
* **Wave 2 (convergence)**: 0 core lines for 5 benchmarks. Three ship their
  own engine manifest (`newton@1.0`, `motrixsim@1.0` with its own `[graphics]` EGL backend,
  `cadquery@2.4`); BlenderGym and RoboTwin 2.0 are pure packs on the existing
  `blender@4.2` and `maniskill3@3.0` engines.
* **Hand-written container plumbing**: 0 lines in every wave. `chamber build` has generated
  every Dockerfile, compose file and `test.sh` since Wave 0, so this column did not converge;
  it stayed at 0. What did converge is the per-engine code inside core.

## Measured data

| wave | onboarded | commit(s) | core lines | spec/sdk/format | engines/ in core | hand-written plumbing |
|---|---|---|---:|---:|---:|---:|
| 0 | LIBERO | `be84e0a` | 1,308 | 100 | 1,065 | 0 |
| 0 | Meta-World | `91f23ff` | 172 | 0 | 172 | 0 |
| 0 | ManiSkill3 | `27a822f` | 459 | 0 | 459 | 0 |
| 0 | Blender | `5760bfa` | 1,753 | 156 | 1,524 | 0 |
| 0 | RoboDojo | `ccfc5d9` | 1,422 | 24 | 840 | 0 |
| 0 | Mind2Act | `9ccf2de` | 1,042 | 16 | 1,023 | 0 |
| 1 | RoboCasa, 3DCodeBench, 4DCodeBench | `77b6fe5`, `5d46549` | 1,757 | 653 | 0 | 0 |
| 1 | Genesis, MuJoCo Warp, Sculta, Bob | `6848736` | 1,095 | 1,059 | 36 | 0 |
| 2 | Newton | working tree | 0 | 0 | 0 | 0 |
| 2 | MotrixSim | working tree | 0 | 0 | 0 | 0 |
| 2 | CadQuery | working tree | 0 | 0 | 0 | 0 |
| 2 | BlenderGym | working tree | 0 | 0 | 0 | 0 |
| 2 | RoboTwin 2.0 | working tree | 0 | 0 | 0 | 0 |

Core work that onboarded no benchmark (not plotted):

* `c45a460` P0 layering refactor (spec/sdk split, zero cycles, Harbor overlay): 10,221 core lines.
* `8514eb0` Chamber Format v0.3 (host-path-free RoboDojo / Mind2Act): 1,720 core lines.

Reproduce: `uv run --no-project --with matplotlib python reports/convergence/plot_convergence.py`
(stdlib + git for the numbers; matplotlib only for the figure). Raw numbers: `summary.json`.

## Caveats

* A "core lines" figure is the whole onboarding commit's diff under `src/chamber/`, so it
  also counts work that shipped in the same commit (for example the engine registry in the
  LIBERO commit and the v0.3 build/verify primitives in the RoboCasa / 3DCodeBench /
  4DCodeBench commit). Wave 1 commits onboarded several benchmarks at once, so the per-benchmark
  value is the commit total divided evenly.
* No Wave-2 engine ran for real on this macOS host, except CadQuery: real CadQuery 2.8.0 (in
  an ephemeral `uv run --with cadquery` env) built the oracle flange, and the stdlib verifier
  scored its OpenCASCADE-tessellated STL 1.0. The Newton, MotrixSim and RoboTwin backends are
  written against their published APIs and were not executed; CI runs the deterministic
  reference backends, and every signed record names its backend (`physics_backend`).

## Friction observed (nothing in `src/chamber/` was edited)

1. **Closed-world tests outside Wave-2A's file boundary fail as soon as new examples exist.**
   `tests/unit/test_capabilities_and_wave1.py::test_existing_locks_are_byte_identical` treats
   every example that is not one of the four Wave-1 tasks as "pre-Wave-1" and asserts that it
   uses none of `camera_hw` / `stages` / `base` / `torso` / `dof`. Three Wave-2 examples must
   use them (Newton `stages`, MotrixSim `base` + `dof`, RoboTwin `stages` + `dof` +
   `camera_hw`), so 3 of its parametrizations fail. Their locks are fine (the same test's lock
   assertion passes before the field assertion). Fix (outside this boundary): pin
   `OLD_EXAMPLES` to the pre-Wave-1 list. `tests/unit/test_converters.py` (example count and
   `converters.REGISTRY` parity, +15 parametrizations for the new examples) and
   `tests/unit/test_docs.py` (`docs/benchmarks.md` amortization table) are closed-world in the
   same way; both were already failing after Wave 1.
2. **`chamber build` has no `--check` flag and `chamber lint` needs the Docker CLI.** Up-to-date
   checks therefore use `build_task_dir(path, check=True)`, and lint runs every rule except
   Harbor's `docker compose config` checks on this host (no Docker CLI), as in the Wave-1
   tests. Compose checks were not run.
3. **`uv.lock` does not list the five new workspace members.** They are installed with
   `uv pip install -e` and the root `pyproject.toml` glob (`packs/*`) already covers them, but
   a `uv lock` by the owners of `pyproject.toml` / `uv.lock` will add them.
4. **Vendored stdlib files need Python 3.10+.** The BlenderGym renderer and the build kernels
   use `X | Y` annotations, so the oracle fails under macOS's system Python 3.9. The engine
   images pin Python 3.12, where it runs.
