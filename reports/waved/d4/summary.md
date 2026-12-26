# Wave D4: live 5090b `chamber run -e bwrap` across the 7 build datasets

**Verdict: pass after two real bugs were fixed.** Every oracle scores success 1.0 and every nop 0.0 under `bwrap` on 5090b (GPU 7), the benchmark source tree stays byte-identical, and the exported Harbor bundle lints clean and runs.

Command: `chamber run -d <dataset> -a {oracle,nop} -e bwrap --gpu-ids 7 --jobs-dir /tmp/chamber-waved/d4/jobs --ek engine_image=never` with the patched worktree `src/` on `PYTHONPATH`.

| dataset | tasks | oracle success | nop success | oracle wall (s) | nop wall (s) | engine actually exercised |
|---|---|---|---|---|---|---|
| chamber-blender | bracket-build, scene-stack | 1.0 | 0.0 | 19.7 | 2.1 | Blender 4.2.23 (agent build + verifier Cycles renders) |
| 3dcodebench | image-to-table | 1.0 | 0.0 | 1.8 | 1.6 | pure-Python oracle generator; verifier silhouette |
| 4dcodebench | video-to-bounce | 1.0 | 0.0 | 3.0 | 1.6 | pure-Python oracle simulator + mp4 encode |
| blendergym | lighting-match | 1.0 | 0.0 | 2.4 | 1.4 | Blender 4.2.23 (agent render) |
| bob | rattle-scene | 1.0 | 0.0 | 1.5 | 1.4 | pure-Python reference kernel (shipped oracle) |
| cadquery | flange-mount | 1.0 | 0.0 | 1.5 | 1.5 | pure-Python reference backend (no CadQuery venv on 5090b) |
| sculta | mcp-gear | 1.0 | 0.0 | 1.4 | 1.4 | pure-Python oracle |
| bob (real Bob v1.0.2 binary) | rattle-scene-realbob | 1.0 | 0.0 | 1.6 | 1.4 | real /tmp/bob v1.0.2 (bob eval + path tracer) in bwrap |

Wall time is the whole `chamber run` process (lint, staging, sandbox start, agent, verifier). chamber-blender runs two tasks, each with Blender in the agent and a 6-view Cycles render plus turntable in the verifier.

## Bugs found live and fixed

- **`src/chamber/environments/bwrap/environment.py`**: every build-task verifier scored 0: blender venv imported a stale chamber 0.1.0 wheel without chamber.runtime.verify_runner; bob/cadquery/sculta (no toolchain venv) fell back to chamber-dev whose editable chamber source is not bound into the sandbox (ModuleNotFoundError: chamber). Fix: build tasks on the host OS bind the host's Chamber package read-only at /chamber/py/chamber and set PYTHONPATH=/chamber/py in agent and verifier sandboxes.
- **`src/chamber/format/stage.py`**: `chamber lint` / `chamber run -p` on a `chamber export --harbor` bundle failed with 10 chamber/v04-source findings (bundle treated as a 0.4 source with generated dirs). Fix: is_staged_bundle(): a task.toml starting with STAGED_HEADER is a compiled Harbor bundle; is_v04_task() excludes it; export_task copies such bundles as-is.

Before the bwrap fix, all 7 oracles scored 0.0 (same as nop).

## Source-tree pollution

`/mnt/workspace/chamber/repo_v04/benchmarks`: 0 new or removed paths and 0 changed files across 248 paths (md5 before vs after every run); 0 `environment/`, `tests/`, `.chamber/` or `__pycache__` dirs.

## Harbor export

`chamber export -d chamber-blender --harbor --out /tmp/chamber-waved/d4/export`, then `chamber lint` on both bundles: 0 findings. `chamber run -p <bundle> -a oracle -e bwrap`: bracket-build 1.0, scene-stack 1.0; bundle files unchanged afterwards.

## Real Bob v1.0.2

`BobBuildTool` with the real binary on PATH: backend `cli`, 0.063 s, watertight single shell, bbox 50x50x120 mm. Through `chamber run` in bwrap (task copy whose oracle calls `bob eval`, script in [bob_rattle_scene.pipe](bob_rattle_scene.pipe)): oracle 1.0, nop 0.0.

## Caveats

- 3dcodebench, 4dcodebench, sculta and the shipped bob oracle are pure Python and never call Blender/Bob; only chamber-blender and blendergym exercise real Blender in these trials
- cadquery oracle ran on its pure-Python reference backend: no CadQuery venv exists on 5090b and installing one was out of disk budget
- no build task requests a GPU, so GPU 7 was leased but unused (gpu_ids=[] in the sandbox records)
- first real-Bob attempt scored render_valid=0 (object cover 0.84 > 0.8 with Bob's default framing); an explicit camera brought cover to 0.68 and success to 1.0

![gallery](build_bwrap_live_gallery.png)
