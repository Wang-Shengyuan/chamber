# Chamber Agent & Contributor Guidelines

## Platform Scope
- **Supported**: Linux (full simulator, GPU, `bwrap`/OCI sandbox, and rollout server) and macOS (CLI, planning, offline scoring, remote control).
- **Not supported**: Native Windows (Windows users should use WSL2). Do not add native Windows symlink or subprocess workarounds.

## Harbor Alignment & Scoring Invariants
- Keep CLI flags, resume semantics (`task_digest`/`grader_digest` lock, `-f/--filter-error-type` defaulting to `CancelledError` + missing episodes), and official scoring contracts aligned with Harbor.
- Official scores always use the full planned denominator (`completed + errored + missing`); errored/missing episodes count as `0` in `success_rate` and are excluded from `completed_success_rate`.
- Never leak host credentials (`OPENAI_*`, `CHAMBER_POLICY_API_KEY`, cloud/git/proxy secrets) into simulator workers, supervisors, `bwrap`, or `metric.py` subprocesses (`src/chamber/sdk/subprocess_env.py`).
- Eval mode with `bwrap` requires private `/proc` (`mount` mode); never silently downgrade to host-shared `/proc` or `local`.

## Standard Verification Commands
- Lint & format:
  - `uv run ruff check .`
  - `uv run ruff format --check src tests converters`
- Targeted unit tests (fast local loop):
  - `CHAMBER_CACHE_DIR=$(mktemp -d) uv run pytest tests/unit/<target>.py`
- Full parallel unit suite:
  - `CHAMBER_CACHE_DIR=$(mktemp -d) uv run pytest tests/unit -n auto --dist loadscope`

## PR & Real-Machine Gate
- Never push directly to `main`; always open a PR (use Draft PRs so GitHub Linux CI runs in parallel with review and real-machine checks).
- Preserve external contributors' commit history when polishing community PRs.
- Changes touching GPUs, simulators, adapters, sandboxes (`bwrap`/OCI), warm pools, or eval runners MUST be verified on a real Linux + NVIDIA GPU host before marking ready or merging (GitHub CPU CI has no GPU, simulator, or live `bwrap`).
- Distill every real bug caught in review, Linux CI, or real-machine tests into a fast automated regression test in the same PR.
