# Changelog

All notable changes to **Chamber** are documented here and published on
[GitHub Releases](https://github.com/tsinghua-fib-lab/chamber/releases).

## [v0.1.5](https://github.com/tsinghua-fib-lab/chamber/releases/tag/v0.1.5) — 2026-12-27

### Highlights
- **Hub adapter settings (#28)** — Simulator workers now receive documented runtime settings for Hub adapters, including RoboDojo extensions, RoboCasa assets and the RUA-Bench planner.
- **Verifier timeout (#29)** — Set `runtime.verify_timeout_s` in `dataset.toml` or use `CHAMBER_VERIFY_TIMEOUT_S` to give slow verifiers more time without extending step or reset timeouts.

### Upgrade
```bash
uv tool upgrade chamber-framework
```

---

## [v0.1.4](https://github.com/tsinghua-fib-lab/chamber/releases/tag/v0.1.4) — 2026-12-27

### Highlights
- **Harbor-Aligned Resume, Provenance & Content Locks (#9, #11, #12)**:
  - Protects existing run directories and LeRobot/veRL exports from accidental overwrites when `--resume` is omitted, validates YAML+CLI merged resume settings strictly, archives stale top-level reports before re-scoring, and repairs truncated JSONL tails safely.
  - Locks task, grader, and static `metric.py` import graphs by SHA-256 (`task_digest.py`), stabilizes cross-shard ordering/deduplication (`task_sources.py`), refuses silent cross-commit score merges, and adds Harbor-style `-f/--filter-error-type` selective retries (defaulting to `CancelledError` + missing episodes).
- **Full-Denominator Scoring, Protocol Parity & Multi-Dataset / GRPO Support (#10, #18, #19, #20, #21, #22, #23)**:
  - Unifies full-denominator `by_tag` and overall scoring across native policy, harness, resume, and offline `chamber score`, reporting both official and completed-only rates while keeping errors at `reward = 0`.
  - Enforces explicit `EpisodeSpace` protocol constraints (`official_fields`, `state_field`, `allow_diagnostic_out_of_range`, `wrap_seed`) with fail-closed conflict validation before diagnostic filtering, per-dataset official scoring on multi-dataset runs, and per-dataset GRPO sibling detection (preserving `stats.json` as `diagnostic_only` while keeping official single-trial runs strict).
- **Hardened `vlm-tools` & `responses_client` Cost / Failure Guards (#16, #17, #18, #19, #20, #21, #22, #23, #24, #25, #26)**:
  - Latches trusted mid-command success without leaking success signals to the VLM, classifies `ProviderTimeoutError` with `timeout_phase` (`queue`/`backoff`/`request`) and `request_dispatched`, decouples long-reasoning idle timeouts (`--request-timeout`), validates model identity before truncation, adds a 5-turn idle circuit breaker, and streams per-episode ATIF output to avoid RAM buildup.
  - Enforces `--max-output-tokens` (default `16384`) and hard `--max-episode-tokens` pre-request reservation + immediate post-turn cutoff (taking conservative upper bounds across aliases/SSE snapshots, extracting billed usage from JSON and WHATWG CRLF/CR/LF + UTF-8 BOM SSE errors, halting retries on billed 429/502/503 responses, and clearing unbilled zero usage before retrying).
- **Security Isolation, Warm-Pool Reliability & Faster CI (#13, #14, #15, #21)**:
  - Enforces stdlib-only allowlisted worker environments (`subprocess_env.py`) compatible with all 18 `chamber-hub` datasets while blocking secret/credential leakage, unifies `bwrap --clearenv` + private `/proc`, adds `breaks_world()` eviction and transactional `WarmWorldPool` cancellation rollback, fixes Open-RUA non-zero exit handling, and enables parallel `pytest-xdist` CI (~1.5m).

### Upgrade
```bash
uv tool upgrade chamber-framework
```

---

## [v0.1.3](https://github.com/tsinghua-fib-lab/chamber/releases/tag/v0.1.3) — 2026-12-27

### Highlights
- **Checkpointed Full-Denominator Rollout & `--resume`**: Freezes planned episodes in `manifest.json` (with `chamber_version` & `dataset_commit`), appends per-episode `episodes.jsonl` atomically, counts failed/missing episodes in the denominator, and resumes cleanly with `--resume`.
- **Harbor-Aligned Official Scoring (`chamber score` & `metric_script`)**: Datasets can declare an optional `metric_script = "metric.py"` in `dataset.toml` executed with Harbor's `-i/-o` CLI contract; `chamber score <run_dir>...` merges shards and computes official benchmark scores offline.
- **Unified Minimal Tool-Calling Harness (`vlm-tools`) & Calibrated Depth Deprojection**: Added a clean model-agnostic tool loop (`move_eef`, `inspect_depth`, `wait_steps`, `finish`/`give_up`, plus capability-gated `move_base`/`set_hand`) and pure-NumPy calibrated depth deprojection (`geometry.py`).
- **Standard OpenAI Responses API SSE Client (`responses_client.py`)**: Added `--harness-runtime responses|responses-sync`, `--reasoning-effort`, `--api-key-file`, verbatim multi-turn `reasoning` item round-tripping, bounded 429 `Retry-After` backoff, and loopback proxy bypass.
- **RL Warm-Pool & Adapter Ergonomics**:
  - Trusted local `adapter` and `adapter_kwargs` overrides on `WorkerSpec.from_task(...)` and `chamber verify-warm-reset` (strictly local-only, narrowing-only bounds).
  - Per-target `reset_options` on `MultiTaskWorldPool.prefetch_batch` (accepting `RolloutRequest` or 3-tuples) plus `prefetch(..., queue=...)`.
  - Fixed action-exception classification (`applied == 0` pre-physics `InvalidActionError` no longer kills healthy warm workers; `applied > 0` stays non-retryable) and per-action stale `receipt` cleanup on zero-tick steps.
  - Added optional `--commit` / `commit` pinning in `chamber datasets registry` and restored CPU-only lint + unit-test CI (#2).

### Upgrade
```bash
uv tool upgrade chamber-framework
```

---

## [v0.1.2](https://github.com/tsinghua-fib-lab/chamber/releases/tag/v0.1.2) — 2026-12-26

### Highlights
- **Interactive Scalar Rollout Leases (`pool.lease_session`)**: Exposed `WorldSession` on both `WarmWorldPool` and `MultiTaskWorldPool` so native RL and VLM training engines can lease pre-reset simulator workers step-by-step with raw arrays (zero HTTP/Base64 overhead) and automatically return workers to background speculative reset.
- **GRPO Prefetch Cache Fix**: Keyed `PrefetchQueue` slots on physical `reset_options` rather than per-episode index, lifting GRPO group prefetch hit rates from 0% to 100%.
- **Closed-Loop Tick Hook & Runtime Equivalence CLI**: Added `adapter.commands(action)` hook, nested `receipt` passthrough, and `chamber verify-warm-reset` to verify warm-reused vs. fresh simulator equivalence.

### Upgrade
```bash
uv tool upgrade chamber-framework
```

---

## [v0.1.1](https://github.com/tsinghua-fib-lab/chamber/releases/tag/v0.1.1) — 2026-12-26

### Highlights
- **Harbor-Style Zero-Clone CLI**: `chamber datasets pull <suite>` fetches directly from `tsinghua-fib-lab/chamber-hub` via sparse checkout without cloning the full Hub repository, while keeping zero-copy local directory precedence offline.
- **Deployment Topology & Sizing Guide**: Documented colocated (A100/A800/H100 for non-Isaac suites) vs. disaggregated (RTX RT-Core GPUs for Isaac Sim / Genie Sim) setups, plus `--calibrate-vram` and `--workers auto`.
- **DirectVLM Plugin Execution**: Fixed CLI execution path for custom `chamber.direct_vlm` plugins across both `eval` and `rl` modes.
- **24h Release Update Notice**: Added non-intrusive CLI update check (`update_check.py`) against GitHub Releases.

### Upgrade
```bash
uv tool upgrade chamber-framework
```

---

## [v0.1.0](https://github.com/tsinghua-fib-lab/chamber/releases/tag/v0.1.0) — 2026-12-26

### Highlights
- Initial public release of **Chamber** under Apache-2.0.
- Warm-pool multi-worker simulator orchestration, OCI / bubblewrap / process sandboxes, and unified eval & RL rollout pipelines.
