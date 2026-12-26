---
name: Bug Report (Framework / Simulator / Sandbox)
about: Report a reproducible bug in Chamber runtime, rollout scheduler, sandbox, or CLI.
title: "[Bug]: "
labels: bug
---

> **Note:** Chamber is model- and prompt-neutral. For model-private prompt formats, action schemas, or decoding parameters, please implement a `chamber.direct_vlm` plugin in your own package (see README -> *Bring Your Own Model*). Use this template for **Chamber runtime, simulator adapter, sandbox, or rollout infrastructure** bugs.

### Summary
A clear, concise description of the bug.

### Minimal Reproduction
- **Chamber version / commit**:
- **Command run**:
  ```bash
  # exact chamber CLI or Python command
  ```
- **Benchmark / Task** (e.g., `libero@1.0`, `robotwin@2.0`, `geniesim@4.0`):
- **Sandbox / Mode** (`--mode eval` / `--mode rl`, `--sandbox local` / `--sandbox oci` / `--env bwrap` / `--env docker`):

### Environment
- OS & kernel (`uname -a`):
- GPU(s) & NVIDIA driver (`nvidia-smi --query-gpu=name,driver_version --format=csv,noheader`):
- Python version:

### Expected vs. Actual Behavior
- **Expected**:
- **Actual** (paste traceback, worker log, or `stats.json` excerpt — please redact any API keys or internal hostnames):
