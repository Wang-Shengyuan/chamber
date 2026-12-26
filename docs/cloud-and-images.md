# Chamber Cloud Execution & Image Distribution Strategy

This document records Chamber's agreed **dual-track image & cloud execution architecture**, empirical findings on BLSC (Beijing Supercomputing Center AI Cloud), and the unified OCI bridge that lets the exact same Docker image run on both Docker hosts and daemonless container clouds.

---

## 1. Dual-Track Deployment Specification

| Track | Target Use Case | Runtime Backend | Image / Environment Source |
|---|---|---|---|
| **External Release & Official Leaderboard (Harbor-Standard)** | Open-source users, external benchmark authors, reproducible leaderboard runs | `--env docker` (local / cloud GPU host), `--env blsc` (BLSC ECS VM with full Docker), Modal, etc. | Standard **Docker / OCI images** published to public registries (GHCR, Docker Hub, Aliyun ACR), referenced via `[metadata.chamber.{world,agent,verify}.deps].docker_image` in `task.toml`. |
| **Lab Development & High-Throughput Data Generation** | Fast iteration, low-cost batch rollouts (from `¥0.30/h` for 0.1× RTX 5090 vGPU) | `--env blsc-ackcs` (BLSC Container Cloud + `bwrap` sandbox) | BLSC node-cached **public base image** (`PyTorch-25.01-py3`) + zone-wide persistent shared storage **`/root/shared-nvme/chamber-cache`** (50 GB free per zone) holding `uv` caches, engine environments, and assets. |

### Key Rule: Never Fork Task Definitions Between Tracks
Benchmark authors always write **one** Chamber Format v0.3 task (`task.toml` + optional `deps.docker_image` / `deps.pip` / `deps.apt`). Execution backends adapt to the task, never the other way around.

---

## 2. Empirical BLSC Findings (Dec 2026)

1. **BLSC Cloud Server (`--env blsc`, ECS VM)**:
   - Has a full Docker daemon + NVIDIA Container Toolkit.
   - Directly pulls arbitrary standard Docker images (GHCR / Docker Hub / Aliyun ACR) and runs Chamber's production two-container Docker Compose isolation + separate Verifier.
   - Best for official release checks, full Docker verification, and external Harbor parity.

2. **BLSC Container Cloud (`--env blsc-ackcs`, vGPU + `bwrap`)**:
   - Supports fractional RTX 5090 / 4090 vGPUs (`0.1 / 0.25 / 0.5 / 1.0` GPU, auto-selected from `task.toml` `resources.vram_gb`) and Chamber's exact unprivileged `bwrap` isolation (`--unshare-net`, `setpriv`, read-only rootfs, `PR_SET_DUMPABLE=0`).
   - **No nested Docker daemon** and cannot point directly at external `ghcr.io/...` registries in `CreateServices`.
   - **Public base image + `/root/shared-nvme` beats `ackci` private snapshots for lightweight workloads**:
     - Public image (`PyTorch-25.01-py3`, pre-cached on BLSC hosts) + warm `/root/shared-nvme` cache: **167.2 s** end-to-end (`uv` prepared 100+ packages in **701 ms**, `¥0.0139/run`).
     - Private `ackci` snapshot (`chamber-base-v1`, `ackci-0nek15vkwin1yup9`): **347.3 s** end-to-end (`¥0.0289/run`, plus ~15 min snapshot build time, and requires `StopServices(stoppedMode=1)` before `CreateImages`).
   - **Rule of thumb on ACKCS**:
     - Lightweight / Python / MuJoCo tasks → use default public image + `/root/shared-nvme`.
     - Heavyweight multi-10 GB engines (Isaac Sim, Blender, ManiSkill3) → either unpack once into `/root/shared-nvme/engines/<engine_id>/` or bake an `ackci` custom image via `scripts/bake_ackcs_base_image.py`.

---

## 3. Unified Future Bridge: Harbor-Style Standard Docker Images Inside Container Clouds (No Docker Daemon)

To get **true single-artifact portability**—where authors publish **one standard Docker/OCI image** and users can run it identically on Docker, BLSC ECS, Modal, **and** BLSC ACKCS container cloud—Chamber can add a rootless OCI rootfs cache layer for `bwrap`:

```text
Published Standard Docker/OCI Image (GHCR / Aliyun ACR)
   ├──▶ --env docker / --env blsc (ECS) ──▶ `docker pull` + Docker Compose (native)
   └──▶ --env blsc-ackcs (Container Cloud, no Docker daemon)
          └──▶ Rootless OCI pull (`skopeo`/`umoci` or `crane export`)
                 ──▶ Unpack once into `/root/shared-nvme/oci/<image_sha256>/rootfs`
                 ──▶ `bwrap --ro-bind <rootfs> / ...` (0s cached reuse, Harbor-identical image!)
```

### Why This Solves Both Worlds
1. **Standardized publishing**: Benchmark authors only ever build and push standard Docker images (100% Harbor-compatible).
2. **Fast & cheap container cloud**: BLSC ACKCS still boots the node-cached public image quickly, then mounts the unpacked OCI image rootfs read-only from `/root/shared-nvme` in 0 seconds on all subsequent runs—zero nested Docker daemon needed and zero slow `ackci` private-image cold pulls.
