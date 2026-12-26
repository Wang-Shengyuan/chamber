# OCI rootfs + bwrap on BLSC ACKCS: live spike report

**Verdict: feasible.** A standard Docker Hub image (`python:3.12-slim`, Debian 13) was pulled
with no Docker daemon inside a BLSC ACKCS vGPU container, unpacked once into the zone's shared
NVMe cache, and run under Chamber-style `bwrap` as uid 62900 with a read-only `/`, no network,
`PR_SET_DUMPABLE=0`, Chamber's own in-sandbox exec server, and working CUDA on the RTX 5090
vGPU. All 5 probes passed in both live runs.

Tools: [`src/chamber/environments/oci_rootfs.py`](../src/chamber/environments/oci_rootfs.py) (stdlib-only
puller/unpacker + `build_oci_bwrap_argv`), [`scripts/probe_ackcs_oci_bwrap.py`](../scripts/probe_ackcs_oci_bwrap.py)
(live probe), raw data of the last run in `docs/oci-ackcs-spike-report.json`.

## Runs and cost

| Run | What it showed | Container lifetime | Cost |
|---|---|---|---|
| 1 | Cold pull; found the `/root` traversal and vGPU-limit issues | 354.9 s | ¥0.0296 |
| 2 | Re-verified after fixes; cross-container cache hit | 232.9 s | ¥0.0194 |
| **Total** | | | **¥0.049** |

Both on `vgpu.split10.rtx5090.xeon6530.xlarge` (0.1 GPU, 3.2 GB VRAM, 1 vCPU, ¥0.30/h,
PostPaid), image `PyTorch-25.01-py3` (Ubuntu 24.04.1, kernel 5.15.0-119, `/root` mode 700,
bubblewrap 0.9.0, util-linux `setpriv`). Each container was deleted in `finally`; afterwards
`chamber cloud ackcs list --zone cn-zhongwei-ec` returned `0 service(s)` and the ledger
`~/.chamber/blsc_ackcs_active.json` was `{"instances": []}`.

## Results

| # | Probe | Result | Evidence |
|---|---|---|---|
| 1 | Cold pull + unpack `python:3.12-slim` | PASS | Run 1, via `docker.1ms.run` (first mirror tried). 41.3 MiB compressed in 4 layers, download 190.2 s, unpack 60.2 s (4443 files, 709 dirs, 502 symlinks, 1 hardlink), 114.3 MiB rootfs at `/root/shared-nvme/chamber-cache/oci/c0f2c86b…/rootfs`. Manifest digest `sha256:c0f2c86b…` (linux/amd64 picked from index `sha256:d3483490…`). |
| 2 | Warm cache hit | PASS | Same container: 8.3 ms, 0 network calls (the opener raised on any use). New container in run 2: 74 ms for the first lookup, 3 ms for the second, so the shared NVMe cache survives across containers. |
| 3 | Image's `python3` inside bwrap | PASS | `/etc/os-release` = Debian GNU/Linux 13 (trixie), not the host's Ubuntu 24.04. `sys.executable` = `/usr/local/bin/python3.12` (3.12.16). `getuid() == 62900`. Dumpable went 1 -> 0. Writes to `/etc`, `/usr` and `/` failed with `EROFS`; `/tmp` writable. TCP connect gave `ENETUNREACH`; only `lo` exists. The host marker file in `/root` and `/root/shared-nvme` were not visible. |
| 4 | Chamber code bound read-only at `/opt/chamber` | PASS | `import chamber` (0.1.0) worked on the image's Python. Chamber's real exec server (`environments/bwrap/server.py`) started (`CHAMBER_BWRAP_READY`) and answered `ping` and `exec`, which printed `62900` / `debian 13` / `3.12.16`. A write to `/opt/chamber` failed with `EROFS`. `/opt/chamber` does not exist in the image, so this also exercised the tmpfs-root fallback. |
| 5 | GPU inside the OCI rootfs | PASS | Bound `/dev/nvidia{0,ctl,-uvm,-uvm-tools}` plus 18 host libs from `/usr/lib/x86_64-linux-gnu` (`libcuda.so*`, `libnvidia-*.so*`) at `/opt/chamber-nvidia/lib`. `open("/dev/nvidia0")` worked, `cuInit(0)=0`, 1 device (`NVIDIA GeForce RTX 5090`), context created, a 64 MiB `cuMemAlloc` succeeded, `nvmlInit` worked, driver 570.172.08. |

### Launch styles (probe 3)

| Style | Result | Why |
|---|---|---|
| Host `setpriv --reuid=62900` + bwrap, rootfs on `/root/shared-nvme` | **fails** | `bwrap: Can't find source path …/rootfs: Permission denied`. `/root` is 0700, and bwrap resolves the bind source as uid 62900. |
| Same, through Chamber's `staging.py` (root-side bind mount) | **fails** | `staging: failed to write the identity uid/gid map`. The ACKCS container cannot write a full `0 0 4294967295` identity map. |
| Host `setpriv` + bwrap, rootfs copied to `/opt` (0755) | **passes, adopted in run 2** | `cp -a` of the 114 MiB rootfs to container-local disk took 30.7 s. The process really is unprivileged: the image's own 0700 `/root` gives `EACCES`. |
| bwrap `--unshare-user --uid 62900` only, as root | passes | Run 1's fallback. Inside, uid is 62900, but the host side is root (the 0700 image `/root` is listable), so it is weaker isolation. |

`bwrap --unshare-user --uid/--gid 62900` sets the uid the sandbox sees, so the image does not
need `setpriv` (`python:3.12-slim` happens to ship `/usr/bin/setpriv`; it was not used). The
host `setpriv` runs before bwrap. `/proc/self/uid_map` reads `62900 0 1` in both passing
styles because bwrap nests a second user namespace. The `EACCES` on the image's `/root` is
what proves the setpriv style is unprivileged.

### vGPU memory limit (HAMi-core)

The 0.1-GPU slice is enforced in user space, not by the driver. The host has
`/etc/ld.so.preload = /usr/local/vgpu/libvgpu.so` and env vars `CUDA_DEVICE_MEMORY_LIMIT_0=3260m`,
`CUDA_DEVICE_SM_LIMIT=10` and `CUDA_DEVICE_MEMORY_SHARED_CACHE=/usr/local/vgpu/<uuid>.cache`.

| Inside the OCI rootfs | CUDA context total memory |
|---|---|
| Host process (baseline) | 3260 MiB |
| Driver libs only (probe 5 as above) | **32119 MiB (the whole 5090)** |
| + `LD_PRELOAD=/usr/local/vgpu/libvgpu.so`, the `CUDA_DEVICE_*` env vars, read-write bind of `/usr/local/vgpu` (run 2) | 3260 MiB |

Run 1 tried the preload with a read-only `/usr/local/vgpu` and segfaulted (rc 139):
`HAMI-core ERROR … Fail to lock shrreg …: errno=9`. The directory is mode 0777 (`nobody`),
so the read-write bind also works for uid 62900. `build_oci_bwrap_argv` gained
`extra_rw_binds` for this.

## Quirks found and fixed

- **Mirror CDN blocks urllib's User-Agent.** `docker.1ms.run` answers the manifest, then
  redirects blobs to CloudFront, which returns 403 to `Python-urllib/3.x`. The puller now
  sends `User-Agent: chamber-oci/0.1`, and the fake registry in the unit tests rejects
  `Python-urllib` to guard against a regression. The bearer token goes in an unredirected
  header, so it never reaches the CDN.
- **Mount points missing from a read-only rootfs.** `--ro-bind <rootfs> /` cannot take a bind
  at `/opt/chamber` when the image lacks it. When any bind target is missing,
  `build_oci_bwrap_argv` switches to `--tmpfs /`, binds each top-level entry of the rootfs
  read-only, rebuilds only the ancestors of the target, and ends with `--remount-ro /`.
- **`/root` cache is not traversable** and **HAMi preload is needed**; both are described above.

## Takeaways for `--env blsc-ackcs` with OCI images

1. **Where the rootfs lives.** The shared cache is only mounted under the 0700 `/root`, and
   `staging.py` does not work in ACKCS. Choose one of these:
   (a) copy the rootfs to `/opt/chamber-run/oci/<digest>` once per container (30.7 s for
   114 MiB, then reused by every trial);
   (b) `chmod o+x /root`, which allows traversal but not listing (cheapest, but it changes the host);
   (c) run bwrap as root with `--uid 62900` (works, but the host side is root).
   I recommend (a) by default and (b) as an opt-in.
2. **Always forward HAMi when present.** If `/etc/ld.so.preload` names `libvgpu.so`, pass
   `LD_PRELOAD`, the `CUDA_DEVICE_*` env vars, and a read-write bind of its directory into the
   sandbox. Without them, a sandboxed agent sees and can use the whole 32 GB card instead of
   its 3.2 GB slice.
3. **GPU libs.** Bind `/usr/lib/x86_64-linux-gnu/{libcuda.so*,libnvidia-*.so*}` to a private
   dir plus `LD_LIBRARY_PATH`. Do not overlay the image's `/usr/lib`. glibc in Debian 13 loaded
   the host's 570 driver libs without trouble.
4. **What can run inside arbitrary images.** Chamber's stdlib-only parts (the exec server,
   staging) run on any image Python 3.10 or newer. `chamber.format` and `chamber.runtime` need
   `harbor` and `pydantic`, so world and verifier code inside an image needs a bound venv or
   wheelhouse built for that image's Python and libc.
5. **Cold-start budget.** A cold pull on the 1-vCPU tier took about 4 minutes (190 s download
   at about 0.2 MiB/s through the mirror, 60 s unpacking onto shared NVMe). The same pull took
   12.5 s from a dev Mac. The zone-shared cache turns later containers into a 74 ms lookup, so
   pre-pull images once per zone. Pulling or unpacking on a bigger tier, or unpacking to local
   disk first, would cut the 60 s.

## Not yet proven

- That uid 62900 cannot actually allocate past 3.2 GB under HAMi. The probe compared only the
  reported totals and one 64 MiB allocation.
- zstd layers (common in newer images) are rejected with a clear error; the stdlib has no
  zstd decoder.
- Only anonymous pulls were tested, from Docker Hub through `docker.1ms.run`. The other
  fallbacks were exercised only from the dev Mac, before the User-Agent fix: `docker.xuanyuan.me`
  and `m.daocloud.io` returned 403 on blobs, and direct `registry-1.docker.io` worked.

## Generated summary (last run)

<!-- probe:begin -->
Generated by `scripts/probe_ackcs_oci_bwrap.py --live`; raw data in `docs/oci-ackcs-spike-report.json`.

### Container

- vgpu.split10.rtx5090.xeon6530.xlarge in cn-zhongwei-ec (0.1 GPU, 3.2 GB VRAM), image `PyTorch-25.01-py3`
- 0.3 CNY/h x 232.9 s = **0.0194 CNY**; deleted: True
- phases: {"provision_and_ssh_s": 57.6, "setup_s": 15.8, "upload_s": 0.7, "probes_s": 157.9}
- host OS: Ubuntu 24.04.1 LTS; kernel 5.15.0-119-generic; `/root` mode 700
- host GPU: NVIDIA GeForce RTX 5090, 3260 MiB, 570.172.08; `/etc/ld.so.preload`: `/usr/local/vgpu/libvgpu.so`
- cache root: `/root/shared-nvme/chamber-cache` (shared NVMe: True)

### Results

| # | Probe | Result | Evidence |
|---|---|---|---|
| 1 | Cold pull + unpack `python:3.12-slim` | PASS | via `docker.1ms.run`; 41.3 MiB compressed; download 190.186 s, unpack 60.212 s; rootfs 114.3 MiB (already cached on shared NVMe from an earlier container) |
| 2 | Warm cache hit | PASS | cached=True, 0.003 s, network calls=0 |
| 3 | python3 of the image in bwrap | PASS | launch `setpriv_traversable_copy`; Debian GNU/Linux 13 (trixie), `/usr/local/bin/python3.12` 3.12.16; uid=62900; dumpable 1->0; /etc EROFS, /usr EROFS, / EROFS, /tmp WRITABLE; TCP OSError:ENETUNREACH; ifaces ['lo']; host marker visible=False |
| 4 | Chamber code at /opt/chamber | PASS | chamber 0.1.0; exec server `CHAMBER_BWRAP_READY pid=1900 sock=/tmp/ctl/exec.sock`; exec -> `62900 / debian / 13 / 3.12.16`; write EROFS; imports {'chamber.format': "ModuleNotFoundError: No module named 'harbor'", 'chamber.runtime': "ModuleNotFoundError: No module named 'pydantic'", 'chamber.environments.bwrap.layout': "ModuleNotFoundError: No module named 'harbor'"} |
| 5 | GPU inside the OCI rootfs | PASS | cuInit=0, devices=1, `NVIDIA GeForce RTX 5090` 32119 MiB (ctx total 32119 MiB, 64 MiB alloc rc=0); NVML `NVIDIA GeForce RTX 5090` 32607 MiB, driver 570.172.08; host baseline 3260 MiB |

#### vGPU (HAMi-core) memory limit inside the OCI rootfs

- `sandbox`: rc=0, cuInit=0, ctx total 32119 MiB, 64 MiB alloc rc=0
- `sandbox_with_preload`: rc=0, cuInit=0, ctx total 3260 MiB, 64 MiB alloc rc=0
- `sandbox_with_preload_root_backed`: rc=0, cuInit=0, ctx total 3260 MiB, 64 MiB alloc rc=0
- host baseline (HAMi active): ctx total 3260 MiB; limit enforced in sandbox: True (root-backed: True)

#### Launch styles (probe 3)

| style | rc | isolated | note |
|---|---|---|---|
| `setpriv_direct` | 1 | False | `bwrap: Can't find source path /root/shared-nvme/chamber-cache/oci/c0f2c86bffc717a7b42cb53ff6022ff5f51f25f355ef496fca4b06b316e78fcd/rootfs: Permission denied` |
| `setpriv_staged` | 1 | False | `mber-oci-spike/staging.py", line 109, in enter_private_namespace raise RuntimeError("staging: failed to write the identity uid/gid map") RuntimeError: staging: failed to write the identity uid/gid map` |
| `bwrap_uid_only_as_root` | 0 | True | uid=62900 uid_map=`62900 0 1` |
| `setpriv_traversable_copy` | 0 | True | uid=62900 uid_map=`62900 0 1` |
<!-- probe:end -->
