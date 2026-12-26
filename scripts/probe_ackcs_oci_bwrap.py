#!/usr/bin/env python3
"""Can a standard Docker image run daemonless in a BLSC ACKCS container via OCI unpack + bwrap?

    .venv/bin/python scripts/probe_ackcs_oci_bwrap.py                 # dry run: plan + price only
    .venv/bin/python scripts/probe_ackcs_oci_bwrap.py --live          # one 0.1-GPU RTX 5090

Live mode creates ONE `chamber-*` ACKCS container (PostPaid, capped by --max-hourly-cny and
--max-minutes), installs bubblewrap, uploads `chamber/environments/oci_rootfs.py`, this script and a
copy of `src/chamber`, runs this script with `--remote-driver` inside the container, and
always deletes the container in `finally`. The remote driver runs five probes:

1. cold pull + unpack of the image into `<cache>/oci/<digest>/rootfs` (no Docker daemon);
2. warm cache hit with an opener that fails on any network use;
3. `python3` of the image under setpriv + bwrap (`--ro-bind <rootfs> /`, `--unshare-net`,
   uid 62900, PR_SET_DUMPABLE=0): OS identity, uid, read-only `/`, no network, /tmp, no host /root;
4. a read-only bind of Chamber's source at `/opt/chamber`, running Chamber's real in-sandbox
   exec server (`environments/bwrap/server.py`) on the image's Python;
5. GPU: `/dev/nvidia*` + host NVIDIA userspace libs bound into the rootfs; cuInit / NVML.

Reports: `docs/oci-ackcs-spike-report.json` and `docs/oci-ackcs-spike-report.md`.
Credentials only via `--credentials-file` (never printed).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
REMOTE_DIR = "/opt/chamber-oci-spike"  # 0755 path: reachable by the sandbox uid
MARKER = "/root/chamber-oci-spike-host-marker"
JSON_TAG = "OCI_PROBE_JSON="
INNER_TAG = "INNER_JSON="
SANDBOX_UID = 62900
DEFAULT_REF = "python:3.12-slim"
DEFAULT_CACHE = "/root/shared-nvme/chamber-cache"

# --------------------------------------------------------------------------- in-sandbox code
# Run by the *image's* python3 inside bwrap; stdlib only, one JSON line on stdout.

INNER_ISOLATION = r"""
import ctypes, errno, json, os, socket, sys
r = {}
libc = ctypes.CDLL(None, use_errno=True)
r["dumpable_before"] = libc.prctl(3, 0, 0, 0, 0)
r["set_dumpable_rc"] = libc.prctl(4, 0, 0, 0, 0)
r["dumpable_after"] = libc.prctl(3, 0, 0, 0, 0)
r["executable"] = os.path.realpath(sys.executable)
r["python"] = sys.version.split()[0]
osr = dict(l.split("=", 1) for l in open("/etc/os-release").read().splitlines() if "=" in l)
r["os_id"] = osr.get("ID", "").strip('"')
r["os_pretty"] = osr.get("PRETTY_NAME", "").strip('"')
r["uid"], r["euid"], r["gid"] = os.getuid(), os.geteuid(), os.getgid()
r["groups"] = os.getgroups()
r["uid_map"] = " ".join(open("/proc/self/uid_map").read().split())
def w(p):
    try:
        with open(p, "w") as fh:
            fh.write("x")
        return "WRITABLE"
    except OSError as e:
        return errno.errorcode.get(e.errno, str(e.errno))
r["write_etc"] = w("/etc/chamber_test")
r["write_usr"] = w("/usr/chamber_test")
r["write_slash"] = w("/chamber_test")
r["write_tmp"] = w("/tmp/chamber_test")
def conn(host, port):
    try:
        socket.create_connection((host, port), timeout=3).close()
        return "CONNECTED"
    except OSError as e:
        return type(e).__name__ + ":" + str(errno.errorcode.get(e.errno, e.errno))
r["net_tcp_ip"] = conn("223.5.5.5", 53)
r["net_tcp_dns"] = conn("pypi.tuna.tsinghua.edu.cn", 443)
r["net_ifaces"] = [l.split(":")[0].strip() for l in open("/proc/net/dev").read().splitlines()[2:]]
r["host_marker_visible"] = os.path.exists(MARKER)
r["shared_nvme_visible"] = os.path.exists("/root/shared-nvme")
try:
    r["root_listing"] = sorted(os.listdir("/root"))
except OSError as e:
    r["root_listing"] = errno.errorcode.get(e.errno, str(e.errno))
r["hostname"] = socket.gethostname()
r["setpriv_in_image"] = os.path.exists("/usr/bin/setpriv")
print("INNER_JSON=" + json.dumps(r))
""".replace("MARKER", repr(MARKER))

INNER_CHAMBER = r"""
import errno, importlib, importlib.util, json, os, socket, subprocess, sys, time
sys.path.insert(0, "/opt/chamber")
r = {}
import chamber
r["chamber_version"] = chamber.__version__
r["chamber_file"] = chamber.__file__
mods = {}
for name in ("chamber.format", "chamber.runtime", "chamber.environments.bwrap.layout"):
    try:
        importlib.import_module(name)
        mods[name] = "ok"
    except Exception as e:
        mods[name] = (type(e).__name__ + ": " + str(e))[:160]
r["imports"] = mods
try:
    open("/opt/chamber/x", "w")
    r["write_code"] = "WRITABLE"
except OSError as e:
    r["write_code"] = errno.errorcode.get(e.errno, str(e.errno))
server = "/opt/chamber/chamber/environments/bwrap/server.py"
os.makedirs("/tmp/ctl", exist_ok=True)
sock_path = "/tmp/ctl/exec.sock"
proc = subprocess.Popen([sys.executable, "-u", server, sock_path], stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)
r["server_ready_line"] = proc.stdout.readline().strip()
def call(req):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(sock_path)
    s.sendall((json.dumps(req) + "\n").encode())
    data = b""
    while True:
        chunk = s.recv(65536)
        if not chunk:
            break
        data += chunk
    s.close()
    return json.loads(data or b"{}")
r["ping"] = call({"op": "ping"})
r["exec"] = call({"op": "exec", "cmd": "id -u; . /etc/os-release; echo $ID $VERSION_ID; "
                  "python3 -c 'import sys; print(sys.version.split()[0])'", "timeout": 20})
try:
    call({"op": "shutdown"})
except Exception as e:
    r["shutdown_note"] = type(e).__name__
proc.wait(timeout=10)
r["server_rc"] = proc.returncode
print("INNER_JSON=" + json.dumps(r))
"""

INNER_GPU = r"""
import ctypes, json, os
r = {"dev_nodes": sorted(n for n in os.listdir("/dev") if n.startswith("nvidia"))}
try:
    os.close(os.open("/dev/nvidia0", os.O_RDWR))
    r["open_nvidia0"] = "ok"
except OSError as e:
    r["open_nvidia0"] = type(e).__name__ + ": " + str(e)
r["ld_library_path"] = os.environ.get("LD_LIBRARY_PATH")
r["ld_preload"] = os.environ.get("LD_PRELOAD")
try:
    cu = ctypes.CDLL("libcuda.so.1")
    r["cuInit"] = cu.cuInit(0)
    n = ctypes.c_int(0)
    r["cuDeviceGetCount"] = cu.cuDeviceGetCount(ctypes.byref(n))
    r["cuda_devices"] = n.value
    if n.value:
        dev = ctypes.c_int(0)
        cu.cuDeviceGet(ctypes.byref(dev), 0)
        buf = ctypes.create_string_buffer(128)
        cu.cuDeviceGetName(buf, 128, dev)
        r["cuda_name"] = buf.value.decode()
        mem = ctypes.c_size_t(0)
        cu.cuDeviceTotalMem_v2(ctypes.byref(mem), dev)
        r["cuda_total_mem_mib"] = mem.value // (1 << 20)
        ctx = ctypes.c_void_p()
        r["cuCtxCreate"] = cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)
        free, total = ctypes.c_size_t(0), ctypes.c_size_t(0)
        r["cuMemGetInfo"] = cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))
        r["ctx_total_mem_mib"] = total.value // (1 << 20)
        ptr = ctypes.c_uint64(0)
        r["cuMemAlloc_64MiB"] = cu.cuMemAlloc_v2(ctypes.byref(ptr), 64 << 20)
        if r["cuMemAlloc_64MiB"] == 0:
            cu.cuMemFree_v2(ptr)
except OSError as e:
    r["libcuda"] = "OSError: " + str(e)
try:
    nv = ctypes.CDLL("libnvidia-ml.so.1")
    r["nvmlInit"] = nv.nvmlInit_v2()
    h = ctypes.c_void_p()
    r["nvmlHandle"] = nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h))
    buf = ctypes.create_string_buffer(96)
    nv.nvmlDeviceGetName(h, buf, 96)
    r["nvml_name"] = buf.value.decode()
    class Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                    ("used", ctypes.c_ulonglong)]
    m = Mem()
    r["nvmlMem"] = nv.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m))
    r["nvml_total_mem_mib"] = m.total // (1 << 20)
    drv = ctypes.create_string_buffer(80)
    nv.nvmlSystemGetDriverVersion(drv, 80)
    r["driver"] = drv.value.decode()
except OSError as e:
    r["libnvidia_ml"] = "OSError: " + str(e)
print("INNER_JSON=" + json.dumps(r))
"""


# --------------------------------------------------------------------------- remote driver


def _sh(cmd: str, timeout: float = 60) -> str:
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {timeout}s"
    return (p.stdout + p.stderr).strip()


def _run(argv: list[str], timeout: float = 120) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"rc": None, "error": f"timeout after {timeout}s"}
    except OSError as exc:
        return {"rc": None, "error": f"{type(exc).__name__}: {exc}"}
    out: dict[str, Any] = {"rc": p.returncode, "wall_s": round(time.monotonic() - t0, 3)}
    for line in p.stdout.splitlines():
        if line.startswith(INNER_TAG):
            out["inner"] = json.loads(line[len(INNER_TAG) :])
    if "inner" not in out:
        out["stdout_tail"] = p.stdout[-800:]
    if p.stderr.strip():
        out["stderr_tail"] = p.stderr[-800:]
    return out


def _tree_bytes(root: Path) -> int:
    """Apparent size of a tree (like `du -sb`), symlinks not followed."""
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            total += os.lstat(os.path.join(dirpath, name)).st_size
    return total


def _cache_root(wanted: str) -> tuple[Path, bool]:
    path = Path(wanted)
    try:
        (path / "oci").mkdir(parents=True, exist_ok=True)
        probe = path / "oci" / f".write-test-{os.getpid()}"
        probe.write_text("x")
        probe.unlink()
        return path, True
    except OSError:
        fallback = Path("/root/chamber-oci-cache")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback, False


def _gpu_libs() -> tuple[list[str], list[str]]:
    """(host lib files to bind, dirs they came from) for libcuda / libnvidia-*."""
    found: dict[str, str] = {}
    for line in _sh("ldconfig -p").splitlines():
        if "=>" not in line:
            continue
        name, _, path = line.strip().partition("=>")
        path = path.strip()
        base = os.path.basename(path)
        if base.startswith(("libcuda.so", "libnvidia-")) and "x86-64" in name:
            found.setdefault(base, path)
    dirs = sorted({os.path.dirname(p) for p in found.values()})
    for d in dirs:
        for p in glob.glob(f"{d}/libcuda.so*") + glob.glob(f"{d}/libnvidia-*.so*"):
            found.setdefault(os.path.basename(p), p)
    return sorted(found.values()), dirs


def remote_driver(args: argparse.Namespace) -> int:
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import oci_rootfs as oci  # uploaded next to this file

    report: dict[str, Any] = {"ref": args.ref}
    staging = str(here / "staging.py")
    code_dir = str(here / "chamber_code")
    stage = here / "stage" / "rootfs"
    stage.mkdir(parents=True, exist_ok=True)
    os.chmod(here, 0o755)
    Path(MARKER).write_text("host-only\n")
    preload = Path("/etc/ld.so.preload")
    report["host"] = {
        "os": _sh(". /etc/os-release; echo $PRETTY_NAME"),
        "id": _sh("id"),
        "kernel": _sh("uname -r"),
        "nvidia_smi": _sh("nvidia-smi -L"),
        "nvidia_smi_mem": _sh(
            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"
        ),
        "dev_nvidia": sorted(glob.glob("/dev/nvidia*")),
        "ld_so_preload": preload.read_text().strip() if preload.exists() else None,
        "gpu_env": {
            k: v
            for k, v in os.environ.items()
            if any(t in k.upper() for t in ("NVIDIA", "CUDA", "VGPU", "GPU_", "HAMI"))
        },
        "bwrap": _sh("command -v bwrap && bwrap --version"),
        "setpriv": _sh("command -v setpriv"),
        "root_mode": _sh("stat -c %a /root"),
        "python3": _sh("python3 --version"),
    }
    cache_root, shared = _cache_root(args.cache_root)
    report["cache_root"] = str(cache_root)
    report["cache_on_shared_nvme"] = shared
    report["cache_df"] = _sh(f"df -h {shlex.quote(str(cache_root))} | tail -1")

    # 1: cold pull + unpack
    logs: list[str] = []
    t0 = time.monotonic()
    try:
        img = oci.pull_image(args.ref, cache_root, log=logs.append, timeout=60)
    except Exception as exc:  # noqa: BLE001 - report every failure
        report["p1_pull"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "log": logs}
        print(JSON_TAG + json.dumps(report), flush=True)
        return 1
    cold_from_cache = img.cached
    if img.cached and args.force_cold:
        local = Path("/root/chamber-oci-cold")
        shutil.rmtree(local, ignore_errors=True)
        t0 = time.monotonic()
        img_cold = oci.pull_image(args.ref, local, log=logs.append, timeout=60)
        report["p1_forced_cold_meta"] = img_cold.meta
        shutil.rmtree(local, ignore_errors=True)
    wall = time.monotonic() - t0
    report["p1_pull"] = {
        "ok": img.rootfs.is_dir(),
        "cached_already": cold_from_cache,
        "wall_s": round(wall, 3),
        "digest": img.digest,
        "rootfs": str(img.rootfs),
        "rootfs_bytes": _tree_bytes(img.rootfs),
        "meta": img.meta,
        "log": logs,
        "image_env": img.env(),
        "image_cmd": img.command,
    }

    # 2: warm cache hit, any network use raises
    class NoNetwork:
        calls = 0

        def open(self, *a: Any, **k: Any) -> Any:
            NoNetwork.calls += 1
            raise RuntimeError("network used on a cache hit")

    t0 = time.monotonic()
    warm = oci.pull_image(args.ref, cache_root, opener=NoNetwork())  # type: ignore[arg-type]
    report["p2_warm"] = {
        "ok": warm.cached and NoNetwork.calls == 0 and warm.elapsed_s < 0.1,
        "cached": warm.cached,
        "elapsed_s": round(warm.elapsed_s, 5),
        "wall_s": round(time.monotonic() - t0, 5),
        "network_calls": NoNetwork.calls,
        "same_digest": warm.digest == img.digest,
    }

    rootfs = img.rootfs
    env = img.env({"HOME": "/tmp"})
    py = ["python3", "-I", "-c"]

    def staged(argv: list[str]) -> list[str]:
        return ["python3", "-I", staging, f"{rootfs}={stage}", "--", *argv]

    # 3: isolation, three launch styles
    variants: dict[str, dict[str, Any]] = {}
    variants["setpriv_direct"] = _run(
        oci.build_oci_bwrap_argv(rootfs, py + [INNER_ISOLATION], env=env)
    )
    variants["setpriv_staged"] = _run(
        staged(oci.build_oci_bwrap_argv(rootfs, py + [INNER_ISOLATION], env=env, bind_source=stage))
    )
    variants["bwrap_uid_only_as_root"] = _run(
        oci.build_oci_bwrap_argv(rootfs, py + [INNER_ISOLATION], env=env, setpriv=None)
    )
    # Copy of the rootfs on a 0755 path: the host uid really is 62900 (setpriv) here.
    copy_root = here / "rootfs-copy"
    t_copy = time.monotonic()
    _sh(f"rm -rf {shlex.quote(str(copy_root))}; cp -a {shlex.quote(str(rootfs))} "
        f"{shlex.quote(str(copy_root))}", timeout=300)  # fmt: skip
    copy_s = round(time.monotonic() - t_copy, 2)
    variants["setpriv_traversable_copy"] = _run(
        oci.build_oci_bwrap_argv(copy_root, py + [INNER_ISOLATION], env=env)
    )
    variants["setpriv_traversable_copy"]["copy_s"] = copy_s

    def isolated(v: dict[str, Any]) -> bool:
        i = v.get("inner") or {}
        return bool(
            v.get("rc") == 0
            and i.get("os_id") == "debian"
            and i.get("uid") == SANDBOX_UID
            and i.get("dumpable_after") == 0
            and all(i.get(k) in ("EROFS", "EACCES") for k in ("write_etc", "write_usr"))
            and i.get("write_tmp") == "WRITABLE"
            and "CONNECTED" not in (i.get("net_tcp_ip"), i.get("net_tcp_dns"))
            and not i.get("host_marker_visible")
            and not i.get("shared_nvme_visible")
        )

    for v in variants.values():
        v["isolated"] = isolated(v)
    order = (
        "setpriv_direct",
        "setpriv_staged",
        "setpriv_traversable_copy",
        "bwrap_uid_only_as_root",
    )
    primary = next((k for k in order if variants[k]["isolated"]), None)
    report["p3_isolation"] = {"ok": primary is not None, "primary": primary, "variants": variants}

    def launch(cmd: list[str], run_env: dict[str, str] = env, **kw: Any) -> list[str]:
        """argv in the first launch style that passed probe 3."""
        if primary == "setpriv_staged":
            argv = oci.build_oci_bwrap_argv(rootfs, cmd, env=run_env, bind_source=stage, **kw)
            return staged(argv)
        if primary == "setpriv_traversable_copy":
            return oci.build_oci_bwrap_argv(copy_root, cmd, env=run_env, **kw)
        if primary == "bwrap_uid_only_as_root":
            return oci.build_oci_bwrap_argv(rootfs, cmd, env=run_env, setpriv=None, **kw)
        return oci.build_oci_bwrap_argv(rootfs, cmd, env=run_env, **kw)

    # 4: Chamber code bound read-only at /opt/chamber (missing in the image -> tmpfs root)
    _sh(f"chmod -R a+rX {shlex.quote(code_dir)}")
    binds = [(code_dir, "/opt/chamber")]
    p4 = _run(launch(py + [INNER_CHAMBER], extra_ro_binds=binds), timeout=90)
    i4 = p4.get("inner") or {}
    ex = i4.get("exec") or {}
    p4["ok"] = bool(
        p4.get("rc") == 0
        and isinstance(i4.get("ping"), dict)
        and "error" not in i4["ping"]
        and ex.get("rc") == 0
        and str(SANDBOX_UID) in ex.get("stdout", "")
        and "debian" in ex.get("stdout", "")
        and i4.get("write_code") in ("EROFS", "EACCES")
    )
    report["p4_chamber_code"] = p4

    # 5: GPU inside the OCI rootfs
    devs = [d for d in sorted(glob.glob("/dev/nvidia*")) if os.path.exists(d)]
    libs, lib_dirs = _gpu_libs()
    lib_binds = [(p, f"/opt/chamber-nvidia/lib/{os.path.basename(p)}") for p in libs]
    gpu_env = {"LD_LIBRARY_PATH": "/opt/chamber-nvidia/lib", "CUDA_VISIBLE_DEVICES": "0"}
    host_gpu = _run(["python3", "-I", "-c", INNER_GPU], timeout=90)
    p5: dict[str, Any] = {"host_baseline": host_gpu, "libs": libs, "lib_dirs": lib_dirs}
    if primary is not None:
        env5 = {**env, **gpu_env}
        argv5 = launch(py + [INNER_GPU], env5, bind_gpu_devs=devs, extra_ro_binds=lib_binds)
        p5["sandbox"] = _run(argv5, timeout=90)
        pre = report["host"]["ld_so_preload"]
        if pre:
            # HAMi-core (vGPU split): its preload lib enforces CUDA_DEVICE_MEMORY_LIMIT_* and
            # needs its shared-region file (CUDA_DEVICE_MEMORY_SHARED_CACHE) writable.
            pre_libs = [p for p in pre.split() if os.path.exists(p)]
            env_pre = {**env5, **report["host"]["gpu_env"], "LD_PRELOAD": " ".join(pre_libs)}
            env_pre["LD_LIBRARY_PATH"] = gpu_env["LD_LIBRARY_PATH"]
            env_pre["CUDA_VISIBLE_DEVICES"] = "0"
            shared = report["host"]["gpu_env"].get("CUDA_DEVICE_MEMORY_SHARED_CACHE")
            rw_dirs = sorted({os.path.dirname(p) for p in pre_libs} | (
                {os.path.dirname(shared)} if shared else set()))  # fmt: skip
            rw = [(d, d) for d in rw_dirs if os.path.isdir(d)]
            p5["vgpu_rw_binds"] = rw_dirs
            p5["vgpu_dir_listing"] = _sh("ls -la " + " ".join(map(shlex.quote, rw_dirs)))
            argv_pre = launch(
                py + [INNER_GPU], env_pre, bind_gpu_devs=devs, extra_ro_binds=lib_binds,
                extra_rw_binds=rw,
            )  # fmt: skip
            p5["sandbox_with_preload"] = _run(argv_pre, timeout=90)
            if primary != "bwrap_uid_only_as_root":
                argv_root = oci.build_oci_bwrap_argv(
                    rootfs, py + [INNER_GPU], env=env_pre, setpriv=None, bind_gpu_devs=devs,
                    extra_ro_binds=lib_binds, extra_rw_binds=rw,
                )  # fmt: skip
                p5["sandbox_with_preload_root_backed"] = _run(argv_root, timeout=90)
    s5 = (p5.get("sandbox") or {}).get("inner") or {}
    p5["ok"] = bool(s5.get("cuInit") == 0 and s5.get("cuda_devices", 0) > 0)
    hb = host_gpu.get("inner") or {}
    sp = (p5.get("sandbox_with_preload") or {}).get("inner") or {}
    sr = (p5.get("sandbox_with_preload_root_backed") or {}).get("inner") or {}

    def limited(i: dict[str, Any]) -> bool:
        return i.get("cuInit") == 0 and i.get("ctx_total_mem_mib") == hb.get("ctx_total_mem_mib")

    p5["vgpu_limit_enforced"] = limited(sp)
    p5["vgpu_limit_enforced_root_backed"] = limited(sr)
    report["p5_gpu"] = p5
    print(JSON_TAG + json.dumps(report), flush=True)
    return 0


# --------------------------------------------------------------------------- local side

SETUP = r"""
set -eu
export DEBIAN_FRONTEND=noninteractive
if ! command -v bwrap >/dev/null 2>&1; then
  if ! (apt-get update -qq && apt-get install -y -qq bubblewrap); then
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list \
             /etc/apt/sources.list.d/*.sources; do
      [ -f "$f" ] && sed -i.chamberbak -E \
        's#https?://([a-z0-9.-]*archive|security|ports)\.ubuntu\.com#@TUNA@#g' "$f"
    done
    apt-get update -qq && apt-get install -y -qq bubblewrap
  fi
fi
bwrap --version
command -v setpriv
mkdir -p @DIR@ && chmod 0755 /opt @DIR@
"""


def _payload(tmp: Path) -> Path:
    from chamber.environments import oci_rootfs
    from chamber.environments.bwrap import staging

    d = tmp / "payload"
    d.mkdir()
    shutil.copy2(oci_rootfs.__file__, d / "oci_rootfs.py")
    shutil.copy2(staging.__file__, d / "staging.py")
    shutil.copy2(__file__, d / "driver.py")
    shutil.copytree(
        REPO / "src" / "chamber",
        d / "chamber_code" / "chamber",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    return d


def live(args: argparse.Namespace) -> int:
    from chamber.cloud.blsc import BlscClient, BlscCredentials
    from chamber.cloud.blsc_ackcs import TUNA_UBUNTU, BlscAckcsConfig, BlscAckcsHost

    client = BlscClient(BlscCredentials.load(Path(args.credentials_file).expanduser()))
    cfg = BlscAckcsConfig(
        zone=args.zone,
        model=args.model,
        gpus=args.gpus,
        max_hourly_cny=args.max_hourly_cny,
        max_minutes=args.max_minutes,
        dry_run=not args.live,
    )
    job = f"oci-spike-{time.strftime('%Y%m%d-%H%M%S')}"
    host = BlscAckcsHost(client, cfg, job_name=job, jobs_dir=REPO / "jobs")
    plan = host.plan()
    out: dict[str, Any] = {"plan": plan.as_dict(), "job_name": job}
    print(f"plan: {plan.spec.service_model} in {plan.spec.zone_code}, "
          f"{plan.hourly_price_cny:.4f} CNY/h, max {cfg.max_minutes} min", flush=True)  # fmt: skip
    if not args.live:
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    t_start = time.monotonic()
    budget_s = cfg.max_minutes * 60.0
    report: dict[str, Any] | None = None
    phases: dict[str, float] = {}
    try:
        t = time.monotonic()
        host.provision(plan)
        ssh = host.connect()
        phases["provision_and_ssh_s"] = round(time.monotonic() - t, 1)
        t = time.monotonic()
        setup = SETUP.replace("@TUNA@", TUNA_UBUNTU).replace("@DIR@", REMOTE_DIR)
        res = ssh.run(setup, timeout=300, on_line=lambda ln: host.log(f"  [setup] {ln}"))
        if res.returncode != 0:
            raise RuntimeError(f"bubblewrap setup failed (exit {res.returncode})")
        phases["setup_s"] = round(time.monotonic() - t, 1)
        with tempfile.TemporaryDirectory() as tmp:
            t = time.monotonic()
            ssh.upload(_payload(Path(tmp)), REMOTE_DIR)
            phases["upload_s"] = round(time.monotonic() - t, 1)
        remaining = budget_s - (time.monotonic() - t_start) - 120
        if remaining < 60:
            raise RuntimeError("not enough of --max-minutes left for the probes")
        cmd = (
            f"cd / && python3 {REMOTE_DIR}/driver.py --remote-driver "
            f"--ref {shlex.quote(args.ref)} --cache-root {shlex.quote(args.cache_root)}"
            + (" --force-cold" if args.force_cold else "")
        )
        lines: list[str] = []

        def on_line(line: str) -> None:
            lines.append(line)
            if not line.startswith(JSON_TAG):
                host.log(f"  [remote] {line[:300]}")

        t = time.monotonic()
        res = ssh.run(cmd, timeout=remaining, on_line=on_line)
        phases["probes_s"] = round(time.monotonic() - t, 1)
        for line in lines:
            if line.startswith(JSON_TAG):
                report = json.loads(line[len(JSON_TAG) :])
        if report is None:
            out["remote_error"] = host.redact((res.stdout + res.stderr)[-1500:])
    except BaseException as exc:
        out["error"] = host.redact(f"{type(exc).__name__}: {exc}")
        if not isinstance(exc, Exception):
            raise
    finally:
        host.teardown()
    rec = host.record()
    out.update(
        {
            "phases": phases,
            "container": {
                k: rec.get(k)
                for k in (
                    "zone_code",
                    "service_model",
                    "gpus",
                    "gpu_memory_gb",
                    "image_name",
                    "hourly_price_cny",
                    "duration_s",
                    "estimated_cost_cny",
                    "deleted",
                    "shared_cache_used",
                )
            },  # fmt: skip
            "probes": report,
        }
    )
    _write_reports(out)
    print(markdown(out))
    if not host.deleted:
        print("!!! DELETION NOT CONFIRMED: run `chamber cloud ackcs cleanup` NOW", file=sys.stderr)
        return 3
    return 0 if report else 1


# --------------------------------------------------------------------------- reports


def _ok(flag: Any) -> str:
    return "PASS" if flag else "FAIL"


def _mib(n: Any) -> str:
    return f"{(n or 0) / (1 << 20):.1f} MiB"


def markdown(out: dict[str, Any]) -> str:
    c = out.get("container") or {}
    p = out.get("probes") or {}
    lines = [
        "# OCI rootfs + bwrap on BLSC ACKCS: live spike report",
        "",
        "Generated by `scripts/probe_ackcs_oci_bwrap.py --live`; raw data in "
        "`docs/oci-ackcs-spike-report.json`.",
        "",
        "## Container",
        "",
        f"- {c.get('service_model')} in {c.get('zone_code')} ({c.get('gpus')} GPU, "
        f"{c.get('gpu_memory_gb')} GB VRAM), image `{c.get('image_name')}`",
        f"- {c.get('hourly_price_cny')} CNY/h x {c.get('duration_s')} s = "
        f"**{c.get('estimated_cost_cny')} CNY**; deleted: {c.get('deleted')}",
        f"- phases: {json.dumps(out.get('phases'))}",
    ]
    if out.get("error"):
        lines += [f"- error: `{out['error']}`"]
    if not p:
        lines += ["", "No probe report (see error / remote_error in the JSON)."]
        return "\n".join(lines) + "\n"
    h = p.get("host") or {}
    lines += [
        f"- host OS: {h.get('os')}; kernel {h.get('kernel')}; `/root` mode {h.get('root_mode')}",
        f"- host GPU: {h.get('nvidia_smi_mem')}; `/etc/ld.so.preload`: `{h.get('ld_so_preload')}`",
        f"- cache root: `{p.get('cache_root')}` (shared NVMe: {p.get('cache_on_shared_nvme')})",
    ]
    p1, p2 = p.get("p1_pull") or {}, p.get("p2_warm") or {}
    p3, p4, p5 = p.get("p3_isolation") or {}, p.get("p4_chamber_code") or {}, p.get("p5_gpu") or {}
    m = p1.get("meta") or {}
    cold_meta = p.get("p1_forced_cold_meta") or m
    v = (p3.get("variants") or {}).get(p3.get("primary") or "", {})
    i3 = v.get("inner") or {}
    i4 = p4.get("inner") or {}
    s5 = (p5.get("sandbox") or {}).get("inner") or {}
    hb = (p5.get("host_baseline") or {}).get("inner") or {}
    exec_out = " / ".join(((i4.get("exec") or {}).get("stdout") or "").split())
    lines += [
        "",
        "## Results",
        "",
        "| # | Probe | Result | Evidence |",
        "|---|---|---|---|",
        f"| 1 | Cold pull + unpack `{p.get('ref')}` | {_ok(p1.get('ok'))} | "
        f"via `{cold_meta.get('registry_endpoint')}`; {_mib(cold_meta.get('compressed_bytes'))} "
        f"compressed; download {cold_meta.get('download_s')} s, unpack "
        f"{cold_meta.get('unpack_s')} s; rootfs {_mib(p1.get('rootfs_bytes'))}"
        + (
            " (already cached on shared NVMe from an earlier container)"
            if p1.get("cached_already")
            else ""
        )
        + " |",  # fmt: skip
        f"| 2 | Warm cache hit | {_ok(p2.get('ok'))} | cached={p2.get('cached')}, "
        f"{p2.get('elapsed_s')} s, network calls={p2.get('network_calls')} |",
        f"| 3 | python3 of the image in bwrap | {_ok(p3.get('ok'))} | launch "
        f"`{p3.get('primary')}`; {i3.get('os_pretty')}, `{i3.get('executable')}` "
        f"{i3.get('python')}; uid={i3.get('uid')}; dumpable {i3.get('dumpable_before')}->"
        f"{i3.get('dumpable_after')}; /etc {i3.get('write_etc')}, /usr {i3.get('write_usr')}, "
        f"/ {i3.get('write_slash')}, /tmp {i3.get('write_tmp')}; TCP {i3.get('net_tcp_ip')}; "
        f"ifaces {i3.get('net_ifaces')}; host marker visible={i3.get('host_marker_visible')} |",
        f"| 4 | Chamber code at /opt/chamber | {_ok(p4.get('ok'))} | chamber "
        f"{i4.get('chamber_version')}; exec server `{i4.get('server_ready_line')}`; exec -> "
        f"`{exec_out}`; write "
        f"{i4.get('write_code')}; imports {i4.get('imports')} |",
        f"| 5 | GPU inside the OCI rootfs | {_ok(p5.get('ok'))} | cuInit={s5.get('cuInit')}, "
        f"devices={s5.get('cuda_devices')}, `{s5.get('cuda_name')}` "
        f"{s5.get('cuda_total_mem_mib')} MiB (ctx total {s5.get('ctx_total_mem_mib')} MiB, "
        f"64 MiB alloc rc={s5.get('cuMemAlloc_64MiB')}); NVML `{s5.get('nvml_name')}` "
        f"{s5.get('nvml_total_mem_mib')} MiB, driver {s5.get('driver')}; host baseline "
        f"{hb.get('cuda_total_mem_mib')} MiB |",
        "",
        "### vGPU (HAMi-core) memory limit inside the OCI rootfs",
        "",
    ]
    for key in ("sandbox", "sandbox_with_preload", "sandbox_with_preload_root_backed"):
        run = p5.get(key)
        if not run:
            continue
        i = run.get("inner") or {}
        err = " ".join((run.get("stderr_tail") or "").split())[-160:]
        lines.append(
            f"- `{key}`: rc={run.get('rc')}, cuInit={i.get('cuInit')}, ctx total "
            f"{i.get('ctx_total_mem_mib')} MiB, 64 MiB alloc rc={i.get('cuMemAlloc_64MiB')}"
            + (f"; stderr `{err}`" if err and not i else "")
        )
    lines += [
        f"- host baseline (HAMi active): ctx total {hb.get('ctx_total_mem_mib')} MiB; limit "
        f"enforced in sandbox: {p5.get('vgpu_limit_enforced')} (root-backed: "
        f"{p5.get('vgpu_limit_enforced_root_backed')})",
        "",
        "### Launch styles (probe 3)",
        "",
        "| style | rc | isolated | note |",
        "|---|---|---|---|",
    ]
    for name, var in (p3.get("variants") or {}).items():
        inner = var.get("inner") or {}
        err = var.get("error") or var.get("stderr_tail") or var.get("stdout_tail") or ""
        note = (
            f"uid={inner.get('uid')} uid_map=`{inner.get('uid_map')}`"
            if inner
            else "`" + " ".join(err.split())[-200:] + "`"
        )
        lines.append(f"| `{name}` | {var.get('rc')} | {var.get('isolated')} | {note} |")
    return "\n".join(lines) + "\n"


def _write_reports(out: dict[str, Any]) -> None:
    docs = REPO / "docs"
    (docs / "oci-ackcs-spike-report.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    )
    md = docs / "oci-ackcs-spike-report.md"
    body = markdown(out)
    old = md.read_text() if md.exists() else ""
    begin, end = "<!-- probe:begin -->", "<!-- probe:end -->"
    if begin in old and end in old:  # Keep the hand-written takeaways around the block.
        head, rest = old.split(begin, 1)
        block = body.split("\n", 2)[2].replace("\n### ", "\n#### ").replace("\n## ", "\n### ")
        body = head + begin + "\n" + block + end + rest.split(end, 1)[1]
    md.write_text(body)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--live", action="store_true", help="create the container (default: plan)")
    p.add_argument("--remote-driver", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--credentials-file", default="~/.chamber/blsc.env")
    p.add_argument("--zone", default="cn-zhongwei-ec")
    p.add_argument("--model", default="5090")
    p.add_argument("--gpus", type=float, default=0.1)
    p.add_argument("--max-hourly-cny", type=float, default=1.0)
    p.add_argument("--max-minutes", type=int, default=15)
    p.add_argument("--ref", default=DEFAULT_REF)
    p.add_argument("--cache-root", default=DEFAULT_CACHE)
    p.add_argument("--force-cold", action="store_true", help="re-pull to local disk if cached")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.remote_driver:
        return remote_driver(args)
    sys.path.insert(0, str(REPO / "src"))
    return live(args)


if __name__ == "__main__":
    sys.exit(main())
