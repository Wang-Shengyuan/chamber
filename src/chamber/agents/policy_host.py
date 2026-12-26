"""`ManagedPolicyHost`: one managed policy server per `chamber run` job (Mode 2).

Mode 2 is Mode 1 (`PolicyServerAgent` talking to a policy server from the
Harbor host) plus a job-scoped server that Chamber starts and stops itself:

    chamber run examples/demo-0 examples/demo-1 --agent policy \\
        --policy-model replay:demos.json            # built-in runner
    chamber run ... --agent policy --policy-serve-cmd 'python serve.py --port {port}'

Layering: the server is neither part of a trial's `BaseEnvironment` (that would
put it in the `no-network` world sandbox) nor of a per-trial agent (that would
reload the model for every trial). `chamber run` starts it once, after the GPU
plugin built the pool and before Harbor runs any trial, and stops it in a
`finally` after the last trial. Nothing about it is in the task format.

* Binds `127.0.0.1:<ephemeral port>` and authenticates with a per-job random
  256-bit bearer token. The token lives in this process (and the server's env)
  only: agents get it from the in-process registry (`managed_token(url)`), so it
  is never in Harbor's job config, any trial sandbox, or
  `chamber-policy-host.json`.
* GPUs: a job-level `GpuPool` lease (`role="policy"`, `acquire_job_lease`),
  either shared (its VRAM is deducted from the device before the model loads, so
  trials co-locate on what is left) or exclusive (trials use the other GPUs).
  The server sees only its leased GPUs (`CUDA_VISIBLE_DEVICES` by UUID,
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`).
* The server runs in its own process group (`start_new_session=True`); stop
  sends SIGTERM to the group, escalates to SIGKILL after a grace period, checks
  no process of the group is left, then releases the GPU lease. An `atexit`
  hook kills the group if the host exits without `stop()`, and the built-in
  runner exits on its own when this process dies.
* `<job_dir>/chamber-policy-host.json` records the command (template, token
  redacted), pid / pgid, GPU lease, startup / teardown time and exit code;
  server stdout+stderr go to `<job_dir>/chamber-policy-host.log`.
"""

import asyncio
import atexit
import contextlib
import json
import os
import secrets
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Literal

from chamber.gpu.pool import GpuLease, GpuPool

RECORD_FILE = "chamber-policy-host.json"
LOG_FILE = "chamber-policy-host.log"
REDACTED = "<redacted>"
TOKEN_ENV = "CHAMBER_POLICY_TOKEN"
RUNNER_MODULE = "chamber.agents.policy_server_runner"
RUNNER_FILE = Path(__file__).with_name("policy_server_runner.py")
PlacementMode = Literal["auto", "shared", "exclusive"]
# Interpreter / CUDA settings of the Chamber process that must not leak into a
# policy running in its own venv on its own GPU lease.
_SCRUBBED_ENV = (
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    TOKEN_ENV,
)

_REGISTRY_LOCK = threading.Lock()
_TOKENS: dict[str, str] = {}


class PolicyHostError(RuntimeError):
    """The managed policy server could not be started (or was misconfigured)."""


def managed_token(url: str) -> str | None:
    """The bearer token of the managed policy server at `url` (in-process only)."""
    with _REGISTRY_LOCK:
        return _TOKENS.get(url)


def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


@dataclass
class PolicyHostConfig:
    serve_cmd: str | None = None  # Template with {host} / {port} / {token}.
    model: str | None = None  # replay:<f> | torch:<module:callable> | hf:<repo_id>
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    python: str | None = None
    protocol: str = "http"
    family: str = "raw"
    gpus: int = 0
    vram_gb: float = 8.0
    placement: PlacementMode = "auto"
    ready_timeout_s: float = 180.0
    health_path: str | None = None
    stop_grace_s: float = 10.0
    host: str = "127.0.0.1"

    def __post_init__(self) -> None:
        if bool(self.serve_cmd) == bool(self.model):
            raise PolicyHostError("set exactly one of serve_cmd / model")
        if self.model and self.protocol != "http":
            raise PolicyHostError("the built-in runner (--policy-model) speaks protocol 'http'")
        if self.protocol not in ("http", "openpi"):
            raise PolicyHostError(f"unknown policy protocol {self.protocol!r}")
        if self.gpus < 0 or self.vram_gb < 0:
            raise PolicyHostError("policy gpus / vram_gb must be >= 0")
        if self.placement not in ("auto", "shared", "exclusive"):
            raise PolicyHostError(f"bad placement {self.placement!r}")
        if self.ready_timeout_s <= 0:
            raise PolicyHostError("ready timeout must be > 0")
        if self.host not in ("127.0.0.1", "localhost", "::1"):
            raise PolicyHostError("the managed policy server only binds loopback")

    @property
    def kind(self) -> str:
        return "serve_cmd" if self.serve_cmd else "model"


def plan_policy_placement(
    pool: GpuPool | None,
    gpus: int,
    vram_gb: float,
    mode: PlacementMode = "auto",
    trial_vram_gb: float | None = 0.0,
) -> Literal["cpu", "shared", "exclusive"]:
    """Where the policy goes: `cpu`, `shared` (VRAM next to trials) or `exclusive` GPU(s).

    `auto`: shared when the policy's VRAM plus the largest trial's VRAM fit on
    one device (or the pool has no spare GPU); exclusive when they do not fit
    together and the pool has GPUs left for trials. `trial_vram_gb=None` means
    trials take whole GPUs.
    """
    if gpus == 0:
        return "cpu"
    if mode == "exclusive":
        return "exclusive"
    if mode == "shared" or vram_gb <= 0 and mode != "auto":
        return "shared"
    if vram_gb <= 0:
        return "exclusive"
    if pool is None or len(pool.devices) <= gpus:
        return "shared"
    if trial_vram_gb is None:
        return "exclusive"
    best = max(d.capacity_gb for d in pool.devices.values())
    return "shared" if vram_gb + trial_vram_gb <= best + 1e-9 else "exclusive"


def _tail(path: Path | None, n: int = 40) -> str:
    if path is None or not path.is_file():
        return ""
    lines = path.read_text(errors="replace").splitlines()
    return "\n".join(lines[-n:])


def _group_pids(pgid: int) -> list[int]:
    """PIDs whose process group is `pgid` (Linux /proc; elsewhere [] or [pgid])."""
    proc = Path("/proc")
    if proc.is_dir():
        pids = []
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text()
            except OSError:
                continue
            # pid (comm) state ppid pgrp ...; comm may contain spaces.
            fields = stat.rsplit(")", 1)[-1].split()
            if len(fields) > 2 and fields[2] == str(pgid) and fields[0] != "Z":
                pids.append(int(entry.name))
        return sorted(pids)
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return []
    except PermissionError:
        return [pgid]
    return [pgid]


class ManagedPolicyHost:
    """Start / stop one policy server for a job (see module docstring)."""

    def __init__(
        self,
        config: PolicyHostConfig,
        *,
        port: int | None = None,
        token: str | None = None,
        job_id: str = "job",
    ) -> None:
        self.config = config
        self.port = int(port) if port else free_port(config.host)
        self._token = token or secrets.token_hex(32)  # 256 bits.
        self.job_id = job_id
        self.proc: Any = None
        self.pgid: int | None = None
        self.lease: GpuLease | None = None
        self.pool: GpuPool | None = None
        self.placement: str = "cpu"
        self.job_dir: Path | None = None
        self.record: dict[str, Any] = {}
        self.n_starts = 0
        self._log: IO[bytes] | None = None
        self._stopped = True
        self._atexit_registered = False

    # ------------------------------------------------------------------ endpoints

    @property
    def base_url(self) -> str:
        return "http://" + f"{self.config.host}:{self.port}"

    @property
    def url(self) -> str:
        """What `PolicyServerAgent` connects to (`--policy-url` equivalent)."""
        if self.config.protocol == "openpi":
            return "ws://" + f"{self.config.host}:{self.port}"
        return self.base_url + "/act"

    @property
    def reset_url(self) -> str:
        return self.base_url + "/reset"

    @property
    def health_url(self) -> str:
        path = self.config.health_path
        if path is None:
            path = "/healthz" if self.config.protocol == "openpi" else "/health"
        return self.base_url + (path if path.startswith("/") else "/" + path)

    def agent_kwargs(self) -> dict[str, Any]:
        """`PolicyServerAgent` kwargs (no secret: the token comes from `managed_token`)."""
        return {
            "policy_url": self.url,
            "policy_protocol": self.config.protocol,
            "policy_family": self.config.family,
            "policy_managed": True,
        }

    # ------------------------------------------------------------------ command

    def command(self, *, redact: bool = False) -> list[str]:
        cfg = self.config
        if cfg.serve_cmd:
            text = cfg.serve_cmd.replace("{host}", cfg.host).replace("{port}", str(self.port))
            text = text.replace("{token}", REDACTED if redact else self._token)
            return ["/bin/sh", "-c", text]
        python = cfg.python or sys.executable
        same = Path(python).absolute() == Path(sys.executable).absolute()
        entry = ["-m", RUNNER_MODULE] if same else [str(RUNNER_FILE)]
        argv = [python, *entry, "--model", str(cfg.model)]
        if cfg.model_kwargs:
            argv += ["--model-kwargs", json.dumps(cfg.model_kwargs, sort_keys=True)]
        return argv

    def _child_env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in _SCRUBBED_ENV}
        env |= {
            "CHAMBER_POLICY_HOST": self.config.host,
            "CHAMBER_POLICY_PORT": str(self.port),
            TOKEN_ENV: self._token,
            "CHAMBER_POLICY_PARENT_PID": str(os.getpid()),
            "CHAMBER_POLICY_PROTOCOL": self.config.protocol,
            "CHAMBER_POLICY_FAMILY": self.config.family,
            "PYTHONUNBUFFERED": "1",
        }
        if self.lease is not None and not self.lease.empty:
            uuids = [u for u in self.lease.gpu_uuids if u]
            ids = [str(i) for i in self.lease.gpu_indices]
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(uuids if len(uuids) == len(ids) else ids)
            env["CHAMBER_POLICY_GPUS"] = ",".join(ids)
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        if self.config.model and not self.config.python:
            # Same interpreter as Chamber: keep `-m chamber...` importable.
            src = str(Path(__file__).resolve().parents[2])
            env["PYTHONPATH"] = src
        return env

    # ------------------------------------------------------------------ record

    def _write_record(self) -> None:
        if self.job_dir is None:
            return
        tmp = self.job_dir / (RECORD_FILE + ".tmp")
        tmp.write_text(json.dumps(self.record, indent=2, default=str) + "\n")
        tmp.replace(self.job_dir / RECORD_FILE)

    def _base_record(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "kind": cfg.kind,
            "command": self.command(redact=True),
            "serve_cmd_template": cfg.serve_cmd,
            "model": cfg.model,
            "model_kwargs": cfg.model_kwargs,
            "python": cfg.python or (sys.executable if cfg.model else None),
            "protocol": cfg.protocol,
            "family": cfg.family,
            "url": self.url,
            "health_url": self.health_url,
            "host": cfg.host,
            "port": self.port,
            "auth": "bearer (per-job random 256-bit token; never written to disk)",
            "placement": self.placement,
            "requested": {
                "gpus": cfg.gpus,
                "vram_gb": cfg.vram_gb,
                "placement": cfg.placement,
            },
            "gpu_lease": self.lease.stamp() if self.lease else None,
            "cuda_visible_devices": None,
            "n_starts": self.n_starts,
            "pid": None,
            "pgid": None,
            "status": "starting",
            "startup_s": None,
            "teardown_s": None,
            "exit_code": None,
            "lingering_pids": None,
            "final_health": None,
            "log": LOG_FILE,
        }

    # ------------------------------------------------------------------ start

    async def _acquire_lease(self, pool: GpuPool | None, trial_vram_gb: float | None) -> None:
        cfg = self.config
        self.placement = plan_policy_placement(
            pool, cfg.gpus, cfg.vram_gb, cfg.placement, trial_vram_gb
        )
        if self.placement == "cpu":
            return
        if pool is None:
            raise PolicyHostError(
                f"--policy-gpus {cfg.gpus} needs the GPU scheduler (drop --no-gpu-scheduler "
                "or pass --gpu-ids)"
            )
        self.pool = pool
        self.lease = await pool.acquire_job_lease(
            f"{self.job_id}:policy",
            cfg.gpus,
            cfg.vram_gb,
            exclusive=self.placement == "exclusive",
            timeout_s=cfg.ready_timeout_s,
        )

    def _health(self, timeout: float = 2.0) -> tuple[int, Any]:
        req = urllib.request.Request(self.health_url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                status = resp.status
        except urllib.error.HTTPError as exc:
            return exc.code, None
        try:
            return status, json.loads(raw or b"null")
        except json.JSONDecodeError:
            return status, raw[:200].decode(errors="replace")

    async def start(
        self,
        job_dir: Path | str | None = None,
        pool: GpuPool | None = None,
        *,
        trial_vram_gb: float | None = 0.0,
    ) -> "ManagedPolicyHost":
        if not self._stopped:
            raise PolicyHostError("policy host already started")
        import subprocess

        self.job_dir = Path(job_dir) if job_dir is not None else None
        if self.job_dir is not None:
            self.job_dir.mkdir(parents=True, exist_ok=True)
        self._stopped = False
        started = time.monotonic()
        try:
            await self._acquire_lease(pool, trial_vram_gb)
            self.record = self._base_record()
            env = self._child_env()
            self.record["cuda_visible_devices"] = env.get("CUDA_VISIBLE_DEVICES")
            log_path = self.job_dir / LOG_FILE if self.job_dir else None
            self._log = open(log_path, "ab") if log_path else None  # noqa: SIM115
            with _REGISTRY_LOCK:
                _TOKENS[self.url] = self._token
            self._register_atexit()
            self.proc = subprocess.Popen(
                self.command(),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=self._log or subprocess.DEVNULL,
                stderr=subprocess.STDOUT if self._log else subprocess.DEVNULL,
                start_new_session=True,
            )
            self.n_starts += 1
            self.pgid = self.proc.pid  # A new session: pgid == pid.
            self.record |= {"pid": self.proc.pid, "pgid": self.pgid, "n_starts": self.n_starts}
            self._write_record()
            await self._wait_ready(started, log_path)
        except BaseException as exc:
            self.record = self.record or self._base_record()
            self.record["status"] = "failed"
            self.record["error"] = f"{type(exc).__name__}: {exc}"
            await self.stop()
            raise
        self.record["status"] = "running"
        self.record["startup_s"] = round(time.monotonic() - started, 3)
        self._write_record()
        return self

    async def _wait_ready(self, started: float, log_path: Path | None) -> None:
        deadline = started + self.config.ready_timeout_s
        last = "no response"
        while True:
            code = self.proc.poll()
            if code is not None:
                tail = _tail(log_path)
                raise PolicyHostError(
                    f"managed policy server exited with code {code} before it was ready"
                    + (f"; last log lines:\n{tail}" if tail else "")
                )
            try:
                status, payload = await asyncio.to_thread(self._health, 2.0)
                if 200 <= status < 300:
                    self.record["ready_health"] = payload
                    return
                last = f"HTTP {status}"
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                last = str(exc)
            if time.monotonic() > deadline:
                tail = _tail(log_path)
                raise PolicyHostError(
                    f"managed policy server not ready at {self.health_url} within "
                    f"{self.config.ready_timeout_s}s ({last})"
                    + (f"; last log lines:\n{tail}" if tail else "")
                )
            await asyncio.sleep(0.2)

    # ------------------------------------------------------------------ stop

    def _register_atexit(self) -> None:
        if not self._atexit_registered:
            atexit.register(self._kill_now)
            self._atexit_registered = True

    def _kill_now(self) -> None:
        """Last-resort sync cleanup (atexit / signal): SIGKILL the whole group."""
        if self._stopped or self.pgid is None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.pgid, signal.SIGKILL)
        if self.pool is not None and self.lease is not None:
            self.pool.release_nowait(self.lease)

    def _terminate_group(self) -> dict[str, Any]:
        out: dict[str, Any] = {"signal": None}
        proc, pgid = self.proc, self.pgid
        if proc is None or pgid is None:
            return out
        if proc.poll() is None or _group_pids(pgid):
            out["signal"] = "SIGTERM"
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, signal.SIGTERM)
            deadline = time.monotonic() + self.config.stop_grace_s
            while time.monotonic() < deadline:
                if proc.poll() is not None and not _group_pids(pgid):
                    break
                time.sleep(0.05)
            else:
                out["signal"] = "SIGKILL"
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(pgid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(timeout=10)
        lingering: list[int] = []
        for _ in range(40):
            lingering = _group_pids(pgid)
            if not lingering:
                break
            time.sleep(0.05)
        out["exit_code"] = proc.returncode
        out["lingering_pids"] = lingering
        return out

    async def stop(self) -> None:
        """Tear down the server and release its GPU lease (idempotent)."""
        if self._stopped:
            return
        started = time.monotonic()
        try:
            if self.proc is not None and self.proc.poll() is None:
                with contextlib.suppress(Exception):
                    status, payload = await asyncio.to_thread(self._health, 2.0)
                    if 200 <= status < 300:
                        self.record["final_health"] = payload
            result = await asyncio.to_thread(self._terminate_group)
            self.record |= result
        finally:
            with _REGISTRY_LOCK:
                _TOKENS.pop(self.url, None)
            if self.pool is not None and self.lease is not None:
                released = await self.pool.release_job_lease(self.lease)
                self.record["gpu_lease_released"] = released
            if self._log is not None:
                with contextlib.suppress(OSError):
                    self._log.close()
                self._log = None
            self._stopped = True
            if self.record.get("status") != "failed":
                self.record["status"] = "stopped"
            self.record["teardown_s"] = round(time.monotonic() - started, 3)
            if self.record:
                with contextlib.suppress(OSError):
                    self._write_record()

    async def __aenter__(self) -> "ManagedPolicyHost":
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()


__all__ = [
    "LOG_FILE",
    "RECORD_FILE",
    "ManagedPolicyHost",
    "PolicyHostConfig",
    "PolicyHostError",
    "free_port",
    "managed_token",
    "plan_policy_placement",
]
