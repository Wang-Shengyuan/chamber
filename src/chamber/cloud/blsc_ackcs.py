"""`BlscAckcsHost`: one PostPaid BLSC Container Cloud (ACKCS) vGPU container per job.

`chamber run --env blsc-ackcs` rents the smallest matching ACKCS GPU container
(by default the cheapest tier whose vGPU memory fits the tasks' declared VRAM,
e.g. `vgpu.split10.rtx5090.xeon6530.xlarge` with 3.2 GB at about 0.30 CNY/hour
for tasks that need no GPU memory) and runs the whole job inside it with `--env bwrap`. A live probe
(`scripts/probe_blsc_ackcs_bwrap.py`) showed the container is root with
`Seccomp: 0`, `NoNewPrivs: 0` and unprivileged user namespaces, so Chamber's
exact bwrap layout (`setpriv` uid drop, read-only rootfs, `--unshare-net`,
`/dev/nvidia*` passthrough under HAMi vGPU) works unchanged. There is no Docker
in the container, so `--env docker` is not an option there.

Lifecycle (mirrors `BlscEcsHost`):

1. `plan()`: ACKCS zones come from `ack_product/DescribeACKServiceTypes {}` (the
   container zones such as `cn-zhongwei-ec` differ from the ECS zones), the
   service model is filtered by `--ackcs-model` / `--ackcs-gpus` (exact fraction,
   else the smallest one above it); without `--ackcs-gpus` the tier is auto-selected
   from the tasks' `[metadata.chamber.resources]` VRAM (`infer_required_vram_gb`,
   plus `vram_headroom`) against `serviceGpumem`. Stock is checked via
   `DescribeACKAvailableResources` (which answers HTTP 500 on live BLSC today, so
   errors only warn), an image is picked from `DescribeACKPublicImages`
   (comma-separated `vhostType`; with `--ackcs-image` also the account's own
   `ackci/DescribeImages` snapshots), and `InquiryPriceCreateServices` quotes every
   candidate of that size; the cheapest is kept. `max_hourly_cny` and the account
   balance (against `max_minutes`) are enforced before anything is created;
   `--ackcs-dry-run` stops here.
2. `provision()`: a pending entry in `~/.chamber/blsc_ackcs_active.json`
   (`$CHAMBER_BLSC_ACKCS_LEDGER`) *before* `ackcs/CreateServices` (PostPaid,
   `count=1`, `autoContinue=False`, `chamber-` alias; never retried), then
   `ack_job/DescribeJobs` -> `Running` -> `ackcs/DescribeServicesSSH`
   (`url` like `root@ackcs-xxx@ssh.zw1.paratera.com:2222`; the user itself
   contains `@`, so the URL is split at the *last* `@`). The password is tried
   hex-decoded first, then as returned; it lives only in this process and the
   `ssh` child's env.
3. `bootstrap()`: idempotent and quick (no Docker): `bubblewrap`, `setpriv` and
   `/usr/bin/python3` (apt, TUNA Ubuntu mirror fallback), `uv` (TUNA PyPI),
   Chamber into `/opt/chamber-run/src` (`resolve_chamber_install`: `--ackcs-wheel` /
   `$CHAMBER_WHEEL`, else this checkout with `uv.lock` rewritten to TUNA, else the
   installed wheel re-zipped, else `chamber-framework==<version>`) and the managed
   Python installed under `/opt/chamber-run/python`. When the zone's persistent
   `/root/shared-nvme` volume is mounted and writable, uv's wheel cache
   (`UV_CACHE_DIR`) and Python download cache (`UV_PYTHON_CACHE_DIR`) live under
   `/root/shared-nvme/chamber-cache`, with `UV_LINK_MODE=copy`: the venv
   and interpreter stay under `/opt/chamber-run`, so the sandbox uid never has to
   traverse `/root` (often `0700`).
   Everything under `/opt/chamber-run` is made world-readable (`a+rX`) and the
   bootstrap proves that an unprivileged uid can run `.venv/bin/python -c
   'import chamber'` via `setpriv` (the sandbox runs under a leased uid, not root).
4. `sync_tasks()`: task dirs to `/opt/chamber-run/tasks/NN-name`, `chmod -R a+rX`.
5. `run_remote()`: `chamber run <tasks> --env bwrap ...`; forwarded env vars go
   over SSH stdin into a 0600 file on `/dev/shm` that is sourced and deleted. With
   `run(..., rollout_config=...)` (`chamber run --mode rl --env blsc-ackcs`) the container
   instead runs `chamber run --mode rl -c <job>.rollout.json` (the local
   `RolloutJobConfig` as JSON over SSH stdin, with the synced task paths and its rollout
   dir at `<remote jobs>/<job_name>`), exactly like `BlscEcsHost`.
6. `<job_dir>` (the eval job dir, or the rollout dir with `stats.json` and
   `trajectories/`) is pulled back into the local `--jobs-dir`.
7. teardown in `finally` (plus SIGTERM / SIGHUP -> KeyboardInterrupt unless SIGHUP
   is already ignored by `nohup`, and an `atexit` hook): `DeleteServices`, wait
   until the service is gone, drop the ledger entry only then, and write
   `<job_dir>/chamber-blsc-ackcs-host.json` (redacted; price, duration, cost).
"""

import atexit
import contextlib
import json
import os
import re
import shlex
import signal
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chamber.cloud.blsc import (
    BILLING_TYPES,
    POSTPAID,
    BlscApiError,
    BlscClient,
    BlscError,
    BlscTimeoutError,
    Job,
)
from chamber.cloud.blsc_host import (
    ALIAS_PREFIX,
    REMOTE_ROOT,
    ActiveLedger,
    BlscHostError,
    BlscPriceCapError,
    ChamberInstall,
    OpenSshRunner,
    SshFactory,
    SshRunner,
    SshTarget,
    make_alias,
    remote_install_command,
    resolve_chamber_install,
    write_rollout_config,
)

RECORD_FILE = "chamber-blsc-ackcs-host.json"
LEDGER_ENV = "CHAMBER_BLSC_ACKCS_LEDGER"
DEFAULT_LEDGER = Path("~/.chamber/blsc_ackcs_active.json")
REDACTED = "<redacted>"
RUNNING = "running"
GONE_STATUSES = frozenset(
    {"deleted", "released", "destroyed", "destroying", "deleting", "terminated"}
)
STOPPED_STATUSES = frozenset({"stopped", "shutdown", "shut_down", "closed", "poweroff"})
FAILED_STATUSES = frozenset({"failed", "error", "createfailed", "create_failed", "abnormal"})
TUNA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"
TUNA_UBUNTU = "https://mirrors.tuna.tsinghua.edu.cn"
PYTHON_MIRROR = "https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone"
# Any unprivileged uid works for the access check; 62900 is the one the probe used.
CHECK_UID = 62900
BOOTSTRAP_OK = "chamber-ackcs-bootstrap-ok"
SANDBOX_UID_OK = "chamber-ackcs-sandbox-uid-ok"
SHARED_CACHE_MARK = "chamber-ackcs-shared-cache:"
DEFAULT_SHARED_CACHE_DIR = "/root/shared-nvme/chamber-cache"
SHARED_CACHE_SUBDIRS = ("uv-cache", "uv-python", "assets")
# VRAM assumed for a role that requests GPUs but declares no `vram_gb`.
DEFAULT_GPU_VRAM_GB = 2.0
# `serviceGpumem` must cover the declared need times this factor (HAMi caps it hard).
DEFAULT_VRAM_HEADROOM = 1.1
# Fallback when a service type does not report `serviceGpumem`: GB per whole GPU.
FALLBACK_GB_PER_GPU = 24.0


class AckcsError(BlscHostError):
    """The ACKCS host could not plan, provision, run or tear down a job."""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _f(value: Any) -> float | None:
    try:
        return None if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return None


def _gb(value: Any) -> float | None:
    """Memory counts: bytes on the live API, GB in small fixtures."""
    number = _f(value)
    if number is None:
        return None
    return round(number / 1024**3, 1) if number >= 1024 * 1024 else number


def _rows(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        for key in ("rows", "list", "records", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        return []
    return [row for row in data if isinstance(row, dict)]


def _zone_of(raw: dict[str, Any], fallback: str | None = None) -> str | None:
    zone = raw.get("zone")
    if isinstance(zone, dict) and zone.get("zoneCode"):
        return zone["zoneCode"]
    return raw.get("zoneCode") or fallback


def _compact(text: str) -> str:
    return re.sub(r"[\s_-]+", "", (text or "").lower())


def parse_sold_out(value: Any) -> bool | None:
    """`soldOut` (typed str in the SDK) -> True (sold out) / False (in stock) / None."""
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y", "soldout", "sold_out"):
        return True
    if text in ("false", "0", "no", "n"):
        return False
    return None


# --------------------------------------------------------------------------- models


@dataclass(frozen=True)
class AckServiceType:
    zone_code: str
    model: str
    service_type: str | None = None
    cpus: float | None = None
    memory_gb: float | None = None
    gpus: float = 0.0
    gpu_memory_gb: float | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any], zone: str | None = None) -> "AckServiceType":
        return cls(
            zone_code=_zone_of(raw, zone) or "",
            model=str(raw.get("serviceModel") or ""),
            service_type=raw.get("serviceType"),
            cpus=_f(raw.get("serviceCpus")),
            memory_gb=_gb(raw.get("serviceMemory")),
            gpus=_f(raw.get("serviceGpus")) or 0.0,
            gpu_memory_gb=_gb(raw.get("serviceGpumem")),
        )

    @property
    def vram_gb(self) -> float:
        """`serviceGpumem`, else an estimate from the GPU fraction (`gpus * 24 GB`)."""
        if self.gpu_memory_gb is not None:
            return self.gpu_memory_gb
        return round(self.gpus * FALLBACK_GB_PER_GPU, 1)


@dataclass(frozen=True)
class AckImage:
    image_uuid: str
    name: str = ""
    zone_code: str | None = None
    os: str | None = None
    version: str | None = None
    vhost_type: str | None = None  # comma-separated, e.g. "rtx4090-pcie,rtx4090d-pcie"
    platform: str | None = None
    description: str | None = None
    source: str = "public"  # "public" (DescribeACKPublicImages) | "custom" (ackci)

    @classmethod
    def parse(cls, raw: dict[str, Any], zone: str | None = None) -> "AckImage":
        platform = " ".join(str(raw[k]) for k in ("platformName", "platformVersion") if raw.get(k))
        return cls(
            image_uuid=str(raw.get("imageUuid") or ""),
            name=str(raw.get("imageName") or ""),
            zone_code=_zone_of(raw, zone),
            os=raw.get("imageOs"),
            version=raw.get("imageVersion"),
            vhost_type=raw.get("vhostType"),
            platform=platform or None,
            description=raw.get("imageDesc"),
        )

    @property
    def vhost_types(self) -> set[str]:
        return {v.strip().lower() for v in (self.vhost_type or "").split(",") if v.strip()}

    @property
    def haystack(self) -> str:
        parts = (self.name, self.os, self.version, self.platform, self.description)
        return " ".join(p for p in parts if p).lower()


@dataclass(frozen=True)
class AckcsCustomImage:
    """One `ackci/DescribeImages` row: a container image saved from one of your services."""

    image_uuid: str
    name: str = ""
    zone_code: str | None = None
    image_type: str | None = None
    os: str | None = None
    version: str | None = None
    arch: str | None = None
    description: str | None = None
    min_disk_size: float | None = None
    vhost_type: str | None = None
    platform_name: str | None = None
    platform_version: str | None = None
    status: str | None = None
    created_time: str | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any], zone: str | None = None) -> "AckcsCustomImage":
        return cls(
            image_uuid=str(raw.get("imageUuid") or ""),
            name=str(raw.get("imageName") or raw.get("aliasName") or ""),
            zone_code=_zone_of(raw, zone),
            image_type=raw.get("imageType"),
            os=raw.get("imageOs"),
            version=raw.get("imageVersion"),
            arch=raw.get("imageArch"),
            description=raw.get("imageDesc"),
            min_disk_size=_f(raw.get("minDiskSize")),
            vhost_type=raw.get("vhostType"),
            platform_name=raw.get("platformName"),
            platform_version=raw.get("platformVersion"),
            status=raw.get("imageStatus") or raw.get("status"),
            created_time=raw.get("createdTime") or raw.get("createTime"),
        )

    def as_image(self) -> AckImage:
        """The same image in the shape `pick_image` / `CreateServices` use."""
        platform = " ".join(p for p in (self.platform_name, self.platform_version) if p)
        return AckImage(
            image_uuid=self.image_uuid,
            name=self.name,
            zone_code=self.zone_code,
            os=self.os,
            version=self.version,
            vhost_type=self.vhost_type,
            platform=platform or None,
            description=self.description,
            source="custom",
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AckService:
    """One `DescribeServices` row."""

    uuid: str
    alias: str | None = None
    status: str | None = None
    zone_code: str | None = None
    billing_type: str | None = None
    model: str | None = None
    created_time: str | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any], zone: str | None = None) -> "AckService":
        itype = raw.get("instanceType") if isinstance(raw.get("instanceType"), dict) else {}
        return cls(
            uuid=str(raw.get("serviceUuid") or raw.get("resourceUuid") or ""),
            alias=raw.get("aliasName"),
            status=raw.get("serviceStatus") or raw.get("resourceStatus"),
            zone_code=_zone_of(raw, zone),
            billing_type=raw.get("billingType"),
            model=itype.get("serviceModel") or itype.get("vhostModel"),
            created_time=raw.get("createdTime") or raw.get("createTime"),
        )

    @property
    def running(self) -> bool:
        return (self.status or "").lower() == RUNNING

    @property
    def gone(self) -> bool:
        return (self.status or "").lower() in GONE_STATUSES

    @property
    def failed(self) -> bool:
        return (self.status or "").replace(" ", "").lower() in FAILED_STATUSES


@dataclass(frozen=True)
class AckQuote:
    """`InquiryPriceCreateServices`: `originPrice` (CNY/hour for PostPaid) + balance."""

    price_cny: float
    cash_balance_cny: float | None = None

    @classmethod
    def parse(cls, raw: Any) -> "AckQuote":
        raw = raw if isinstance(raw, dict) else {}
        price = _f(raw.get("originPrice"))
        if price is None:
            raise BlscApiError("InquiryPriceCreateServices", "response has no originPrice")
        return cls(price, _f(raw.get("cashBalance")))


@dataclass(frozen=True)
class AckSsh:
    target: SshTarget
    passwords: tuple[str, ...] = field(repr=False)

    def __repr__(self) -> str:
        t = self.target
        return f"AckSsh({t.user}@{t.host}:{t.port}, passwords={REDACTED})"


@dataclass(frozen=True)
class CreateServicesSpec:
    """A `CreateServices` / `InquiryPriceCreateServices` body (exact SDK field names)."""

    zone_code: str
    service_model: str
    image_uuid: str
    alias: str
    billing_type: str = POSTPAID
    count: int = 1
    auto_continue: bool = False
    pay_period: int = 0

    def body(self) -> dict[str, Any]:
        return {
            "zoneCode": self.zone_code,
            "aliasName": self.alias,
            "autoContinue": self.auto_continue,
            "billingType": self.billing_type,
            "count": self.count,
            "imageUuid": self.image_uuid,
            "payPeriod": self.pay_period,
            "serviceModel": self.service_model,
        }


def guard_create_body(body: dict[str, Any]) -> None:
    """Hard billing guard in front of `CreateServices` (no override exists)."""
    billing = body.get("billingType")
    if billing not in BILLING_TYPES:
        raise ValueError(f"unknown billingType {billing!r}")
    if billing != POSTPAID:
        raise ValueError(f"refusing billingType={billing!r}: Chamber only creates PostPaid")
    if body.get("autoContinue") is not False:
        raise ValueError("refusing autoContinue != False (auto-renewal) for a Chamber container")
    if body.get("count") != 1:
        raise ValueError("refusing count != 1")
    if not str(body.get("aliasName") or "").startswith(ALIAS_PREFIX):
        raise ValueError(f"refusing an alias without the {ALIAS_PREFIX!r} prefix")


def parse_ssh_url(url: str) -> SshTarget:
    """`root@ackcs-x@ssh.zw1.paratera.com:2222`, `ssh -p P user@host`, `ssh://u@h:P`, `h:P`.

    The ACKCS user name itself contains `@`, so the host is what follows the *last* `@`.
    """
    text = (url or "").strip()
    if not text:
        raise AckcsError("DescribeServicesSSH returned an empty url")
    port: int | None = None
    if text.startswith("ssh://"):
        text = text[len("ssh://") :]
    match = re.search(r"(?:^|\s)-p\s*(\d+)", text)
    if match:
        port = int(match.group(1))
        text = (text[: match.start()] + " " + text[match.end() :]).strip()
    tokens = [t for t in text.split() if t != "ssh" and not t.startswith("-")]
    if not tokens:
        raise AckcsError("cannot parse the SSH url returned by DescribeServicesSSH")
    hostpart = next((t for t in tokens if "@" in t), tokens[0]).rstrip("/")
    user = "root"
    if "@" in hostpart:
        user, hostpart = hostpart.rsplit("@", 1)
    if hostpart.count(":") == 1:
        hostpart, _, port_text = hostpart.partition(":")
        if port_text.isdigit():
            port = int(port_text)
    if not hostpart:
        raise AckcsError("cannot parse the SSH host returned by DescribeServicesSSH")
    return SshTarget(hostpart, port or 22, user or "root")


def password_candidates(password: str) -> list[str]:
    """The hex-decoded password first (SDK `PasswordUtils.fromHex`) when it decodes, then raw."""
    raw = password or ""
    if len(raw) >= 8 and len(raw) % 2 == 0 and re.fullmatch(r"[0-9a-fA-F]+", raw):
        try:
            decoded = bytes.fromhex(raw).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            decoded = ""
        if decoded and decoded.isprintable() and decoded != raw:
            return [decoded, raw]
    return [raw]


# --------------------------------------------------------------------------- client


class AckcsClient:
    """ACKCS / ACK actions over `BlscClient.call` (signing, retries and errors reused)."""

    def __init__(self, client: BlscClient, *, log: Callable[[str], None] | None = None) -> None:
        self.client = client
        self.log = log or (lambda msg: None)

    @property
    def credentials(self):
        return self.client.credentials

    # -- product (read-only)

    def list_service_types(self, zone: str | None = None) -> list[AckServiceType]:
        body = {"zoneCode": zone} if zone else {}
        data = self.client.call("ack_product", "DescribeACKServiceTypes", body)
        items = [AckServiceType.parse(r, zone) for r in _rows(data)]
        return [i for i in items if i.model and (not zone or i.zone_code == zone)]

    def zones(self) -> list[str]:
        """ACKCS zone codes (e.g. `cn-zhongwei-ec`), from `DescribeACKServiceTypes {}`."""
        seen: list[str] = []
        for item in self.list_service_types():
            if item.zone_code and item.zone_code not in seen:
                seen.append(item.zone_code)
        return seen

    def available_resources(
        self, pairs: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], bool | None] | None:
        """`{(zone, model): sold_out}`; None when BLSC cannot answer (it is HTTP 500 today)."""
        if not pairs:
            return {}
        body = {"serviceModels": [{"zoneCode": z, "serviceModel": m} for z, m in pairs]}
        try:
            # Not retried: it is only a hint, and on live BLSC it answers HTTP 500 today.
            data = self.client.call(
                "ack_product", "DescribeACKAvailableResources", body, retry=False
            )
        except BlscApiError as exc:
            self.log(f"ackcs: warning: stock check unavailable ({exc}); continuing with the quote")
            return None
        return {
            (str(r.get("zoneCode")), str(r.get("serviceModel"))): parse_sold_out(r.get("soldOut"))
            for r in _rows(data)
        }

    def list_public_images(self, zone: str) -> list[AckImage]:
        data = self.client.call("ack_product", "DescribeACKPublicImages", {"zoneCode": zone})
        items = [AckImage.parse(r, zone) for r in _rows(data)]
        return [i for i in items if i.image_uuid and i.zone_code in (None, zone)]

    # -- ackci (custom images saved from a service)

    def create_image(
        self, zone_code: str, service_uuid: str, alias_name: str, image_desc: str = ""
    ) -> list[Job]:
        """`ackci/CreateImages`: snapshot a service's container into a custom image."""
        if not (zone_code and service_uuid and alias_name):
            raise ValueError("create_image needs zone_code, service_uuid and alias_name")
        body = {
            "zoneCode": zone_code,
            "aliasName": alias_name,
            "serviceUuid": service_uuid,
            "imageDesc": image_desc,
        }
        # Never retried: a lost response must not create a second image.
        data = self.client.call("ackci", "CreateImages", body, retry=False)
        return [Job.parse(j) for j in _rows(data)]

    def describe_custom_images(
        self, zone_code: str, *, alias_name: str | None = None, image_uuid: str | None = None
    ) -> list[AckcsCustomImage]:
        """`ackci/DescribeImages`, every page (filters re-applied here)."""
        out: dict[str, AckcsCustomImage] = {}
        page = 1
        while True:
            body: dict[str, Any] = {"zoneCode": zone_code, "pageNum": page, "pageSize": 200}
            if alias_name:
                body["aliasName"] = alias_name
            if image_uuid:
                body["imageUuid"] = image_uuid
            data = self.client.call("ackci", "DescribeImages", body) or {}
            rows = [AckcsCustomImage.parse(r, zone_code) for r in _rows(data)]
            for row in rows:
                if not row.image_uuid or row.zone_code not in (None, zone_code):
                    continue
                if (image_uuid and row.image_uuid != image_uuid) or (
                    alias_name and row.name != alias_name
                ):
                    continue
                out.setdefault(row.image_uuid, row)
            total = _f(data.get("total")) if isinstance(data, dict) else None
            if not rows or total is None or page * 200 >= total or page >= 50:
                break
            page += 1
        return list(out.values())

    def delete_images(self, zone_code: str, image_uuids: Sequence[str]) -> Any:
        """`ackci/DeleteImages` (never retried)."""
        uuids = [u for u in image_uuids if u]
        if not uuids:
            raise ValueError("delete_images needs at least one image uuid")
        body = {"zoneCode": zone_code, "imageUuids": uuids}
        return self.client.call("ackci", "DeleteImages", body, retry=False)

    # -- ackcs

    def inquiry_price(self, spec: CreateServicesSpec) -> AckQuote:
        return AckQuote.parse(self.client.call("ackcs", "InquiryPriceCreateServices", spec.body()))

    def create_service(self, spec: CreateServicesSpec) -> list[Job]:
        body = spec.body()
        guard_create_body(body)
        # Never retried: a lost response must not create a second container.
        data = self.client.call("ackcs", "CreateServices", body, retry=False)
        return [Job.parse(j) for j in _rows(data)]

    def describe_jobs(self, job_uuid: str, zone: str | None = None) -> list[Job]:
        body: dict[str, Any] = {"jobUuid": job_uuid}
        if zone:
            body["zoneCode"] = zone
        rows = _rows(self.client.call("ack_job", "DescribeJobs", body))
        return [j for j in (Job.parse(r) for r in rows) if j.job_uuid == job_uuid]

    def wait_job(
        self,
        job_uuid: str,
        *,
        zone: str | None = None,
        timeout_s: float = 900.0,
        poll_s: float = 5.0,
        max_missing_polls: int = 4,
    ) -> Job | None:
        """The finished job, or None when BLSC stops listing it (callers look up the service)."""
        deadline = self.client.clock() + timeout_s
        missing = 0
        last: tuple | None = None
        while True:
            jobs = self.describe_jobs(job_uuid, zone)
            job = jobs[0] if jobs else None
            if job is not None:
                missing = 0
                state = (job.progress, job.done, job.success)
                if state != last:
                    self.log(
                        f"ackcs: job {job_uuid} progress={job.progress} done={job.done} "
                        f"success={job.success}"
                    )
                    last = state
                if job.done:
                    if job.success is False:
                        detail = f": {job.errmsg}" if job.errmsg else ""
                        raise BlscApiError("DescribeJobs", f"ACK job {job_uuid} failed{detail}")
                    return job
            else:
                missing += 1
                if missing >= max_missing_polls:
                    self.log(f"ackcs: job {job_uuid} no longer listed; checking the service")
                    return None
            if self.client.clock() >= deadline:
                raise BlscTimeoutError(f"ACK job {job_uuid} not done after {timeout_s:.0f}s")
            self.client.sleep(poll_s)

    def list_services(
        self, zone: str | None = None, *, uuid: str | None = None, alias: str | None = None
    ) -> list[AckService]:
        """Every page of one zone (`Describe*` may ignore filters: re-filtered here)."""
        out: dict[str, AckService] = {}
        page = 1
        while True:
            body: dict[str, Any] = {"pageNum": page, "pageSize": 200}
            if zone:
                body["zoneCode"] = zone
            if uuid:
                body["serviceUuid"] = uuid
            if alias:
                body["aliasName"] = alias
            data = self.client.call("ackcs", "DescribeServices", body) or {}
            rows = [AckService.parse(r, zone) for r in _rows(data)]
            for row in rows:
                if zone and row.zone_code and row.zone_code != zone:
                    continue
                if (uuid and row.uuid != uuid) or (alias and row.alias != alias):
                    continue
                out.setdefault(row.uuid, row)
            total = _f(data.get("total")) if isinstance(data, dict) else None
            if not rows or total is None or page * 200 >= total or page >= 50:
                break
            page += 1
        return list(out.values())

    def list_all_services(self, zone: str | None = None) -> list[AckService]:
        zones = [zone] if zone else self.zones()
        seen: dict[str, AckService] = {}
        for z in zones:
            for svc in self.list_services(z):
                seen.setdefault(svc.uuid, svc)
        return list(seen.values())

    def get_service(self, uuid: str, zone: str | None = None) -> AckService | None:
        rows = self.list_services(zone, uuid=uuid)
        live = [r for r in rows if not r.gone]
        return live[0] if live else (rows[0] if rows else None)

    def find_by_alias(self, alias: str, zone: str | None = None) -> AckService | None:
        live = [s for s in self.list_services(zone, alias=alias) if not s.gone]
        return live[0] if live else None

    def get_ssh(self, uuid: str, zone: str | None = None) -> AckSsh | None:
        body: dict[str, Any] = {"serviceUuids": [uuid]}
        if zone:
            body["zoneCode"] = zone
        data = self.client.call("ackcs", "DescribeServicesSSH", body)
        sshes = data.get("sshes") if isinstance(data, dict) else data
        for row in _rows(sshes):
            if row.get("serviceUuid") not in (None, uuid):
                continue
            if row.get("url") and row.get("password"):
                return AckSsh(
                    parse_ssh_url(str(row["url"])),
                    tuple(password_candidates(str(row["password"]))),
                )
            if row.get("failReason"):
                self.log(f"ackcs: DescribeServicesSSH failReason: {row['failReason']}")
        return None

    def delete_services(self, uuids: Sequence[str], zone: str | None = None) -> list[Job]:
        if not uuids:
            return []
        body: dict[str, Any] = {"serviceUuids": list(uuids)}
        if zone:
            body["zoneCode"] = zone
        return [
            Job.parse(j)
            for j in _rows(self.client.call("ackcs", "DeleteServices", body, retry=False))
        ]

    def stop_services(
        self, uuids: Sequence[str], zone: str | None = None, *, keep_charging: bool | None = None
    ) -> list[Job]:
        """`ackcs/StopServices` (`ackci/CreateImages` only accepts a stopped container).

        `keep_charging` maps to `stoppedMode` 0 (KEEP_CHARGING) / 1 (STOP_CHARGING).
        On live BLSC, PostPaid containers require `stoppedMode=1` (`keep_charging=False`)
        and reject mode 0. The container disk is kept (`saveEnv`). Never retried.
        """
        if not uuids:
            return []
        body: dict[str, Any] = {
            "serviceUuids": list(uuids),
            "saveEnv": True,
        }
        if keep_charging is not None:
            body["stoppedMode"] = 0 if keep_charging else 1
        if zone:
            body["zoneCode"] = zone
        return [
            Job.parse(j)
            for j in _rows(self.client.call("ackcs", "StopServices", body, retry=False))
        ]

    def wait_service_stopped(
        self, uuid: str, zone: str | None = None, *, timeout_s: float = 300.0, poll_s: float = 5.0
    ) -> AckService:
        deadline = self.client.clock() + timeout_s
        while True:
            svc = self.get_service(uuid, zone)
            if svc is not None and (svc.status or "").lower() in STOPPED_STATUSES:
                return svc
            if svc is not None and (svc.failed or svc.gone):
                raise AckcsError(f"ACKCS service {uuid} is {svc.status}")
            if self.client.clock() >= deadline:
                state = svc.status if svc else "not listed"
                raise BlscTimeoutError(
                    f"ACKCS service {uuid} not stopped after {timeout_s:.0f}s (status: {state})"
                )
            self.client.sleep(poll_s)

    def wait_service_running(
        self, uuid: str, zone: str | None = None, *, timeout_s: float = 900.0, poll_s: float = 5.0
    ) -> AckService:
        deadline = self.client.clock() + timeout_s
        while True:
            svc = self.get_service(uuid, zone)
            if svc is not None and svc.running:
                if svc.billing_type in BILLING_TYPES and svc.billing_type != POSTPAID:
                    raise AckcsError(f"service {uuid} billingType is {svc.billing_type}")
                return svc
            if svc is not None and (svc.failed or svc.gone):
                raise AckcsError(f"ACKCS service {uuid} is {svc.status}")
            if self.client.clock() >= deadline:
                state = svc.status if svc else "not listed"
                raise BlscTimeoutError(
                    f"ACKCS service {uuid} not Running after {timeout_s:.0f}s (status: {state})"
                )
            self.client.sleep(poll_s)

    def wait_ssh(
        self, uuid: str, zone: str | None = None, *, timeout_s: float = 600.0, poll_s: float = 5.0
    ) -> AckSsh:
        deadline = self.client.clock() + timeout_s
        while True:
            try:
                info = self.get_ssh(uuid, zone)
            except BlscApiError as exc:
                self.log(f"ackcs: DescribeServicesSSH: {exc}")
                info = None
            if info is not None:
                return info
            if self.client.clock() >= deadline:
                raise BlscTimeoutError("DescribeServicesSSH returned no url/password in time")
            self.client.sleep(poll_s)

    def wait_service_deleted(
        self, uuid: str, zone: str | None = None, *, timeout_s: float = 300.0, poll_s: float = 5.0
    ) -> None:
        deadline = self.client.clock() + timeout_s
        while True:
            live = [s for s in self.list_services(zone, uuid=uuid) if not s.gone]
            if not live:
                return
            if self.client.clock() >= deadline:
                raise BlscTimeoutError(
                    f"ACKCS service {uuid} still {live[0].status} {timeout_s:.0f}s after "
                    "DeleteServices"
                )
            self.client.sleep(poll_s)


# --------------------------------------------------------------------------- ledger


class AckcsLedger(ActiveLedger):
    """`~/.chamber/blsc_ackcs_active.json` (`$CHAMBER_BLSC_ACKCS_LEDGER`), same format."""

    def __init__(self, path: Path | None = None) -> None:
        super().__init__(Path(path or os.environ.get(LEDGER_ENV) or DEFAULT_LEDGER))


# --------------------------------------------------------------------------- config / plan


@dataclass
class BlscAckcsConfig:
    zone: str | None = None
    model: str | None = None  # substring ("5090", "vgpu.split10.rtx5090") or exact serviceModel
    gpus: float | None = None  # None: auto-select from the tasks' VRAM
    image: str | None = None  # image uuid or name substring
    max_hourly_cny: float = 5.0
    max_minutes: int = 30
    dry_run: bool = False
    forward_env: tuple[str, ...] = ()
    max_quotes: int = 8
    remote_root: str = REMOTE_ROOT
    chamber_source: Path | None = None  # default: this checkout (`resolve_chamber_install`)
    wheel: Path | None = None  # a chamber_framework-*.whl to install instead (`--ackcs-wheel`)
    bootstrap_prelude: str = ""
    boot_timeout_s: float = 900.0
    delete_timeout_s: float = 300.0
    poll_s: float = 5.0
    # Zone-wide persistent volume for uv's caches; None disables it.
    shared_cache_dir: str | None = DEFAULT_SHARED_CACHE_DIR
    vram_headroom: float = DEFAULT_VRAM_HEADROOM

    def __post_init__(self) -> None:
        if self.gpus is not None and self.gpus <= 0:
            raise ValueError("gpus must be > 0")
        if self.vram_headroom < 1.0:
            raise ValueError("vram_headroom must be >= 1.0")
        if self.shared_cache_dir is not None:
            self.shared_cache_dir = validate_shared_cache_dir(self.shared_cache_dir)
        if self.max_hourly_cny <= 0:
            raise ValueError("max_hourly_cny must be > 0")
        if self.max_minutes <= 0:
            raise ValueError("max_minutes must be > 0")


@dataclass(frozen=True)
class AckcsPlan:
    spec: CreateServicesSpec
    service_type: AckServiceType
    image: AckImage
    quote: AckQuote
    max_hourly_cny: float
    max_minutes: int
    sold_out: bool | None = None
    alternatives: tuple[tuple[str, str, float], ...] = ()  # (zone, model, price) quoted
    selection_mode: str = "explicit"  # "auto" (from the tasks' VRAM) | "explicit"
    requested_vram_gb: float | None = None  # the tasks' declared need (before headroom)
    min_vram_gb: float | None = None  # what the tier had to cover (with headroom)
    vram_by_task: tuple[tuple[str, float], ...] = ()

    @property
    def selection_note(self) -> str:
        st = self.service_type
        size = f"{st.gpus:g} GPU ({st.vram_gb:g} GB VRAM"
        if self.selection_mode == "auto":
            need = self.requested_vram_gb or 0.0
            return (
                f"auto-selected {size} >= {self.min_vram_gb or 0.0:g} GB required: "
                f"{need:g} GB declared by the tasks + headroom)"
            )
        return f"explicit {size})"

    @property
    def hourly_price_cny(self) -> float:
        return self.quote.price_cny

    def as_dict(self) -> dict[str, Any]:
        st = self.service_type
        return {
            "zone_code": self.spec.zone_code,
            "service_model": self.spec.service_model,
            "service_type": st.service_type,
            "gpus": st.gpus,
            "gpu_memory_gb": st.gpu_memory_gb,
            "cpus": st.cpus,
            "memory_gb": st.memory_gb,
            "image_uuid": self.image.image_uuid,
            "image_name": self.image.name,
            "billing_type": self.spec.billing_type,
            "sold_out": self.sold_out,
            "hourly_price_cny": self.quote.price_cny,
            "cash_balance_cny": self.quote.cash_balance_cny,
            "max_hourly_cny": self.max_hourly_cny,
            "max_minutes": self.max_minutes,
            "max_cost_cny": round(self.quote.price_cny * self.max_minutes / 60.0, 4),
            "image_source": self.image.source,
            "selection_mode": self.selection_mode,
            "requested_vram_gb": self.requested_vram_gb,
            "min_vram_gb": self.min_vram_gb,
            "vram_by_task": dict(self.vram_by_task),
            "selection": self.selection_note,
            "quoted": [
                {"zone_code": z, "service_model": m, "hourly_price_cny": p}
                for z, m, p in self.alternatives
            ],
        }


@dataclass
class AckcsRunResult:
    plan: AckcsPlan
    dry_run: bool
    exit_code: int | None = None
    job_dir: Path | None = None
    record_path: Path | None = None
    pulled: bool = False


def model_matches(st: AckServiceType, wanted: str | None) -> bool:
    if not wanted:
        return True
    if st.model == wanted:
        return True
    key = _compact(wanted).removeprefix("rtx")
    return key in _compact(f"{st.model} {st.service_type or ''}")


def pick_gpu_types(
    types: Sequence[AckServiceType], *, model: str | None, gpus: float
) -> list[AckServiceType]:
    """One size of GPU types: an exact `serviceModel`, else exact `gpus`, else the next size up."""
    exact = [t for t in types if model and t.model == model]
    if exact:
        return exact
    pool = [t for t in types if t.gpus > 0 and model_matches(t, model)]
    same = [t for t in pool if abs(t.gpus - gpus) < 1e-6]
    if same:
        return same
    bigger = sorted({t.gpus for t in pool if t.gpus >= gpus})
    return [t for t in pool if t.gpus == bigger[0]] if bigger else []


@dataclass(frozen=True)
class VramRequirement:
    """The largest single-task VRAM need of a batch (tasks run one container)."""

    required_gb: float = 0.0
    by_task: dict[str, float] = field(default_factory=dict)


def _role_vram(gpus: int, vram_gb: float) -> float:
    if vram_gb > 0:
        return float(vram_gb)
    return DEFAULT_GPU_VRAM_GB if gpus > 0 else 0.0


def infer_required_vram_gb(task_dirs: Sequence[Path]) -> VramRequirement:
    """Max over tasks of `max(agent, verifier)` VRAM from `[metadata.chamber.resources]`.

    The world runs inside the agent's sandbox and shares its `gpus` / `vram_gb`; the
    verifier declares `verifier_gpus` / `verifier_vram_gb`. A role with GPUs but no
    `vram_gb` counts as `DEFAULT_GPU_VRAM_GB`; a task without GPUs needs 0 GB.
    """
    from chamber.format.runtime_spec import load_task

    by_task: dict[str, float] = {}
    for path in task_dirs:
        path = Path(path)
        try:
            _, meta, _ = load_task(path)
        except Exception as exc:  # noqa: BLE001 - any invalid task.toml is a plan error
            raise AckcsError(f"{path}: cannot read the task's resources: {exc}") from exc
        res = meta.resources
        need = max(
            _role_vram(res.gpus, res.vram_gb),
            _role_vram(res.verifier_gpus, res.verifier_vram_gb),
        )
        key = path.name
        while key in by_task:  # two dirs with the same basename
            key = f"{key}'"
        by_task[key] = need
    return VramRequirement(max(by_task.values(), default=0.0), by_task)


def pick_vram_types(
    types: Sequence[AckServiceType], *, model: str | None, min_vram_gb: float
) -> list[AckServiceType]:
    """Auto mode: per GPU kind (zone + `serviceType`), the smallest size with enough VRAM.

    A bigger fraction of the same GPU is never cheaper, so only those get quoted; the
    plan then keeps the cheapest quote (ties: less VRAM, fewer GPUs).
    """
    pool = [
        t
        for t in types
        if t.gpus > 0 and model_matches(t, model) and t.vram_gb + 1e-6 >= min_vram_gb
    ]
    best: dict[tuple[str, str], tuple[float, float]] = {}
    for t in pool:
        kind = (t.zone_code, (t.service_type or t.model).lower())
        size = (t.vram_gb, t.gpus)
        if kind not in best or size < best[kind]:
            best[kind] = size
    keep = [
        t
        for t in pool
        if (t.vram_gb, t.gpus) == best[(t.zone_code, (t.service_type or t.model).lower())]
    ]
    return sorted(keep, key=lambda t: (t.vram_gb, t.gpus, t.zone_code, t.model))


def pick_image(
    images: Sequence[AckImage], service_type: str | None, wanted: str | None
) -> AckImage | None:
    pool = list(images)
    if wanted:
        exact = [i for i in pool if i.image_uuid == wanted]
        pool = exact or [i for i in pool if wanted.lower() in i.haystack]
    if service_type:
        want = service_type.lower()
        typed = [i for i in pool if not i.vhost_types or want in i.vhost_types]
        pool = typed or pool

    def score(img: AckImage) -> tuple:
        text = img.haystack
        return (
            0 if "ubuntu" in text else 1,
            0 if any(k in text for k in ("pytorch", "torch", "cuda")) else 1,
            0 if "24.04" in text else (1 if "22.04" in text else 2),
            img.name,
        )

    return min(pool, key=score) if pool else None


# --------------------------------------------------------------------------- bootstrap

BOOTSTRAP_SCRIPT = r"""
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  if sudo -n true 2>/dev/null; then SUDO="sudo -n"; else
    echo "chamber-ackcs: non-root user $(id -un) needs passwordless sudo" >&2; exit 1
  fi
fi
@PRELUDE@
$SUDO mkdir -p @ROOT@/tasks @ROOT@/jobs @ROOT@/src @ROOT@/python
NEED=""
command -v bwrap >/dev/null 2>&1 || NEED="$NEED bubblewrap"
command -v setpriv >/dev/null 2>&1 || NEED="$NEED util-linux"
[ -x /usr/bin/python3 ] || NEED="$NEED python3"
if [ -n "$NEED" ]; then
  if ! ($SUDO apt-get update -qq && $SUDO apt-get install -y -qq $NEED); then
    echo "chamber-ackcs: apt failed; retrying with the TUNA Ubuntu mirror"
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list \
             /etc/apt/sources.list.d/*.sources; do
      [ -f "$f" ] && $SUDO sed -i.chamberbak -E \
        's#https?://([a-z0-9.-]*archive|security|ports)\.ubuntu\.com#@TUNA_UBUNTU@#g' "$f"
    done
    $SUDO apt-get update -qq && $SUDO apt-get install -y -qq $NEED
  fi
fi
bwrap --version
command -v setpriv >/dev/null
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L
else
  echo "chamber-ackcs: WARNING: no nvidia-smi in this container" >&2
fi
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  if ! python3 -m pip --version >/dev/null 2>&1; then
    $SUDO apt-get update -qq && $SUDO apt-get install -y -qq python3-pip
  fi
  python3 -m pip install --user --no-cache-dir -i @TUNA_PYPI@ uv \
    || python3 -m pip install --user --break-system-packages --no-cache-dir -i @TUNA_PYPI@ uv
fi
echo @OK@
"""


def bootstrap_script(root: str, prelude: str = "") -> str:
    return (
        BOOTSTRAP_SCRIPT.replace("@PRELUDE@", prelude)
        .replace("@ROOT@", shlex.quote(root))
        .replace("@TUNA_UBUNTU@", TUNA_UBUNTU)
        .replace("@TUNA_PYPI@", TUNA_PYPI)
        .replace("@OK@", BOOTSTRAP_OK)
    )


def validate_shared_cache_dir(path: str) -> str:
    """An absolute, `..`-free path of safe characters below a mount (e.g. `/root/shared-nvme`)."""
    text = (path or "").strip().rstrip("/")
    parts = text.split("/")
    if (
        not text.startswith("/")
        or len(parts) < 3
        or any(p in ("", ".", "..") for p in parts[1:])
        or not re.fullmatch(r"[A-Za-z0-9._/-]+", text)
    ):
        raise ValueError(
            f"shared_cache_dir must be an absolute path below a mount, e.g. "
            f"{DEFAULT_SHARED_CACHE_DIR} (got {path!r})"
        )
    return text


def shared_cache_probe_script(cache_dir: str) -> str:
    """Prints `SHARED_CACHE_MARK <cache_dir>` when usable, else `SHARED_CACHE_MARK none`.

    Usable means the parent mount (e.g. `/root/shared-nvme`) is a writable directory and
    `<cache_dir>/{uv-cache,uv-python,assets}` can be created and written. Only those
    directories are created or chmod-ed; nothing else on the volume is touched. Never
    fails: an absent or read-only volume just falls back to `/opt/chamber-run`.
    """
    q = shlex.quote
    cache = validate_shared_cache_dir(cache_dir)
    parent = cache.rsplit("/", 1)[0]
    subdirs = " ".join(q(f"{cache}/{d}") for d in SHARED_CACHE_SUBDIRS)
    probe = q(f"{cache}/.chamber-write-probe")
    return (
        f"if [ -d {q(parent)} ] && [ -w {q(parent)} ] "
        f"&& mkdir -p {subdirs} 2>/dev/null && touch {probe} 2>/dev/null; then "
        f"rm -f {probe}; chmod a+rX {q(cache)} {subdirs} 2>/dev/null || true; "
        f"echo {SHARED_CACHE_MARK} {q(cache)}; "
        f"else echo {SHARED_CACHE_MARK} none; fi"
    )


def parse_shared_cache_probe(stdout: str) -> str | None:
    for line in reversed((stdout or "").splitlines()):
        if line.startswith(SHARED_CACHE_MARK):
            value = line[len(SHARED_CACHE_MARK) :].strip()
            return None if value in ("", "none") else value
    return None


def uv_env(root: str, shared_cache: str | None = None) -> str:
    """uv on TUNA PyPI; the managed Python under `<root>/python` (readable by sandbox uids).

    With `shared_cache`, uv's wheel cache and its Python *download* cache live on the
    zone's persistent volume, and `UV_LINK_MODE=copy` copies packages into the venv.
    The interpreter is still installed under `<root>/python` and the venv under
    `<root>/src/.venv`, so nothing the sandbox uid executes or imports resolves into
    `/root` (which is typically `0700`).
    """
    q = shlex.quote
    env = (
        'export PATH="$HOME/.local/bin:$PATH" '
        f'UV_DEFAULT_INDEX="${{UV_DEFAULT_INDEX:-{TUNA_PYPI}}}" '
        f'UV_INDEX_URL="${{UV_INDEX_URL:-{TUNA_PYPI}}}" '
        'UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-60}" '
        f'UV_PYTHON_INSTALL_MIRROR="${{UV_PYTHON_INSTALL_MIRROR:-{PYTHON_MIRROR}}}" '
        f"UV_PYTHON_INSTALL_DIR={q(root + '/python')}"
    )
    if shared_cache:
        env += (
            f" UV_CACHE_DIR={q(shared_cache + '/uv-cache')}"
            f" UV_PYTHON_CACHE_DIR={q(shared_cache + '/uv-python')}"
            " UV_LINK_MODE=copy"
        )
    return env


def venv_outside_cache_check(root: str, shared_cache: str) -> str:
    """Fail if the venv's interpreter resolves onto the shared volume (the `/root` trap)."""
    q = shlex.quote
    py = q(f"{root}/src/.venv/bin/python")
    return (
        f'case "$(readlink -f {py})" in {q(shared_cache)}/*|/root/*) '
        'echo "chamber-ackcs: the venv interpreter resolves into /root; the sandbox uid '
        'could not run it" >&2; exit 1;; esac'
    )


def permissions_script(root: str) -> str:
    """Make the venv, its base Python and Chamber's source readable by the sandbox uid.

    `chamber run --env bwrap` runs as root inside the container and drops every trial
    to a leased unprivileged uid (`setpriv --reuid=U`). That uid execs
    `<root>/src/.venv/bin/python` (whose base interpreter is under `<root>/python`)
    and imports Chamber from the editable `<root>/src/src`, so all of it must be
    `a+rX` and every parent dir `a+x`. The check at the end fails fast with the real
    `Permission denied` instead of a confusing in-sandbox error.
    """
    q = shlex.quote
    py = q(f"{root}/src/.venv/bin/python")
    return (
        "set -eu; "
        f"chmod a+rx /opt {q(root)} 2>/dev/null || true; "
        f"chmod -R a+rX {q(root + '/src')} {q(root + '/python')} {q(root + '/tasks')}; "
        f"chmod 0755 {q(root + '/jobs')}; "
        f'cd /; if [ "$(id -u)" -ne 0 ]; then echo {SANDBOX_UID_OK}; exit 0; fi; '
        f"setpriv --reuid={CHECK_UID} --regid={CHECK_UID} --clear-groups "
        f"{py} -c 'import chamber, chamber.runtime.dummy' "
        f"&& echo {SANDBOX_UID_OK}"
    )


# --------------------------------------------------------------------------- host


def _raise_interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


class BlscAckcsHost:
    """Plan -> provision -> bootstrap -> sync -> remote `--env bwrap` run -> pull -> teardown."""

    def __init__(
        self,
        client: BlscClient,
        config: BlscAckcsConfig,
        *,
        job_name: str,
        jobs_dir: Path = Path("jobs"),
        ssh_factory: SshFactory | None = None,
        ledger: ActiveLedger | None = None,
        log: Callable[[str], None] | None = None,
        environ: dict[str, str] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.job_name = job_name
        self.jobs_dir = Path(jobs_dir)
        self.ssh_factory: SshFactory = ssh_factory or OpenSshRunner
        self.ledger = ledger or AckcsLedger()
        self._log_sink = log or (lambda msg: print(msg, flush=True))
        self.environ = os.environ if environ is None else environ
        self.clock = clock
        self.sleep = sleep
        self._secrets: set[str] = set(client.credentials.secrets)
        self.api = AckcsClient(client, log=self.log)
        self.alias = make_alias(job_name)
        self.plan_: AckcsPlan | None = None
        self.service_uuid: str | None = None
        self.job_uuid: str | None = None
        self.service: AckService | None = None
        self.ssh_target: SshTarget | None = None
        self.created_at: str | None = None
        self.deleted_at: str | None = None
        self._created_mono: float | None = None
        self._deleted_mono: float | None = None
        self._create_requested = False
        self._torn_down = False
        self.deleted = False
        self.remote_exit_code: int | None = None
        self.error: str | None = None
        self.shared_cache_used = False
        self.shared_cache_path: str | None = None
        self._ssh: SshRunner | None = None
        self.install: ChamberInstall | None = None

    # -- logging / redaction

    def redact(self, text: str) -> str:
        for value in sorted(self._secrets, key=len, reverse=True):
            if value and len(value) >= 4:
                text = text.replace(value, REDACTED)
        return text

    def log(self, message: str) -> None:
        self._log_sink(self.redact(message))

    @property
    def job_dir(self) -> Path:
        return self.jobs_dir / self.job_name

    @property
    def remote_job_dir(self) -> str:
        return f"{self.config.remote_root}/jobs/{self.job_name}"

    @property
    def zone(self) -> str | None:
        return self.plan_.spec.zone_code if self.plan_ else None

    # -- 1: plan

    def plan(
        self, *, enforce_cap: bool = True, task_dirs: Sequence[Path] | None = None
    ) -> AckcsPlan:
        cfg = self.config
        need = infer_required_vram_gb(task_dirs) if task_dirs else VramRequirement()
        min_vram = round(need.required_gb * cfg.vram_headroom, 2)
        types = self.api.list_service_types(cfg.zone)
        if not types:
            where = cfg.zone or "any ACKCS zone"
            raise AckcsError(f"no ACKCS service types in {where}; see `chamber cloud ackcs zones`")
        exact_model = bool(cfg.model) and any(t.model == cfg.model for t in types)
        mode = "explicit" if cfg.gpus is not None or exact_model else "auto"
        if mode == "explicit":
            candidates = pick_gpu_types(types, model=cfg.model, gpus=cfg.gpus or 0.0)
            if not candidates:
                raise AckcsError(
                    f"no ACKCS GPU service type matching model={cfg.model or 'any'!r} with >= "
                    f"{cfg.gpus or 0:g} GPU in {cfg.zone or 'any zone'}; "
                    "see `chamber cloud ackcs gpus`"
                )
            small = [t for t in candidates if t.vram_gb + 1e-6 < min_vram]
            if small and len(small) == len(candidates):
                self.log(
                    f"ackcs: warning: {candidates[0].model} has {candidates[0].vram_gb:g} GB "
                    f"VRAM; the tasks declare {need.required_gb:g} GB "
                    f"({min_vram:g} GB with headroom)"
                )
        else:
            candidates = pick_vram_types(types, model=cfg.model, min_vram_gb=min_vram)
            if not candidates:
                pool = [t for t in types if t.gpus > 0 and model_matches(t, cfg.model)]
                if not pool:
                    raise AckcsError(
                        f"no ACKCS GPU service type matching model={cfg.model or 'any'!r} in "
                        f"{cfg.zone or 'any zone'}; see `chamber cloud ackcs gpus`"
                    )
                most = max(t.vram_gb for t in pool)
                raise AckcsError(
                    f"the tasks need {need.required_gb:g} GB VRAM ({min_vram:g} GB with "
                    f"headroom) but the largest ACKCS GPU tier matching "
                    f"model={cfg.model or 'any'!r} in {cfg.zone or 'any zone'} has {most:g} GB; "
                    "see `chamber cloud ackcs gpus`"
                )
        stock: dict[tuple[str, str], bool | None] = {}
        by_zone: dict[str, list[AckServiceType]] = {}
        for t in candidates:
            by_zone.setdefault(t.zone_code, []).append(t)
        for items in by_zone.values():
            answer = self.api.available_resources([(t.zone_code, t.model) for t in items])
            stock.update(answer or {})
        in_stock = [t for t in candidates if stock.get((t.zone_code, t.model)) is not True]
        if not in_stock:
            raise AckcsError(
                "every matching ACKCS GPU service type is sold out: "
                + ", ".join(f"{t.zone_code}/{t.model}" for t in candidates)
            )
        images: dict[str, list[AckImage]] = {}
        quoted: list[tuple[AckServiceType, AckImage, AckQuote, CreateServicesSpec]] = []
        errors: list[str] = []
        for t in in_stock[: cfg.max_quotes]:
            if t.zone_code not in images:
                images[t.zone_code] = self._zone_images(t.zone_code, errors)
            image = pick_image(images[t.zone_code], t.service_type, cfg.image)
            if image is None:
                kind = "public or custom" if cfg.image else "public"
                errors.append(f"{t.zone_code}/{t.model}: no matching {kind} image")
                continue
            spec = CreateServicesSpec(t.zone_code, t.model, image.image_uuid, self.alias)
            try:
                quote = self.api.inquiry_price(spec)
            except BlscApiError as exc:
                errors.append(f"{t.zone_code}/{t.model}: {exc}")
                continue
            quoted.append((t, image, quote, spec))
        if not quoted:
            raise AckcsError(
                "no ACKCS GPU plan could be priced: " + "; ".join(errors[:3] or ["no candidates"])
            )
        st, image, quote, spec = min(
            quoted, key=lambda q: (q[2].price_cny, q[0].vram_gb, q[0].gpus, q[0].model)
        )
        plan = AckcsPlan(
            spec,
            st,
            image,
            quote,
            cfg.max_hourly_cny,
            cfg.max_minutes,
            sold_out=stock.get((st.zone_code, st.model)),
            alternatives=tuple((q[0].zone_code, q[0].model, q[2].price_cny) for q in quoted),
            selection_mode=mode,
            requested_vram_gb=need.required_gb,
            min_vram_gb=min_vram,
            vram_by_task=tuple(need.by_task.items()),
        )
        self.log(f"ackcs: {plan.selection_note}: {st.model} in {st.zone_code}")
        if enforce_cap:
            if quote.price_cny > cfg.max_hourly_cny:
                raise BlscPriceCapError(
                    f"{spec.service_model} in {spec.zone_code} costs {quote.price_cny:.4f} "
                    f"CNY/hour, above --ackcs-max-hourly-cny {cfg.max_hourly_cny:.2f}; "
                    "nothing created"
                )
            budget = quote.price_cny * cfg.max_minutes / 60.0
            if quote.cash_balance_cny is not None and quote.cash_balance_cny < budget:
                raise AckcsError(
                    f"account balance {quote.cash_balance_cny:.2f} CNY is below the "
                    f"{budget:.2f} CNY a {cfg.max_minutes}-minute run may cost; nothing created"
                )
        self.plan_ = plan
        return plan

    def _zone_images(self, zone: str, errors: list[str]) -> list[AckImage]:
        """Public images, plus (with `--ackcs-image`) the account's `ackci` custom images."""
        out: list[AckImage] = []
        try:
            out += self.api.list_public_images(zone)
        except BlscApiError as exc:
            errors.append(f"{zone} images: {exc}")
        if self.config.image:
            try:
                custom = self.api.describe_custom_images(zone)
            except BlscApiError as exc:
                self.log(f"ackcs: warning: custom images of {zone} unavailable ({exc})")
                custom = []
            out += [c.as_image() for c in custom]
        return out

    # -- 2: provision

    def provision(self, plan: AckcsPlan) -> AckService:
        cfg = self.config
        guard_create_body(plan.spec.body())
        zone = plan.spec.zone_code
        self.created_at = _now_iso()
        # Recorded *before* CreateServices: a crash or lost response stays findable by alias.
        self.ledger.upsert(
            self.alias,
            status="pending",
            zone_code=zone,
            job_id=self.job_name,
            created_at=self.created_at,
            service_model=plan.spec.service_model,
            hourly_price_cny=plan.hourly_price_cny,
            service_uuid=None,
            job_uuid=None,
        )
        self._create_requested = True
        self._created_mono = self.clock()
        self.log(
            f"ackcs: creating {plan.spec.service_model} in {zone} as {self.alias} "
            f"({plan.hourly_price_cny:.4f} CNY/hour, PostPaid)"
        )
        jobs = self.api.create_service(plan.spec)
        job = jobs[0] if jobs else None
        self.job_uuid = job.job_uuid if job else None
        self.service_uuid = job.resource_uuid if job and job.resource_uuid else None
        self.ledger.upsert(
            self.alias, status="created", job_uuid=self.job_uuid, service_uuid=self.service_uuid
        )
        if self.job_uuid:
            done = self.api.wait_job(
                self.job_uuid, zone=zone, timeout_s=cfg.boot_timeout_s, poll_s=cfg.poll_s
            )
            if done is not None and done.resource_uuid:
                self.service_uuid = self.service_uuid or done.resource_uuid
        if not self.service_uuid:
            found = self.api.find_by_alias(self.alias, zone)
            self.service_uuid = found.uuid if found else None
        if not self.service_uuid:
            raise AckcsError(f"CreateServices returned no service id for {self.alias}")
        self.ledger.upsert(self.alias, service_uuid=self.service_uuid)
        self.service = self.api.wait_service_running(
            self.service_uuid, zone, timeout_s=cfg.boot_timeout_s, poll_s=cfg.poll_s
        )
        self.log(f"ackcs: service {self.service_uuid} Running")
        return self.service

    def connect(self) -> SshRunner:
        assert self.service_uuid is not None
        cfg = self.config
        info = self.api.wait_ssh(
            self.service_uuid, self.zone, timeout_s=cfg.boot_timeout_s, poll_s=cfg.poll_s
        )
        self._secrets.update(info.passwords)
        self.ssh_target = t = info.target
        self.log(f"ackcs: SSH endpoint {t.user}@{t.host}:{t.port}")
        runners = [self.ssh_factory(t, pw) for pw in info.passwords]
        deadline = self.clock() + cfg.boot_timeout_s
        try:
            while True:
                for idx, runner in enumerate(runners):
                    try:
                        ok = runner.run("true", timeout=30).returncode == 0
                    except TimeoutError:
                        ok = False
                    if ok:
                        form = "hex-decoded" if len(runners) > 1 and idx == 0 else "as returned"
                        self.log(f"ackcs: SSH ready (password {form})")
                        self._ssh = runner
                        return runner
                if self.clock() >= deadline:
                    raise AckcsError(
                        f"SSH to {t.host}:{t.port} not ready after {cfg.boot_timeout_s:.0f}s"
                    )
                self.sleep(cfg.poll_s)
        finally:
            for runner in runners:
                if runner is not self._ssh:
                    with contextlib.suppress(Exception):
                        runner.close()

    # -- 3-4: bootstrap + sync

    def _remote(self, ssh: SshRunner, command: str, what: str, timeout: float = 1800.0) -> str:
        lines: list[str] = []

        def on_line(line: str) -> None:
            lines.append(line)
            self.log(f"  [ackcs] {line}")

        result = ssh.run(command, timeout=timeout, on_line=on_line)
        if result.returncode != 0:
            tail = self.redact((result.stdout + result.stderr)[-800:])
            raise AckcsError(f"{what} failed in the container (exit {result.returncode}): {tail}")
        return result.stdout

    def bootstrap(self, ssh: SshRunner) -> None:
        cfg = self.config
        root = cfg.remote_root
        self.log("ackcs: bootstrapping bubblewrap / uv (no Docker needed)")
        self._remote(ssh, bootstrap_script(root, cfg.bootstrap_prelude), "bootstrap")
        cache = self._probe_shared_cache(ssh)
        with tempfile.TemporaryDirectory(prefix="chamber-wheel-") as tmp:
            self.install = resolve_chamber_install(
                wheel=cfg.wheel,
                source=cfg.chamber_source,
                environ=self.environ,
                workdir=Path(tmp),
                log=lambda m: self.log(f"ackcs: {m}"),
            )
            install = remote_install_command(
                ssh, self.install, root, uv_env(root, cache), log=lambda m: self.log(f"ackcs: {m}")
            )
        if cache:
            install += f"; {venv_outside_cache_check(root, cache)}"
        self._remote(ssh, f"set -euo pipefail; {install}", "installing Chamber")
        out = self._remote(ssh, permissions_script(root), "sandbox-uid access check")
        if SANDBOX_UID_OK not in out:
            self.log("ackcs: warning: sandbox-uid access check printed no confirmation")

    def _probe_shared_cache(self, ssh: SshRunner) -> str | None:
        cache_dir = self.config.shared_cache_dir
        if not cache_dir:
            self.log("ackcs: shared cache disabled; uv caches stay in the container")
            return None
        out = self._remote(ssh, shared_cache_probe_script(cache_dir), "shared cache probe", 120)
        self.shared_cache_path = parse_shared_cache_probe(out)
        self.shared_cache_used = self.shared_cache_path is not None
        if self.shared_cache_path:
            self.log(f"ackcs: reusing the zone's persistent uv cache at {self.shared_cache_path}")
        else:
            parent = cache_dir.rsplit("/", 1)[0]
            self.log(f"ackcs: {parent} not mounted or not writable; using local caches")
        return self.shared_cache_path

    def sync_tasks(self, ssh: SshRunner, paths: Sequence[Path]) -> list[str]:
        root = self.config.remote_root
        remote: list[str] = []
        for i, path in enumerate(paths):
            path = Path(path).resolve()
            target = f"{root}/tasks/{i:02d}-{path.name}"
            ssh.upload(path, target)
            remote.append(target)
        tasks = shlex.quote(f"{root}/tasks")
        # Task world files are read inside bwrap by the unprivileged sandbox uid.
        self._remote(ssh, f"chmod a+rx {tasks} && chmod -R a+rX {tasks}", "chmod tasks", 120)
        return remote

    # -- 5: remote run

    def remote_argv(
        self, remote_tasks: Sequence[str], run_args: Sequence[str], n_concurrent: int
    ) -> list[str]:
        root = self.config.remote_root
        # ACKCS containers run `--env bwrap` without Docker CLI, so remote Harbor Compose
        # lint would always fail; add `--skip-lint` unless the caller already passed it.
        extra = ["--skip-lint"] if "--skip-lint" not in run_args else []
        return [
            f"{root}/src/.venv/bin/chamber", "run", *remote_tasks,
            "--env", "bwrap",
            "--jobs-dir", f"{root}/jobs",
            "--job-name", self.job_name,
            "--n-concurrent", str(n_concurrent),
            *run_args,
            *extra,
        ]  # fmt: skip

    def rollout_argv(
        self, ssh: SshRunner, remote_tasks: Sequence[str], rollout_config: dict[str, Any]
    ) -> list[str]:
        """Write the container's `--mode rl` job config; return its `chamber run` argv.

        The rollout runs with the config's own `sandbox` (`auto` is bwrap there)."""
        return write_rollout_config(
            ssh,
            rollout_config,
            remote_root=self.config.remote_root,
            remote_tasks=remote_tasks,
            job_name=self.job_name,
            out=self.remote_job_dir,
            where="the container",
        )

    def forwarded_env(self) -> dict[str, str]:
        values: dict[str, str] = {}
        for name in self.config.forward_env:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise AckcsError(f"invalid env var name to forward: {name!r}")
            value = self.environ.get(name)
            if value is None:
                self.log(f"ackcs: warning: {name} is not set locally; not forwarded")
                continue
            values[name] = value
            self._secrets.add(value)
        return values

    def run_remote(self, ssh: SshRunner, argv: Sequence[str], *, timeout: float) -> int:
        env = self.forwarded_env()
        prefix = "export HARBOR_TELEMETRY=0; umask 022; "
        if env:
            env_file = shlex.quote(f"/dev/shm/{self.alias}.env")
            payload = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items())
            # Over stdin into tmpfs (0600), sourced then deleted: never in argv or on disk.
            result = ssh.run(
                f"umask 077; cat > {env_file}", input=payload.encode("utf-8"), timeout=60
            )
            if result.returncode != 0:
                raise AckcsError("could not write forwarded credentials in the container")
            prefix += f"trap 'rm -f {env_file}' EXIT; . {env_file}; rm -f {env_file}; "
        command = f"{prefix}cd {shlex.quote(self.config.remote_root)} && {shlex.join(argv)}"
        self.log(f"ackcs: remote: {shlex.join(argv)}")
        result = ssh.run(
            command, timeout=timeout, on_line=lambda line: self.log(f"  [ackcs] {line}")
        )
        return result.returncode

    # -- 7: teardown

    def teardown(self) -> None:
        """Delete the container (idempotent); keep the ledger entry unless deletion is confirmed."""
        if self._torn_down:
            return
        self._torn_down = True
        previous = None
        if threading.current_thread() is threading.main_thread():
            previous = signal.signal(signal.SIGINT, self._ignore_interrupt)
        try:
            if self._ssh is not None:
                with contextlib.suppress(Exception):
                    self._ssh.close()
            if self._create_requested:
                self._delete_service()
            self._write_record()
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)

    def _ignore_interrupt(self, signum: int, frame: Any) -> None:
        self.log("ackcs: teardown in progress (deleting the container); please wait")

    def _mark_deleted(self, message: str) -> None:
        self.deleted = True
        self.deleted_at = _now_iso()
        self._deleted_mono = self.clock()
        self.ledger.remove(self.alias)
        self.log(message)

    def _delete_service(self) -> None:
        cfg = self.config
        zone = self.zone
        try:
            if not self.service_uuid and self.job_uuid:
                with contextlib.suppress(BlscError):
                    jobs = self.api.describe_jobs(self.job_uuid, zone)
                    self.service_uuid = next(
                        (j.resource_uuid for j in jobs if j.resource_uuid), None
                    )
            if not self.service_uuid:
                found = self.api.find_by_alias(self.alias, zone)
                self.service_uuid = found.uuid if found else None
            if not self.service_uuid:
                # CreateServices never created anything under our alias.
                self.deleted = True
                self.ledger.remove(self.alias)
                self.log(f"ackcs: no service named {self.alias} exists; nothing to delete")
                return
            last: BaseException | None = None
            for attempt in range(3):
                try:
                    self.log(f"ackcs: DeleteServices {self.service_uuid}")
                    self.api.delete_services([self.service_uuid], zone)
                    break
                except BlscError as exc:
                    last = exc
                    with contextlib.suppress(BlscError):
                        existing = self.api.get_service(self.service_uuid, zone)
                        if existing is None or existing.gone:
                            self._mark_deleted(f"ackcs: {self.service_uuid} is already gone")
                            return
                    self.sleep(2.0 * (attempt + 1))
            else:
                raise last  # type: ignore[misc]
            self.api.wait_service_deleted(
                self.service_uuid, zone, timeout_s=cfg.delete_timeout_s, poll_s=cfg.poll_s
            )
            self._mark_deleted(f"ackcs: {self.service_uuid} deleted; billing stopped")
        except BaseException as exc:  # noqa: BLE001 - never mask the run's own error
            self.ledger.upsert(self.alias, status="delete-failed", service_uuid=self.service_uuid)
            self.log(
                f"ackcs: ERROR: could not confirm deletion of {self.service_uuid or self.alias}: "
                f"{exc}. It is still in {self.ledger.path}; run `chamber cloud ackcs cleanup "
                "--yes` NOW to stop billing."
            )

    def record(self) -> dict[str, Any]:
        plan = self.plan_
        start = self._created_mono
        end = self._deleted_mono if self._deleted_mono is not None else self.clock()
        duration = None if start is None else round(max(0.0, end - start), 1)
        price = plan.hourly_price_cny if plan else None
        target = self.ssh_target
        return {
            "provider": "blsc-ackcs",
            "job_name": self.job_name,
            "alias": self.alias,
            "service_uuid": self.service_uuid,
            "job_uuid": self.job_uuid,
            "zone_code": plan.spec.zone_code if plan else None,
            "service_model": plan.spec.service_model if plan else None,
            "gpus": plan.service_type.gpus if plan else None,
            "gpu_memory_gb": plan.service_type.gpu_memory_gb if plan else None,
            "selection_mode": plan.selection_mode if plan else None,
            "requested_vram_gb": plan.requested_vram_gb if plan else None,
            "min_vram_gb": plan.min_vram_gb if plan else None,
            "selection": plan.selection_note if plan else None,
            "shared_cache_used": self.shared_cache_used,
            "shared_cache_path": self.shared_cache_path,
            "image_uuid": plan.image.image_uuid if plan else None,
            "image_name": plan.image.name if plan else None,
            "billing_type": plan.spec.billing_type if plan else None,
            "ssh_endpoint": f"{target.host}:{target.port}" if target else None,
            "remote_env": "bwrap",
            "hourly_price_cny": price,
            "max_hourly_cny": self.config.max_hourly_cny,
            "max_minutes": self.config.max_minutes,
            "created_at": self.created_at,
            "deleted_at": self.deleted_at,
            "duration_s": duration,
            "estimated_cost_cny": (
                round(price * duration / 3600.0, 4)
                if price is not None and duration is not None
                else None
            ),
            "deleted": self.deleted,
            "remote_exit_code": self.remote_exit_code,
            "forwarded_env": sorted(self.config.forward_env),  # names only
            "error": self.redact(self.error) if self.error else None,
        }

    def _write_record(self) -> Path | None:
        if not self._create_requested:
            return None
        self.job_dir.mkdir(parents=True, exist_ok=True)
        path = self.job_dir / RECORD_FILE
        path.write_text(self.redact(json.dumps(self.record(), indent=2)) + "\n")
        return path

    def _atexit(self) -> None:
        if self._create_requested and not self._torn_down:
            self.teardown()

    # -- full lifecycle

    def run(
        self,
        paths: Sequence[Path],
        run_args: Sequence[str] = (),
        *,
        n_concurrent: int = 1,
        rollout_config: dict[str, Any] | None = None,
    ) -> AckcsRunResult:
        """The whole lifecycle (module docstring); `rollout_config`: a `--mode rl` job."""
        plan = self.plan(task_dirs=paths)
        self.log("ackcs: plan " + json.dumps(plan.as_dict(), ensure_ascii=False))
        result = AckcsRunResult(plan=plan, dry_run=self.config.dry_run)
        if self.config.dry_run:
            self.log("ackcs: --ackcs-dry-run: CreateServices not called; nothing billed")
            return result
        main_thread = threading.current_thread() is threading.main_thread()
        previous: dict[int, Any] = {}
        if main_thread:
            for sig in (signal.SIGTERM, signal.SIGHUP):
                if sig == signal.SIGHUP and signal.getsignal(sig) == signal.SIG_IGN:
                    continue  # keep `nohup`'s SIG_IGN: a closed terminal must not kill the run
                previous[sig] = signal.signal(sig, _raise_interrupt)
        atexit.register(self._atexit)
        try:
            self.provision(plan)
            deadline = self.clock() + self.config.max_minutes * 60.0
            ssh = self.connect()
            self.bootstrap(ssh)
            remote_tasks = self.sync_tasks(ssh, paths)
            if rollout_config is not None:
                argv = self.rollout_argv(ssh, remote_tasks, rollout_config)
            else:
                argv = self.remote_argv(remote_tasks, run_args, n_concurrent)
            remaining = deadline - self.clock()
            if remaining <= 0:
                raise AckcsError(
                    f"--ackcs-max-minutes {self.config.max_minutes} used up before the job started"
                )
            try:
                self.remote_exit_code = self.run_remote(ssh, argv, timeout=remaining)
            except TimeoutError:
                raise AckcsError(
                    f"remote job exceeded --ackcs-max-minutes {self.config.max_minutes}"
                ) from None
            result.exit_code = self.remote_exit_code
            self.log(f"ackcs: pulling {self.remote_job_dir} -> {self.jobs_dir}")
            result.pulled = ssh.download(self.remote_job_dir, self.jobs_dir)
            if not result.pulled:
                self.log("ackcs: warning: the remote job produced no job directory")
        except BaseException as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                self.teardown()
            finally:
                atexit.unregister(self._atexit)
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
        result.job_dir = self.job_dir
        result.record_path = self.job_dir / RECORD_FILE
        return result


# --------------------------------------------------------------------------- cleanup


@dataclass
class AckcsCleanupItem:
    alias: str | None
    service_uuid: str | None
    zone_code: str | None
    status: str | None
    source: str  # "ledger" | "ledger+api" | "api"
    action: str = "delete"  # "delete" | "forget"
    deleted: bool = False
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def ackcs_cleanup_candidates(
    api: AckcsClient, ledger: ActiveLedger, *, ledger_only: bool = False
) -> list[AckcsCleanupItem]:
    """Ledger entries plus (unless `ledger_only`) live `chamber-*` services; nothing else."""
    entries = ledger.entries()
    zones = sorted({e["zone_code"] for e in entries if e.get("zone_code")})
    if not ledger_only:
        zones = list(dict.fromkeys([*zones, *api.zones()]))
    live: list[AckService] = []
    for zone in zones:
        live += api.list_services(zone)
    by_uuid = {s.uuid: s for s in live}
    by_alias = {s.alias: s for s in live if s.alias and not s.gone}
    items: dict[str, AckcsCleanupItem] = {}
    for entry in entries:
        alias = entry["alias"]
        svc = by_uuid.get(entry.get("service_uuid") or "") or by_alias.get(alias)
        if svc is None or svc.gone:
            items[alias] = AckcsCleanupItem(
                alias, entry.get("service_uuid"), entry.get("zone_code"),
                svc.status if svc else "not found", "ledger", action="forget",
            )  # fmt: skip
        else:
            items[alias] = AckcsCleanupItem(
                alias, svc.uuid, svc.zone_code or entry.get("zone_code"), svc.status, "ledger+api"
            )
    if not ledger_only:
        for svc in live:
            alias = svc.alias or ""
            if alias.startswith(ALIAS_PREFIX) and alias not in items and not svc.gone:
                items[alias] = AckcsCleanupItem(alias, svc.uuid, svc.zone_code, svc.status, "api")
    return list(items.values())


def ackcs_cleanup(
    api: AckcsClient,
    ledger: ActiveLedger,
    items: list[AckcsCleanupItem],
    *,
    timeout_s: float = 300.0,
    poll_s: float = 5.0,
) -> list[AckcsCleanupItem]:
    """Delete every `delete` item (only `chamber-*` / ledger ones), wait until gone, forget."""
    for item in items:
        try:
            if item.action == "delete" and item.service_uuid:
                if not (item.alias or "").startswith(ALIAS_PREFIX) and item.source == "api":
                    raise AckcsError(f"refusing to delete non-Chamber service {item.service_uuid}")
                api.delete_services([item.service_uuid], item.zone_code)
                api.wait_service_deleted(
                    item.service_uuid, item.zone_code, timeout_s=timeout_s, poll_s=poll_s
                )
            item.deleted = True
            if item.alias:
                ledger.remove(item.alias)
        except BlscError as exc:
            item.error = str(exc)
    return items


__all__ = [
    "RECORD_FILE",
    "AckImage",
    "AckQuote",
    "AckService",
    "AckServiceType",
    "AckSsh",
    "AckcsCleanupItem",
    "AckcsClient",
    "AckcsCustomImage",
    "AckcsError",
    "AckcsLedger",
    "AckcsPlan",
    "AckcsRunResult",
    "BlscAckcsConfig",
    "BlscAckcsHost",
    "CreateServicesSpec",
    "VramRequirement",
    "ackcs_cleanup",
    "ackcs_cleanup_candidates",
    "guard_create_body",
    "infer_required_vram_gb",
    "parse_ssh_url",
    "password_candidates",
    "pick_gpu_types",
    "pick_image",
    "pick_vram_types",
    "shared_cache_probe_script",
    "uv_env",
]
