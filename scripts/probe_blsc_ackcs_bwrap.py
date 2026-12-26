#!/usr/bin/env python3
"""Does a BLSC Container Cloud (ACKCS) GPU container support Chamber's bwrap sandbox?

    .venv/bin/python scripts/probe_blsc_ackcs_bwrap.py --dry-run          # default; creates nothing
    .venv/bin/python scripts/probe_blsc_ackcs_bwrap.py --live --max-hourly-cny 10
    .venv/bin/python scripts/probe_blsc_ackcs_bwrap.py --cleanup [--yes]

Credentials: `$BLSC_ACCESS_KEY` / `$BLSC_SECRET_KEY` or `--credentials-file` (same
formats as `BlscCredentials.from_file`); endpoint `$BLSC_ENDPOINT` or `--endpoint`.

ACKCS wire format (field names from the `aicloud-sdk-python` 3.0 wheel; every call
goes through `BlscClient.call(service, action, body)`, which signs any service):

* `region/DescribeZones {}` -> `[Zone]`.
* `ack_product/DescribeACKServiceTypes {zoneCode}` -> `[ACKServiceType]`: `zone`,
  `serviceModel`, `serviceType`, `serviceCpus`, `serviceMemory`, `serviceGpus`
  (float: 0.25 / 0.5 / 1 ...), `serviceGpumem`, `localSysdiskType`, `localSysdiskSize`.
  No price field.
* `ack_product/DescribeACKAvailableResources {serviceModels: [{zoneCode, serviceModel}]}`
  -> `[{zoneCode, serviceModel, soldOut}]` (`soldOut` is typed `str`).
* `ack_product/DescribeACKPublicImages {zoneCode}` -> `[ACKCI]`: `zone`, `imageUuid`,
  `imageName`, `imageType`, `imageOs`, `imageVersion`, `imageArch`, `imageDesc`,
  `minDiskSize`, `vhostType`, `platformName`, `platformVersion`.
* `ackcs/InquiryPriceCreateServices` and `ackcs/CreateServices` share the
  `CreateServicesRequest` body: `zoneCode`, `aliasName`, `autoContinue`, `billingType`,
  `count`, `imageUuid`, `payPeriod`, `serviceModel`. The price answer is
  `{cashBalance, originPrice, items: [{resourceType, subResourceType, attr, size,
  originPrice}]}`; CreateServices answers `[Job]` (`jobUuid`, `resourceUuid`, `type`,
  `progress`, `done`, `success`).
* `ack_job/DescribeJobs {jobUuid}` -> `[Job]` (service constant `ACK_JOB_SERVICE`).
* `ackcs/DescribeServices {zoneCode, aliasName, serviceUuid, billingType, serviceStatus,
  serviceType, pageNum, pageSize}` -> `{pageNum, pageSize, total, rows: [ACKCS]}`; a row
  has `serviceUuid`, `serviceStatus`, `aliasName`, `zone`, `billingType`, `image`,
  `operatingSystem`, `instanceType` (an ACKServiceType) and the usual billing times.
* `ackcs/DescribeServicesSSH {zoneCode, serviceUuids}` -> `{sshes: [{serviceUuid, url,
  password, failReason}]}`. The `url` format is undocumented, so `parse_ssh_url` accepts
  `ssh -p P user@host`, `ssh://user@host:P`, `user@host:P` and `host:P`; the password
  may be hex (the SDK ships `PasswordUtils.fromHex`), so both forms are tried.
* `ackcs/DeleteServices {zoneCode, serviceUuids}` -> `[Job]`.

Like the ECS endpoints, `Describe*` may ignore `zoneCode`, so every answer is
filtered client-side.

Safety: `--live` creates exactly one container, only `PostPaid` (anything else is a
hard error), `count=1`, `autoContinue=False`, only after a successful price quote at
or below `--max-hourly-cny`. CreateServices is never retried. Deletion runs in
`finally` (SIGTERM/SIGHUP raise KeyboardInterrupt; SIGINT is ignored during
teardown) and waits until the service disappears from DescribeServices. AK/SK and
the SSH password are redacted from every line this script prints.
"""

import argparse
import contextlib
import json
import re
import secrets
import shlex
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from chamber.cloud.blsc import (
    BILLING_TYPES,
    POSTPAID,
    BlscApiError,
    BlscClient,
    BlscCredentials,
    BlscError,
    BlscTimeoutError,
)
from chamber.cloud.blsc_host import OpenSshRunner, SshResult, SshRunner, SshTarget

ALIAS_PREFIX = "chamber-ackcs-probe-"
REDACTED = "<redacted>"
DEFAULT_MAX_HOURLY_CNY = 10.0
PREFERRED_GPU_FRACTIONS = (0.25, 0.5, 1.0)
PREFERRED_MODELS = ("4090", "3090", "5090")
RUNNING = "running"
GONE_STATUSES = frozenset(
    {"deleted", "released", "destroyed", "destroying", "deleting", "terminated"}
)
FAILED_STATUSES = frozenset({"failed", "error", "createfailed", "create_failed", "abnormal"})
SANDBOX_UID = 62900
TUNA = "https://mirrors.tuna.tsinghua.edu.cn"
NET_TARGET = "pypi.tuna.tsinghua.edu.cn"

SshFactory = Callable[[SshTarget, str], SshRunner]


class ProbeError(RuntimeError):
    """A planning / lifecycle step failed (message is safe to print)."""


# --------------------------------------------------------------------------- redaction


class Redactor:
    def __init__(self, secrets_: Iterable[str] = ()) -> None:
        self._secrets: set[str] = set()
        self.add(*secrets_)

    def add(self, *values: str | None) -> None:
        for value in values:
            if value and len(value) >= 4:
                self._secrets.add(value)

    def __call__(self, text: str) -> str:
        for secret in sorted(self._secrets, key=len, reverse=True):
            text = text.replace(secret, REDACTED)
        return text


# --------------------------------------------------------------------------- parsing


def _f(value: Any) -> float | None:
    try:
        return None if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return None


def _gb(value: Any) -> float | None:
    """Memory counts: bytes on the live API (ECS precedent), GB in small fixtures."""
    number = _f(value)
    if number is None:
        return None
    return round(number / 1024**3, 1) if number >= 1024 * 1024 else number


def _rows(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        for key in ("rows", "list", "data"):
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


@dataclass
class ServiceType:
    zone_code: str
    model: str
    service_type: str | None = None
    cpus: float | None = None
    memory_gb: float | None = None
    gpus: float = 0.0
    gpu_memory_gb: float | None = None
    sysdisk: str | None = None
    sold_out_raw: Any = None
    sold_out: bool | None = None
    price_cny: float | None = None
    price_error: str | None = None
    cash_balance_cny: float | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any], zone: str) -> "ServiceType":
        disk = raw.get("localSysdiskType")
        if raw.get("localSysdiskSize") is not None:
            disk = f"{disk or ''}:{raw.get('localSysdiskSize')}"
        return cls(
            zone_code=_zone_of(raw, zone) or zone,
            model=str(raw.get("serviceModel") or ""),
            service_type=raw.get("serviceType"),
            cpus=_f(raw.get("serviceCpus")),
            memory_gb=_gb(raw.get("serviceMemory")),
            gpus=_f(raw.get("serviceGpus")) or 0.0,
            gpu_memory_gb=_gb(raw.get("serviceGpumem")),
            sysdisk=disk,
        )

    @property
    def key(self) -> tuple[str, str]:
        return (self.zone_code, self.model)


@dataclass
class AckImage:
    image_uuid: str
    name: str = ""
    zone_code: str | None = None
    os: str | None = None
    version: str | None = None
    vhost_type: str | None = None
    platform: str | None = None
    description: str | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any], zone: str) -> "AckImage":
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
    def haystack(self) -> str:
        parts = (self.name, self.os, self.version, self.platform, self.description)
        return " ".join(p for p in parts if p).lower()


@dataclass
class Service:
    uuid: str
    alias: str | None
    status: str | None
    zone_code: str | None
    billing_type: str | None = None
    model: str | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any], zone: str | None = None) -> "Service":
        itype = raw.get("instanceType") if isinstance(raw.get("instanceType"), dict) else {}
        return cls(
            uuid=str(raw.get("serviceUuid") or raw.get("resourceUuid") or ""),
            alias=raw.get("aliasName"),
            status=raw.get("serviceStatus") or raw.get("resourceStatus"),
            zone_code=_zone_of(raw, zone),
            billing_type=raw.get("billingType"),
            model=itype.get("serviceModel") or itype.get("vhostModel"),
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


def parse_ssh_url(url: str) -> SshTarget:
    """`ssh -p 31022 root@1.2.3.4`, `ssh://root@h:31022`, `root@h:31022`, `h:31022`."""
    text = (url or "").strip()
    if not text:
        raise ProbeError("DescribeServicesSSH returned an empty url")
    port: int | None = None
    if text.startswith("ssh://"):
        text = text[len("ssh://") :]
    match = re.search(r"(?:^|\s)-p\s*(\d+)", text)
    if match:
        port = int(match.group(1))
        text = (text[: match.start()] + " " + text[match.end() :]).strip()
    tokens = [t for t in text.split() if t != "ssh" and not t.startswith("-")]
    if not tokens:
        raise ProbeError("cannot parse the SSH url returned by DescribeServicesSSH")
    hostpart = next((t for t in tokens if "@" in t), tokens[0]).rstrip("/")
    user = "root"
    if "@" in hostpart:
        user, hostpart = hostpart.rsplit("@", 1)
    if hostpart.count(":") == 1:
        hostpart, _, port_text = hostpart.partition(":")
        if port_text.isdigit():
            port = int(port_text)
    if not hostpart:
        raise ProbeError("cannot parse the SSH host returned by DescribeServicesSSH")
    return SshTarget(hostpart, port or 22, user or "root")


def password_candidates(password: str) -> list[str]:
    """The password as returned, plus its hex-decoded form when it decodes cleanly.

    A hex-looking value is tried decoded first (the SDK's `PasswordUtils.fromHex`).
    """
    raw = password or ""
    if len(raw) >= 8 and len(raw) % 2 == 0 and re.fullmatch(r"[0-9a-fA-F]+", raw):
        try:
            decoded = bytes.fromhex(raw).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            decoded = ""
        if decoded and decoded.isprintable() and decoded != raw:
            return [decoded, raw]
    return [raw]


# --------------------------------------------------------------------------- ACKCS API


class AckcsApi:
    """Thin ACKCS / ACK wrappers over `BlscClient.call` (exact SDK field names)."""

    def __init__(self, client: BlscClient, log: Callable[[str], None]) -> None:
        self.client = client
        self.log = log

    def zones(self) -> list[str]:
        # ACKCS uses its own container zone codes (e.g. cn-zhongwei-ec), distinct from ECS zones.
        # Discover them from DescribeACKServiceTypes({}) first; fall back to DescribeZones.
        seen: list[str] = []
        try:
            for row in _rows(self.client.call("ack_product", "DescribeACKServiceTypes", {})):
                z = _zone_of(row)
                if z and z not in seen:
                    seen.append(z)
        except BlscError:
            pass
        if seen:
            return seen
        data = self.client.call("region", "DescribeZones", {})
        return [z["zoneCode"] for z in _rows(data) if z.get("zoneCode")]

    def service_types(self, zone: str) -> list[ServiceType]:
        data = self.client.call("ack_product", "DescribeACKServiceTypes", {"zoneCode": zone})
        items = [ServiceType.parse(r, zone) for r in _rows(data)]
        return [i for i in items if i.zone_code == zone and i.model]

    def available(self, pairs: Sequence[tuple[str, str]]) -> dict[tuple[str, str], Any]:
        if not pairs:
            return {}
        body = {"serviceModels": [{"zoneCode": z, "serviceModel": m} for z, m in pairs]}
        data = self.client.call("ack_product", "DescribeACKAvailableResources", body)
        return {
            (str(r.get("zoneCode")), str(r.get("serviceModel"))): r.get("soldOut")
            for r in _rows(data)
        }

    def public_images(self, zone: str) -> list[AckImage]:
        data = self.client.call("ack_product", "DescribeACKPublicImages", {"zoneCode": zone})
        items = [AckImage.parse(r, zone) for r in _rows(data)]
        return [i for i in items if i.image_uuid and (i.zone_code in (None, zone))]

    def inquiry_price(self, body: dict[str, Any]) -> dict[str, Any]:
        data = self.client.call("ackcs", "InquiryPriceCreateServices", body)
        return data if isinstance(data, dict) else {}

    def create(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        guard_create_body(body)
        # Never retried: a lost response must not create a second container.
        return _rows(self.client.call("ackcs", "CreateServices", body, retry=False))

    def jobs(self, job_uuid: str, zone: str | None) -> list[dict[str, Any]]:
        body: dict[str, Any] = {"jobUuid": job_uuid}
        if zone:
            body["zoneCode"] = zone
        rows = _rows(self.client.call("ack_job", "DescribeJobs", body))
        return [r for r in rows if r.get("jobUuid") == job_uuid]

    def services(
        self,
        zone: str | None,
        *,
        uuid: str | None = None,
        alias: str | None = None,
    ) -> list[Service]:
        out: dict[str, Service] = {}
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
            rows = [Service.parse(r, zone) for r in _rows(data)]
            for row in rows:
                if zone and row.zone_code and row.zone_code != zone:
                    continue
                if uuid and row.uuid != uuid:
                    continue
                if alias and row.alias != alias:
                    continue
                out.setdefault(row.uuid, row)
            total = _f(data.get("total")) if isinstance(data, dict) else None
            if not rows or total is None or page * 200 >= total or page >= 50:
                break
            page += 1
        return list(out.values())

    def ssh_info(self, uuid: str, zone: str | None) -> dict[str, Any] | None:
        body: dict[str, Any] = {"serviceUuids": [uuid]}
        if zone:
            body["zoneCode"] = zone
        data = self.client.call("ackcs", "DescribeServicesSSH", body)
        sshes = data.get("sshes") if isinstance(data, dict) else data
        for row in _rows(sshes):
            if row.get("serviceUuid") in (None, uuid):
                return row
        return None

    def delete(self, uuid: str, zone: str | None) -> list[dict[str, Any]]:
        body: dict[str, Any] = {"serviceUuids": [uuid]}
        if zone:
            body["zoneCode"] = zone
        return _rows(self.client.call("ackcs", "DeleteServices", body, retry=False))


def create_body(zone: str, model: str, image_uuid: str, alias: str) -> dict[str, Any]:
    return {
        "zoneCode": zone,
        "aliasName": alias,
        "autoContinue": False,
        "billingType": POSTPAID,
        "count": 1,
        "imageUuid": image_uuid,
        "payPeriod": 0,
        "serviceModel": model,
    }


def guard_create_body(body: dict[str, Any]) -> None:
    """Hard billing guard in front of CreateServices."""
    if body.get("billingType") != POSTPAID:
        raise ProbeError(f"refusing billingType={body.get('billingType')!r}: only PostPaid")
    if body.get("autoContinue") is not False:
        raise ProbeError("refusing autoContinue != False")
    if body.get("count") != 1:
        raise ProbeError("refusing count != 1")
    if not str(body.get("aliasName") or "").startswith(ALIAS_PREFIX):
        raise ProbeError(f"refusing an alias without the {ALIAS_PREFIX} prefix")


# --------------------------------------------------------------------------- planning


@dataclass
class Plan:
    zone_code: str
    service: ServiceType
    image: AckImage
    alias: str
    price_cny: float
    cash_balance_cny: float | None
    body: dict[str, Any]
    candidates: list[ServiceType] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "zone": self.zone_code,
            "serviceModel": self.service.model,
            "gpus": self.service.gpus,
            "gpuMemoryGb": self.service.gpu_memory_gb,
            "cpus": self.service.cpus,
            "memoryGb": self.service.memory_gb,
            "image": asdict(self.image),
            "hourlyPriceCny": self.price_cny,
            "cashBalanceCny": self.cash_balance_cny,
            "createServicesBody": self.body,
        }


def _model_rank(model: str) -> int:
    low = model.lower()
    for rank, key in enumerate(PREFERRED_MODELS):
        if key in low:
            return rank
    return len(PREFERRED_MODELS)


def _fraction_rank(gpus: float) -> int:
    for rank, frac in enumerate(PREFERRED_GPU_FRACTIONS):
        if abs(gpus - frac) < 1e-6:
            return rank
    return len(PREFERRED_GPU_FRACTIONS)


def pick_image(images: Sequence[AckImage], service_type: str | None, wanted: str | None):
    pool = list(images)
    if wanted:
        pool = [i for i in pool if wanted.lower() in i.haystack or i.image_uuid == wanted]
    if service_type:
        want_vt = service_type.lower()
        typed = [
            i
            for i in pool
            if not i.vhost_type
            or want_vt in {v.strip().lower() for v in i.vhost_type.split(",") if v.strip()}
        ]
        pool = typed or pool

    def score(img: AckImage) -> tuple[int, int, int, str]:
        text = img.haystack
        return (
            0 if "ubuntu" in text else 1,
            0 if ("cuda" in text or "pytorch" in text or "torch" in text) else 1,
            0 if "22.04" in text else (1 if "24.04" in text else 2),
            img.name,
        )

    return min(pool, key=score) if pool else None


class Planner:
    def __init__(
        self,
        api: AckcsApi,
        *,
        zone: str | None,
        model: str | None,
        image: str | None,
        max_hourly_cny: float,
        max_gpus: float,
        max_quotes: int,
        allow_unknown_stock: bool,
        log: Callable[[str], None],
    ) -> None:
        self.api = api
        self.zone = zone
        self.model = model
        self.image = image
        self.max_hourly_cny = max_hourly_cny
        self.max_gpus = max_gpus
        self.max_quotes = max_quotes
        self.allow_unknown_stock = allow_unknown_stock
        self.log = log
        self.report: dict[str, Any] = {"errors": []}

    def _err(self, where: str, exc: BaseException) -> None:
        self.report["errors"].append(f"{where}: {exc}")
        self.log(f"ackcs: {where}: {exc}")

    def plan(self, alias: str) -> Plan:
        zones = [self.zone] if self.zone else self.api.zones()
        self.report["zones"] = zones
        types: dict[tuple[str, str], ServiceType] = {}
        images: dict[str, list[AckImage]] = {}
        for zone in zones:
            try:
                for st in self.api.service_types(zone):
                    types.setdefault(st.key, st)
            except BlscApiError as exc:
                self._err(f"DescribeACKServiceTypes[{zone}]", exc)
        all_types = list(types.values())
        self.report["serviceTypesTotal"] = len(all_types)
        gpu = [t for t in all_types if t.gpus > 0 and t.gpus <= self.max_gpus + 1e-9]
        if self.model:
            gpu = [t for t in gpu if self.model.lower() in t.model.lower()]
        self.report["gpuServiceTypes"] = len(gpu)
        by_zone: dict[str, list[ServiceType]] = {}
        for t in gpu:
            by_zone.setdefault(t.zone_code, []).append(t)
        for zone, items in by_zone.items():
            try:
                stock = self.api.available([t.key for t in items])
            except BlscApiError as exc:
                self._err(f"DescribeACKAvailableResources[{zone}]", exc)
                stock = {}
            for t in items:
                t.sold_out_raw = stock.get(t.key)
                t.sold_out = parse_sold_out(t.sold_out_raw)
            try:
                images[zone] = self.api.public_images(zone)
            except BlscApiError as exc:
                self._err(f"DescribeACKPublicImages[{zone}]", exc)
                images[zone] = []
        self.report["images"] = {
            z: [f"{i.name} ({i.image_uuid})" for i in imgs[:20]] for z, imgs in images.items()
        }
        in_stock = [
            t
            for t in gpu
            if t.sold_out is False or (t.sold_out is None and self.allow_unknown_stock)
        ]
        in_stock.sort(key=lambda t: (_fraction_rank(t.gpus), _model_rank(t.model), t.gpus))
        quoted: list[tuple[ServiceType, AckImage]] = []
        for t in in_stock[: self.max_quotes]:
            img = pick_image(images.get(t.zone_code, []), t.service_type, self.image)
            if img is None:
                t.price_error = "no public image in this zone"
                continue
            try:
                quote = self.api.inquiry_price(
                    create_body(t.zone_code, t.model, img.image_uuid, alias)
                )
            except BlscApiError as exc:
                t.price_error = str(exc)
                continue
            t.price_cny = _f(quote.get("originPrice"))
            t.cash_balance_cny = _f(quote.get("cashBalance"))
            if t.price_cny is None:
                t.price_error = "InquiryPriceCreateServices returned no originPrice"
                continue
            quoted.append((t, img))
        self.report["candidates"] = [asdict(t) for t in gpu]
        if not gpu:
            raise ProbeError("no ACKCS GPU service type matches the filters")
        if not in_stock:
            raise ProbeError(
                "every matching ACKCS GPU service type is sold out (or its stock is unknown; "
                "see soldOut in the candidate list, --allow-unknown-stock to accept)"
            )
        if not quoted:
            errors = sorted({t.price_error for t in in_stock if t.price_error})
            raise ProbeError(
                "no in-stock ACKCS GPU plan could be priced via InquiryPriceCreateServices: "
                + "; ".join(errors[:3])
            )
        affordable = [(t, i) for t, i in quoted if t.price_cny <= self.max_hourly_cny]
        if not affordable:
            cheapest = min(t.price_cny for t, _ in quoted)
            raise ProbeError(
                f"cheapest in-stock ACKCS GPU plan costs {cheapest:.2f} CNY/h, above the "
                f"--max-hourly-cny cap of {self.max_hourly_cny:.2f}"
            )
        best, img = min(
            affordable,
            key=lambda ti: (ti[0].price_cny, _fraction_rank(ti[0].gpus), _model_rank(ti[0].model)),
        )
        return Plan(
            zone_code=best.zone_code,
            service=best,
            image=img,
            alias=alias,
            price_cny=float(best.price_cny),
            cash_balance_cny=best.cash_balance_cny,
            body=create_body(best.zone_code, best.model, img.image_uuid, alias),
            candidates=gpu,
        )


# --------------------------------------------------------------------------- probe battery


@dataclass(frozen=True)
class Check:
    name: str
    command: str
    timeout: float = 60.0


def _sh(script: str) -> str:
    return f"/bin/sh -c {shlex.quote(script)}"


NET_PROBE = (
    "if command -v python3 >/dev/null 2>&1; then "
    "python3 -c "
    + shlex.quote(
        "import socket\n"
        "try:\n"
        f"    socket.create_connection(('{NET_TARGET}', 443), timeout=4).close()\n"
        "    print('NET_REACHABLE')\n"
        "except Exception as e:\n"
        "    print('NET_BLOCKED', type(e).__name__, e)\n"
    )
    + "; "
    "elif command -v bash >/dev/null 2>&1 && timeout 5 bash -c "
    f"'exec 3<>/dev/tcp/{NET_TARGET}/443' 2>/dev/null; then echo NET_REACHABLE; "
    "else echo NET_BLOCKED; fi; "
    "echo IFACES: $(tail -n +3 /proc/net/dev | cut -d: -f1 | tr -d ' ' | tr '\\n' ' ')"
)
RO_PROBE = (
    "if touch {path} 2>&1; then echo RO_WRITE_ALLOWED; rm -f {path}; else echo RO_WRITE_BLOCKED; fi"
)
GPU_PROBE = "nvidia-smi -L 2>&1; echo NVSMI_RC=$?"
DUMPABLE_PROBE = (
    "if command -v python3 >/dev/null 2>&1; then python3 -c "
    + shlex.quote(
        "import ctypes\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "rc = libc.prctl(4, 0, 0, 0, 0)\n"  # PR_SET_DUMPABLE
        "now = libc.prctl(3, 0, 0, 0, 0)\n"  # PR_GET_DUMPABLE
        "ok = rc == 0 and now == 0\n"
        "print('DUMPABLE_OK' if ok else 'DUMPABLE_FAIL', rc, now, ctypes.get_errno())\n"
    )
    + "; else echo DUMPABLE_SKIPPED_NO_PYTHON3; fi"
)
# Every /dev/nvidia* node that exists, as --dev-bind arguments (Chamber binds the
# control nodes plus the selected /dev/nvidiaN).
GPU_BINDS = (
    'GPU_BINDS=""; for n in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools '
    "/dev/nvidia-modeset /dev/nvidia-caps /dev/nvidia[0-9]*; do "
    '[ -e "$n" ] && GPU_BINDS="$GPU_BINDS --dev-bind $n $n"; done'
)
# Mirror of `BwrapLayout.bwrap_args()` (layout.py): --tmpfs / root, read-only
# /usr /etc /opt /sys, merged-/usr symlinks, --bind /proc, fresh /dev + GPU nodes.
CHAMBER_ARGS = (
    'CH="--unshare-user --uid 0 --gid 0 --unshare-net --unshare-ipc --unshare-uts '
    '--hostname chamber-probe --die-with-parent --clearenv --tmpfs / --ro-bind /usr /usr"; '
    'for p in /etc /opt /sys; do [ -e "$p" ] && CH="$CH --ro-bind $p $p"; done; '
    'CH="$CH --symlink usr/bin /bin --symlink usr/sbin /sbin --symlink usr/lib /lib '
    "--symlink usr/lib64 /lib64 --bind /proc /proc --dev /dev --tmpfs /dev/shm $GPU_BINDS "
    "--tmpfs /tmp --tmpfs /root --setenv HOME /root "
    '--setenv PATH /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin --chdir /"'
)
INNER_CHAMBER = "; ".join(
    [
        "id",
        "echo HOSTNAME=$(hostname 2>/dev/null || cat /proc/sys/kernel/hostname)",
        "echo UID_MAP: $(cat /proc/self/uid_map)",
        RO_PROBE.format(path="/usr/.chamber_should_fail"),
        RO_PROBE.format(path="/etc/should_fail"),
        "(touch /tmp/ok && echo TMP_WRITABLE) || echo TMP_NOT_WRITABLE",
        NET_PROBE,
        GPU_PROBE,
        DUMPABLE_PROBE,
    ]
)
INSTALL_BWRAP = f"""
set -u
export DEBIAN_FRONTEND=noninteractive
SUDO=""
if [ "$(id -u)" != 0 ]; then SUDO="sudo -n"; fi
if command -v bwrap >/dev/null 2>&1; then
  echo BWRAP_PRESENT
elif command -v apt-get >/dev/null 2>&1; then
  if $SUDO apt-get update -qq && $SUDO apt-get install -y -qq bubblewrap; then
    echo BWRAP_INSTALLED_APT
  else
    echo "apt failed; retrying with the TUNA mirror"
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list \
             /etc/apt/sources.list.d/*.sources; do
      [ -f "$f" ] && $SUDO sed -i.chamberbak -E \
        's#https?://([a-z0-9.-]*archive|security|ports)\\.ubuntu\\.com#{TUNA}#g' "$f"
    done
    $SUDO apt-get update -qq && $SUDO apt-get install -y -qq bubblewrap \
      && echo BWRAP_INSTALLED_TUNA
  fi
elif command -v dnf >/dev/null 2>&1; then
  $SUDO dnf install -y -q bubblewrap && echo BWRAP_INSTALLED_DNF
elif command -v yum >/dev/null 2>&1; then
  $SUDO yum install -y -q bubblewrap && echo BWRAP_INSTALLED_YUM
fi
if command -v bwrap >/dev/null 2>&1; then
  echo BWRAP_PATH=$(command -v bwrap)
  bwrap --version
  ls -la "$(command -v bwrap)"
  echo SETPRIV_PATH=$(command -v setpriv || echo missing)
else
  echo BWRAP_MISSING
  exit 3
fi
"""

BASE_BWRAP = "bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp"


def probe_checks() -> list[Check]:
    unpriv = (
        f'{GPU_BINDS}; {CHAMBER_ARGS}; cd /; if [ "$(id -u)" = 0 ]; then '
        f"setpriv --reuid={SANDBOX_UID} --regid={SANDBOX_UID} --clear-groups "
        f"bwrap $CH -- {_sh(INNER_CHAMBER)}; echo BWRAP_RC=$?; "
        "else echo SKIPPED_NOT_ROOT; fi"
    )
    return [
        # 1: environment
        Check("env.id", "id"),
        Check("env.uname", "uname -a"),
        Check("env.os_release", "cat /etc/os-release"),
        Check("env.nvidia_smi", "nvidia-smi -L"),
        Check(
            "env.proc_status",
            "grep -E '^(Seccomp|Seccomp_filters|NoNewPrivs|CapEff|CapBnd|CapPrm):' "
            "/proc/self/status",
        ),
        Check(
            "env.unprivileged_userns_clone",
            "cat /proc/sys/kernel/unprivileged_userns_clone 2>/dev/null || echo N/A",
        ),
        Check(
            "env.apparmor_restrict_unprivileged_userns",
            "cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns 2>/dev/null || echo N/A",
        ),
        Check(
            "env.max_user_namespaces",
            "cat /proc/sys/user/max_user_namespaces 2>/dev/null || echo N/A",
        ),
        Check("env.uid_map", "cat /proc/self/uid_map; cat /proc/self/gid_map"),
        Check("env.dev_nvidia", "ls -la /dev/nvidia*"),
        Check("env.merged_usr", "ls -ld /bin /sbin /lib /lib64 2>&1"),
        Check("env.cgroup", "cat /proc/self/cgroup | head -5; stat -fc %T /sys/fs/cgroup"),
        Check(
            "env.tools",
            "for t in unshare setpriv python3 ip sudo apt-get; do "
            'echo "$t=$(command -v $t || echo missing)"; done',
        ),
        Check("env.net_control", NET_PROBE, timeout=30),
        # 2-3: raw namespaces
        Check("unshare_user", "unshare --user --map-root-user id"),
        Check(
            "unshare_mount_net_pid",
            "unshare --user --map-root-user --mount --net --pid --fork true && echo UNSHARE_OK",
        ),
        # 4: bwrap
        Check("bwrap_install", INSTALL_BWRAP, timeout=900),
        Check(
            "bwrap_basic",
            f"{BASE_BWRAP} --unshare-user --unshare-pid --die-with-parent -- {_sh('echo ok; id')}",
        ),
        Check(
            "bwrap_unshare_net",
            f"{BASE_BWRAP} --unshare-user --unshare-net --unshare-pid --die-with-parent -- "
            f"{_sh('ip link 2>&1; ' + NET_PROBE)}",
        ),
        Check(
            "bwrap_ro_and_gpu",
            f"{GPU_BINDS}; {BASE_BWRAP} $GPU_BINDS --unshare-user --unshare-net "
            "--unshare-pid --die-with-parent -- "
            + _sh(RO_PROBE.format(path="/etc/should_fail") + "; " + GPU_PROBE),
        ),
        Check(
            "bwrap_chamber_layout",
            f"{GPU_BINDS}; {CHAMBER_ARGS}; bwrap $CH -- {_sh(INNER_CHAMBER)}",
            timeout=90,
        ),
        Check("bwrap_setpriv_unpriv", unpriv, timeout=90),
        Check(
            "pr_set_dumpable",
            f"{BASE_BWRAP} --unshare-user --unshare-net --unshare-pid --die-with-parent -- "
            f"{_sh(DUMPABLE_PROBE)}",
        ),
        # 5: docker (completeness)
        Check(
            "docker_check",
            "echo DOCKER_BIN=$(command -v docker || echo missing); "
            "ls -la /var/run/docker.sock 2>&1 || true",
        ),
    ]


@dataclass
class CheckResult:
    name: str
    returncode: int | None
    stdout: str = ""
    stderr: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and self.error is None

    @property
    def text(self) -> str:
        return f"{self.stdout}\n{self.stderr}"


def run_battery(
    ssh: SshRunner, redact: Callable[[str], str], log: Callable[[str], None]
) -> dict[str, CheckResult]:
    results: dict[str, CheckResult] = {}
    for check in probe_checks():
        log(f"probe: {check.name}")
        try:
            res: SshResult = ssh.run(check.command, timeout=check.timeout)
            results[check.name] = CheckResult(
                check.name,
                res.returncode,
                redact(res.stdout)[-6000:],
                redact(res.stderr)[-3000:],
            )
        except TimeoutError as exc:
            results[check.name] = CheckResult(check.name, None, error=redact(str(exc)))
    return results


# --------------------------------------------------------------------------- verdict


EPERM_RE = re.compile(r"operation not permitted|permission denied|EPERM", re.I)
CAP_SYS_ADMIN = 21


def _status_field(text: str, name: str) -> str | None:
    match = re.search(rf"^{name}:\s*(\S+)", text, re.M)
    return match.group(1) if match else None


def _first_line(text: str, needle: str | re.Pattern[str]) -> str | None:
    for line in text.splitlines():
        hit = needle.search(line) if isinstance(needle, re.Pattern) else needle in line
        if hit:
            return line.strip()[:200]
    return None


def _gpu_lines(text: str) -> int:
    return len(re.findall(r"^GPU \d+:", text, re.M))


def _net_blocked(text: str) -> bool:
    """NET_BLOCKED, never NET_REACHABLE, and (when listed) no interface but `lo`."""
    if "NET_BLOCKED" not in text or "NET_REACHABLE" in text:
        return False
    match = re.search(r"^IFACES:(.*)$", text, re.M)
    return match is None or set(match.group(1).split()) <= {"lo"}


def analyze(results: dict[str, CheckResult]) -> dict[str, Any]:
    def get(name: str) -> CheckResult:
        return results.get(name) or CheckResult(name, None, error="not run")

    status = get("env.proc_status").text
    facts: dict[str, Any] = {
        "uid": (re.search(r"uid=(\d+)", get("env.id").text) or [None, None])[1],
        "seccomp": _status_field(status, "Seccomp"),
        "no_new_privs": _status_field(status, "NoNewPrivs"),
        "cap_eff": _status_field(status, "CapEff"),
        "unprivileged_userns_clone": get("env.unprivileged_userns_clone").stdout.strip(),
        "apparmor_restrict_unprivileged_userns": get(
            "env.apparmor_restrict_unprivileged_userns"
        ).stdout.strip(),
        "max_user_namespaces": get("env.max_user_namespaces").stdout.strip(),
        "host_gpus": _gpu_lines(get("env.nvidia_smi").text),
        "host_network": "NET_REACHABLE" in get("env.net_control").text,
    }
    cap = facts["cap_eff"]
    facts["cap_sys_admin"] = (
        bool(int(cap, 16) >> CAP_SYS_ADMIN & 1) if cap and re.fullmatch(r"[0-9a-f]+", cap) else None
    )
    root = facts["uid"] == "0"

    install = get("bwrap_install")
    basic = get("bwrap_basic")
    net = get("bwrap_unshare_net")
    ro_gpu = get("bwrap_ro_and_gpu")
    chamber = get("bwrap_chamber_layout")
    unpriv = get("bwrap_setpriv_unpriv")
    dumpable = get("pr_set_dumpable")

    net_severed = net.ok and _net_blocked(net.text)
    chamber_net = _net_blocked(chamber.text)
    chamber_ro = "RO_WRITE_BLOCKED" in chamber.text and "RO_WRITE_ALLOWED" not in chamber.text
    gpu_in_bwrap = _gpu_lines(ro_gpu.text) > 0 or _gpu_lines(chamber.text) > 0
    unpriv_skipped = "SKIPPED_NOT_ROOT" in unpriv.text
    unpriv_ok = unpriv.ok and "BWRAP_RC=0" in unpriv.text and "RO_WRITE_BLOCKED" in unpriv.text
    checks = {
        "unshare_user": get("unshare_user").ok,
        "unshare_mount_net_pid": get("unshare_mount_net_pid").ok,
        "bwrap_available": install.ok and "BWRAP_MISSING" not in install.text,
        "bwrap_basic": basic.ok and "ok" in basic.stdout,
        "bwrap_unshare_net_severed": net_severed,
        "bwrap_ro_rootfs": "RO_WRITE_BLOCKED" in ro_gpu.text,
        "bwrap_gpu": gpu_in_bwrap,
        "bwrap_chamber_layout": chamber.ok and chamber_ro and chamber_net,
        "bwrap_setpriv_unpriv": None if unpriv_skipped else unpriv_ok,
        "bwrap_setpriv_gpu": None if unpriv_skipped else _gpu_lines(unpriv.text) > 0,
        "pr_set_dumpable": "DUMPABLE_OK" in dumpable.text,
    }

    blockers: list[str] = []
    userns_err = _first_line(get("unshare_user").text, EPERM_RE)
    if not checks["unshare_user"]:
        blockers.append(
            "EPERM on CLONE_NEWUSER (unshare --user)" + (f": {userns_err}" if userns_err else "")
        )
    if not checks["unshare_mount_net_pid"] and checks["unshare_user"]:
        line = _first_line(get("unshare_mount_net_pid").text, EPERM_RE)
        blockers.append("CLONE_NEWNS/NEWNET/NEWPID denied" + (f": {line}" if line else ""))
    if facts["max_user_namespaces"] == "0":
        blockers.append("user.max_user_namespaces=0")
    if facts["unprivileged_userns_clone"] == "0":
        blockers.append("kernel.unprivileged_userns_clone=0")
    if facts["apparmor_restrict_unprivileged_userns"] == "1":
        blockers.append("kernel.apparmor_restrict_unprivileged_userns=1")
    if facts["seccomp"] == "2" and not checks["unshare_user"]:
        blockers.append("Seccomp=2 (filter mode; likely the runtime profile blocks unshare/clone)")
    if facts["no_new_privs"] == "1" and not checks["bwrap_basic"]:
        blockers.append("NoNewPrivs=1 (a setuid bwrap cannot help either)")
    if not checks["bwrap_available"]:
        blockers.append("bubblewrap is not installed and could not be installed")
    for name in (
        "bwrap_basic",
        "bwrap_unshare_net_severed",
        "bwrap_ro_rootfs",
        "bwrap_gpu",
        "bwrap_chamber_layout",
        "pr_set_dumpable",
    ):
        if checks["bwrap_available"] and not checks[name]:
            result = {
                "bwrap_unshare_net_severed": net,
                "bwrap_ro_rootfs": ro_gpu,
                "bwrap_gpu": ro_gpu,
            }.get(name, get(name))
            line = _first_line(result.text, re.compile(r"bwrap:|error|fail|denied", re.I))
            blockers.append(f"{name} failed" + (f": {line}" if line else ""))
    if checks["bwrap_setpriv_unpriv"] and checks["bwrap_setpriv_gpu"] is False:
        blockers.append(f"GPU not usable by uid {SANDBOX_UID} inside setpriv + bwrap")
    if checks["bwrap_setpriv_unpriv"] is False:
        line = _first_line(unpriv.text, re.compile(r"bwrap:|setpriv:|denied|error", re.I))
        blockers.append(
            f"setpriv --reuid={SANDBOX_UID} + bwrap failed" + (f": {line}" if line else "")
        )
    if checks["bwrap_unshare_net_severed"] and not facts["host_network"]:
        blockers.append(
            "note: the container itself has no outbound network, so the net-severed check "
            "proves little"
        )

    core = ("bwrap_basic", "bwrap_unshare_net_severed", "bwrap_ro_rootfs")
    full = core + ("bwrap_gpu", "bwrap_chamber_layout", "pr_set_dumpable")
    full_ok = all(checks[c] for c in full) and all(
        checks[c] is not False for c in ("bwrap_setpriv_unpriv", "bwrap_setpriv_gpu")
    )
    if full_ok:
        verdict: bool | str = True
    elif checks["bwrap_basic"]:
        verdict = "Partial"
    else:
        verdict = False
    return {
        "CHAMBER_BWRAP_SUPPORTED": verdict,
        "checks": checks,
        "blockers": [b for b in blockers if not b.startswith("note:")],
        "notes": [b for b in blockers if b.startswith("note:")]
        + ([] if root else ["not root in the container: setpriv per-uid isolation untested"]),
        "facts": facts,
        "docker": get("docker_check").stdout.strip(),
    }


def verdict_text(analysis: dict[str, Any]) -> str:
    lines = [f"CHAMBER_BWRAP_SUPPORTED = {analysis['CHAMBER_BWRAP_SUPPORTED']}"]
    for name, ok in analysis["checks"].items():
        mark = "skip" if ok is None else ("PASS" if ok else "FAIL")
        lines.append(f"  [{mark}] {name}")
    facts = analysis["facts"]
    lines.append(
        "  facts: uid={uid} Seccomp={seccomp} NoNewPrivs={no_new_privs} CapEff={cap_eff} "
        "max_user_namespaces={max_user_namespaces} host_gpus={host_gpus}".format(**facts)
    )
    for blocker in analysis["blockers"]:
        lines.append(f"  blocker: {blocker}")
    for note in analysis["notes"]:
        lines.append(f"  {note}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- live lifecycle


def _raise_interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt(f"signal {signum}")


class LiveProbe:
    def __init__(
        self,
        api: AckcsApi,
        plan: Plan,
        *,
        ssh_factory: SshFactory,
        redact: Redactor,
        log: Callable[[str], None],
        timeout_s: float,
        poll_s: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.api = api
        self.plan = plan
        self.ssh_factory = ssh_factory
        self.redact = redact
        self.log = log
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.sleep = sleep
        self.clock = clock
        self.zone = plan.zone_code
        self.alias = plan.alias
        self.service_uuid: str | None = None
        self.job_uuid: str | None = None
        self.create_requested = False
        self.deleted: bool | None = None
        self.ssh: SshRunner | None = None
        self.ssh_target: SshTarget | None = None
        self.timeline: list[tuple[str, float]] = []
        self._t0 = clock()

    def mark(self, event: str) -> None:
        self.timeline.append((event, round(self.clock() - self._t0, 1)))
        self.log(f"ackcs: {event}")

    # -- steps

    def create(self) -> None:
        self.create_requested = True
        self.mark(f"CreateServices {self.plan.service.model} in {self.zone} as {self.alias}")
        jobs = self.api.create(self.plan.body)
        if jobs:
            self.job_uuid = jobs[0].get("jobUuid")
            self.service_uuid = jobs[0].get("resourceUuid") or None

    def wait_job(self) -> None:
        if not self.job_uuid:
            return
        deadline = self.clock() + self.timeout_s
        missing = 0
        while True:
            jobs = self.api.jobs(self.job_uuid, self.zone)
            if jobs:
                job = jobs[0]
                missing = 0
                self.service_uuid = self.service_uuid or job.get("resourceUuid") or None
                if job.get("done"):
                    if job.get("success") is False:
                        detail = job.get("errmsg") or job.get("result") or ""
                        raise ProbeError(f"ACK job {self.job_uuid} failed: {detail}")
                    self.mark(f"job {self.job_uuid} done")
                    return
            else:
                missing += 1
                if missing >= 4:
                    self.mark(f"job {self.job_uuid} no longer listed; checking the service")
                    return
            if self.clock() >= deadline:
                raise BlscTimeoutError(f"ACK job {self.job_uuid} not done after {self.timeout_s}s")
            self.sleep(self.poll_s)

    def _find(self) -> Service | None:
        if self.service_uuid:
            rows = self.api.services(self.zone, uuid=self.service_uuid)
        else:
            rows = self.api.services(self.zone, alias=self.alias)
        live = [r for r in rows if not r.gone]
        if live and not self.service_uuid:
            self.service_uuid = live[0].uuid
        return live[0] if live else (rows[0] if rows else None)

    def wait_running(self) -> Service:
        deadline = self.clock() + self.timeout_s
        last: Service | None = None
        while True:
            last = self._find()
            if last is not None and last.running:
                if str(last.billing_type) in BILLING_TYPES and last.billing_type != POSTPAID:
                    raise ProbeError(f"service billingType is {last.billing_type}, not PostPaid")
                self.mark(f"service {last.uuid} Running")
                return last
            if last is not None and (last.failed or last.gone):
                raise ProbeError(f"service {last.uuid} is {last.status}")
            if self.clock() >= deadline:
                state = last.status if last else "not listed"
                raise BlscTimeoutError(
                    f"ACKCS service not Running after {self.timeout_s:.0f}s (status: {state})"
                )
            self.sleep(self.poll_s)

    def fetch_ssh(self) -> tuple[SshTarget, list[str]]:
        assert self.service_uuid
        deadline = self.clock() + self.timeout_s
        while True:
            info = None
            try:
                info = self.api.ssh_info(self.service_uuid, self.zone)
            except BlscApiError as exc:
                self.log(f"ackcs: DescribeServicesSSH: {self.redact(str(exc))}")
            if info and info.get("url") and info.get("password"):
                candidates = password_candidates(str(info["password"]))
                self.redact.add(str(info["password"]), *candidates)
                target = parse_ssh_url(str(info["url"]))
                self.mark(f"SSH endpoint {target.user}@{target.host}:{target.port}")
                return target, candidates
            if info and info.get("failReason"):
                self.log(f"ackcs: DescribeServicesSSH failReason: {info['failReason']}")
            if self.clock() >= deadline:
                raise BlscTimeoutError("DescribeServicesSSH returned no url/password in time")
            self.sleep(self.poll_s)

    def connect(self, target: SshTarget, candidates: Sequence[str]) -> SshRunner:
        self.ssh_target = target
        runners = [self.ssh_factory(target, pw) for pw in candidates]
        deadline = self.clock() + self.timeout_s
        try:
            while True:
                for idx, runner in enumerate(runners):
                    try:
                        res = runner.run("true", timeout=30)
                    except TimeoutError:
                        continue
                    if res.returncode == 0:
                        form = "hex-decoded" if len(candidates) > 1 and idx == 0 else "as returned"
                        self.mark(f"SSH ready (password {form})")
                        self.ssh = runner
                        return runner
                if self.clock() >= deadline:
                    raise ProbeError(
                        f"SSH to {target.host}:{target.port} not ready after {self.timeout_s:.0f}s"
                    )
                self.sleep(self.poll_s)
        finally:
            for runner in runners:
                if runner is not self.ssh:
                    with contextlib.suppress(Exception):
                        runner.close()

    # -- teardown

    def teardown(self) -> None:
        previous: dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, self._ignore)
        try:
            if self.ssh is not None:
                with contextlib.suppress(Exception):
                    self.ssh.close()
            if self.create_requested:
                self._delete()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    def _ignore(self, signum: int, frame: Any) -> None:
        self.log("ackcs: teardown in progress (deleting the container); please wait")

    def _delete(self) -> None:
        try:
            if not self.service_uuid:
                for _ in range(3):
                    with contextlib.suppress(BlscError):
                        self._find()
                    if self.service_uuid:
                        break
                    self.sleep(self.poll_s)
            if not self.service_uuid:
                self.deleted = True
                self.mark(f"no service named {self.alias} exists; nothing to delete")
                return
            last: BaseException | None = None
            for attempt in range(3):
                try:
                    self.mark(f"DeleteServices {self.service_uuid}")
                    self.api.delete(self.service_uuid, self.zone)
                    break
                except BlscError as exc:
                    last = exc
                    self.log(f"ackcs: DeleteServices failed: {self.redact(str(exc))}")
                    with contextlib.suppress(BlscError):
                        if not [s for s in self.api.services(self.zone, uuid=self.service_uuid)
                                if not s.gone]:  # fmt: skip
                            break
                    self.sleep(2.0 * (attempt + 1))
            else:
                raise last  # type: ignore[misc]
            deadline = self.clock() + max(self.timeout_s, 300.0)
            while True:
                rows = [
                    s for s in self.api.services(self.zone, uuid=self.service_uuid) if not s.gone
                ]
                if not rows:
                    self.deleted = True
                    self.mark(f"service {self.service_uuid} gone; billing stopped")
                    return
                if self.clock() >= deadline:
                    raise BlscTimeoutError(
                        f"service {self.service_uuid} still {rows[0].status} after DeleteServices"
                    )
                self.sleep(self.poll_s)
        except BaseException as exc:  # noqa: BLE001 - report loudly, never mask the run error
            self.deleted = False
            self.log(
                f"ackcs: ERROR: could not confirm deletion of {self.service_uuid or self.alias}: "
                f"{self.redact(str(exc))}. Run `scripts/probe_blsc_ackcs_bwrap.py --cleanup "
                "--yes` NOW to stop billing."
            )

    # -- whole run

    def run(self) -> dict[str, Any]:
        report: dict[str, Any] = {"plan": self.plan.as_dict(), "alias": self.alias}
        prev = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGHUP):
                prev[sig] = signal.signal(sig, _raise_interrupt)
        try:
            try:
                self.create()
                self.wait_job()
                self.wait_running()
                target, candidates = self.fetch_ssh()
                ssh = self.connect(target, candidates)
                results = run_battery(ssh, self.redact, self.log)
                report["results"] = {k: asdict(v) for k, v in results.items()}
                report["analysis"] = analyze(results)
            except BaseException as exc:
                report["error"] = f"{type(exc).__name__}: {self.redact(str(exc))}"
                if not isinstance(exc, Exception):
                    report["interrupted"] = True
            finally:
                self.teardown()
        finally:
            for sig, handler in prev.items():
                signal.signal(sig, handler)
        report["serviceUuid"] = self.service_uuid
        report["deleted"] = self.deleted
        report["timeline"] = self.timeline
        elapsed_h = (self.clock() - self._t0) / 3600
        report["estimatedCostCny"] = round(self.plan.price_cny * max(elapsed_h, 1 / 60), 3)
        return report


# --------------------------------------------------------------------------- cleanup


def cleanup(
    api: AckcsApi,
    *,
    zone: str | None,
    yes: bool,
    log: Callable[[str], None],
    timeout_s: float,
    poll_s: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    zones = [zone] if zone else api.zones()
    found: dict[str, Service] = {}
    for z in zones:
        try:
            for svc in api.services(z):
                if (svc.alias or "").startswith(ALIAS_PREFIX) and not svc.gone:
                    found.setdefault(svc.uuid, svc)
        except BlscApiError as exc:
            log(f"ackcs: DescribeServices[{z}]: {exc}")
    items = [asdict(s) for s in found.values()]
    if not yes:
        return {"preview": True, "services": items, "hint": "re-run with --yes to delete"}
    deleted, failed = [], []
    for svc in found.values():
        try:
            log(f"ackcs: DeleteServices {svc.uuid} ({svc.alias})")
            api.delete(svc.uuid, svc.zone_code)
        except BlscError as exc:
            failed.append({"serviceUuid": svc.uuid, "error": str(exc)})
            continue
        deadline = clock() + timeout_s
        while [s for s in api.services(svc.zone_code, uuid=svc.uuid) if not s.gone]:
            if clock() >= deadline:
                failed.append({"serviceUuid": svc.uuid, "error": "still listed after delete"})
                break
            sleep(poll_s)
        else:
            deleted.append(svc.uuid)
    return {"preview": False, "services": items, "deleted": deleted, "failed": failed}


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="plan only (default)")
    mode.add_argument("--live", action="store_true", help="create ONE PostPaid container")
    mode.add_argument("--cleanup", action="store_true", help="delete chamber-ackcs-probe-*")
    parser.add_argument("--yes", action="store_true", help="--cleanup: actually delete")
    parser.add_argument("--zone", help="zoneCode (default: every zone)")
    parser.add_argument("--model", help="substring filter on serviceModel, e.g. 4090")
    parser.add_argument("--image", help="substring / imageUuid filter for the public image")
    parser.add_argument("--max-hourly-cny", type=float, default=DEFAULT_MAX_HOURLY_CNY)
    parser.add_argument("--max-gpus", type=float, default=1.0, help="largest GPU count to plan")
    parser.add_argument("--max-quotes", type=int, default=15, help="price quotes to request")
    parser.add_argument(
        "--allow-unknown-stock",
        action="store_true",
        help="treat an unparseable soldOut value as in stock",
    )
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--credentials-file", type=Path)
    parser.add_argument("--endpoint", help="default $BLSC_ENDPOINT or https://ai.blsc.cn")
    parser.add_argument("--report", type=Path, help="also write the JSON report here")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    client: BlscClient | None = None,
    ssh_factory: SshFactory | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    poll_s: float = 5.0,
    out: Callable[[str], None] | None = None,
    err: Callable[[str], None] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.max_hourly_cny <= 0:
        print("--max-hourly-cny must be > 0", file=sys.stderr)
        return 2
    if client is None:
        try:
            client = BlscClient(BlscCredentials.load(args.credentials_file), endpoint=args.endpoint)
        except (BlscError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    redact = Redactor(client.credentials.secrets)
    write_out = out or (lambda s: print(s, flush=True))
    write_err = err or (lambda s: print(s, file=sys.stderr, flush=True))

    def log(message: str) -> None:
        write_err(redact(message))

    def emit(obj: dict[str, Any], text: str | None = None) -> None:
        body = redact(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
        write_out(body)
        if text:
            write_out(redact(text))
        if args.report:
            args.report.write_text(body + "\n")

    api = AckcsApi(client, log)
    if args.cleanup:
        try:
            result = cleanup(
                api, zone=args.zone, yes=args.yes, log=log, timeout_s=args.timeout_s,
                poll_s=poll_s, sleep=sleep, clock=clock,
            )  # fmt: skip
        except BlscError as exc:
            log(f"error: {exc}")
            return 1
        emit({"mode": "cleanup", **result})
        return 1 if result.get("failed") else 0

    alias = f"{ALIAS_PREFIX}{secrets.token_hex(4)}"
    planner = Planner(
        api,
        zone=args.zone,
        model=args.model,
        image=args.image,
        max_hourly_cny=args.max_hourly_cny,
        max_gpus=args.max_gpus,
        max_quotes=args.max_quotes,
        allow_unknown_stock=args.allow_unknown_stock,
        log=log,
    )
    mode = "live" if args.live else "dry-run"
    try:
        plan = planner.plan(alias)
    except (ProbeError, BlscError) as exc:
        emit({"mode": mode, "error": str(exc), "planner": planner.report})
        return 2
    if not args.live:
        emit(
            {"mode": "dry-run", "plan": plan.as_dict(), "planner": planner.report},
            f"DRY RUN: would create {plan.service.model} ({plan.service.gpus} GPU) in "
            f"{plan.zone_code} at {plan.price_cny:.2f} CNY/h (cap {args.max_hourly_cny:.2f}); "
            "nothing was created.",
        )
        return 0

    if plan.price_cny > args.max_hourly_cny:  # pragma: no cover - planner already enforces
        log("refusing: price above cap")
        return 2
    probe = LiveProbe(
        api,
        plan,
        ssh_factory=ssh_factory or (lambda target, pw: OpenSshRunner(target, pw)),
        redact=redact,
        log=log,
        timeout_s=args.timeout_s,
        poll_s=poll_s,
        sleep=sleep,
        clock=clock,
    )
    report = probe.run()
    analysis = report.get("analysis")
    text = verdict_text(analysis) if analysis else f"PROBE FAILED: {report.get('error')}"
    if report["deleted"] is False:
        text += (
            f"\n!!! DELETION NOT CONFIRMED for {report['serviceUuid'] or alias}: run "
            "--cleanup --yes NOW"
        )
    emit({"mode": "live", **report}, text)
    if report["deleted"] is False:
        return 3
    if report.get("interrupted"):
        return 130
    return 0 if analysis else 1


if __name__ == "__main__":
    sys.exit(main())
