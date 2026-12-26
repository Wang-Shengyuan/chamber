"""Zero-dependency client for the BLSC (Paratera) AI Cloud OpenAPI 3.0.

Wire format (verified against the public `aicloud-sdk-python` 3.0 wheel,
`client/AICloudRestTemplateMain.py` + `common/utils/SignUtils.py`):

* `POST {scheme}://{host}:{port}/platform/v3/{service}/{Action}` with a JSON body
  (`json.dumps(body)`, default separators). The response is
  `{"code": 200, "message": ..., "data": ...}`; any other `code` is an error.
* Headers: `X-AIC-Action`, `X-AIC-Accesskey`, `X-AIC-Service`, `X-AIC-Version: V3`,
  `X-AIC-Timestamp`, `X-AIC-Signedheaders: content-type;host`,
  `Content-Type: application/json; charset=utf-8`, `Host: {host}:{port}` and
  `X-AIC-Signature`.
* Signature (V3 HMAC-SHA256)::

      CanonicalRequest = "POST\\n{servletPath}\\n\\ncontent-type:{ct}\\nhost:{host}\\n"
                         "content-type;host\\n{sha256_hex(body)}"
      StringToSign     = "HmacSHA256\\nV3\\n{ak}\\n{service}\\nparatera/aicloud/{service}\\n"
                         "{sha256_hex(CanonicalRequest)}"
      Signature        = hmac_sha256("BC_SIGNATURE&" + sk, StringToSign).hexdigest()

  (`host` in the canonical request has its port stripped; the upstream wheel's
  `from _sha256 import sha256` is replaced by `hashlib.sha256`.)

Safety: the secret key is only ever an HMAC key; `BlscCredentials` redacts both
keys in `repr`; request bodies (which can carry a VM password) are never logged
or put into exceptions; `run_instances` refuses anything but `PostPaid` unless
explicitly overridden and is never retried (a retry could buy a second VM).
"""

import hashlib
import hmac
import ipaddress
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_HOST = "ai.blsc.cn"
DEFAULT_PORT = 443
ENDPOINT_ENV = "BLSC_ENDPOINT"
ACCESS_KEY_ENV = "BLSC_ACCESS_KEY"
SECRET_KEY_ENV = "BLSC_SECRET_KEY"
CONTENT_TYPE = "application/json; charset=utf-8"
SIGNED_HEADERS = "content-type;host"
SIGNING_PREFIX = "BC_SIGNATURE&"
ALGORITHM = "HmacSHA256"
VERSION = "V3"
POSTPAID = "PostPaid"
BILLING_TYPES = ("PostPaid", "PreDay", "PreWeek", "PrePaid", "PreYear")
REDACTED = "<redacted>"
# resourceStatus values meaning the VM is gone (compared case-insensitively).
GONE_STATUSES = frozenset({"deleted", "released", "destroyed", "destroying", "deleting"})
# `stopType` of `ecs/StopInstances` / `ecs/RebootInstances` (aicloud_sdk_python 3.0).
STOP_TYPES = ("SOFT", "HARD")
# `stoppedMode` default of `ecs/StopInstances`: a stopped GPU VM stops billing its GPU.
STOP_CHARGING = "STOP_CHARGING"


class BlscError(RuntimeError):
    """Base class of every BLSC client error."""


class BlscCredentialsError(BlscError):
    """No (or malformed) BLSC access key / secret key."""


class BlscApiError(BlscError):
    """The API answered with an HTTP error or a non-200 `code`."""

    def __init__(
        self, action: str, message: str, *, code: Any = None, http_status: int | None = None
    ):
        self.action = action
        self.code = code
        self.http_status = http_status
        self.api_message = message
        where = f"HTTP {http_status}" if http_status else f"code={code}"
        super().__init__(f"BLSC {action} failed ({where}): {message}")


class BlscTimeoutError(BlscError):
    """A wait (job, instance state, deletion) ran past its deadline."""


# --------------------------------------------------------------------------- credentials


@dataclass(frozen=True)
class BlscCredentials:
    access_key: str = field(repr=False)
    secret_key: str = field(repr=False)

    def __post_init__(self) -> None:
        if not self.access_key or not self.secret_key:
            raise BlscCredentialsError("BLSC access key and secret key must both be non-empty")

    def __repr__(self) -> str:
        return f"BlscCredentials(access_key={REDACTED}, secret_key={REDACTED})"

    __str__ = __repr__

    @property
    def secrets(self) -> tuple[str, str]:
        return (self.access_key, self.secret_key)

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "BlscCredentials":
        env = os.environ if environ is None else environ
        ak, sk = env.get(ACCESS_KEY_ENV, "").strip(), env.get(SECRET_KEY_ENV, "").strip()
        if not ak or not sk:
            raise BlscCredentialsError(
                f"set {ACCESS_KEY_ENV} and {SECRET_KEY_ENV} (or pass --blsc-credentials-file)"
            )
        return cls(ak, sk)

    @classmethod
    def from_file(cls, path: Path) -> "BlscCredentials":
        """A JSON object or `KEY=value` lines with `BLSC_ACCESS_KEY` / `BLSC_SECRET_KEY`.

        JSON may also use `access_key` / `secret_key` (or `accessKey` / `secretKey`).
        The file content is never echoed in errors.
        """
        try:
            text = Path(path).expanduser().read_text()
        except OSError as exc:
            raise BlscCredentialsError(
                f"cannot read BLSC credentials file {path}: {exc.strerror}"
            ) from None
        values: dict[str, str] = {}
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            values = {str(k): str(v) for k, v in data.items() if isinstance(v, str)}
        else:
            for line in text.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                key, sep, value = line.removeprefix("export ").partition("=")
                if sep:
                    values[key.strip()] = value.strip().strip("'\"")
        for ak_key, sk_key in (
            (ACCESS_KEY_ENV, SECRET_KEY_ENV),
            ("access_key", "secret_key"),
            ("accessKey", "secretKey"),
        ):
            if values.get(ak_key) and values.get(sk_key):
                return cls(values[ak_key], values[sk_key])
        raise BlscCredentialsError(
            f"{path}: expected {ACCESS_KEY_ENV} and {SECRET_KEY_ENV} entries"
        )

    @classmethod
    def load(cls, path: Path | None = None) -> "BlscCredentials":
        return cls.from_file(path) if path is not None else cls.from_env()


# --------------------------------------------------------------------------- signing


def sha256_hex(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def canonical_request(
    servlet_path: str, host: str, payload: str, content_type: str = CONTENT_TYPE
) -> str:
    host = host.split(":")[0]
    return (
        f"POST\n{servlet_path}\n\ncontent-type:{content_type}\nhost:{host}\n"
        f"{SIGNED_HEADERS}\n{sha256_hex(payload)}"
    )


def string_to_sign(access_key: str, service: str, canonical: str) -> str:
    return (
        f"{ALGORITHM}\n{VERSION}\n{access_key}\n{service}\nparatera/aicloud/{service}\n"
        f"{sha256_hex(canonical)}"
    )


def sign(
    credentials: BlscCredentials,
    *,
    service: str,
    servlet_path: str,
    host: str,
    payload: str,
    content_type: str = CONTENT_TYPE,
) -> str:
    sts = string_to_sign(
        credentials.access_key,
        service,
        canonical_request(servlet_path, host, payload, content_type),
    )
    key = (SIGNING_PREFIX + credentials.secret_key).encode("utf-8")
    return hmac.new(key, sts.encode("utf-8"), hashlib.sha256).hexdigest()


# --------------------------------------------------------------------------- models


def _f(value: Any) -> float | None:
    try:
        return None if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return None


def _i(value: Any) -> int | None:
    number = _f(value)
    return None if number is None else int(number)


def _gb(value: Any) -> int | None:
    """Convert BLSC memory/VRAM counts (bytes on the live API, or GB in small test fixtures)."""
    number = _i(value)
    if number is None:
        return None
    if number >= 1024 * 1024:
        return round(number / (1024**3))
    return number


def _zone_code(raw: dict[str, Any] | None, fallback: str | None = None) -> str | None:
    zone = (raw or {}).get("zone")
    if isinstance(zone, dict) and zone.get("zoneCode"):
        return zone["zoneCode"]
    return (raw or {}).get("zoneCode") or fallback


@dataclass(frozen=True)
class Zone:
    zone_code: str
    zone_name: str | None = None
    region_code: str | None = None
    region_name: str | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> "Zone":
        return cls(
            raw.get("zoneCode", ""),
            raw.get("zoneName"),
            raw.get("regionCode"),
            raw.get("regionName"),
        )


@dataclass(frozen=True)
class InstanceType:
    model: str
    zone_code: str | None = None
    vhost_type: str | None = None
    cpus: int | None = None
    memory_gb: int | None = None
    gpus: float = 0.0
    gpu_memory_gb: int | None = None
    root_disk_types: tuple[str, ...] = ()

    @classmethod
    def parse(cls, raw: dict[str, Any], zone: str | None = None) -> "InstanceType":
        return cls(
            model=raw.get("vhostModel", ""),
            zone_code=_zone_code(raw, zone),
            vhost_type=raw.get("vhostType"),
            cpus=_i(raw.get("vhostCpus")),
            memory_gb=_gb(raw.get("vhostMemory")),
            gpus=_f(raw.get("vhostGpus")) or 0.0,
            gpu_memory_gb=_gb(raw.get("vhostGpumem")),
            root_disk_types=tuple(raw.get("rootDiskTypes") or ()),
        )


@dataclass(frozen=True)
class Image:
    image_id: str
    name: str = ""
    zone_code: str | None = None
    image_type: str | None = None
    os: str | None = None
    version: str | None = None
    arch: str | None = None
    min_disk_gb: int | None = None
    vhost_type: str | None = None
    description: str | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any], zone: str | None = None) -> "Image":
        return cls(
            image_id=raw.get("imageId", ""),
            name=raw.get("imageName") or "",
            zone_code=_zone_code(raw, zone),
            image_type=raw.get("imageType"),
            os=raw.get("imageOs"),
            version=raw.get("imageVersion"),
            arch=raw.get("imageArch"),
            min_disk_gb=_i(raw.get("minDiskSize")),
            vhost_type=raw.get("vhostType"),
            description=raw.get("imageDesc"),
        )


@dataclass(frozen=True)
class DiskType:
    disk_type: str
    zone_code: str | None = None
    disk_size: str | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any], zone: str | None = None) -> "DiskType":
        size = raw.get("diskSize")
        return cls(
            raw.get("diskType", ""), _zone_code(raw, zone), None if size is None else str(size)
        )


@dataclass(frozen=True)
class NetworkType:
    network_type: str
    zone_code: str | None = None
    network_size: str | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any], zone: str | None = None) -> "NetworkType":
        size = raw.get("networkSize")
        return cls(
            raw.get("networkType", ""), _zone_code(raw, zone), None if size is None else str(size)
        )


@dataclass(frozen=True)
class PriceQuote:
    """`InquiryPriceRunInstances`: `originPrice` (CNY; per hour for PostPaid) + balance."""

    price_cny: float
    cash_balance_cny: float | None = None
    items: tuple[dict[str, Any], ...] = ()

    @classmethod
    def parse(cls, raw: dict[str, Any] | None) -> "PriceQuote":
        raw = raw or {}
        price = _f(raw.get("originPrice"))
        if price is None:
            raise BlscApiError("InquiryPriceRunInstances", "response has no originPrice")
        items = tuple(
            {
                "resourceType": it.get("resourceType"),
                "subResourceType": it.get("subResourceType"),
                "size": it.get("size"),
                "originPrice": _f(it.get("originPrice")),
            }
            for it in (raw.get("items") or [])
            if isinstance(it, dict)
        )
        return cls(price, _f(raw.get("cashBalance")), items)


@dataclass(frozen=True)
class Job:
    job_uuid: str
    resource_uuid: str | None = None
    type: str | None = None
    progress: float | None = None
    done: bool = False
    success: bool | None = None
    errno: str | None = None
    errmsg: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> "Job":
        known = {
            "jobUuid",
            "resourceUuid",
            "type",
            "progress",
            "done",
            "success",
            "errno",
            "errmsg",
            "result",
        }
        msg = raw.get("errmsg") or raw.get("result")
        extra = {k: v for k, v in raw.items() if k not in known and v not in (None, "")}
        return cls(
            job_uuid=raw.get("jobUuid", ""),
            resource_uuid=raw.get("resourceUuid"),
            type=raw.get("type"),
            progress=_f(raw.get("progress")),
            done=bool(raw.get("done")),
            success=raw.get("success"),
            errno=None if raw.get("errno") is None else str(raw.get("errno")),
            errmsg=None if msg is None else str(msg),
            extra=extra,
        )


@dataclass(frozen=True)
class Instance:
    """One `DescribeInstances` row. `loginPassword` is deliberately not kept."""

    ecs_uuid: str
    alias: str | None = None
    status: str | None = None
    zone_code: str | None = None
    eip: str | None = None
    ip: str | None = None
    login_name: str | None = None
    login_port: int | None = None
    billing_type: str | None = None
    model: str | None = None
    created_time: str | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any], zone: str | None = None) -> "Instance":
        itype = raw.get("instanceType") if isinstance(raw.get("instanceType"), dict) else {}
        eip = raw.get("eip")
        if not eip and raw.get("eipList"):
            first = raw["eipList"][0]
            eip = first.get("ip") if isinstance(first, dict) else first
        return cls(
            ecs_uuid=raw.get("resourceUuid", ""),
            alias=raw.get("aliasName"),
            status=raw.get("resourceStatus"),
            zone_code=_zone_code(raw, zone),
            eip=eip or None,
            ip=raw.get("ip"),
            login_name=raw.get("loginName"),
            login_port=_i(raw.get("loginPort")),
            billing_type=raw.get("billingType"),
            model=itype.get("vhostModel"),
            created_time=raw.get("createdTime"),
        )

    @property
    def running(self) -> bool:
        return (self.status or "").lower() == "running"

    @property
    def gone(self) -> bool:
        return (self.status or "").lower() in GONE_STATUSES


@dataclass(frozen=True)
class RunInstancesSpec:
    """A `RunInstances` / `InquiryPriceRunInstances` request (exact SDK field names)."""

    zone_code: str
    ecs_model: str
    image_uuid: str
    root_disk_type: str
    root_disk_size: int
    network_type: str | None = None
    network_size: int | None = None
    alias: str | None = None
    billing_type: str = POSTPAID
    count: int = 1
    auto_continue: bool = False
    pay_period: int = 0
    ebs: tuple[tuple[str, int], ...] = ()

    def body(self, password: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "zoneCode": self.zone_code,
            "count": self.count,
            "ecsModel": self.ecs_model,
            "imageUuid": self.image_uuid,
            "rootDiskType": self.root_disk_type,
            "rootDiskSize": self.root_disk_size,
            "billingType": self.billing_type,
            "autoContinue": self.auto_continue,
            "payPeriod": self.pay_period,
            "ebs": [{"diskType": t, "diskSize": s} for t, s in self.ebs],
        }
        if self.alias:
            body["aliasName"] = self.alias
        if self.network_type:
            body["eip"] = {"networkType": self.network_type, "networkSize": self.network_size}
        if password is not None:
            body["password"] = password  # raw; the SDK un-hexes before sending
        return body


# --------------------------------------------------------------------------- client


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def parse_endpoint(endpoint: str | None) -> tuple[str, str, int]:
    """`(scheme, host, port)`; plain http is accepted for loopback test servers only."""
    if not endpoint:
        return ("https", DEFAULT_HOST, DEFAULT_PORT)
    if "://" not in endpoint:
        endpoint = f"https://{endpoint}"
    parsed = urllib.parse.urlsplit(endpoint)
    scheme, host = parsed.scheme, parsed.hostname or ""
    if scheme not in ("https", "http") or not host:
        raise ValueError(f"invalid BLSC endpoint {endpoint!r}")
    if scheme == "http" and not _is_loopback(host):
        raise ValueError("BLSC endpoint must be https:// (plain http only for loopback tests)")
    port = parsed.port or (443 if scheme == "https" else 80)
    return (scheme, host, port)


class BlscClient:
    """Signed calls to the 10 OpenAPI 3.0 actions Chamber needs (plus wait helpers)."""

    def __init__(
        self,
        credentials: BlscCredentials,
        *,
        endpoint: str | None = None,
        timeout_s: float = 60.0,
        read_retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.credentials = credentials
        self.scheme, self.host, self.port = parse_endpoint(
            endpoint if endpoint is not None else os.environ.get(ENDPOINT_ENV)
        )
        self.timeout_s = timeout_s
        self.read_retries = read_retries
        self.sleep = sleep
        self.clock = clock
        self.calls: list[str] = []  # action names only, for audit / tests

    def __repr__(self) -> str:
        endpoint = f"{self.scheme}://{self.host}:{self.port}"
        return f"BlscClient(endpoint={endpoint}, credentials={self.credentials!r})"

    # -- transport

    def call(
        self, service: str, action: str, body: dict[str, Any] | None = None, *, retry: bool = True
    ) -> Any:
        """POST one action and return its `data` (raises `BlscApiError`)."""
        servlet_path = f"/platform/v3/{service}/{action}"
        url = f"{self.scheme}://{self.host}:{self.port}{servlet_path}"
        payload = json.dumps(body or {})
        attempts = 1 + (self.read_retries if retry else 0)
        last: BaseException | None = None
        for attempt in range(attempts):
            headers = {
                "X-AIC-Action": action,
                "X-AIC-Accesskey": self.credentials.access_key,
                "X-AIC-Service": service,
                "X-AIC-Version": VERSION,
                "X-AIC-Timestamp": str(int(time.time())),
                "X-AIC-Signedheaders": SIGNED_HEADERS,
                "Content-Type": CONTENT_TYPE,
                "Host": f"{self.host}:{self.port}",
            }
            headers["X-AIC-Signature"] = sign(
                self.credentials,
                service=service,
                servlet_path=servlet_path,
                host=self.host,
                payload=payload,
            )
            request = urllib.request.Request(
                url, data=payload.encode("utf-8"), headers=headers, method="POST"
            )
            self.calls.append(action)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    raw = response.read()
            except urllib.error.HTTPError as exc:
                detail = _error_message(exc.read())
                if exc.code >= 500 and attempt + 1 < attempts:
                    last = exc
                    self.sleep(1.0 + attempt)
                    continue
                raise BlscApiError(action, detail, http_status=exc.code) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = exc
                if attempt + 1 < attempts:
                    self.sleep(1.0 + attempt)
                    continue
                reason = getattr(exc, "reason", exc)
                raise BlscApiError(action, f"network error: {reason}") from None
            return _unwrap(action, raw)
        raise BlscApiError(action, f"network error: {last}")  # pragma: no cover

    # -- region / product (read-only)

    def describe_zones(self) -> list[Zone]:
        return [Zone.parse(z) for z in _as_list(self.call("region", "DescribeZones", {}))]

    def describe_instance_types(self, zone_code: str) -> list[InstanceType]:
        data = self.call("product", "DescribeInstanceTypes", {"zoneCode": zone_code})
        items = [InstanceType.parse(r, zone_code) for r in _as_list(data)]
        return [i for i in items if not i.zone_code or i.zone_code == zone_code]

    def describe_images(self, zone_code: str) -> list[Image]:
        data = self.call("product", "DescribeImages", {"zoneCode": zone_code})
        items = [Image.parse(r, zone_code) for r in _as_list(data)]
        return [i for i in items if not i.zone_code or i.zone_code == zone_code]

    def describe_disk_types(self, zone_code: str) -> list[DiskType]:
        data = self.call("product", "DescribeDiskTypes", {"zoneCode": zone_code})
        items = [DiskType.parse(r, zone_code) for r in _as_list(data)]
        return [i for i in items if not i.zone_code or i.zone_code == zone_code]

    def describe_network_types(self, zone_code: str) -> list[NetworkType]:
        data = self.call("product", "DescribeNetworkTypes", {"zoneCode": zone_code})
        items = [NetworkType.parse(r, zone_code) for r in _as_list(data)]
        return [i for i in items if not i.zone_code or i.zone_code == zone_code]

    # -- ecs

    def inquiry_price_run_instances(self, spec: RunInstancesSpec) -> PriceQuote:
        return PriceQuote.parse(self.call("ecs", "InquiryPriceRunInstances", spec.body()))

    def run_instances(
        self, spec: RunInstancesSpec, *, password: str | None = None, allow_prepaid: bool = False
    ) -> list[Job]:
        """Create VM(s). Billing guard: only `PostPaid` unless `allow_prepaid=True`."""
        if spec.billing_type not in BILLING_TYPES:
            raise ValueError(f"unknown billingType {spec.billing_type!r}")
        if spec.billing_type != POSTPAID and not allow_prepaid:
            raise ValueError(
                f"refusing billingType={spec.billing_type!r}: Chamber only creates PostPaid "
                "(pay-as-you-go) VMs unless allow_prepaid=True"
            )
        if spec.auto_continue and not allow_prepaid:
            raise ValueError("refusing autoContinue=True (auto-renewal) for a Chamber VM")
        if spec.count < 1:
            raise ValueError("count must be >= 1")
        # Never retried: a lost response must not create a second VM.
        data = self.call("ecs", "RunInstances", spec.body(password), retry=False)
        return [Job.parse(j) for j in _as_list(data)]

    def describe_instances(
        self,
        *,
        zone_code: str | None = None,
        ecs_uuid: str | None = None,
        alias: str | None = None,
        page_num: int = 1,
        page_size: int = 100,
    ) -> tuple[list[Instance], int]:
        if page_num <= 0:
            raise ValueError("page_num must be >= 1")
        body: dict[str, Any] = {"pageNum": page_num, "pageSize": page_size}
        if zone_code:
            body["zoneCode"] = zone_code
        if ecs_uuid:
            body["ecsUuid"] = ecs_uuid
        if alias:
            body["aliasName"] = alias
        data = self.call("ecs", "DescribeInstances", body) or {}
        rows = [Instance.parse(r, zone_code) for r in _as_list(data.get("rows"))]
        return rows, _i(data.get("total")) or len(rows)

    def list_instances(
        self, *, zone_code: str | None = None, alias: str | None = None
    ) -> list[Instance]:
        """Every instance (all pages) of one zone, or of every zone when `zone_code` is None."""
        zones = [zone_code] if zone_code else [z.zone_code for z in self.describe_zones()]
        seen: dict[str, Instance] = {}
        for zone in zones:
            page = 1
            while True:
                rows, total = self.describe_instances(zone_code=zone, alias=alias, page_num=page)
                for row in rows:
                    seen.setdefault(row.ecs_uuid, row)
                if not rows or page * 100 >= total:
                    break
                page += 1
        return list(seen.values())

    def get_instance(self, ecs_uuid: str, zone_code: str | None = None) -> Instance | None:
        rows, _total = self.describe_instances(zone_code=zone_code, ecs_uuid=ecs_uuid)
        for row in rows:
            if row.ecs_uuid == ecs_uuid:
                return row
        return None

    def delete_instances(
        self,
        ecs_uuids: list[str],
        *,
        zone_code: str | None = None,
        delete_eip: bool = True,
        delete_ebs: bool = True,
    ) -> list[Job]:
        if not ecs_uuids:
            return []
        body: dict[str, Any] = {
            "ecsUuids": list(ecs_uuids),
            "deleteEip": delete_eip,
            "deleteEbs": delete_ebs,
        }
        if zone_code:
            body["zoneCode"] = zone_code
        return [
            Job.parse(j) for j in _as_list(self.call("ecs", "DeleteInstances", body, retry=False))
        ]

    # -- lifecycle (official SDK `StartInstances` / `StopInstances` / `RebootInstances`)

    def _lifecycle(
        self, action: str, ecs_uuids: Sequence[str], zone_code: str | None, **fields: Any
    ) -> list[Job]:
        if not ecs_uuids:
            return []
        body: dict[str, Any] = {"ecsUuids": list(ecs_uuids), **fields}
        if zone_code:
            body["zoneCode"] = zone_code
        return [Job.parse(j) for j in _as_list(self.call("ecs", action, body, retry=False))]

    def start_instances(
        self, ecs_uuids: Sequence[str], *, zone_code: str | None = None
    ) -> list[Job]:
        """`ecs/StartInstances` (a started PostPaid VM bills again)."""
        return self._lifecycle("StartInstances", ecs_uuids, zone_code)

    def stop_instances(
        self,
        ecs_uuids: Sequence[str],
        *,
        zone_code: str | None = None,
        stop_type: str = "SOFT",
        stopped_mode: str = STOP_CHARGING,
        release_eip: bool = False,
    ) -> list[Job]:
        """`ecs/StopInstances`; `STOP_CHARGING` (default) stops GPU billing while stopped."""
        stop_type = _choice("stop_type", stop_type, STOP_TYPES)
        stopped_mode = str(stopped_mode).strip().upper()
        if not stopped_mode:
            raise ValueError("stopped_mode must not be empty")
        return self._lifecycle(
            "StopInstances",
            ecs_uuids,
            zone_code,
            stopType=stop_type,
            stoppedMode=stopped_mode,
            releaseEip=bool(release_eip),
        )

    def reboot_instances(
        self, ecs_uuids: Sequence[str], *, zone_code: str | None = None, stop_type: str = "HARD"
    ) -> list[Job]:
        """`ecs/RebootInstances`."""
        stop_type = _choice("stop_type", stop_type, STOP_TYPES)
        return self._lifecycle("RebootInstances", ecs_uuids, zone_code, stopType=stop_type)

    # -- job

    def describe_jobs(self, job_uuid: str, zone_code: str | None = None) -> list[Job]:
        body: dict[str, Any] = {"jobUuid": job_uuid}
        if zone_code:
            body["zoneCode"] = zone_code
        return [Job.parse(j) for j in _as_list(self.call("job", "DescribeJobs", body))]

    # -- waits

    def wait_job(
        self,
        job_uuid: str,
        *,
        zone_code: str | None = None,
        timeout_s: float = 900.0,
        poll_s: float = 5.0,
        max_missing_polls: int = 4,
        on_poll: Callable[[Job | None], None] | None = None,
    ) -> Job:
        """Poll `DescribeJobs` until the job is done; raise if it failed, vanished or timed out."""
        deadline = self.clock() + timeout_s
        missing = 0
        last_state: tuple[Any, ...] | None = None
        while True:
            jobs = [j for j in self.describe_jobs(job_uuid, zone_code) if j.job_uuid == job_uuid]
            job = jobs[0] if jobs else None
            state = (
                None
                if job is None
                else (job.type, job.progress, job.done, job.success, job.errno, job.errmsg)
            )
            if on_poll is not None and state != last_state:
                on_poll(job)
                last_state = state
            if job is not None:
                missing = 0
                if job.done:
                    if job.success is False:
                        detail = f": {job.errmsg}" if job.errmsg else ""
                        if job.errno and job.errno != "0":
                            detail += f" (errno={job.errno})"
                        if job.extra:
                            detail += f" {json.dumps(job.extra, ensure_ascii=False)}"
                        raise BlscApiError(
                            "DescribeJobs", f"job {job_uuid} ({job.type}) failed{detail}"
                        )
                    return job
            else:
                missing += 1
                if max_missing_polls > 0 and missing >= max_missing_polls:
                    raise BlscApiError(
                        "DescribeJobs",
                        f"job {job_uuid} is no longer listed by BLSC (empty after {missing} polls)",
                    )
            if self.clock() >= deadline:
                progress = (
                    f" at progress {job.progress}" if job and job.progress is not None else ""
                )
                raise BlscTimeoutError(
                    f"BLSC job {job_uuid} not done after {timeout_s:.0f}s{progress}"
                )
            self.sleep(poll_s)

    def wait_instance_running(
        self,
        ecs_uuid: str,
        *,
        zone_code: str | None = None,
        timeout_s: float = 900.0,
        poll_s: float = 5.0,
        need_eip: bool = True,
    ) -> Instance:
        """Poll `DescribeInstances` until `Running` (and a public EIP when `need_eip`)."""
        deadline = self.clock() + timeout_s
        last: Instance | None = None
        while True:
            last = self.get_instance(ecs_uuid, zone_code)
            if last is not None and last.running and (last.eip or not need_eip):
                return last
            if last is not None and last.gone:
                raise BlscApiError("DescribeInstances", f"instance {ecs_uuid} is {last.status}")
            if self.clock() >= deadline:
                state = last.status if last else "not listed"
                raise BlscTimeoutError(
                    f"BLSC instance {ecs_uuid} not Running with an EIP after {timeout_s:.0f}s "
                    f"(status: {state})"
                )
            self.sleep(poll_s)

    def wait_instance_deleted(
        self,
        ecs_uuid: str,
        *,
        zone_code: str | None = None,
        timeout_s: float = 300.0,
        poll_s: float = 5.0,
    ) -> None:
        deadline = self.clock() + timeout_s
        while True:
            inst = self.get_instance(ecs_uuid, zone_code)
            if inst is None or inst.gone:
                return
            if self.clock() >= deadline:
                raise BlscTimeoutError(
                    f"BLSC instance {ecs_uuid} still {inst.status} {timeout_s:.0f}s after "
                    "DeleteInstances"
                )
            self.sleep(poll_s)


def _choice(name: str, value: str, allowed: Sequence[str]) -> str:
    upper = str(value).upper()
    if upper not in allowed:
        raise ValueError(f"{name} must be one of {list(allowed)}, got {value!r}")
    return upper


def _as_list(data: Any) -> list[dict[str, Any]]:
    if data is None:
        return []
    if isinstance(data, dict) and isinstance(data.get("rows"), list):
        data = data["rows"]
    if not isinstance(data, list):
        return []
    return [d for d in data if isinstance(d, dict)]


def _error_message(raw: bytes) -> str:
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return raw[:200].decode("utf-8", "replace") or "no body"
    if isinstance(obj, dict):
        return str(obj.get("message") or obj.get("msg") or obj.get("code") or "error")
    return "error"


def _unwrap(action: str, raw: bytes) -> Any:
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise BlscApiError(action, "response is not JSON") from None
    if not isinstance(obj, dict):
        raise BlscApiError(action, "response is not a JSON object")
    code = obj.get("code")
    if str(code) != "200":
        raise BlscApiError(action, str(obj.get("message") or "error"), code=code)
    return obj.get("data")


__all__ = [
    "BILLING_TYPES",
    "POSTPAID",
    "BlscApiError",
    "BlscClient",
    "BlscCredentials",
    "BlscCredentialsError",
    "BlscError",
    "BlscTimeoutError",
    "DiskType",
    "Image",
    "Instance",
    "InstanceType",
    "Job",
    "NetworkType",
    "PriceQuote",
    "RunInstancesSpec",
    "Zone",
    "canonical_request",
    "parse_endpoint",
    "sign",
    "string_to_sign",
]
