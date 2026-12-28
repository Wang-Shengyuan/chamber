"""Zero-dependency client and cleanup ledger for AutoDL Container Instance Pro.

Only status and snapshot are GETs, with the UUID in the query and no body.
Mutations are never retried. A lost create response can still mean a billed
instance, recoverable via the live list of chamber-* instances.
"""

import contextlib
import fcntl
import http.client
import ipaddress
import json
import os
import re
import shlex
import tempfile
import time
import urllib.parse
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_ENDPOINT = "https://api.autodl.com"
DEFAULT_BASE_IMAGE = "base-image-l2t43iu6uk"
DEFAULT_LEDGER = Path("~/.chamber/autodl_active.json")
LEDGER_ENV = "CHAMBER_AUTODL_LEDGER"
ALIAS_PREFIX = "chamber-"
GPU_SPEC_ALIASES = {
    "5090": "5090-p",
    "5090-32g": "5090-p",
    "4090-48g": "v-48g",
    "vgpu-48g": "v-48g",
    "4090d": "4090D",
    "4080-32g": "v-32g-p",
    "4080s-32g": "v-32g-p",
    "3090-48g": "v-48g-350w",
    "pro6000": "pro6000-p",
    "pro6000-96g": "pro6000-p",
    "h800": "h800",
}
_PRO = "instance/pro"
_STOPPED = {"stopped", "shutdown"}
_REDACTED = "<redacted>"
_LOGIN_SECRETS = ("root_password", "jupyter_token")


class AutodlError(RuntimeError):
    """Base class of AutoDL client and ledger errors."""


class AutodlCredentialsError(AutodlError):
    """Missing or malformed AutoDL token."""


class AutodlApiError(AutodlError):
    """Transport, envelope or response shape error. Never includes a raw response."""

    def __init__(
        self,
        action: str,
        message: str,
        *,
        code: str | None = None,
        http_status: int | None = None,
        request_id: str | None = None,
    ):
        self.action = action
        self.code = code
        self.http_status = http_status
        self.request_id = request_id
        self.api_message = message
        details = [f"HTTP {http_status}"] if http_status else []
        if code:
            details.append(f"code={code}")
        if request_id:
            details.append(f"request_id={request_id}")
        where = f" ({', '.join(details)})" if details else ""
        super().__init__(f"AutoDL {action} failed{where}: {message}")


class AutodlTimeoutError(AutodlError):
    """An instance did not reach the requested state in time."""


@dataclass(frozen=True)
class AutodlCredentials:
    token: str = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.token, str) or not re.fullmatch(r"[!-~]+", self.token):
            raise AutodlCredentialsError("expected a non-empty, single-line AUTODL_TOKEN")

    def __repr__(self) -> str:
        return f"AutodlCredentials(token={_REDACTED})"

    @classmethod
    def from_file(cls, path: Path) -> "AutodlCredentials":
        try:
            lines = Path(path).expanduser().read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            raise AutodlCredentialsError(f"cannot read AutoDL credentials file {path}") from None
        lines = [s.strip() for s in lines if s.strip() and not s.lstrip().startswith("#")]
        for line in lines:
            key, sep, value = line.removeprefix("export ").partition("=")
            if sep and key.strip() == "AUTODL_TOKEN":
                return cls(value.strip().strip("'\""))
        # A raw token can have trailing base64 padding. Do not mistake another
        # environment assignment for a credential and send it to AutoDL.
        if len(lines) == 1 and "=" not in lines[0].strip("'\"").rstrip("="):
            return cls(lines[0].strip("'\""))
        raise AutodlCredentialsError(f"{path}: expected AUTODL_TOKEN or one raw token")

    @classmethod
    def load(cls, path: Path | None = None) -> "AutodlCredentials":
        if path is not None:
            return cls.from_file(path)
        if token := os.environ.get("AUTODL_TOKEN", "").strip():
            return cls(token)
        default = Path("~/.chamber/autodl.env").expanduser()
        if default.is_file():
            return cls.from_file(default)
        raise AutodlCredentialsError(
            "set AUTODL_TOKEN, use ~/.chamber/autodl.env or pass --credentials-file"
        )


def parse_endpoint(endpoint: str | None) -> tuple[str, str, int]:
    """Require HTTPS outside loopback and never echo a malformed URL with userinfo."""
    endpoint = endpoint or DEFAULT_ENDPOINT
    if not endpoint.isprintable() or any(c.isspace() for c in endpoint):
        raise ValueError("invalid AutoDL endpoint")
    try:
        url = urllib.parse.urlsplit(endpoint if "://" in endpoint else f"https://{endpoint}")
        host, port = url.hostname, url.port
    except ValueError:
        raise ValueError("invalid AutoDL endpoint") from None
    if (
        not host
        or url.scheme not in ("https", "http")
        or url.username is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
        or port == 0
    ):
        raise ValueError("invalid AutoDL endpoint")
    if url.scheme == "http" and host != "localhost":
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            raise ValueError("AutoDL endpoint must be https:// (http only for loopback tests)")
    return url.scheme, host, port or (443 if url.scheme == "https" else 80)


def resolve_gpu_spec(spec: str) -> str:
    """Expand known model names, preserving the case of other provider IDs."""
    spec = spec.strip()
    if not spec:
        raise ValueError("GPU spec must not be empty")
    return GPU_SPEC_ALIASES.get(spec.lower(), spec)


def build_pubkey_start_command(pubkey: str, extra_command: str | None = None) -> str:
    """Install one plain OpenSSH public key. Only extra_command is executable input."""
    if not re.fullmatch(
        r"(?:ssh-(?:ed25519|rsa)|ecdsa-sha2-nistp(?:256|384|521)|"
        r"sk-(?:ssh-ed25519|ecdsa-sha2-nistp256)@openssh\.com)"
        r"[ \t]+[A-Za-z0-9+/]+={0,2}(?:[ \t]+[^\r\n\x00]*)?",
        pubkey,
    ):
        raise ValueError("expected a single-line OpenSSH public key without options")
    # Use a subshell so the key and private umask don't affect the user's command.
    command = (
        f"(umask 077 && key={shlex.quote(pubkey)} && file=/root/.ssh/authorized_keys && "
        'mkdir -p /root/.ssh && chmod 0700 /root/.ssh && touch "$file" && chmod 0600 "$file" && '
        '(grep -Fqx -- "$key" "$file" || { '
        # Separate the new key from an existing last line even if it has no trailing LF.
        '[ -z "$(tail -c 1 "$file")" ] || printf \'\\n\' >> "$file"; '
        'printf \'%s\\n\' "$key" >> "$file"; }))'
    )
    if extra_command:
        command += f" && sh -c {shlex.quote(extra_command)}"
    return command


# --------------------------------------------------------------------------- models


def _object(action: str, data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise AutodlApiError(action, "expected an object")
    return data


def _string(action: str, data: Any) -> str:
    if not isinstance(data, str) or not data.strip() or not data.isprintable():
        raise AutodlApiError(action, "expected a non-empty string")
    if _REDACTED in data:
        raise AutodlApiError(action, "refusing a sensitive identifier or status")
    return data


def _optional_text(action: str, value: Any) -> str | None:
    """Do not pass nested objects or terminal control sequences through a text field."""
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.isprintable():
        raise AutodlApiError(action, "expected a single-line text field")
    return value


def _integer(action: str, value: Any) -> int:
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool):
        raise AutodlApiError(action, "expected an integer")
    return value


@dataclass(frozen=True)
class AutodlBalance:
    assets_cny: float
    accumulate_cny: float
    voucher_balance_cny: float


@dataclass(frozen=True)
class AutodlGpuStock:
    gpu_name: str
    total_gpu_num: int
    idle_gpu_num: int


@dataclass(frozen=True)
class AutodlInstance:
    instance_uuid: str
    instance_name: str
    status: str
    region_sign: str
    gpu_name: str

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> "AutodlInstance":
        def text(key: str, fallback: str) -> str:
            return _optional_text("list", raw.get(key) or raw.get(fallback)) or ""

        return cls(
            instance_uuid=_string("list", raw.get("instance_uuid") or raw.get("uuid")),
            instance_name=text("instance_name", "name"),
            status=text("status", "instance_status"),
            region_sign=text("region_sign", "data_center"),
            gpu_name=text("snapshot_gpu_alias_name", "gpu_name"),
        )


@dataclass(frozen=True)
class AutodlSnapshot:
    """Allowlisted connection and price fields only. No raw payload or login secrets."""

    instance_uuid: str
    region_sign: str | None
    payg_price_cny: float | None
    origin_pay_price_cny: float | None
    snapshot_gpu_alias_name: str | None
    proxy_host: str | None
    ssh_port: int | None
    ssh_command: str | None

    @classmethod
    def parse(cls, instance_uuid: str, raw: dict[str, Any]) -> "AutodlSnapshot":
        def hourly(key: str) -> float | None:
            return None if raw.get(key) is None else _integer("snapshot", raw[key]) / 1000.0

        def text(key: str) -> str | None:
            value = _optional_text("snapshot", raw.get(key))
            return _redact(value, _login_secrets(raw)) if value else None

        return cls(
            instance_uuid=instance_uuid,
            region_sign=text("region_sign"),
            payg_price_cny=hourly("payg_price"),
            origin_pay_price_cny=hourly("origin_pay_price"),
            snapshot_gpu_alias_name=text("snapshot_gpu_alias_name"),
            proxy_host=text("proxy_host"),
            ssh_port=_integer("snapshot", raw["ssh_port"]) if raw.get("ssh_port") else None,
            ssh_command=text("ssh_command"),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AutodlImage:
    image_uuid: str
    name: str
    status: str
    image_size: int | None
    create_at: str | int | None

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> "AutodlImage":
        return cls(
            image_uuid=_string("image/private/list", raw.get("image_uuid")),
            name=raw.get("name") or "",
            status=raw.get("status") or "",
            image_size=raw.get("image_size"),
            create_at=raw.get("create_at"),
        )


# --------------------------------------------------------------------------- client


def _redact(text: str, secrets: Sequence[str]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, _REDACTED)
    return text


def _login_secrets(data: Any) -> tuple[str, ...]:
    if not isinstance(data, dict):
        return ()
    return tuple(data[k] for k in _LOGIN_SECRETS if isinstance(data.get(k), str) and data[k])


def _public_data(data: Any, secrets: Sequence[str]) -> Any:
    """Drop login fields and mask their values if echoed elsewhere, e.g. in ssh_command."""
    if isinstance(data, dict):
        local = (*secrets, *_login_secrets(data))
        return {k: _public_data(v, local) for k, v in data.items() if k not in _LOGIN_SECRETS}
    if isinstance(data, list):
        return [_public_data(row, secrets) for row in data]
    return _redact(data, secrets) if isinstance(data, str) else data


def _unwrap(action: str, status: int, raw: bytes, *, token: str, start_command: str = "") -> Any:
    http_error = status if not 200 <= status < 300 else None
    try:
        obj = json.loads(raw)
    except ValueError:
        raise AutodlApiError(action, "response is not JSON", http_status=http_error) from None
    if not isinstance(obj, dict):
        raise AutodlApiError(action, "response is not a JSON object", http_status=http_error)
    if http_error or obj.get("code") != "Success":
        # Neither a failed response's data nor a request containing a startup
        # script belongs in diagnostics, even when the server echoes it back.
        secrets = (token, start_command, *_login_secrets(obj), *_login_secrets(obj.get("data")))

        def detail(key: str) -> str | None:
            value = obj.get(key)
            if not isinstance(value, str | int):
                return None
            value = _redact(str(value), secrets)
            if any(k in value.lower() for k in (*_LOGIN_SECRETS, "start_command")):
                return _REDACTED
            return value[:300]

        raise AutodlApiError(
            action,
            detail("msg") or "request rejected",
            code=detail("code"),
            http_status=http_error,
            request_id=detail("request_id"),
        )
    # A short start command (e.g. "id") can also be part of a valid UUID.
    return _public_data(obj.get("data"), (token,))


class AutodlClient:
    """AutoDL Container Instance Pro. Only read-only actions can opt into retries."""

    def __init__(
        self,
        credentials: AutodlCredentials,
        *,
        endpoint: str | None = None,
        timeout_s: float = 60.0,
        read_retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if read_retries < 0 or timeout_s <= 0:
            raise ValueError("expected non-negative read_retries and positive timeout_s")
        self.credentials = credentials
        self.scheme, self.host, self.port = parse_endpoint(
            endpoint if endpoint is not None else os.environ.get("AUTODL_ENDPOINT")
        )
        self.timeout_s = timeout_s
        self.read_retries = read_retries
        self.sleep = sleep
        self.clock = clock

    def __repr__(self) -> str:
        return f"AutodlClient(credentials={self.credentials!r})"

    def _call(
        self,
        action: str,
        body: dict[str, Any] | None = None,
        *,
        query: dict[str, str] | None = None,
        read: bool = False,
    ) -> Any:
        path = f"/api/v1/dev/{action}"
        if query is not None:
            path += "?" + urllib.parse.urlencode(query)
            method, payload = "GET", None
        else:
            method, payload = "POST", json.dumps(body or {}).encode("utf-8")
        token = self.credentials.token
        headers = {"Authorization": token, "Content-Type": "application/json"}
        # http.client does not follow redirects (which could forward the token
        # or replay a billable request), and sends no body for the two GETs.
        connection = (
            http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        )
        retries = self.read_retries if read else 0
        for attempt in range(retries + 1):
            conn = connection(self.host, self.port, timeout=self.timeout_s)
            try:
                conn.request(method, path, body=payload, headers=headers)
                with conn.getresponse() as response:
                    status, raw = response.status, response.read()
            except (OSError, http.client.HTTPException):
                if attempt == retries:
                    raise AutodlApiError(action, "network error") from None
            else:
                if status < 500 or attempt == retries:
                    return _unwrap(
                        action,
                        status,
                        raw,
                        token=token,
                        start_command=(body or {}).get("start_command", ""),
                    )
            finally:
                conn.close()
            self.sleep(1.0 + attempt)

    def balance(self) -> AutodlBalance:
        action = "wallet/balance"
        data = _object(action, self._call(action, {}, read=True))
        return AutodlBalance(
            assets_cny=_integer(action, data.get("assets")) / 1000.0,
            accumulate_cny=_integer(action, data.get("accumulate")) / 1000.0,
            voucher_balance_cny=_integer(action, data.get("voucher_balance")) / 1000.0,
        )

    def gpu_stock(self, region: str) -> list[AutodlGpuStock]:
        action = "machine/region/gpu_stock"
        rows = self._call(action, {"region_sign": region}, read=True)
        if not isinstance(rows, list):
            raise AutodlApiError(action, "expected a list")
        stock = []
        for row in rows:
            for name, values in _object(action, row).items():
                counts = _object(action, values)
                stock.append(
                    AutodlGpuStock(
                        name,
                        _integer(action, counts.get("total_gpu_num")),
                        _integer(action, counts.get("idle_gpu_num")),
                    )
                )
        return stock

    def create(
        self,
        gpu_spec_uuid: str,
        *,
        req_gpu_amount: int = 1,
        expand_system_disk_by_gb: int = 0,
        image_uuid: str = DEFAULT_BASE_IMAGE,
        cuda_v_from: int = 120,
        data_center_list: Sequence[str] | None = None,
        instance_name: str | None = None,
        start_command: str | None = None,
    ) -> str:
        """Create exactly once. Check list_instances before retrying a lost response."""
        amounts = (req_gpu_amount, expand_system_disk_by_gb, cuda_v_from)
        if not all(isinstance(n, int) and not isinstance(n, bool) for n in amounts):
            raise ValueError("GPU count, disk and CUDA values must be integers")
        if req_gpu_amount < 1 or expand_system_disk_by_gb < 0 or cuda_v_from < 0:
            raise ValueError("expected at least one GPU and non-negative disk and CUDA values")
        if not image_uuid.strip():
            raise ValueError("image_uuid must not be empty")
        if isinstance(data_center_list, str) or any(
            not isinstance(region, str) or not region.strip() for region in data_center_list or ()
        ):
            raise ValueError("data_center_list must be a sequence of non-empty region signs")
        body: dict[str, Any] = {
            "req_gpu_amount": req_gpu_amount,
            "expand_system_disk_by_gb": expand_system_disk_by_gb,
            "gpu_spec_uuid": resolve_gpu_spec(gpu_spec_uuid),
            "image_uuid": image_uuid,
            "cuda_v_from": cuda_v_from,
        }
        if data_center_list:
            body["data_center_list"] = list(data_center_list)
        if instance_name:
            body["instance_name"] = instance_name
        if start_command:
            body["start_command"] = start_command
        return _string("create", self._call(f"{_PRO}/create", body))

    def status(self, instance_uuid: str) -> str:
        data = self._call(f"{_PRO}/status", query={"instance_uuid": instance_uuid}, read=True)
        return _string("status", data)

    def snapshot(self, instance_uuid: str) -> AutodlSnapshot:
        data = self._call(f"{_PRO}/snapshot", query={"instance_uuid": instance_uuid}, read=True)
        return AutodlSnapshot.parse(instance_uuid, _object("snapshot", data))

    def _pages(self, action: str, page_size: int) -> Iterator[dict[str, Any]]:
        if page_size < 1:
            raise ValueError("page_size must be >= 1")
        page, received = 1, 0
        total = last_page = None
        while True:
            body = {"page_index": page, "page_size": page_size}
            data = _object(action, self._call(action, body, read=True))
            if "list" not in data or not isinstance(data["list"], list | None):
                raise AutodlApiError(action, "expected a list or null")
            if data.get("result_total") is not None:
                total = _integer(action, data["result_total"])
            if data.get("max_page") is not None:
                last_page = _integer(action, data["max_page"])
            rows = data["list"] or []
            for row in rows:
                yield _object(action, row)
            received += len(rows)
            if total is not None and received >= total:
                return
            if not rows or (last_page is not None and page >= last_page):
                # Cleanup must not forget live UUIDs based on a truncated response.
                if total is not None and received < total:
                    raise AutodlApiError(action, "incomplete paginated list")
                return
            if total is None and last_page is None:
                return
            page += 1

    def list_instances(self, *, page_size: int = 100) -> list[AutodlInstance]:
        return [AutodlInstance.parse(row) for row in self._pages(f"{_PRO}/list", page_size)]

    def list_private_images(self, *, page_size: int = 100) -> list[AutodlImage]:
        action = f"{_PRO}/image/private/list"
        return [AutodlImage.parse(row) for row in self._pages(action, page_size)]

    def power_on(self, instance_uuid: str, *, start_command: str | None = None) -> None:
        body = {"instance_uuid": instance_uuid, "payload": "gpu"}
        if start_command:
            body["start_command"] = start_command
        self._call(f"{_PRO}/power_on", body)

    def power_off(self, instance_uuid: str) -> None:
        self._call(f"{_PRO}/power_off", {"instance_uuid": instance_uuid})

    def release(self, instance_uuid: str) -> None:
        """Release an already stopped instance. Use stop_and_release for a running one."""
        self._call(f"{_PRO}/release", {"instance_uuid": instance_uuid})

    def save_image(
        self,
        instance_uuid: str,
        image_name: str,
        *,
        stop_first: bool = False,
        timeout_s: float = 120,
        poll_s: float = 3,
    ) -> str:
        """Save a stopped instance as a private image; set stop_first=True to power off first."""
        if not image_name.strip():
            raise ValueError("image_name must not be empty")
        if stop_first:
            state = self.status(instance_uuid).lower()
            if state == "released":
                raise AutodlApiError("status", f"instance {instance_uuid} is already released")
            if state not in _STOPPED:
                if state not in {"stopping", "removing"}:
                    self.power_off(instance_uuid)
                state = self.wait_stopped(instance_uuid, timeout_s=timeout_s, poll_s=poll_s)
                if state == "released":
                    raise AutodlApiError("status", f"instance {instance_uuid} is already released")
        body = {"instance_uuid": instance_uuid, "image_name": image_name}
        action = f"{_PRO}/image/save"
        return _string(action, _object(action, self._call(action, body)).get("image_uuid"))

    def mount_nfs(self, region: str, mountable: bool | int) -> None:
        if isinstance(mountable, bool):
            mountable = 1 if mountable else -1
        if mountable not in (1, -1):
            raise ValueError("mountable must be 1 or -1")
        self._call("exclusive_nfs/mount", {"data_center": region, "mountable": mountable})

    def _wait(self, instance_uuid: str, *, running: bool, timeout_s: float, poll_s: float) -> str:
        deadline = self.clock() + timeout_s
        while True:
            state = self.status(instance_uuid).lower()
            if running:
                if state == "running":
                    return state
                if state in _STOPPED | {"failed", "removing", "released"}:
                    raise AutodlApiError("status", f"instance {instance_uuid} is {state}")
            elif state in _STOPPED or state == "released":
                return state
            remaining = deadline - self.clock()
            if remaining <= 0:
                target = "running" if running else "stopped"
                raise AutodlTimeoutError(
                    f"AutoDL instance {instance_uuid} not {target} after {timeout_s:g}s "
                    f"(status: {state})"
                )
            self.sleep(min(poll_s, remaining))

    def wait_running(self, instance_uuid: str, *, timeout_s: float = 600, poll_s: float = 5) -> str:
        return self._wait(instance_uuid, running=True, timeout_s=timeout_s, poll_s=poll_s)

    def wait_stopped(self, instance_uuid: str, *, timeout_s: float = 120, poll_s: float = 3) -> str:
        return self._wait(instance_uuid, running=False, timeout_s=timeout_s, poll_s=poll_s)

    def stop_and_release(
        self, instance_uuid: str, timeout_s: float = 120, *, poll_s: float = 3
    ) -> None:
        """Do not release until shutdown is confirmed, or re-release a gone instance."""
        state = self.status(instance_uuid).lower()
        if state not in _STOPPED and state != "released":
            if state not in {"stopping", "removing"}:
                self.power_off(instance_uuid)
            state = self._wait(instance_uuid, running=False, timeout_s=timeout_s, poll_s=poll_s)
        if state != "released":
            self.release(instance_uuid)


# --------------------------------------------------------------------------- ledger


class AutodlLedger:
    """Unreleased Chamber instances, keyed by UUID because names can be reused."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or os.environ.get(LEDGER_ENV) or DEFAULT_LEDGER).expanduser()

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Lock a stable sibling. The ledger inode changes with every replace.
            with self.path.with_name(self.path.name + ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
        except OSError as exc:
            raise AutodlError(f"cannot access AutoDL ledger {self.path}: {exc.strerror}") from None

    def _read(self) -> list[dict[str, str]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except ValueError:
            raise AutodlError(f"unreadable AutoDL ledger {self.path}") from None
        entries = data.get("instances") if isinstance(data, dict) else None
        if not isinstance(entries, list) or not all(
            isinstance(e, dict)
            and isinstance(e.get("instance_uuid"), str)
            and e["instance_uuid"]
            and isinstance(e.get("alias"), str)
            and e["alias"].startswith(ALIAS_PREFIX)
            for e in entries
        ):
            raise AutodlError(f"invalid AutoDL ledger {self.path}")
        return entries

    def _write(self, entries: list[dict[str, str]]) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"instances": entries}, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    def entries(self) -> list[dict[str, str]]:
        with self._locked():
            return self._read()

    def upsert(self, alias: str, *, instance_uuid: str) -> None:
        if not alias.startswith(ALIAS_PREFIX) or not instance_uuid:
            raise AutodlError("expected a chamber-* name and a non-empty AutoDL instance UUID")
        with self._locked():
            entries = [e for e in self._read() if e["instance_uuid"] != instance_uuid]
            entries.append({"alias": alias, "instance_uuid": instance_uuid})
            self._write(entries)

    def remove(self, instance_uuid: str) -> None:
        with self._locked():
            entries = self._read()
            kept = [e for e in entries if e["instance_uuid"] != instance_uuid]
            if len(kept) != len(entries):
                self._write(kept)


# --------------------------------------------------------------------------- cleanup


@dataclass
class CleanupItem:
    alias: str
    instance_uuid: str
    status: str
    source: str  # "ledger" | "ledger+api" | "api"
    action: str = "release"  # "release" | "forget"
    error: str | None = None


def cleanup_candidates(
    client: AutodlClient, ledger: AutodlLedger, *, ledger_only: bool = False
) -> list[CleanupItem]:
    """Preview stale ledger entries and live chamber-* instances. Never match by name alone."""
    entries = ledger.entries()
    live = {i.instance_uuid: i for i in client.list_instances()}
    items = []
    for entry in entries:
        uuid = entry["instance_uuid"]
        inst = live.pop(uuid, None)
        if inst is None or inst.status.lower() == "released":
            status = inst.status if inst else "not found"
            items.append(CleanupItem(entry["alias"], uuid, status, "ledger", action="forget"))
        elif inst.instance_name.startswith(ALIAS_PREFIX):
            items.append(CleanupItem(inst.instance_name, uuid, inst.status, "ledger+api"))
    if not ledger_only:
        for inst in live.values():
            if inst.instance_name.startswith(ALIAS_PREFIX) and inst.status.lower() != "released":
                items.append(
                    CleanupItem(inst.instance_name, inst.instance_uuid, inst.status, "api")
                )
    return items


def cleanup(
    client: AutodlClient,
    ledger: AutodlLedger,
    items: list[CleanupItem],
    *,
    timeout_s: float = 120,
    poll_s: float = 3,
) -> list[CleanupItem]:
    """Apply a preview, retaining failed entries so a later cleanup can retry."""
    for item in items:
        try:
            if not item.alias.startswith(ALIAS_PREFIX) or item.action not in {"release", "forget"}:
                raise AutodlError(f"refusing unsafe cleanup of {item.instance_uuid}")
            if item.action == "release":
                client.stop_and_release(item.instance_uuid, timeout_s=timeout_s, poll_s=poll_s)
            ledger.remove(item.instance_uuid)
            item.error = None
        except AutodlError as exc:
            item.error = str(exc)
    return items


__all__ = [
    "ALIAS_PREFIX",
    "DEFAULT_BASE_IMAGE",
    "DEFAULT_ENDPOINT",
    "GPU_SPEC_ALIASES",
    "AutodlApiError",
    "AutodlBalance",
    "AutodlClient",
    "AutodlCredentials",
    "AutodlCredentialsError",
    "AutodlError",
    "AutodlGpuStock",
    "AutodlImage",
    "AutodlInstance",
    "AutodlLedger",
    "AutodlSnapshot",
    "AutodlTimeoutError",
    "CleanupItem",
    "build_pubkey_start_command",
    "cleanup",
    "cleanup_candidates",
    "parse_endpoint",
    "resolve_gpu_spec",
]
