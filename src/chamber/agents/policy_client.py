"""Host-side policy clients for `PolicyServerAgent` (Mode 1: the policy runs outside the sandbox).

Two protocols, one interface (`reset()`, `infer(request) -> PolicyResponse`):

* `http`: `POST <url>` with JSON (`chamber.policy/1`)::

      {"protocol": "chamber.policy/1", "type": "infer", "instruction": str,
       "action_space": id, "proprio_layout": id | null, "policy_family": str,
       "chunk_index": int, "step": int, "observation": {...}}

  Images in `observation` are base64 PNG strings. The reply is
  `{"actions": [[...], ...], "predicted_frames"?: [b64 png, ...],
  "predicted_rollout"?: any, "metadata"?: {...}}`. An API key (read from a
  host env var, never sent into the sandbox) goes in `Authorization: Bearer`.
* `openpi`: OpenPI's WebSocket policy server protocol (`openpi_client.
  WebsocketClientPolicy`, also spoken by OpenPI-compatible servers): on
  connect the server sends its metadata; each `infer` sends one packed
  observation dict and receives a dict with `actions` (an `[H, D]` array).
  msgpack + `msgpack_numpy` arrays by default, or JSON (`codec="json"`).
  The API key goes in `Authorization: Api-Key <key>` like `openpi_client`.
"""

import asyncio
import base64
import contextlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from chamber.agents.msgpack_lite import NDArray, packb, unpackb
from chamber.agents.policy_io import PolicyImage

PROTOCOL_ID = "chamber.policy/1"


class PolicyClientError(RuntimeError):
    pass


@dataclass
class PolicyRequest:
    observation: dict[str, Any]
    instruction: str
    action_space: str
    policy_family: str
    proprio_layout: str | None = None
    chunk_index: int = 0
    step: int = 0


@dataclass
class PolicyResponse:
    actions: list[list[float]]
    predicted_frames: list[str] = field(default_factory=list)  # base64 PNGs (WAM, untrusted)
    predicted_rollout: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0

    @classmethod
    def from_payload(cls, payload: Any, latency_ms: float = 0.0) -> "PolicyResponse":
        if not isinstance(payload, dict) or "actions" not in payload:
            raise PolicyClientError(f"policy reply has no 'actions': {str(payload)[:200]}")
        actions = payload["actions"]
        if isinstance(actions, NDArray):
            actions = actions.tolist()
        if actions and not isinstance(actions[0], list | tuple):
            actions = [actions]  # A single action vector.
        frames = payload.get("predicted_frames") or []
        if not isinstance(frames, list) or not all(isinstance(f, str) for f in frames):
            raise PolicyClientError("predicted_frames must be a list of base64 PNG strings")
        metadata = {
            k: _plain(v)
            for k, v in payload.items()
            if k not in {"actions", "predicted_frames", "predicted_rollout"}
        }
        if isinstance(payload.get("metadata"), dict):
            metadata = {**metadata, **_plain(payload["metadata"])}
            metadata.pop("metadata", None)
        return cls(
            actions=[list(a) for a in actions],
            predicted_frames=list(frames),
            predicted_rollout=_plain(payload.get("predicted_rollout")),
            metadata=metadata,
            latency_ms=latency_ms,
        )


def _plain(value: Any) -> Any:
    """JSON-safe copy (arrays -> lists, bytes -> length marker)."""
    if isinstance(value, NDArray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return value


def api_key_from_env(name: str | None) -> str | None:
    if not name:
        return None
    value = os.environ.get(name)
    if not value:
        raise PolicyClientError(f"policy API key env var ${name} is not set on the host")
    return value


class PolicyClient(Protocol):
    protocol: str

    async def reset(self) -> None: ...

    async def infer(self, request: PolicyRequest) -> PolicyResponse: ...

    async def close(self) -> None: ...


# --------------------------------------------------------------------------- http


def _json_observation(obs: dict[str, Any]) -> Any:
    def conv(value: Any) -> Any:
        if isinstance(value, PolicyImage):
            return value.to_png_b64()
        if isinstance(value, dict):
            return {k: conv(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [conv(v) for v in value]
        return value

    return conv(obs)


class HttpPolicyClient:
    protocol = "http"

    def __init__(
        self,
        url: str,
        *,
        api_key_env: str | None = None,
        timeout_sec: float = 120.0,
        headers: dict[str, str] | None = None,
        api_key: str | None = None,
        reset_url: str | None = None,
    ) -> None:
        if not url.startswith(("http://", "https://")):
            raise PolicyClientError(f"http policy URL must be http(s)://, got {url!r}")
        self.url = url
        self.timeout_sec = float(timeout_sec)
        # `api_key` is for in-process callers (Mode 2's managed token); the CLI path
        # only ever names a host env var.
        self._api_key = api_key or api_key_from_env(api_key_env)
        self._headers = dict(headers or {})
        self.reset_url = reset_url
        self.n_requests = 0

    async def reset(self) -> None:
        if self.reset_url:
            await asyncio.to_thread(
                self._post, {"protocol": PROTOCOL_ID, "type": "reset"}, self.reset_url
            )

    def _post(self, body: dict[str, Any], url: str | None = None) -> Any:
        data = json.dumps(body).encode()
        req = urllib.request.Request(url or self.url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        for key, value in self._headers.items():
            req.add_header(key, value)
        if self._api_key:
            req.add_header("Authorization", f"Bearer {self._api_key}")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read() or b"null")
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:500].decode(errors="replace")
            raise PolicyClientError(f"policy server HTTP {exc.code}: {detail}") from None
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise PolicyClientError(f"policy server {self.url} failed: {exc}") from exc

    async def infer(self, request: PolicyRequest) -> PolicyResponse:
        body = {
            "protocol": PROTOCOL_ID,
            "type": "infer",
            "instruction": request.instruction,
            "action_space": request.action_space,
            "proprio_layout": request.proprio_layout,
            "policy_family": request.policy_family,
            "chunk_index": request.chunk_index,
            "step": request.step,
            "observation": _json_observation(request.observation),
        }
        started = time.perf_counter()
        payload = await asyncio.to_thread(self._post, body)
        self.n_requests += 1
        return PolicyResponse.from_payload(payload, (time.perf_counter() - started) * 1000)

    async def close(self) -> None:
        return None


# --------------------------------------------------------------------------- openpi


def openpi_observation(obs: dict[str, Any]) -> dict[str, Any]:
    """Policy observation -> OpenPI msgpack payload (images and vectors as ndarrays)."""

    def conv(value: Any) -> Any:
        if isinstance(value, PolicyImage):
            return NDArray(value.pixels, "|u1", value.shape)
        if isinstance(value, dict):
            return {k: conv(v) for k, v in value.items()}
        if (
            isinstance(value, list | tuple)
            and value
            and all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)
        ):
            return NDArray.from_values([float(v) for v in value], "<f8")
        return value

    return conv(obs)


class OpenPIPolicyClient:
    """OpenPI WebSocket client (`ws://host:port`), msgpack-numpy or JSON frames."""

    protocol = "openpi"

    def __init__(
        self,
        url: str,
        *,
        api_key_env: str | None = None,
        timeout_sec: float = 120.0,
        codec: str = "msgpack",
        reset_message: Any = None,
        connect_timeout_sec: float = 30.0,
        api_key: str | None = None,
    ) -> None:
        if not url.startswith(("ws://", "wss://")):
            raise PolicyClientError(f"openpi policy URL must be ws(s)://, got {url!r}")
        if codec not in {"msgpack", "json"}:
            raise PolicyClientError("codec must be 'msgpack' or 'json'")
        self.url = url
        self.timeout_sec = float(timeout_sec)
        self.connect_timeout_sec = float(connect_timeout_sec)
        self.codec = codec
        self.reset_message = reset_message
        self._api_key = api_key or api_key_from_env(api_key_env)
        self._ws: Any = None
        self.server_metadata: Any = None
        self.n_requests = 0

    def _encode(self, payload: Any) -> bytes | str:
        if self.codec == "json":
            return json.dumps(_json_observation(payload))
        return packb(payload)

    def _decode(self, message: bytes | str) -> Any:
        if isinstance(message, str):
            if self.codec == "json":
                try:
                    return json.loads(message)
                except json.JSONDecodeError:
                    pass
            # OpenPI's server sends errors (tracebacks) as text frames.
            raise PolicyClientError(f"policy server error: {message[:1000]}")
        if self.codec == "json":
            return json.loads(message)
        return unpackb(message)

    async def _connect(self) -> Any:
        if self._ws is not None:
            return self._ws
        try:
            from websockets.asyncio.client import connect
        except ImportError as exc:  # pragma: no cover - websockets ships with Harbor
            raise PolicyClientError(
                "the openpi protocol needs the `websockets` package on the host"
            ) from exc
        headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
        try:
            self._ws = await asyncio.wait_for(
                connect(
                    self.url,
                    additional_headers=headers,
                    max_size=None,
                    compression=None,
                    proxy=None,
                ),
                timeout=self.connect_timeout_sec,
            )
            self.server_metadata = _plain(
                self._decode(await asyncio.wait_for(self._ws.recv(), self.timeout_sec))
            )
        except PolicyClientError:
            raise
        except Exception as exc:  # noqa: BLE001 - any transport failure
            raise PolicyClientError(f"cannot connect to openpi server {self.url}: {exc}") from exc
        return self._ws

    async def _roundtrip(self, payload: Any) -> Any:
        ws = await self._connect()
        try:
            await ws.send(self._encode(payload))
            return self._decode(await asyncio.wait_for(ws.recv(), self.timeout_sec))
        except PolicyClientError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise PolicyClientError(f"openpi server {self.url} failed: {exc}") from exc

    async def reset(self) -> None:
        await self._connect()
        if self.reset_message is not None:
            await self._roundtrip(self.reset_message)

    async def infer(self, request: PolicyRequest) -> PolicyResponse:
        started = time.perf_counter()
        payload = await self._roundtrip(openpi_observation(request.observation))
        self.n_requests += 1
        return PolicyResponse.from_payload(payload, (time.perf_counter() - started) * 1000)

    async def close(self) -> None:
        if self._ws is not None:
            ws, self._ws = self._ws, None
            with contextlib.suppress(Exception):
                await ws.close()


def make_policy_client(protocol: str, url: str, **kwargs: Any) -> PolicyClient:
    if protocol == "http":
        return HttpPolicyClient(url, **kwargs)
    if protocol == "openpi":
        return OpenPIPolicyClient(url, **kwargs)
    raise PolicyClientError(f"unknown policy protocol {protocol!r}; use 'http' or 'openpi'")


def decode_frame(frame_b64: str) -> bytes:
    """Validated PNG bytes of a predicted frame (raises PolicyClientError)."""
    try:
        raw = base64.b64decode(frame_b64, validate=True)
    except (ValueError, TypeError) as exc:
        raise PolicyClientError(f"predicted frame is not base64: {exc}") from None
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise PolicyClientError("predicted frame is not a PNG")
    return raw


__all__ = [
    "PROTOCOL_ID",
    "HttpPolicyClient",
    "OpenPIPolicyClient",
    "PolicyClient",
    "PolicyClientError",
    "PolicyRequest",
    "PolicyResponse",
    "api_key_from_env",
    "decode_frame",
    "make_policy_client",
    "openpi_observation",
]
