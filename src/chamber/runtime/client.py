"""Typed Python client for the loopback world server (stdlib `urllib`, no proxies)."""

import json
import time
import urllib.error
import urllib.request
from typing import Any

from chamber.sdk.world import (
    WORLD_HOST,
    Action,
    EpisodeRecord,
    FinishAck,
    Observation,
    ObserveRequest,
    WorldSpec,
    resolve_world_port,
)


class WorldClientError(RuntimeError):
    def __init__(self, status: int | None, message: str, payload: Any = None) -> None:
        super().__init__(f"[{status}] {message}" if status else message)
        self.status = status
        self.payload = payload


class WorldClient:
    def __init__(
        self,
        port: int | None = None,
        *,
        host: str = WORLD_HOST,
        base_url: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = (base_url or f"http://{host}:{resolve_world_port(port)}").rstrip("/")
        self.timeout_s = timeout_s
        # Never route loopback traffic through an http_proxy from the environment.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, method: str, path: str, body: Any = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base_url + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read() or b"null")
        except urllib.error.HTTPError as exc:
            try:
                payload = json.loads(exc.read() or b"null")
            except json.JSONDecodeError:
                payload = None
            message = payload.get("error", exc.reason) if isinstance(payload, dict) else exc.reason
            raise WorldClientError(exc.code, str(message), payload) from None
        except (urllib.error.URLError, OSError) as exc:
            raise WorldClientError(
                None, f"World server unreachable at {self.base_url}: {exc}"
            ) from exc

    def wait_ready(self, timeout_s: float = 30.0, interval_s: float = 0.05) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                return self.health()
            except WorldClientError as exc:
                if exc.status is not None or time.monotonic() >= deadline:
                    raise
            time.sleep(interval_s)

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def spec(self) -> WorldSpec:
        return WorldSpec.model_validate(self._request("GET", "/spec"))

    def observe(self, cameras: list[str] | None = None, include_depth: bool = False) -> Observation:
        req = ObserveRequest(cameras=cameras, include_depth=include_depth)
        return Observation.model_validate(self._request("POST", "/observe", req.model_dump()))

    def act(
        self, tool: str, args: dict[str, Any] | None = None, hold_seconds: float | None = None
    ) -> Observation:
        action = Action(tool=tool, args=args or {}, hold_seconds=hold_seconds)
        return self.act_action(action)

    def act_action(self, action: Action) -> Observation:
        payload = action.model_dump(exclude_none=True)
        return Observation.model_validate(self._request("POST", "/act", payload))

    def hold(self, seconds: float) -> Observation:
        return Observation.model_validate(self._request("POST", "/hold", {"seconds": seconds}))

    def reset(self, seed: int | None = None) -> Observation:
        return Observation.model_validate(self._request("POST", "/reset", {"seed": seed}))

    def finish(self) -> EpisodeRecord | FinishAck:
        payload = self._request("POST", "/finish", {})
        if "metrics" in payload:
            return EpisodeRecord.model_validate(payload)
        return FinishAck.model_validate(payload)


__all__ = ["WorldClient", "WorldClientError"]
