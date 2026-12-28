"""JSON and policy proxy transports, scoped to the calling loop."""

import asyncio
import errno
import json
from collections.abc import Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any

CONTEXT_LENGTH_CODES = ("context_length_exceeded", "ContextWindowExceededError")
KEEPALIVE_S = 2.0
RAW_BODY_LIMIT = 2000
#: `post(url, payload, headers, timeout_s) -> (status, body)`; the body is parsed JSON, or
#: `{"raw": text}` when it is not JSON.
PostJson = Callable[[str, Mapping[str, Any], Mapping[str, str], float], Awaitable[tuple[int, Any]]]


def _reset_by_peer(exc):
    """A racing TCP close can surface as a reset instead of an orderly EOF."""
    while exc is not None:
        if isinstance(exc, OSError) and exc.errno in (errno.ECONNRESET, errno.EPIPE):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def proxy_session(**kwargs):
    """Track actual reuse per request, including concurrent calls through one proxy."""
    from aiohttp import ClientSession, TCPConnector, TraceConfig

    trace = TraceConfig()

    async def reused(session, context, params):
        context.trace_request_ctx["reused"] = True

    trace.on_connection_reuseconn.append(reused)
    return ClientSession(
        connector=TCPConnector(keepalive_timeout=KEEPALIVE_S), trace_configs=[trace], **kwargs
    )


@asynccontextmanager
async def proxy_post(session, url, **kwargs):
    """Retry a disconnected pooled POST only before headers, on a fresh connection."""
    from aiohttp import ClientOSError, ClientSession, ServerDisconnectedError

    trace = {}
    try:
        response = await session.post(url, trace_request_ctx=trace, **kwargs)
    except (ServerDisconnectedError, ClientOSError) as exc:
        dropped = (
            isinstance(exc.message, str)
            if isinstance(exc, ServerDisconnectedError)
            else _reset_by_peer(exc)
        )
        if not trace.get("reused") or not dropped:
            raise
        async with (
            ClientSession(timeout=session.timeout) as fresh,
            fresh.post(url, **kwargs) as response,
        ):
            yield response
    else:
        async with response:
            yield response


async def post_json(
    url: str, payload: Mapping[str, Any], headers: Mapping[str, str], timeout_s: float
) -> tuple[int, Any]:
    """POST JSON and return `(status, body)` without raising on HTTP errors.

    `httpx` when installed, else `urllib` in a worker thread."""
    async with JsonHttp(timeout_s=timeout_s, headers=headers) as client:
        return await client.exchange(url, payload)


class JsonHttp:
    """Direct HTTP transport. Open and close on one loop. No redirects or proxy inheritance."""

    def __init__(self, *, timeout_s: float = 120.0, headers: Mapping[str, str] | None = None):
        self.timeout_s = timeout_s
        self.headers = dict(headers or {})
        self._client = None
        self._loop = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.aclose()

    async def exchange(self, url, payload, headers=None):
        # Phase timeouts alone allow a slow stream or a reconnect to run indefinitely.
        async with asyncio.timeout(self.timeout_s):
            return await self._exchange(url, payload, headers)

    async def _exchange(self, url, payload, headers):
        hdrs = {"Content-Type": "application/json", **self.headers, **(headers or {})}
        try:
            import httpx
        except ImportError:
            return await asyncio.to_thread(_post_urllib, url, dict(payload), hdrs, self.timeout_s)
        loop = asyncio.get_running_loop()
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout_s,
                trust_env=False,
                limits=httpx.Limits(
                    max_connections=100, max_keepalive_connections=20, keepalive_expiry=KEEPALIVE_S
                ),
            )
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("HTTP client belongs to another loop")
        # httpcore emits connect_tcp only for new sockets. Never replay a fresh
        # control-plane request, a protocol violation or a partial response body.
        connected = sent = False

        async def trace(event, info):
            nonlocal connected, sent
            if event == "connection.connect_tcp.started":
                connected = True
            elif event == "http11.send_request_headers.started":
                sent = True

        try:
            request = self._client.build_request(
                "POST", url, json=dict(payload), headers=hdrs, extensions={"trace": trace}
            )
            try:
                resp = await self._client.send(request, stream=True)
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError) as exc:
                dropped = (
                    "disconnected without sending a response" in str(exc)
                    if isinstance(exc, httpx.RemoteProtocolError)
                    else _reset_by_peer(exc)
                )
                if connected or not sent or not dropped:
                    raise
                async with httpx.AsyncClient(timeout=self.timeout_s, trust_env=False) as fresh:
                    resp = await fresh.post(url, json=dict(payload), headers=hdrs)
            else:
                try:
                    await resp.aread()
                finally:
                    await resp.aclose()
        except httpx.TimeoutException:
            raise TimeoutError("HTTP deadline exceeded") from None
        return resp.status_code, _decode(resp.text, resp.headers.get("Retry-After"))

    async def post(self, url, payload, headers=None):
        status, body = await self.exchange(url, payload, headers)
        if not 200 <= status < 300:
            raise RuntimeError(f"policy returned HTTP {status}")
        return body

    async def aclose(self):
        if self._client is not None:
            if self._loop is not asyncio.get_running_loop():
                raise RuntimeError("close the HTTP client on its owning loop")
            await self._client.aclose()
            self._client = self._loop = None


def _post_urllib(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float
) -> tuple[int, Any]:
    import urllib.error
    import urllib.request

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    req = urllib.request.Request(url, json.dumps(payload).encode(), headers, method="POST")
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)
        with opener.open(req, timeout=timeout_s) as resp:
            return resp.status, _decode(resp.read().decode(errors="replace"))
    except urllib.error.HTTPError as err:
        with err:
            text = err.read().decode(errors="replace")
        return err.code, _decode(text, err.headers.get("Retry-After"))


def _decode(text: str, retry_after: str | None = None) -> Any:
    try:
        body = json.loads(text) if text else {}
    except json.JSONDecodeError:
        body = {"raw": text[:RAW_BODY_LIMIT]}
    if retry_after and retry_after.isdecimal() and isinstance(body, dict):
        body["retry_after"] = int(retry_after)
    return body


def _is_context_length(status: int, body: Any) -> bool:
    if status != 400:
        return False
    text = json.dumps(body) if not isinstance(body, str) else body
    return any(code in text for code in CONTEXT_LENGTH_CODES)
