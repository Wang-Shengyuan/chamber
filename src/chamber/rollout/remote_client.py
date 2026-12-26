"""Typed calls and stable placement for rollout nodes."""

import hashlib

from chamber.rollout.transport import post_json
from chamber.rollout.v1 import PrefetchInput, PrefetchResult, RemoteError, WarmInput, WarmResult


def task_node(task, count):
    """Same selector, same node across clients, processes and sampling seeds."""
    key = task.get("task_dir") or f"{task['dataset']}\0{task['task_id']}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8]) % count


async def prefetch(
    url: str, payload: PrefetchInput, *, token: str | None, timeout_s: float = 30
) -> PrefetchResult:
    """Schedule resets without waiting for a busy slot or for completion."""
    return await _call(url, "prefetch", payload, PrefetchResult, token, timeout_s)


async def warmup(
    url: str, payload: WarmInput, *, token: str | None, timeout_s: float
) -> WarmResult:
    return await _call(url, "warmup", payload, WarmResult, token, timeout_s)


async def _call(url, route, payload, result, token, timeout_s):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        status, data = await post_json(
            url.rstrip("/") + "/v1/" + route,
            payload.model_dump(exclude_unset=True),
            headers,
            timeout_s,
        )
    except Exception as exc:
        raise RemoteError("transport", True) from exc
    if not isinstance(data, dict):
        raise RemoteError("protocol", False)
    if status != 200:
        raise RemoteError(data.get("error_kind", "protocol"), status >= 500, metadata=data)
    try:
        return result.model_validate(data)
    except ValueError:
        raise RemoteError("protocol", False) from None
