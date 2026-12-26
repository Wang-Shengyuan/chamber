"""`chamber_session`: the agent-side client of a warm Chamber world (stdlib only).

`chamber.rollout.session_bridge` copies this file into every physical-coding episode's
fresh workspace (on `PYTHONPATH`), so the coding agent's scripts drive the warm simulator
the episode checked out::

    import chamber_session

    s = chamber_session.connect()          # CHAMBER_SESSION_URL / CHAMBER_SESSION_TOKEN
    info = s.state()                       # instruction, proprio, action_dim/low/high, step, ...
    s.render()                             # camera PNGs -> renders/, and inline images for the VLM
    out = s.step([0.1, 0, 0, 0, 0, 0, -1]) # one action (or a list of actions: a chunk)
    s.step_chunk(actions)                 # one call, last executed frame only
    s.reset()                              # back to this episode's seed, in milliseconds
    s.save_trajectory(actions)             # the submission: replayed from the seed, then graded

`render(inline=True)` prints each frame as mini-swe-agent's multimodal tag
(`<MSWEA_MULTIMODAL_CONTENT><CONTENT_TYPE>image_url</CONTENT_TYPE>data:image/png;base64,...`)
so the harness' `multimodal_regex` hands the rendered views to the VLM as `image_url` parts.

CLI commands include `python -m chamber_session step_chunk '[[...], [...]]'`,
`state`, `render [camera]`, `reset`, `step '<json>'` and `submit ['<json>']`.

Imports nothing outside the standard library (it runs in whatever Python the agent uses).
"""

import base64
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

URL_ENV = "CHAMBER_SESSION_URL"
TOKEN_ENV = "CHAMBER_SESSION_TOKEN"
MULTIMODAL_TAG = (
    "<MSWEA_MULTIMODAL_CONTENT><CONTENT_TYPE>image_url</CONTENT_TYPE>"
    "{url}</MSWEA_MULTIMODAL_CONTENT>"
)


class SessionError(RuntimeError):
    """The world refused a request (bad action, locked after submit, ...)."""


class Session:
    """One episode's warm world, over the bridge's loopback HTTP API."""

    def __init__(self, url: str, token: str, timeout: float = 600.0) -> None:
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _call(self, method: str, path: str, payload: Any = None) -> Any:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as err:
            body = err.read().decode(errors="replace")
            try:
                message = json.loads(body).get("error", body)
            except (json.JSONDecodeError, AttributeError):
                message = body
            raise SessionError(f"HTTP {err.code}: {message}") from None

    def state(self) -> dict[str, Any]:
        """The current observation summary (no images: see `render`)."""
        return self._call("GET", "/state")

    def snapshot(self, camera: str | None = None) -> dict[str, Any]:
        """State with aligned HxW float32 Z depth (meters, OpenCV axes).

        Depth values support [row, column] indexing with or without NumPy.
        Match snapshot_id against render() before combining separate requests.
        """
        reply = self._call("POST", "/snapshot", {"camera": camera})
        for name, blob in reply["depths"].items():
            data = base64.b64decode(blob["data"])
            try:
                import numpy as np
            except ImportError:
                depth = memoryview(data).cast("f", shape=blob["shape"])
            else:
                depth = np.frombuffer(data, dtype=np.float32).reshape(blob["shape"])
            reply["depths"][name] = depth
        return reply

    def render(self, camera: str | None = None, inline: bool = True) -> list[dict[str, Any]]:
        """Camera PNGs of the current state, saved under `renders/`.

        With `inline`, each frame is also printed as a multimodal tag, so the agent (the
        VLM) sees it in its next observation. Returns `[{camera, path, data_url}, ...]`."""
        reply = self._call("POST", "/render", {"camera": camera})
        images = []
        for image in reply.get("images", []):
            url = "data:image/png;base64," + image["png_base64"]
            images.append(
                {
                    "camera": image["camera"],
                    "path": image["path"],
                    "data_url": url,
                    "snapshot_id": reply.get("snapshot_id"),
                }
            )
            if inline:
                print(f"[{image['camera']} @ step {reply.get('step')}] {image['path']}")
                print(MULTIMODAL_TAG.format(url=url))
        sys.stdout.flush()
        return images

    def step(self, action: Any) -> dict[str, Any]:
        """Execute one action (a list of numbers) or a chunk (a list of such lists)."""
        return self._call("POST", "/step", {"action": action})

    def step_chunk(self, actions: Any) -> dict[str, Any]:
        """Execute a sequence, observing the last applied action."""
        return self._call("POST", "/step_chunk", {"actions": actions})

    def reset(self) -> dict[str, Any]:
        """Back to this episode's seed; the executed-action buffer is cleared."""
        return self._call("POST", "/reset", {})

    def save_trajectory(self, actions: Any = None) -> dict[str, Any]:
        """Submit: `actions` replayed from the seed (default: the actions executed since the
        last reset). The world is locked afterwards and graded once the agent exits."""
        return self._call("POST", "/submit", {"actions": actions})

    submit = save_trajectory


def connect(url: str | None = None, token: str | None = None, timeout: float = 600.0) -> Session:
    """The episode's session (`CHAMBER_SESSION_URL` / `CHAMBER_SESSION_TOKEN` by default)."""
    url = url or os.environ.get(URL_ENV)
    token = token or os.environ.get(TOKEN_ENV)
    if not url or not token:
        raise SessionError(f"set {URL_ENV} and {TOKEN_ENV} (the episode's bridge)")
    return Session(url, token, timeout)


def decode_png(data_url: str) -> bytes:
    """PNG bytes of a `data:image/png;base64,...` URL."""
    return base64.b64decode(data_url.split(",", 1)[1])


def _main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    s = connect()
    op, args = argv[0], argv[1:]
    if op == "state":
        out: Any = s.state()
    elif op == "render":
        s.render(args[0] if args else None, inline=True)
        return 0
    elif op == "reset":
        out = s.reset()
    elif op == "step_chunk":
        out = s.step_chunk(json.loads(args[0]))
    elif op == "step":
        out = s.step(json.loads(args[0]))
    elif op in ("submit", "save_trajectory"):
        out = s.save_trajectory(json.loads(args[0]) if args else None)
    else:
        print(f"unknown command {op!r}", file=sys.stderr)
        return 2
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
