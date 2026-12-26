#!/usr/bin/env python3
"""Replay a recorded action sequence as a policy server (dev / live tests of `--agent policy`).

Serves `solution/demo_actions.json`-style files (`{"actions": [[...], ...]}`) in chunks:

    python scripts/replay_policy_server.py \\
        --actions tests/fixtures/replay/demo_actions.json \\
        --protocol http --port 8711 --chunk 10 [--api-key-env KEY_ENV] [--fake-wam]

* `http`: `POST /` with Chamber's `chamber.policy/1` body; replies `actions[step:step+chunk]`
  (empty once the demo is exhausted, which ends the agent's loop).
* `openpi`: OpenPI WebSocket protocol (msgpack-numpy, stdlib codec); the n-th `infer` gets the
  n-th chunk.

`--fake-wam` returns the request's first camera image as a "predicted frame" so the WAM
artifact path can be exercised. It is a replay, not a policy: it ignores observations.
"""

import argparse
import asyncio
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def _chunk(actions: list, start: int, size: int) -> list:
    return actions[start : start + size]


def serve_http(actions: list, args: argparse.Namespace, api_key: str | None) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            if api_key and self.headers.get("Authorization") != f"Bearer {api_key}":
                self.send_response(401)
                self.end_headers()
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply: dict = {
                "actions": _chunk(actions, int(body.get("step", 0)), args.chunk),
                "metadata": {"replay": True, "chunk_index": body.get("chunk_index")},
            }
            if args.fake_wam:
                images = body.get("observation", {}).get("images") or {}
                first = next(iter(images.values()), None)
                if first:
                    reply["predicted_frames"] = [first]
                    reply["predicted_rollout"] = {"kind": "replay-echo", "horizon": 1}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"REPLAY_POLICY_READY http port={server.server_address[1]}", flush=True)
    server.serve_forever()


def serve_openpi(actions: list, args: argparse.Namespace, api_key: str | None) -> None:
    from websockets.asyncio.server import serve

    from chamber.agents.msgpack_lite import NDArray, packb, unpackb

    async def handler(ws) -> None:
        if api_key and ws.request.headers.get("Authorization") != f"Api-Key {api_key}":
            await ws.close(4001, "bad api key")
            return
        await ws.send(packb({"server": "chamber-replay"}, builtin=True))
        calls = 0
        async for message in ws:
            obs = unpackb(message, builtin=True)
            chunk = _chunk(actions, calls * args.chunk, args.chunk)
            calls += 1
            dim = len(actions[0])
            flat = [float(v) for a in chunk for v in a]
            arr = NDArray.from_values(flat, "<f4") if flat else NDArray(b"", "<f4", (0,))
            arr = NDArray(arr.data, "<f4", (len(chunk), dim))
            state = obs.get("observation/state")
            await ws.send(
                packb(
                    {
                        "actions": arr,
                        "server_timing": {"replay": True},
                        "state_dim": len(state.tolist()) if isinstance(state, NDArray) else None,
                        "image_shape": list(obs["observation/image"].shape)
                        if isinstance(obs.get("observation/image"), NDArray)
                        else None,
                    },
                    builtin=True,
                )
            )

    async def main() -> None:
        async with serve(handler, "127.0.0.1", args.port, max_size=None) as server:
            port = server.sockets[0].getsockname()[1]
            print(f"REPLAY_POLICY_READY openpi port={port}", flush=True)
            await asyncio.Future()

    asyncio.run(main())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actions", required=True, type=Path)
    parser.add_argument("--protocol", choices=["http", "openpi"], default="http")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--fake-wam", action="store_true")
    args = parser.parse_args()
    actions = json.loads(args.actions.read_text())["actions"]
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    (serve_http if args.protocol == "http" else serve_openpi)(actions, args, api_key)


if __name__ == "__main__":
    main()
