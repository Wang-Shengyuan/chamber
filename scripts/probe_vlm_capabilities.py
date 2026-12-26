#!/usr/bin/env python3
"""One-request capability probe per model: PNG `image_url` + one OpenAI tool.

    source /root/.chamber_vlm_secret   # exports the key + base URL; never echo it
    python scripts/probe_vlm_capabilities.py --api-key-env CHAMBER_VLM_API_KEY \
        --base-url "$CHAMBER_VLM_BASE_URL" gpt-6-astra kimi-k3 deepseek-v4.1-flash

Sends exactly one request per model (no retries) through
`OpenAICompatibleVLMBackend`, with the agents' default sampling settings, and checks
that the model calls `report_color` with the colour of a solid 32x32 PNG. Prints a
JSON report (no credentials). Honours `$CHAMBER_VLM_REQUEST_LEDGER` / `_CAP`.
"""

import argparse
import asyncio
import json
import sys
import time

from chamber.agents.backends import OpenAICompatibleVLMBackend, VLMBudgetExceededError
from chamber.agents.context import image_block, text_block
from chamber.runtime.png import encode_png

TOOL = {
    "name": "report_color",
    "description": "Report the dominant colour of the image.",
    "inputSchema": {
        "type": "object",
        "properties": {"color": {"type": "string", "enum": ["red", "green", "blue", "white"]}},
        "required": ["color"],
    },
}


def _png_b64(rgb: tuple[int, int, int], size: int = 32) -> str:
    import base64

    return base64.b64encode(encode_png(size, size, bytes(rgb) * size * size, channels=3)).decode()


async def probe(model: str, base_url: str, api_key_env: str, max_tokens: int) -> dict:
    backend = OpenAICompatibleVLMBackend(
        model, base_url=base_url, api_key_env=api_key_env, max_tokens=max_tokens, max_retries=0
    )
    messages = [
        {"role": "system", "content": "Answer by calling the provided tool."},
        {
            "role": "user",
            "content": [
                text_block("What colour is this image? Call report_color."),
                image_block(_png_b64((40, 170, 70)), 0),
            ],
        },
    ]
    started = time.monotonic()
    out: dict = {"model": model}
    try:
        resp = await backend.complete(messages, [TOOL])
    except VLMBudgetExceededError:
        raise
    except Exception as exc:  # noqa: BLE001 - the probe reports, it does not crash
        out.update(ok=False, error=f"{type(exc).__name__}: {str(exc)[:400]}")
    else:
        calls = [{"name": c.name, "arguments": c.arguments} for c in resp.tool_calls]
        colors = [c["arguments"].get("color") for c in calls if c["name"] == TOOL["name"]]
        color = colors[0] if colors else None
        out.update(
            ok=True,
            accepts_image_and_tools=True,
            tool_called=bool(calls),
            color=color,
            sees_image=color == "green",
            text=(resp.text or "")[:200],
            tool_calls=calls,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            finish_reason=resp.finish_reason,
        )
    out["latency_s"] = round(time.monotonic() - started, 2)
    out["http_requests"] = backend.n_requests
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key-env", default="CHAMBER_VLM_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args(argv)
    results = []
    for model in args.models:
        results.append(asyncio.run(probe(model, args.base_url, args.api_key_env, args.max_tokens)))
        print(json.dumps(results[-1]), flush=True)
        if "[401]" in (results[-1].get("error") or ""):
            print("HTTP 401: stopping", file=sys.stderr)
            return 2
    return 0 if any(r.get("sees_image") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
