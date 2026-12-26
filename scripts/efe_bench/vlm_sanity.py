"""VLM sanity check over the forwarded endpoint: a red|blue PNG must come back as "red, blue".

    OPENAI_API_KEY=... python vlm_sanity.py --base-url http://127.0.0.1:18080/v1 \
        --model Qwen/Qwen3.5-2B

Also measures the HTTP RTT of `GET /v1/models` (10 samples). Prints one JSON line. Stdlib only.
"""

import argparse
import base64
import json
import os
import statistics
import struct
import time
import urllib.request
import zlib


def png(width: int = 64, height: int = 32) -> bytes:
    """Left half red, right half blue."""
    row = b"".join(
        b"\x00"
        + b"".join(b"\xff\x00\x00" if x < width // 2 else b"\x00\x00\xff" for x in range(width))
        for _ in range(height)
    )

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(row))
        + chunk(b"IEND", b"")
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    key = os.environ.get("OPENAI_API_KEY", "")
    hdr = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    rtts = []
    for _ in range(10):
        t = time.time()
        urllib.request.urlopen(
            urllib.request.Request(args.base_url + "/models", headers=hdr), timeout=30
        ).read()
        rtts.append((time.time() - t) * 1000)
    img = base64.b64encode(png()).decode()
    body = {
        "model": args.model,
        "temperature": 0,
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}},
                    {
                        "type": "text",
                        "text": "Name the color of the left half and the right half of this image, "
                        "as two lowercase words separated by a comma and a space.",
                    },
                ],
            }
        ],
    }
    t = time.time()
    req = urllib.request.Request(
        args.base_url + "/chat/completions", data=json.dumps(body).encode(), headers=hdr
    )
    out = json.loads(urllib.request.urlopen(req, timeout=120).read())
    text = out["choices"][0]["message"]["content"].strip()
    print(
        json.dumps(
            {
                "reply": text,
                "ok": text.lower().rstrip(".") == "red, blue",
                "chat_sec": round(time.time() - t, 3),
                "rtt_ms": {
                    "min": round(min(rtts), 1),
                    "median": round(statistics.median(rtts), 1),
                    "max": round(max(rtts), 1),
                },
            }
        )
    )


if __name__ == "__main__":
    main()
