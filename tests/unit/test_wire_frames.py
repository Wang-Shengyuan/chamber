"""The sync worker and async host must enforce identical framing limits."""

import asyncio
import io
import json
import struct

import numpy as np
import pytest

from chamber.rollout import wire


def _read_async(data):
    async def read():
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()
        return await wire.read_frame(reader)

    return asyncio.run(read())


def _read_sync(data):
    return wire.read_frame_sync(io.BytesIO(data))


@pytest.mark.parametrize("read", [_read_sync, _read_async])
@pytest.mark.parametrize(
    "header",
    [
        [],
        {"_blobs": None},
        {"_blobs": {}},
        {"_blobs": "12"},
        {"_blobs": [1, -1]},
        {"_blobs": [True]},
        {"_blobs": [1.0]},
        {"_blobs": ["1"]},
        {"_blobs": [wire.MAX_PAYLOAD + 1]},
        {"_blobs": [1, wire.MAX_PAYLOAD]},
    ],
)
def test_invalid_lengths_rejected_before_first_payload_read(read, header):
    # No body: a premature read would raise EOF instead of a validation error.
    data = json.dumps(header).encode()
    with pytest.raises(ValueError, match="frame"):
        read(struct.pack(">I", len(data)) + data)


@pytest.mark.parametrize("read", [_read_sync, _read_async])
def test_multicamera_rgbd_round_trip_at_payload_limit(read, monkeypatch):
    images = np.full((2, 720, 1280, 3), 123, np.uint8)
    depths = np.full(images.shape[:-1], 1.25, np.float32)
    message = {"rgb": images, "depth": depths, "empty": b""}
    monkeypatch.setattr(wire, "MAX_PAYLOAD", images.nbytes + depths.nbytes)
    frame = wire.pack_frame(message)
    result = read(frame)
    for key in ("rgb", "depth"):
        np.testing.assert_array_equal(message[key], result[key], strict=True)
    assert result["empty"] == b""
    with pytest.raises(ValueError, match="payload"):
        wire.pack_frame(dict(message, extra=b"x"))
    with pytest.raises(EOFError):
        read(frame[:-1])
    monkeypatch.setattr(wire, "MAX_HEADER", 10)
    with pytest.raises(ValueError, match="header"):
        read(frame)
    with pytest.raises(ValueError, match="header"):
        wire.pack_frame({"instruction": "too long"})
