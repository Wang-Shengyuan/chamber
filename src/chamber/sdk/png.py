"""Minimal pure-Python PNG encoder (8-bit RGB / RGBA / grayscale), stdlib only."""

import struct
import zlib

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_COLOR_TYPES = {1: 0, 3: 2, 4: 6}


def _chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def encode_png(width: int, height: int, pixels: bytes, channels: int = 3) -> bytes:
    """Encode row-major `pixels` (`width * height * channels` bytes) as PNG."""
    if channels not in _COLOR_TYPES:
        raise ValueError(f"Unsupported channel count: {channels}")
    stride = width * channels
    if len(pixels) != stride * height:
        raise ValueError(f"Expected {stride * height} bytes, got {len(pixels)}")
    raw = b"".join(b"\x00" + pixels[y * stride : (y + 1) * stride] for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, _COLOR_TYPES[channels], 0, 0, 0)
    return (
        PNG_MAGIC
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, 6))
        + _chunk(b"IEND", b"")
    )


def decode_png_header(data: bytes) -> tuple[int, int, int]:
    """Validate PNG structure and CRCs; return `(width, height, channels)`."""
    if not data.startswith(PNG_MAGIC):
        raise ValueError("Not a PNG (bad magic)")
    pos, width, height, channels, idat = len(PNG_MAGIC), 0, 0, 0, b""
    seen_end = False
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])
        if zlib.crc32(kind + body) & 0xFFFFFFFF != crc:
            raise ValueError(f"Bad CRC in {kind!r} chunk")
        if kind == b"IHDR":
            width, height, _depth, color_type = struct.unpack(">IIBB", body[:10])
            channels = {v: k for k, v in _COLOR_TYPES.items()}[color_type]
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            seen_end = True
            break
        pos += 12 + length
    if not seen_end or not width:
        raise ValueError("Truncated PNG")
    if len(zlib.decompress(idat)) != height * (1 + width * channels):
        raise ValueError("PNG pixel data size mismatch")
    return width, height, channels


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def decode_png(data: bytes) -> tuple[int, int, int, bytes]:
    """Decode an 8-bit non-interlaced PNG; return `(width, height, channels, pixels)`.

    Supports all five scanline filters, so it reads any 8-bit gray/RGB/RGBA
    PNG, not only the ones `encode_png` writes.
    """
    width, height, channels = decode_png_header(data)
    pos, idat = len(PNG_MAGIC), b""
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        if kind == b"IHDR" and data[pos + 8 + 8] != 8:
            raise ValueError("Only 8-bit PNGs are supported")
        if kind == b"IHDR" and data[pos + 8 + 12] != 0:
            raise ValueError("Interlaced PNGs are not supported")
        if kind == b"IDAT":
            idat += data[pos + 8 : pos + 8 + length]
        pos += 12 + length
    raw = zlib.decompress(idat)
    stride = width * channels
    out = bytearray(stride * height)
    prev = bytearray(stride)
    for y in range(height):
        base = y * (stride + 1)
        kind = raw[base]
        line = bytearray(raw[base + 1 : base + 1 + stride])
        if kind == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif kind == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif kind == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif kind == 4:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                up_left = prev[i - channels] if i >= channels else 0
                line[i] = (line[i] + _paeth(left, prev[i], up_left)) & 0xFF
        elif kind != 0:
            raise ValueError(f"Bad PNG filter type {kind}")
        out[y * stride : (y + 1) * stride] = line
        prev = line
    return width, height, channels, bytes(out)


__all__ = ["PNG_MAGIC", "decode_png", "decode_png_header", "encode_png"]
