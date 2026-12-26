"""Minimal MessagePack codec plus OpenPI's `msgpack_numpy` array convention (stdlib only).

OpenPI's WebSocket policy server packs observations and actions with
`msgpack` and encodes numpy arrays as maps with *bin* keys:
`{b"__ndarray__": True, b"data": <bytes>, b"dtype": "<f4", b"shape": [H, D]}`.
`NDArray` is the stdlib stand-in for such an array on the host. The real
`msgpack` package is used when installed; this codec is the fallback and
covers the types the protocol uses (nil, bool, int, float, str, bin, array,
map).
"""

import struct
from dataclasses import dataclass
from typing import Any

_ND_KEY, _DATA, _DTYPE, _SHAPE = b"__ndarray__", b"data", b"dtype", b"shape"
_DTYPES = {
    "|u1": "B",
    "<u1": "B",
    "|i1": "b",
    "<i2": "h",
    "<i4": "i",
    "<i8": "q",
    "<f4": "f",
    "<f8": "d",
    "|b1": "?",
}


class MsgpackError(ValueError):
    pass


@dataclass(frozen=True)
class NDArray:
    """A numpy-compatible array payload (`dtype` in numpy `.str` notation)."""

    data: bytes
    dtype: str
    shape: tuple[int, ...]

    @classmethod
    def from_values(cls, values: list[float], dtype: str = "<f8") -> "NDArray":
        fmt = _DTYPES[dtype]
        return cls(struct.pack(f"<{len(values)}{fmt}", *values), dtype, (len(values),))

    def tolist(self) -> Any:
        fmt = _DTYPES.get(self.dtype)
        if fmt is None:
            raise MsgpackError(f"unsupported ndarray dtype {self.dtype!r}")
        n = 1
        for d in self.shape:
            n *= d
        flat = list(struct.unpack(f"<{n}{fmt}", self.data))
        for dim in reversed(self.shape[1:]):
            flat = [flat[i : i + dim] for i in range(0, len(flat), dim)]
        return flat

    def as_msgpack(self) -> dict[bytes, Any]:
        return {_ND_KEY: True, _DATA: self.data, _DTYPE: self.dtype, _SHAPE: list(self.shape)}


def _ndarray_hook(obj: dict[Any, Any]) -> Any:
    if obj.get(_ND_KEY) is True or obj.get("__ndarray__") is True:
        get = (lambda k: obj[k]) if _ND_KEY in obj else (lambda k: obj[k.decode()])
        return NDArray(bytes(get(_DATA)), str(get(_DTYPE)), tuple(int(d) for d in get(_SHAPE)))
    if b"__npgeneric__" in obj:
        return obj[_DATA]
    return obj


# --------------------------------------------------------------------------- pack


def _pack(obj: Any, out: bytearray) -> None:
    if isinstance(obj, NDArray):
        obj = obj.as_msgpack()
    if obj is None:
        out.append(0xC0)
    elif obj is True:
        out.append(0xC3)
    elif obj is False:
        out.append(0xC2)
    elif isinstance(obj, int):
        if 0 <= obj < 0x80:
            out.append(obj)
        elif -32 <= obj < 0:
            out += struct.pack("b", obj)
        elif 0 <= obj < 1 << 64:
            for limit, code, fmt in (
                (1 << 8, 0xCC, ">B"),
                (1 << 16, 0xCD, ">H"),
                (1 << 32, 0xCE, ">I"),
            ):
                if obj < limit:
                    out.append(code)
                    out += struct.pack(fmt, obj)
                    break
            else:
                out.append(0xCF)
                out += struct.pack(">Q", obj)
        elif -(1 << 63) <= obj < 0:
            out.append(0xD3)
            out += struct.pack(">q", obj)
        else:
            raise MsgpackError(f"integer out of range: {obj}")
    elif isinstance(obj, float):
        out.append(0xCB)
        out += struct.pack(">d", obj)
    elif isinstance(obj, str):
        raw = obj.encode()
        n = len(raw)
        if n < 32:
            out.append(0xA0 | n)
        elif n < 1 << 8:
            out += bytes([0xD9, n])
        elif n < 1 << 16:
            out.append(0xDA)
            out += struct.pack(">H", n)
        else:
            out.append(0xDB)
            out += struct.pack(">I", n)
        out += raw
    elif isinstance(obj, bytes | bytearray | memoryview):
        raw = bytes(obj)
        n = len(raw)
        if n < 1 << 8:
            out += bytes([0xC4, n])
        elif n < 1 << 16:
            out.append(0xC5)
            out += struct.pack(">H", n)
        else:
            out.append(0xC6)
            out += struct.pack(">I", n)
        out += raw
    elif isinstance(obj, list | tuple):
        n = len(obj)
        if n < 16:
            out.append(0x90 | n)
        elif n < 1 << 16:
            out.append(0xDC)
            out += struct.pack(">H", n)
        else:
            out.append(0xDD)
            out += struct.pack(">I", n)
        for item in obj:
            _pack(item, out)
    elif isinstance(obj, dict):
        n = len(obj)
        if n < 16:
            out.append(0x80 | n)
        elif n < 1 << 16:
            out.append(0xDE)
            out += struct.pack(">H", n)
        else:
            out.append(0xDF)
            out += struct.pack(">I", n)
        for key, value in obj.items():
            _pack(key, out)
            _pack(value, out)
    else:
        raise MsgpackError(f"cannot pack {type(obj).__name__}")


def _builtin_packb(obj: Any) -> bytes:
    out = bytearray()
    _pack(obj, out)
    return bytes(out)


# --------------------------------------------------------------------------- unpack


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise MsgpackError("truncated msgpack data")
        chunk = self.data[self.pos : self.pos + n]
        self.pos += n
        return chunk

    def num(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def read(self) -> Any:
        b = self.take(1)[0]
        if b < 0x80:
            return b
        if b >= 0xE0:
            return b - 0x100
        if 0x80 <= b <= 0x8F:
            return self.map(b & 0x0F)
        if 0x90 <= b <= 0x9F:
            return [self.read() for _ in range(b & 0x0F)]
        if 0xA0 <= b <= 0xBF:
            return self.take(b & 0x1F).decode()
        simple = {0xC0: None, 0xC2: False, 0xC3: True}
        if b in simple:
            return simple[b]
        sized = {
            0xC4: (">B", "bin"),
            0xC5: (">H", "bin"),
            0xC6: (">I", "bin"),
            0xD9: (">B", "str"),
            0xDA: (">H", "str"),
            0xDB: (">I", "str"),
            0xDC: (">H", "array"),
            0xDD: (">I", "array"),
            0xDE: (">H", "map"),
            0xDF: (">I", "map"),
        }
        if b in sized:
            fmt, kind = sized[b]
            n = self.num(fmt)
            if kind == "bin":
                return bytes(self.take(n))
            if kind == "str":
                return self.take(n).decode()
            if kind == "array":
                return [self.read() for _ in range(n)]
            return self.map(n)
        numbers = {
            0xCA: ">f",
            0xCB: ">d",
            0xCC: ">B",
            0xCD: ">H",
            0xCE: ">I",
            0xCF: ">Q",
            0xD0: ">b",
            0xD1: ">h",
            0xD2: ">i",
            0xD3: ">q",
        }
        if b in numbers:
            return self.num(numbers[b])
        raise MsgpackError(f"unsupported msgpack type byte 0x{b:02x}")

    def map(self, n: int) -> Any:
        out = {}
        for _ in range(n):
            key = self.read()
            out[key] = self.read()
        return _ndarray_hook(out)


def _builtin_unpackb(data: bytes) -> Any:
    reader = _Reader(bytes(data))
    value = reader.read()
    if reader.pos != len(reader.data):
        raise MsgpackError("trailing bytes after msgpack value")
    return value


# --------------------------------------------------------------------------- public


def _encode_default(obj: Any) -> Any:
    if isinstance(obj, NDArray):
        return obj.as_msgpack()
    raise TypeError(f"cannot pack {type(obj).__name__}")


def packb(obj: Any, *, builtin: bool = False) -> bytes:
    """Pack with `msgpack` when installed (unless `builtin`), else the stdlib codec."""
    if not builtin:
        try:
            import msgpack
        except ImportError:
            pass
        else:
            return msgpack.packb(obj, default=_encode_default, use_bin_type=True)
    return _builtin_packb(obj)


def unpackb(data: bytes, *, builtin: bool = False) -> Any:
    if not builtin:
        try:
            import msgpack
        except ImportError:
            pass
        else:
            return msgpack.unpackb(data, raw=False, object_hook=_ndarray_hook, strict_map_key=False)
    return _builtin_unpackb(data)


__all__ = ["MsgpackError", "NDArray", "packb", "unpackb"]
