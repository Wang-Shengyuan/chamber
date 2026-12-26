"""LeRobot v3.0 dataset export (VLA / world-model training), dependency-free.

Layout written by `export_lerobot_v3` (LeRobot `codebase_version = "v3.0"`):

    <out>/meta/info.json                         features, fps, paths, totals
    <out>/meta/stats.json                        per-feature min / max / mean / std / count
    <out>/meta/chamber.json                      outcomes, skipped trials, export notes
    <out>/meta/tasks.parquet                     task_index + task (pandas index "task")
    <out>/meta/episodes/chunk-000/file-000.parquet
    <out>/data/chunk-000/file-000.parquet        one row per control step
    <out>/videos/observation.images.<cam>/chunk-000/file-000.mp4   (ffmpeg available)

Parquet is written by the small pure-Python writer below (PLAIN encoding, uncompressed,
one row group, Thrift-compact footer), so `chamber-framework` keeps no `pyarrow`
dependency; pyarrow / pandas / LeRobot read the files as usual. Without `ffmpeg` on
PATH (or with `video="image"`) camera frames are embedded as LeRobot `image` features
(`struct<bytes, path>` PNG cells in the data parquet) instead of MP4 files.

Frames come from full-step recordings (`trajectory/steps.jsonl`): frame `t` pairs the
observation *before* call `t` with that call's action. A `step` with `repeat = r` or a
`step_chunk` of `r` actions expands to `r` frames that reuse the pre-call observation.
Primitive tools (`move`, `hold`, ...) without a continuous vector are encoded from
their numeric arguments (`<tool>.<arg>` action names) when no episode has a
continuous action; otherwise they are zero-padded (`chamber.action_is_pad = true`).
Episodes without per-step frames (keyframes only) are skipped and listed in
`meta/chamber.json` `skipped`.
"""

import json
import math
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from chamber import __version__
from chamber.runtime.recording import flatten_proprio

CODEBASE_VERSION = "v3.0"
CHUNKS_SIZE = 1000
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
EPISODES_PATH = "meta/episodes/chunk-000/file-000.parquet"
TASKS_PATH = "meta/tasks.parquet"
CHAMBER_META_PATH = "meta/chamber.json"
CREATED_BY = f"chamber-framework {__version__} (pure-python parquet)"

VideoMode = Literal["auto", "mp4", "image"]

# =========================================================================== parquet

_T_BOOLEAN, _T_INT32, _T_INT64, _T_FLOAT, _T_DOUBLE, _T_BYTE_ARRAY = 0, 1, 2, 4, 5, 6
_REQUIRED, _OPTIONAL, _REPEATED = 0, 1, 2
_CT_UTF8, _CT_LIST = 0, 3
_PLAIN, _RLE = 0, 3
_PTYPES = {
    "bool": _T_BOOLEAN,
    "int32": _T_INT32,
    "int64": _T_INT64,
    "float32": _T_FLOAT,
    "float64": _T_DOUBLE,
    "string": _T_BYTE_ARRAY,
    "binary": _T_BYTE_ARRAY,
}
_PTYPE_NAMES = {
    _T_BOOLEAN: "bool",
    _T_INT32: "int32",
    _T_INT64: "int64",
    _T_FLOAT: "float32",
    _T_DOUBLE: "float64",
    _T_BYTE_ARRAY: "binary",
}

# Thrift compact protocol type ids.
_CT_TRUE, _CT_FALSE, _CT_I32, _CT_I64, _CT_BIN, _CT_LISTT, _CT_STRUCT = 1, 2, 5, 6, 8, 9, 12
_CT_BYTE, _CT_I16, _CT_DOUBLE, _CT_SET, _CT_MAP = 3, 4, 7, 10, 11


@dataclass(frozen=True)
class PqColumn:
    """One top-level column: a leaf, `list<leaf>` (`list_=True`), or `struct<leaves>`."""

    name: str
    ptype: str = "int64"  # bool / int32 / int64 / float32 / float64 / string / binary
    list_: bool = False
    fields: tuple[tuple[str, str], ...] = ()  # struct children (name, ptype)

    @property
    def is_struct(self) -> bool:
        return bool(self.fields)


class ParquetError(ValueError):
    """A parquet file is malformed or uses a feature this codec does not support."""


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _zigzag(n: int) -> int:
    return (n << 1) ^ (n >> 63)


class _Thrift:
    """Minimal Thrift compact-protocol struct encoder: `[(field_id, kind, value), ...]`."""

    @classmethod
    def struct(cls, fields: Sequence[tuple[int, str, Any]]) -> bytes:
        out, last = bytearray(), 0
        for fid, kind, value in fields:
            if value is None:
                continue
            if kind == "bool":
                ctype = _CT_TRUE if value else _CT_FALSE
            else:
                ctype = {"i32": _CT_I32, "i64": _CT_I64, "str": _CT_BIN, "bin": _CT_BIN}.get(
                    kind, _CT_LISTT if kind.startswith("list") else _CT_STRUCT
                )
            delta = fid - last
            if 0 < delta <= 15:
                out.append((delta << 4) | ctype)
            else:
                out.append(ctype)
                out += _varint(_zigzag(fid))
            last = fid
            if kind != "bool":
                out += cls.value(kind, value)
        out.append(0)
        return bytes(out)

    @classmethod
    def value(cls, kind: str, value: Any) -> bytes:
        if kind in ("i32", "i64"):
            return _varint(_zigzag(int(value)))
        if kind in ("str", "bin"):
            data = value.encode() if isinstance(value, str) else bytes(value)
            return _varint(len(data)) + data
        if kind == "struct":
            return value  # Already encoded with `struct()`.
        if kind.startswith("list:"):
            elem = kind.split(":", 1)[1]
            etype = {"i32": _CT_I32, "str": _CT_BIN, "struct": _CT_STRUCT}[elem]
            size = len(value)
            head = bytes([(size << 4) | etype]) if size < 15 else bytes([0xF0 | etype])
            head += b"" if size < 15 else _varint(size)
            return head + b"".join(cls.value(elem, v) for v in value)
        raise ParquetError(f"unsupported thrift kind {kind!r}")


class _ThriftReader:
    """Generic compact-protocol decoder: structs become `{field_id: value}` dicts."""

    def __init__(self, data: bytes, pos: int = 0) -> None:
        self.data, self.pos = data, pos

    def _byte(self) -> int:
        b = self.data[self.pos]
        self.pos += 1
        return b

    def varint(self) -> int:
        shift = result = 0
        while True:
            b = self._byte()
            result |= (b & 0x7F) << shift
            if not b & 0x80:
                return result
            shift += 7

    def zigzag(self) -> int:
        n = self.varint()
        return (n >> 1) ^ -(n & 1)

    def read(self, ctype: int) -> Any:
        if ctype in (_CT_TRUE, _CT_FALSE):
            return ctype == _CT_TRUE
        if ctype == _CT_BYTE:
            return self._byte()
        if ctype in (_CT_I16, _CT_I32, _CT_I64):
            return self.zigzag()
        if ctype == _CT_DOUBLE:
            (v,) = struct.unpack_from("<d", self.data, self.pos)
            self.pos += 8
            return v
        if ctype == _CT_BIN:
            n = self.varint()
            v = self.data[self.pos : self.pos + n]
            self.pos += n
            return v
        if ctype in (_CT_LISTT, _CT_SET):
            head = self._byte()
            size, etype = head >> 4, head & 0x0F
            if size == 15:
                size = self.varint()
            if etype in (_CT_TRUE, _CT_FALSE):
                return [self._byte() == 1 for _ in range(size)]
            return [self.read(etype) for _ in range(size)]
        if ctype == _CT_MAP:
            size = self.varint()
            if size == 0:
                return {}
            kv = self._byte()
            return {self.read(kv >> 4): self.read(kv & 0x0F) for _ in range(size)}
        if ctype == _CT_STRUCT:
            return self.struct()
        raise ParquetError(f"unknown thrift type {ctype}")

    def struct(self) -> dict[int, Any]:
        out: dict[int, Any] = {}
        last = 0
        while True:
            head = self._byte()
            if head == 0:
                return out
            delta, ctype = head >> 4, head & 0x0F
            fid = last + delta if delta else self.zigzag()
            out[fid] = self.read(ctype)
            last = fid


def _bitpack_levels(levels: Sequence[int]) -> bytes:
    """RLE / bit-packed hybrid for bit width 1, 4-byte length prefixed (data page v1)."""
    if not levels:
        return struct.pack("<I", 0)
    groups = (len(levels) + 7) // 8
    body = bytearray(_varint((groups << 1) | 1))
    padded = list(levels) + [0] * (groups * 8 - len(levels))
    for g in range(groups):
        byte = 0
        for i, bit in enumerate(padded[g * 8 : g * 8 + 8]):
            byte |= (bit & 1) << i
        body.append(byte)
    return struct.pack("<I", len(body)) + bytes(body)


def _plain(ptype: str, values: Sequence[Any]) -> bytes:
    if ptype == "bool":
        out = bytearray((len(values) + 7) // 8)
        for i, v in enumerate(values):
            if v:
                out[i // 8] |= 1 << (i % 8)
        return bytes(out)
    if ptype in ("int32", "int64", "float32", "float64"):
        code = {"int32": "i", "int64": "q", "float32": "f", "float64": "d"}[ptype]
        cast = int if ptype.startswith("int") else float
        return struct.pack(f"<{len(values)}{code}", *(cast(v) for v in values))
    out = bytearray()
    for v in values:
        data = v.encode() if isinstance(v, str) else bytes(v)
        out += struct.pack("<I", len(data)) + data
    return bytes(out)


def _leaf_element(name: str, ptype: str, repetition: int) -> bytes:
    return _Thrift.struct(
        [
            (1, "i32", _PTYPES[ptype]),
            (3, "i32", repetition),
            (4, "str", name),
            (6, "i32", _CT_UTF8 if ptype == "string" else None),
        ]
    )


def _schema(columns: Sequence[PqColumn]) -> list[bytes]:
    elements = [_Thrift.struct([(4, "str", "schema"), (5, "i32", len(columns))])]
    for col in columns:
        if col.list_:
            elements += [
                _Thrift.struct(
                    [
                        (3, "i32", _REQUIRED),
                        (4, "str", col.name),
                        (5, "i32", 1),
                        (6, "i32", _CT_LIST),
                    ]
                ),
                _Thrift.struct([(3, "i32", _REPEATED), (4, "str", "list"), (5, "i32", 1)]),
                _leaf_element("element", col.ptype, _REQUIRED),
            ]
        elif col.is_struct:
            elements.append(
                _Thrift.struct(
                    [(3, "i32", _REQUIRED), (4, "str", col.name), (5, "i32", len(col.fields))]
                )
            )
            elements += [_leaf_element(n, p, _REQUIRED) for n, p in col.fields]
        else:
            elements.append(_leaf_element(col.name, col.ptype, _REQUIRED))
    return elements


def _leaves(col: PqColumn, values: Sequence[Any]) -> list[tuple[list[str], str, bytes, int]]:
    """`(path, ptype, page body, num_values)` per leaf column of `col`."""
    if col.list_:
        rep: list[int] = []
        dfn: list[int] = []
        flat: list[Any] = []
        for row in values:
            items = list(row)
            if not items:
                rep.append(0)
                dfn.append(0)
            for i, item in enumerate(items):
                rep.append(0 if i == 0 else 1)
                dfn.append(1)
                flat.append(item)
        body = _bitpack_levels(rep) + _bitpack_levels(dfn) + _plain(col.ptype, flat)
        return [([col.name, "list", "element"], col.ptype, body, len(rep))]
    if col.is_struct:
        return [
            ([col.name, n], p, _plain(p, [row[n] for row in values]), len(values))
            for n, p in col.fields
        ]
    return [([col.name], col.ptype, _plain(col.ptype, values), len(values))]


def write_parquet(
    path: Path,
    columns: Sequence[PqColumn],
    data: dict[str, Sequence[Any]],
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write `data` (column name -> row values) as a single-row-group parquet file."""
    lengths = {len(data[c.name]) for c in columns}
    if len(lengths) > 1:
        raise ParquetError(f"columns have different lengths: {sorted(lengths)}")
    num_rows = lengths.pop() if lengths else 0
    out = bytearray(b"PAR1")
    chunks: list[bytes] = []
    total = 0
    for col in columns:
        for leaf_path, ptype, body, num_values in _leaves(col, data[col.name]):
            page_header = _Thrift.struct(
                [
                    (1, "i32", 0),  # DATA_PAGE
                    (2, "i32", len(body)),
                    (3, "i32", len(body)),
                    (
                        5,
                        "struct",
                        _Thrift.struct(
                            [
                                (1, "i32", num_values),
                                (2, "i32", _PLAIN),
                                (3, "i32", _RLE),
                                (4, "i32", _RLE),
                            ]
                        ),
                    ),
                ]
            )
            offset = len(out)
            out += page_header + body
            size = len(page_header) + len(body)
            total += size
            meta = _Thrift.struct(
                [
                    (1, "i32", _PTYPES[ptype]),
                    (2, "list:i32", [_PLAIN, _RLE]),
                    (3, "list:str", leaf_path),
                    (4, "i32", 0),  # UNCOMPRESSED
                    (5, "i64", num_values),
                    (6, "i64", size),
                    (7, "i64", size),
                    (9, "i64", offset),
                ]
            )
            chunks.append(_Thrift.struct([(2, "i64", offset), (3, "struct", meta)]))
    row_group = _Thrift.struct(
        [(1, "list:struct", chunks), (2, "i64", total), (3, "i64", num_rows)]
    )
    kv = [
        _Thrift.struct([(1, "str", k), (2, "str", v)]) for k, v in sorted((metadata or {}).items())
    ]
    footer = _Thrift.struct(
        [
            (1, "i32", 1),
            (2, "list:struct", _schema(columns)),
            (3, "i64", num_rows),
            (4, "list:struct", [row_group]),
            (5, "list:struct", kv or None),
            (6, "str", CREATED_BY),
        ]
    )
    out += footer + struct.pack("<I", len(footer)) + b"PAR1"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


# ------------------------------------------------------------------------- reading


def _read_levels(data: bytes, pos: int, count: int) -> tuple[list[int], int]:
    (length,) = struct.unpack_from("<I", data, pos)
    pos += 4
    end = pos + length
    levels: list[int] = []
    reader = _ThriftReader(data, pos)
    while reader.pos < end and len(levels) < count:
        header = reader.varint()
        if header & 1:  # bit-packed groups of 8 (bit width 1)
            for _ in range(header >> 1):
                byte = data[reader.pos]
                reader.pos += 1
                levels += [(byte >> i) & 1 for i in range(8)]
        else:  # RLE run of one 1-byte value
            value = data[reader.pos]
            reader.pos += 1
            levels += [value] * (header >> 1)
    return levels[:count], end


def _read_plain(ptype: int, data: bytes, pos: int, count: int) -> list[Any]:
    if ptype == _T_BOOLEAN:
        return [bool((data[pos + i // 8] >> (i % 8)) & 1) for i in range(count)]
    if ptype in (_T_INT32, _T_INT64, _T_FLOAT, _T_DOUBLE):
        code = {_T_INT32: "i", _T_INT64: "q", _T_FLOAT: "f", _T_DOUBLE: "d"}[ptype]
        return list(struct.unpack_from(f"<{count}{code}", data, pos))
    if ptype == _T_BYTE_ARRAY:
        values = []
        for _ in range(count):
            (n,) = struct.unpack_from("<I", data, pos)
            values.append(bytes(data[pos + 4 : pos + 4 + n]))
            pos += 4 + n
        return values
    raise ParquetError(f"unsupported physical type {ptype}")


def read_parquet(path: Path) -> tuple[dict[str, list[Any]], dict[str, str]]:
    """Read a parquet file written by `write_parquet` (columns, key-value metadata).

    Supports the subset this module writes: PLAIN, uncompressed v1 data pages,
    required leaves, `list<required leaf>` and `struct<required leaves>`.
    """
    data = Path(path).read_bytes()
    if data[:4] != b"PAR1" or data[-4:] != b"PAR1":
        raise ParquetError(f"{path}: not a parquet file")
    (flen,) = struct.unpack_from("<I", data, len(data) - 8)
    footer = _ThriftReader(data, len(data) - 8 - flen).struct()
    schema = footer[2]
    kv = {kv[1].decode(): kv[2].decode() for kv in footer.get(5, [])}
    # Walk the flat schema into (top name, kind, utf8 per leaf path).
    tops: list[tuple[str, str]] = []
    utf8: dict[tuple[str, ...], bool] = {}
    i = 1
    while i < len(schema):
        el = schema[i]
        name = el[4].decode()
        children = el.get(5, 0)
        if el.get(6) == _CT_LIST:
            leaf = schema[i + 2]
            utf8[(name, "list", leaf[4].decode())] = leaf.get(6) == _CT_UTF8
            tops.append((name, "list"))
            i += 3
        elif children:
            for child in schema[i + 1 : i + 1 + children]:
                utf8[(name, child[4].decode())] = child.get(6) == _CT_UTF8
            tops.append((name, "struct"))
            i += 1 + children
        else:
            utf8[(name,)] = el.get(6) == _CT_UTF8
            tops.append((name, "leaf"))
            i += 1
    leaves: dict[tuple[str, ...], list[Any]] = {}
    list_rows: dict[str, list[list[Any]]] = {}
    for rg in footer[4]:
        for chunk in rg[1]:
            meta = chunk[3]
            leaf_path = tuple(p.decode() for p in meta[3])
            pos = meta[9]
            reader = _ThriftReader(data, pos)
            header = reader.struct()
            body = reader.pos
            dph = header[5]
            n = dph[1]
            if meta.get(4, 0) != 0 or dph[2] != _PLAIN:
                raise ParquetError(f"{path}: only PLAIN uncompressed pages are supported")
            values_pos = body
            if len(leaf_path) == 3 and leaf_path[1] == "list":
                rep, values_pos = _read_levels(data, values_pos, n)
                dfn, values_pos = _read_levels(data, values_pos, n)
                flat = _read_plain(meta[1], data, values_pos, sum(dfn))
                if utf8.get(leaf_path):
                    flat = [v.decode() for v in flat]
                rows: list[list[Any]] = []
                it = iter(flat)
                for r, d in zip(rep, dfn, strict=True):
                    if r == 0:
                        rows.append([])
                    if d:
                        rows[-1].append(next(it))
                list_rows.setdefault(leaf_path[0], []).extend(rows)
            else:
                values = _read_plain(meta[1], data, values_pos, n)
                if utf8.get(leaf_path):
                    values = [v.decode() for v in values]
                leaves.setdefault(leaf_path, []).extend(values)
    out: dict[str, list[Any]] = {}
    for name, kind in tops:
        if kind == "list":
            out[name] = list_rows.get(name, [])
        elif kind == "struct":
            keys = [k for k in leaves if k[0] == name]
            n_rows = len(leaves[keys[0]]) if keys else 0
            out[name] = [{k[1]: leaves[k][r] for k in keys} for r in range(n_rows)]
        else:
            out[name] = leaves.get((name,), [])
    return out, kv


def read_table(path: Path) -> dict[str, list[Any]]:
    """`read_parquet` columns only."""
    return read_parquet(path)[0]


# =========================================================================== dataset


@dataclass
class _Frame:
    episode_index: int
    frame_index: int
    task_index: int
    action: list[float]
    action_is_pad: bool
    state: list[float]
    reward: float
    done: bool
    tool: str
    images: dict[str, Path] = field(default_factory=dict)


@dataclass
class LeRobotResult:
    out_dir: Path
    total_episodes: int
    total_frames: int
    cameras: list[str]
    video_mode: str
    skipped: list[dict[str, Any]]
    files: list[str]


def _ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def _executed(steps: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s for s in steps if s.get("executed") and s.get("tool") != "reset"]


def _expand(step: dict[str, Any]) -> list[list[float] | None]:
    """The per-control-step continuous actions of one call (None: no vector)."""
    action = step.get("action")
    if isinstance(action, list) and action and isinstance(action[0], list):
        return [list(map(float, a)) for a in action]
    if isinstance(action, list) and action:
        repeat = (step.get("args") or {}).get("repeat", 1)
        n = repeat if isinstance(repeat, int) and repeat >= 1 else 1
        return [list(map(float, action))] * n
    return [None]


def _numeric_args(steps: Sequence[dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for s in steps:
        for key, value in (s.get("args") or {}).items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                names.add(f"{s.get('tool')}.{key}")
    return sorted(names)


def _primitive_vector(step: dict[str, Any], names: Sequence[str]) -> list[float]:
    args = step.get("args") or {}
    tool = step.get("tool")
    out = []
    for name in names:
        t, _, key = name.partition(".")
        value = args.get(key) if t == tool else None
        ok = isinstance(value, int | float) and not isinstance(value, bool)
        out.append(float(value) if ok else 0.0)
    return out


def _stats(rows: Sequence[Sequence[float]]) -> dict[str, list[float]]:
    if not rows:
        return {}
    dims = len(rows[0])
    cols = [[float(r[d]) for r in rows] for d in range(dims)]
    mean = [sum(c) / len(c) for c in cols]
    std = [
        math.sqrt(sum((v - m) ** 2 for v in c) / len(c)) for c, m in zip(cols, mean, strict=True)
    ]
    return {
        "min": [min(c) for c in cols],
        "max": [max(c) for c in cols],
        "mean": mean,
        "std": std,
        "count": [len(rows)],
    }


def _image_stats(paths: Sequence[Path], max_frames: int = 32) -> dict[str, Any] | None:
    """Per-channel stats in [0, 1] (LeRobot `[C, 1, 1]` layout) from up to `max_frames`."""
    from chamber.sdk.png import decode_png

    if not paths:
        return None
    step = max(1, len(paths) // max_frames)
    sums = sq = None
    lo = hi = None
    count = 0
    channels = 3
    for p in list(paths)[::step][:max_frames]:
        try:
            width, height, channels, pixels = decode_png(p.read_bytes())
        except ValueError:
            return None
        if sums is None:
            sums, sq = [0.0] * channels, [0.0] * channels
            lo, hi = [255] * channels, [0] * channels
        for c in range(channels):
            chan = pixels[c::channels]
            sums[c] += sum(chan)
            sq[c] += sum(v * v for v in chan)
            lo[c] = min(lo[c], min(chan))
            hi[c] = max(hi[c], max(chan))
        count += width * height
    assert sums is not None and sq is not None and lo is not None and hi is not None
    mean = [s / count / 255.0 for s in sums]
    std = [math.sqrt(max(q / count / 65025.0 - m * m, 0.0)) for q, m in zip(sq, mean, strict=True)]

    def wrap(values: list[float]) -> list[list[list[float]]]:
        return [[[v]] for v in values]

    return {
        "min": wrap([v / 255.0 for v in lo]),
        "max": wrap([v / 255.0 for v in hi]),
        "mean": wrap(mean),
        "std": wrap(std),
        "count": [len(paths)],
    }


def _encode_video(frames: Sequence[Path], out: Path, fps: int) -> None:
    ffmpeg = _ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chamber-video-") as tmp:
        for i, src in enumerate(frames):
            shutil.copyfile(src, Path(tmp) / f"{i:06d}.png")
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(Path(tmp) / "%06d.png"),
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "2",
            "-crf",
            "23",
            "-r",
            str(fps),
            str(out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:  # e.g. an ffmpeg build without libx264
            cmd[cmd.index("libx264")] = "mpeg4"
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()[-500:]}")


def _png_hw(path: Path) -> tuple[int, int, int]:
    from chamber.sdk.png import decode_png_header

    width, height, channels = decode_png_header(path.read_bytes())
    return height, width, channels


def _tasks_pandas_meta() -> str:
    return json.dumps(
        {
            "index_columns": ["task"],
            "column_indexes": [
                {
                    "name": None,
                    "field_name": None,
                    "pandas_type": "unicode",
                    "numpy_type": "object",
                    "metadata": {"encoding": "UTF-8"},
                }
            ],
            "columns": [
                {
                    "name": "task_index",
                    "field_name": "task_index",
                    "pandas_type": "int64",
                    "numpy_type": "int64",
                    "metadata": None,
                },
                {
                    "name": "task",
                    "field_name": "task",
                    "pandas_type": "unicode",
                    "numpy_type": "object",
                    "metadata": None,
                },
            ],
            "creator": {"library": "chamber-framework", "version": __version__},
            "pandas_version": "2.2.0",
        }
    )


def export_lerobot_v3(
    episodes: Sequence[Any],
    out_dir: Path,
    *,
    fps: int = 10,
    video: VideoMode = "auto",
    robot_type: str | None = None,
) -> LeRobotResult:
    """Write `episodes` (`chamber.trajectories.collector.Episode`) as a LeRobot v3.0 dataset."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    out_dir = Path(out_dir)
    mode = video
    if mode == "auto":
        mode = "mp4" if _ffmpeg() else "image"
    if mode == "mp4" and _ffmpeg() is None:
        raise RuntimeError("video='mp4' needs ffmpeg on PATH (use video='image')")

    skipped: list[dict[str, Any]] = []
    usable = []
    for ep in episodes:
        if not ep.steps or not _executed(ep.steps):
            skipped.append({"trial_id": ep.trial_id, "reason": "no full-step recording"})
        else:
            usable.append(ep)

    # Action space: continuous vectors if any episode has one, else numeric primitive args.
    all_steps = [s for ep in usable for s in _executed(ep.steps)]
    dims = [len(v) for s in all_steps for v in _expand(s) if v is not None]
    dim = max(set(dims), key=dims.count) if dims else 0  # The most common width wins.
    primitive_names = [] if dim else _numeric_args(all_steps)
    action_names = [f"action.{i}" for i in range(dim)] if dim else primitive_names
    action_dim = len(action_names)

    # State: flattened proprio of the pre-call observation.
    def states(ep: Any) -> list[tuple[list[float], list[str]]]:
        obs = [(ep.meta.get("initial_observation") or {}).get("proprio") or {}]
        obs += [s.get("proprio") or {} for s in _executed(ep.steps)]
        return [flatten_proprio(p) for p in obs]

    state_names: list[str] = []
    for ep in usable:
        for values, names in states(ep):
            if values:
                state_names = names
                break
        if state_names:
            break

    # Cameras: every usable episode must have a frame for every camera at every step.
    def frame_sets(ep: Any) -> list[dict[str, Path]]:
        base = ep.trajectory_dir
        initial = (ep.meta.get("initial_observation") or {}).get("frame_paths") or []
        sets = [initial] + [s.get("frame_paths") or [] for s in _executed(ep.steps)]
        out = []
        for paths in sets:
            cams = {}
            for rel in paths:
                stem = Path(rel).stem  # step_0001_<cam>
                cam = stem.split("_", 2)[2] if stem.count("_") >= 2 else stem
                if base is not None and (base / rel).is_file():
                    cams[cam] = base / rel
            out.append(cams)
        return out

    camera_sets = None
    for ep in usable:
        for cams in frame_sets(ep)[:-1]:
            names = set(cams)
            camera_sets = names if camera_sets is None else camera_sets & names
    cameras = sorted(camera_sets or [])

    tasks: dict[str, int] = {}
    frames: list[_Frame] = []
    ep_rows: list[dict[str, Any]] = []
    action_rows: list[list[float]] = []
    kept = []
    for ep in usable:
        calls = _executed(ep.steps)
        st = states(ep)
        if state_names and any(v and len(v) != len(state_names) for v, _ in st):
            skipped.append({"trial_id": ep.trial_id, "reason": "proprio layout differs"})
            continue
        imgs = frame_sets(ep)
        ep_frames: list[_Frame] = []
        # The world's own short task text is the language goal; else the instruction.
        task = ep.meta.get("instruction") or ep.instruction or ep.task_id
        task_index = tasks.setdefault(task, len(tasks))
        index = len(kept)
        bad = False
        for k, call in enumerate(calls):
            vectors = _expand(call)
            for vec in vectors:
                if dim and vec is not None and len(vec) != dim:
                    bad = True
                    break
                if dim:
                    action, pad = (vec, False) if vec is not None else ([0.0] * dim, True)
                else:
                    action, pad = _primitive_vector(call, primitive_names), False
                state = st[k][0] or [0.0] * len(state_names)
                ep_frames.append(
                    _Frame(
                        episode_index=index,
                        frame_index=len(ep_frames),
                        task_index=task_index,
                        action=action,
                        action_is_pad=pad,
                        state=state,
                        reward=float(call.get("reward_delta") or 0.0),
                        done=False,
                        tool=str(call.get("tool")),
                        images={c: imgs[k][c] for c in cameras},
                    )
                )
            if bad:
                break
        if bad or not ep_frames:
            skipped.append({"trial_id": ep.trial_id, "reason": f"action dim != {dim}"})
            continue
        if not any(f.reward for f in ep_frames):
            ep_frames[-1].reward = float(ep.reward)  # Sparse terminal (verified) reward.
        ep_frames[-1].done = True
        start = len(frames)
        frames += ep_frames
        action_rows += [f.action for f in ep_frames]
        kept.append(ep)
        ep_rows.append(
            {
                "episode": ep,
                "task": task,
                "task_index": task_index,
                "from": start,
                "to": len(frames),
            }
        )

    if out_dir.exists():
        for sub in ("meta", "data", "videos"):
            shutil.rmtree(out_dir / sub, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    notes = [
        "frames inside a `step` repeat / `step_chunk` reuse the observation captured before "
        "the call",
        "next.reward is the per-step reward when the world reports one, else the episode's "
        "verified reward on the last frame",
    ]

    # ------------------------------------------------------------------ features
    shapes: dict[str, tuple[int, int, int]] = {}
    for cam in cameras:
        sizes = {_png_hw(f.images[cam]) for f in frames}
        if len(sizes) > 1:
            notes.append(f"camera {cam!r} dropped: frame sizes differ ({sorted(sizes)})")
            continue
        if sizes:
            shapes[cam] = sizes.pop()
    cameras = [c for c in cameras if c in shapes]

    features: dict[str, Any] = {}
    if action_dim:
        features["action"] = {"dtype": "float32", "shape": [action_dim], "names": action_names}
    if state_names:
        features["observation.state"] = {
            "dtype": "float32",
            "shape": [len(state_names)],
            "names": state_names,
        }
    for cam in cameras:
        h, w, c = shapes[cam]
        key = f"observation.images.{cam}"
        if mode == "mp4":
            features[key] = {
                "dtype": "video",
                "shape": [h, w, 3],
                "names": ["height", "width", "channels"],
                "info": {
                    "video.height": h + h % 2,
                    "video.width": w + w % 2,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": fps,
                    "video.channels": 3,
                    "has_audio": False,
                },
            }
        else:
            features[key] = {
                "dtype": "image",
                "shape": [h, w, c],
                "names": ["height", "width", "channels"],
            }
    scalar = {"shape": [1], "names": None}
    features |= {
        "timestamp": {"dtype": "float32", **scalar},
        "frame_index": {"dtype": "int64", **scalar},
        "episode_index": {"dtype": "int64", **scalar},
        "index": {"dtype": "int64", **scalar},
        "task_index": {"dtype": "int64", **scalar},
        "next.reward": {"dtype": "float32", **scalar},
        "next.done": {"dtype": "bool", **scalar},
        "chamber.tool": {"dtype": "string", **scalar},
        "chamber.action_is_pad": {"dtype": "bool", **scalar},
    }

    # ------------------------------------------------------------------ data parquet
    columns: list[PqColumn] = []
    data: dict[str, list[Any]] = {}
    if action_dim:
        columns.append(PqColumn("action", "float32", list_=True))
        data["action"] = [f.action for f in frames]
    if state_names:
        columns.append(PqColumn("observation.state", "float32", list_=True))
        data["observation.state"] = [f.state for f in frames]
    if mode == "image":
        for cam in cameras:
            key = f"observation.images.{cam}"
            columns.append(PqColumn(key, fields=(("bytes", "binary"), ("path", "string"))))
            data[key] = [
                {"bytes": f.images[cam].read_bytes(), "path": f"frame_{i:06d}.png"}
                for i, f in enumerate(frames)
            ]
    columns += [
        PqColumn("timestamp", "float32"),
        PqColumn("frame_index", "int64"),
        PqColumn("episode_index", "int64"),
        PqColumn("index", "int64"),
        PqColumn("task_index", "int64"),
        PqColumn("next.reward", "float32"),
        PqColumn("next.done", "bool"),
        PqColumn("chamber.tool", "string"),
        PqColumn("chamber.action_is_pad", "bool"),
    ]
    data |= {
        "timestamp": [f.frame_index / fps for f in frames],
        "frame_index": [f.frame_index for f in frames],
        "episode_index": [f.episode_index for f in frames],
        "index": list(range(len(frames))),
        "task_index": [f.task_index for f in frames],
        "next.reward": [f.reward for f in frames],
        "next.done": [f.done for f in frames],
        "chamber.tool": [f.tool for f in frames],
        "chamber.action_is_pad": [f.action_is_pad for f in frames],
    }
    data_rel = DATA_PATH.format(chunk_index=0, file_index=0)
    write_parquet(out_dir / data_rel, columns, data)
    written.append(data_rel)

    # ------------------------------------------------------------------ videos
    video_ranges: dict[str, list[tuple[float, float]]] = {}
    if mode == "mp4":
        for cam in cameras:
            key = f"observation.images.{cam}"
            rel = VIDEO_PATH.format(video_key=key, chunk_index=0, file_index=0)
            _encode_video([f.images[cam] for f in frames], out_dir / rel, fps)
            written.append(rel)
            video_ranges[cam] = [(row["from"] / fps, row["to"] / fps) for row in ep_rows]

    # ------------------------------------------------------------------ tasks
    task_list = sorted(tasks.items(), key=lambda kv: kv[1])
    write_parquet(
        out_dir / TASKS_PATH,
        [PqColumn("task_index", "int64"), PqColumn("task", "string")],
        {"task_index": [i for _, i in task_list], "task": [t for t, _ in task_list]},
        metadata={"pandas": _tasks_pandas_meta()},
    )
    written.append(TASKS_PATH)

    # ------------------------------------------------------------------ episodes
    ep_columns = [
        PqColumn("episode_index", "int64"),
        PqColumn("tasks", "string", list_=True),
        PqColumn("task_index", "int64"),
        PqColumn("length", "int64"),
        PqColumn("data/chunk_index", "int64"),
        PqColumn("data/file_index", "int64"),
        PqColumn("dataset_from_index", "int64"),
        PqColumn("dataset_to_index", "int64"),
    ]
    ep_data: dict[str, list[Any]] = {
        "episode_index": list(range(len(ep_rows))),
        "tasks": [[row["task"]] for row in ep_rows],
        "task_index": [row["task_index"] for row in ep_rows],
        "length": [row["to"] - row["from"] for row in ep_rows],
        "data/chunk_index": [0] * len(ep_rows),
        "data/file_index": [0] * len(ep_rows),
        "dataset_from_index": [row["from"] for row in ep_rows],
        "dataset_to_index": [row["to"] for row in ep_rows],
    }
    for cam, ranges in video_ranges.items():
        key = f"videos/observation.images.{cam}"
        ep_columns += [
            PqColumn(f"{key}/chunk_index", "int64"),
            PqColumn(f"{key}/file_index", "int64"),
            PqColumn(f"{key}/from_timestamp", "float64"),
            PqColumn(f"{key}/to_timestamp", "float64"),
        ]
        ep_data |= {
            f"{key}/chunk_index": [0] * len(ranges),
            f"{key}/file_index": [0] * len(ranges),
            f"{key}/from_timestamp": [a for a, _ in ranges],
            f"{key}/to_timestamp": [b for _, b in ranges],
        }
    ep_columns += [
        PqColumn("meta/episodes/chunk_index", "int64"),
        PqColumn("meta/episodes/file_index", "int64"),
        PqColumn("chamber_trial_id", "string"),
        PqColumn("chamber_task_id", "string"),
        PqColumn("chamber_outcome", "string"),
        PqColumn("chamber_reward", "float64"),
        PqColumn("chamber_seed", "int64"),
        PqColumn("chamber_track", "string"),
        PqColumn("chamber_record_verified", "string"),
    ]
    eps = [row["episode"] for row in ep_rows]
    ep_data |= {
        "meta/episodes/chunk_index": [0] * len(ep_rows),
        "meta/episodes/file_index": [0] * len(ep_rows),
        "chamber_trial_id": [e.trial_id for e in eps],
        "chamber_task_id": [e.task_id for e in eps],
        "chamber_outcome": [e.outcome for e in eps],
        "chamber_reward": [float(e.reward) for e in eps],
        "chamber_seed": [int(e.seed) if isinstance(e.seed, int) else -1 for e in eps],
        "chamber_track": [e.track or "" for e in eps],
        "chamber_record_verified": [
            {True: "true", False: "false", None: "unknown"}[e.record_verified] for e in eps
        ],
    }
    write_parquet(out_dir / EPISODES_PATH, ep_columns, ep_data)
    written.append(EPISODES_PATH)

    # ------------------------------------------------------------------ stats + info
    stats: dict[str, Any] = {}
    if action_dim:
        stats["action"] = _stats(action_rows)
    if state_names:
        stats["observation.state"] = _stats([f.state for f in frames])
    for cam in cameras:
        img = _image_stats([f.images[cam] for f in frames])
        if img is not None:
            stats[f"observation.images.{cam}"] = img
    for key, values in (
        ("timestamp", [[f.frame_index / fps] for f in frames]),
        ("frame_index", [[f.frame_index] for f in frames]),
        ("episode_index", [[f.episode_index] for f in frames]),
        ("index", [[i] for i in range(len(frames))]),
        ("task_index", [[f.task_index] for f in frames]),
        ("next.reward", [[f.reward] for f in frames]),
    ):
        if values:
            stats[key] = _stats(values)
    (out_dir / "meta").mkdir(parents=True, exist_ok=True)
    (out_dir / "meta" / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    written.append("meta/stats.json")

    robot = robot_type or next((e.embodiment for e in kept if e.embodiment), None) or "unknown"
    outcomes = [e.outcome for e in kept]
    info = {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": robot,
        "total_episodes": len(kept),
        "total_frames": len(frames),
        "total_tasks": len(tasks),
        "chunks_size": CHUNKS_SIZE,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "fps": fps,
        "splits": {"train": f"0:{len(kept)}"},
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH if mode == "mp4" and cameras else None,
        "features": features,
    }
    (out_dir / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    written.append("meta/info.json")
    # Chamber's own notes live beside info.json (LeRobot warns on unknown info keys).
    chamber = {
        "exporter": CREATED_BY,
        "video_mode": mode,
        "cameras": cameras,
        "action_kind": "continuous" if dim else "primitive_args",
        "outcomes": {k: outcomes.count(k) for k in ("success", "failure", "error")},
        "episodes": [
            {"episode_index": i, "trial_id": e.trial_id, "outcome": e.outcome}
            for i, e in enumerate(eps)
        ],
        "skipped": skipped,
        "notes": notes,
    }
    (out_dir / CHAMBER_META_PATH).write_text(json.dumps(chamber, indent=2) + "\n")
    written.append(CHAMBER_META_PATH)
    return LeRobotResult(
        out_dir=out_dir,
        total_episodes=len(kept),
        total_frames=len(frames),
        cameras=cameras,
        video_mode=mode,
        skipped=skipped,
        files=written,
    )


__all__ = [
    "CHAMBER_META_PATH",
    "CODEBASE_VERSION",
    "DATA_PATH",
    "EPISODES_PATH",
    "TASKS_PATH",
    "VIDEO_PATH",
    "LeRobotResult",
    "ParquetError",
    "PqColumn",
    "export_lerobot_v3",
    "read_parquet",
    "read_table",
    "write_parquet",
]
