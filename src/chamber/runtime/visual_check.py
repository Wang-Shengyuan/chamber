"""Visual self-check helpers for build tasks (3D renders, 4D videos), usable in any sandbox.

A build-task agent iterates on code that renders images or videos. To *look* at its own
output (e.g. with a VLM tool or by reading a PNG), it needs compact views: a frame strip
of a rendered `.mp4`, a contact sheet of multi-view renders, or a reference-vs-render
comparison. This module provides them with the standard library, Chamber's pure-Python
PNG codec (`chamber.runtime.png`) and, for videos only, the `ffmpeg` / `ffprobe` binaries
(no network, no Python media packages)::

    python -m chamber.runtime.visual_check strip /app/output/render.mp4 --frames 8 \\
        --out /tmp/strip.png
    python -m chamber.runtime.visual_check compare /app/input/reference.mp4 \\
        /app/output/render.mp4 --out /tmp/compare.png
    python -m chamber.runtime.visual_check sheet /app/output/views/*.png --cols 3 \\
        --out /tmp/views.png
    python -m chamber.runtime.visual_check probe /app/output/render.mp4
    python -m chamber.runtime.visual_check check        # deliverables vs build.media

`check` validates the deliverables in `$CHAMBER_BUILD_OUTPUT_DIR` against the task's
`[metadata.chamber.build.media]` expectations (`$CHAMBER_BUILD_MEDIA`): the same check a
verifier can run on the uploaded deliverables.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from chamber.sdk.png import PNG_MAGIC, decode_png, encode_png

MEDIA_ENV = "CHAMBER_BUILD_MEDIA"
OUTPUT_ENV = "CHAMBER_BUILD_OUTPUT_DIR"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


class VisualCheckError(RuntimeError):
    """A media file cannot be read, or a needed tool (ffmpeg) is missing."""


@dataclass(frozen=True)
class Image:
    """An 8-bit RGB image, row-major."""

    width: int
    height: int
    pixels: bytes

    def __post_init__(self) -> None:
        if len(self.pixels) != self.width * self.height * 3:
            raise ValueError(f"expected {self.width * self.height * 3} RGB bytes")

    def pixel(self, x: int, y: int) -> tuple[int, int, int]:
        i = (y * self.width + x) * 3
        return self.pixels[i], self.pixels[i + 1], self.pixels[i + 2]


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int
    duration: float


# --------------------------------------------------------------------------- tools


def _tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise VisualCheckError(f"`{name}` is not on PATH (needed for video files)")
    return path


def _run(args: Sequence[str], data: bytes | None = None) -> bytes:
    proc = subprocess.run(list(args), input=data, capture_output=True, check=False)
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace").strip().splitlines()[-3:]
        raise VisualCheckError(f"{Path(args[0]).name} failed: {' | '.join(tail)}")
    return proc.stdout


# --------------------------------------------------------------------------- images


def _to_rgb(width: int, height: int, channels: int, pixels: bytes) -> Image:
    if channels == 3:
        return Image(width, height, pixels)
    out = bytearray(width * height * 3)
    for i in range(width * height):
        if channels == 1:
            out[3 * i : 3 * i + 3] = bytes((pixels[i],) * 3)
        else:  # RGBA: composite over black.
            r, g, b, a = pixels[4 * i : 4 * i + 4]
            out[3 * i : 3 * i + 3] = bytes((r * a // 255, g * a // 255, b * a // 255))
    return Image(width, height, bytes(out))


def read_image(path: Path | str) -> Image:
    """Read a PNG (pure Python) or any other still image (via ffmpeg)."""
    path = Path(path)
    data = path.read_bytes()
    if data.startswith(PNG_MAGIC):
        try:
            return _to_rgb(*decode_png(data))
        except ValueError:
            pass  # e.g. 16-bit PNGs: let ffmpeg convert them.
    frames = _ffmpeg_frames(path)
    if not frames:
        raise VisualCheckError(f"{path}: no image data")
    return frames[0]


def write_image(image: Image, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_png(image.width, image.height, image.pixels, 3))
    return path


def resize(image: Image, width: int, height: int) -> Image:
    """Nearest-neighbour resize (deterministic, good enough for previews)."""
    if (width, height) == (image.width, image.height):
        return image
    xs = [min(image.width - 1, x * image.width // width) for x in range(width)]
    src, out = image.pixels, bytearray(width * height * 3)
    for y in range(height):
        row = min(image.height - 1, y * image.height // height) * image.width
        base = y * width * 3
        for x, sx in enumerate(xs):
            i = (row + sx) * 3
            out[base + 3 * x : base + 3 * x + 3] = src[i : i + 3]
    return Image(width, height, bytes(out))


def contact_sheet(
    images: Sequence[Image],
    cols: int | None = None,
    cell_width: int | None = None,
    gutter: int = 2,
    background: tuple[int, int, int] = (32, 32, 32),
) -> Image:
    """Tile `images` (resized to one cell size) into a grid, row-major."""
    if not images:
        raise ValueError("contact_sheet needs at least one image")
    cols = max(1, min(cols or len(images), len(images)))
    rows = -(-len(images) // cols)
    first = images[0]
    cw = cell_width or first.width
    ch = max(1, round(cw * first.height / first.width))
    width = cols * cw + (cols + 1) * gutter
    height = rows * ch + (rows + 1) * gutter
    out = bytearray(bytes(background) * (width * height))
    for n, img in enumerate(images):
        cell = resize(img, cw, ch)
        x0 = gutter + (n % cols) * (cw + gutter)
        y0 = gutter + (n // cols) * (ch + gutter)
        for y in range(ch):
            dst = ((y0 + y) * width + x0) * 3
            out[dst : dst + cw * 3] = cell.pixels[y * cw * 3 : (y + 1) * cw * 3]
    return Image(width, height, bytes(out))


def stack_rows(rows: Sequence[Image], gutter: int = 4) -> Image:
    """Stack images vertically (e.g. a reference strip above a render strip)."""
    width = max(r.width for r in rows)
    padded = [r if r.width == width else _pad(r, width) for r in rows]
    gap = bytes(width * 3 * gutter)
    pixels = gap.join(r.pixels for r in padded)
    return Image(width, sum(r.height for r in padded) + gutter * (len(rows) - 1), pixels)


def _pad(image: Image, width: int) -> Image:
    pad = bytes((width - image.width) * 3)
    stride = image.width * 3
    rows = (image.pixels[y * stride : (y + 1) * stride] + pad for y in range(image.height))
    return Image(width, image.height, b"".join(rows))


# --------------------------------------------------------------------------- videos


def probe_video(path: Path | str) -> VideoInfo:
    """Size, frame rate, decoded frame count and duration of a video (ffprobe)."""
    out = _run(
        [
            _tool("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_frames:format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    data = json.loads(out)
    streams = data.get("streams") or []
    if not streams:
        raise VisualCheckError(f"{path}: no video stream")
    s = streams[0]
    rate = s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1"
    fps = float(Fraction(rate)) if rate not in ("0/0", "") else 0.0
    frames = int(s.get("nb_read_frames") or 0)
    duration = float((data.get("format") or {}).get("duration") or (frames / fps if fps else 0))
    return VideoInfo(int(s["width"]), int(s["height"]), fps, frames, duration)


def _ffmpeg_frames(path: Path, size: tuple[int, int] | None = None) -> list[Image]:
    """Decode every frame of `path` to RGB (optionally scaled to `size`)."""
    if size is None:
        info = probe_video(path)
        size = (info.width, info.height)
    w, h = size
    args = [_tool("ffmpeg"), "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h}:flags=neighbor"]
    raw = _run([*args, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    frame = w * h * 3
    return [Image(w, h, raw[i : i + frame]) for i in range(0, len(raw) - frame + 1, frame)]


def read_video_frames(
    path: Path | str, count: int | None = None, size: tuple[int, int] | None = None
) -> list[Image]:
    """All frames of a video, or `count` evenly spaced ones (first and last included)."""
    frames = _ffmpeg_frames(Path(path), size)
    if count is None or count >= len(frames):
        return frames
    return [frames[i] for i in sample_indices(len(frames), count)]


def sample_indices(total: int, count: int) -> list[int]:
    """`count` evenly spaced indices in `range(total)`, including both ends."""
    if total <= 0 or count <= 0:
        return []
    if count == 1:
        return [0]
    return sorted({round(i * (total - 1) / (count - 1)) for i in range(count)})


def write_video(frames: Sequence[Image], path: Path | str, fps: float = 24.0) -> Path:
    """Encode RGB frames as an H.264 `.mp4` (yuv420p, bit-exact, no metadata)."""
    if not frames:
        raise ValueError("write_video needs frames")
    w, h = frames[0].width, frames[0].height
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            _tool("ffmpeg"),
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:g}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            str(path),
        ],
        b"".join(f.pixels for f in frames),
    )
    return path


def frame_strip(path: Path | str, frames: int = 8, cell_width: int = 160) -> Image:
    """One row of `frames` evenly spaced frames of a video (or image sequence dir)."""
    images = _media_frames(Path(path), frames)
    return contact_sheet(images, cols=len(images), cell_width=cell_width)


def compare(
    reference: Path | str, candidate: Path | str, frames: int = 8, cell_width: int = 160
) -> Image:
    """Reference strip (top) above candidate strip (bottom), same sampling."""
    return stack_rows(
        [frame_strip(reference, frames, cell_width), frame_strip(candidate, frames, cell_width)]
    )


def _media_frames(path: Path, count: int | None) -> list[Image]:
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if count is not None and count < len(files):
            files = [files[i] for i in sample_indices(len(files), count)]
        return [read_image(p) for p in files]
    if path.suffix.lower() in IMAGE_SUFFIXES:
        return [read_image(path)]
    return read_video_frames(path, count)


# --------------------------------------------------------------------------- deliverables


def _media_info(path: Path, kind: str) -> dict[str, Any]:
    if kind == "image":
        img = read_image(path)
        return {"width": img.width, "height": img.height}
    if kind == "image_sequence":
        frames = _media_frames(path, None)
        first = frames[0] if frames else None
        return {
            "frames": len(frames),
            "width": first.width if first else 0,
            "height": first.height if first else 0,
        }
    return asdict(probe_video(path))


def check_media(
    output_dir: Path | str | None = None, media: Mapping[str, Mapping[str, Any]] | None = None
) -> dict[str, Any]:
    """Check deliverables against `build.media` (default: `$CHAMBER_BUILD_MEDIA`).

    Returns `{"ok": bool, "deliverables": {name: {"info": ..., "problems": [...]}}}`.
    """
    root = Path(output_dir or os.environ.get(OUTPUT_ENV) or "/app/output")
    if media is None:
        media = json.loads(os.environ.get(MEDIA_ENV) or "{}")
    report: dict[str, Any] = {}
    for name, spec in sorted(media.items()):
        path = root / name
        problems: list[str] = []
        info: dict[str, Any] = {}
        if not path.exists():
            problems.append("missing")
        else:
            try:
                info = _media_info(path, spec["type"])
            except (VisualCheckError, ValueError, OSError) as exc:
                problems.append(f"unreadable: {exc}")
        if info:
            for key in ("width", "height", "frames"):
                if spec.get(key) is not None and info.get(key) != spec[key]:
                    problems.append(f"{key} = {info.get(key)}, expected {spec[key]}")
            if spec.get("min_frames") is not None and info.get("frames", 0) < spec["min_frames"]:
                problems.append(f"frames = {info.get('frames')}, expected >= {spec['min_frames']}")
            if spec.get("fps") is not None and abs(info.get("fps", 0.0) - spec["fps"]) > 0.01:
                problems.append(f"fps = {info.get('fps')}, expected {spec['fps']}")
        report[name] = {"info": info, "problems": problems}
    return {"ok": all(not r["problems"] for r in report.values()), "deliverables": report}


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m chamber.runtime.visual_check",
        description="Frame strips, contact sheets and media checks for visual self-debugging.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("strip", help="evenly spaced frames of a video / image dir in one row")
    p.add_argument("media", type=Path)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--cell-width", type=int, default=160)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("compare", help="reference strip above candidate strip")
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--cell-width", type=int, default=160)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("sheet", help="grid of still images (e.g. multi-view renders)")
    p.add_argument("images", type=Path, nargs="+")
    p.add_argument("--cols", type=int)
    p.add_argument("--cell-width", type=int, default=256)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("probe", help="video size / fps / frame count as JSON")
    p.add_argument("media", type=Path)
    p = sub.add_parser("check", help="deliverables vs $CHAMBER_BUILD_MEDIA, as JSON")
    p.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "strip":
            write_image(frame_strip(args.media, args.frames, args.cell_width), args.out)
        elif args.cmd == "compare":
            sheet = compare(args.reference, args.candidate, args.frames, args.cell_width)
            write_image(sheet, args.out)
        elif args.cmd == "sheet":
            images = [read_image(p) for p in args.images]
            write_image(contact_sheet(images, args.cols, args.cell_width), args.out)
        elif args.cmd == "probe":
            print(json.dumps(asdict(probe_video(args.media)), indent=2))
            return 0
        else:
            report = check_media(args.output_dir)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report["ok"] else 1
    except (VisualCheckError, OSError, ValueError) as exc:
        print(f"visual_check: {exc}", file=sys.stderr)
        return 2
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "Image",
    "VideoInfo",
    "VisualCheckError",
    "check_media",
    "compare",
    "contact_sheet",
    "frame_strip",
    "probe_video",
    "read_image",
    "read_video_frames",
    "resize",
    "sample_indices",
    "stack_rows",
    "write_image",
    "write_video",
]
