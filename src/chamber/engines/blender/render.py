"""Headless multi-view renderer: 6 canonical lit views + an optional turntable MP4.

Host side (engine venv / any Python):

    from chamber.engines.blender.render import render_multiview
    manifest = render_multiview("bracket.stl", "renders/", views=6, turntable_mp4=True)

runs this same file inside Blender:

    blender -b --factory-startup --disable-autoexec --python render.py -- \\
        --input X --out DIR [--views front,back,...] [--turntable N] ...

The in-Blender half loads a `.blend` (auto-run scripts off), `.stl` or `.obj`,
replaces cameras and lights with a fixed rig (grey world + key sun), frames the
bounding sphere of all renderable meshes, and renders with Cycles at a fixed seed
and sample count with no denoiser (deterministic). The device is chosen with
`--device auto|cpu|cuda|optix`: `auto` tries the GPU only when one is visible and
falls back to the CPU when a GPU render fails or comes out black, so a render
never silently produces an empty frame. Per-view stats (mean / std / object
coverage vs. the known background) go to `<out>/manifest.json`.

The in-Blender half uses only the stdlib, `bpy`, `mathutils` and Blender's numpy.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

VIEW_DIRECTIONS = {
    "front": (0.0, -1.0, 0.0),
    "back": (0.0, 1.0, 0.0),
    "left": (-1.0, 0.0, 0.0),
    "right": (1.0, 0.0, 0.0),
    "top": (0.0, 0.0, 1.0),
    "iso": (1.0, -1.0, 0.8),
}
CANONICAL_VIEWS = tuple(VIEW_DIRECTIONS)
WORLD_COLOR = (0.30, 0.32, 0.36)
DEFAULT_COLOR = (0.50, 0.56, 0.66)
BLENDER_ENV = "CHAMBER_BLENDER"


class RenderError(RuntimeError):
    """Blender exited without writing a render manifest."""


# =========================================================================== host side


def find_blender(explicit: str | None = None) -> str | None:
    """`explicit` > `$CHAMBER_BLENDER` > `blender` on PATH > `$CHAMBER_ENGINE_VENV/bin/blender`."""
    for candidate in (explicit, os.environ.get(BLENDER_ENV)):
        if candidate:
            return candidate
    found = shutil.which("blender")
    if found:
        return found
    venv = os.environ.get("CHAMBER_ENGINE_VENV")
    if venv and (Path(venv) / "bin" / "blender").exists():
        return str(Path(venv) / "bin" / "blender")
    return None


def blender_command(script: Path, blender: str | None = None) -> list[str]:
    exe = find_blender(blender)
    if exe is None:
        raise RenderError("Blender not found: put it on PATH or set $CHAMBER_BLENDER")
    return [exe, "-b", "--factory-startup", "--disable-autoexec", "--python", str(script), "--"]


def run_blender(
    script: Path, args: list[str], *, blender: str | None = None, timeout: float = 900
) -> subprocess.CompletedProcess:
    cmd = blender_command(script, blender) + args
    env = dict(os.environ)
    env.setdefault("HOME", "/tmp")
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)


def render_multiview(
    input_path: str | Path,
    out_dir: str | Path,
    views: int | list[str] = 6,
    turntable_mp4: bool = True,
    *,
    resolution: int = 512,
    samples: int = 32,
    turntable_frames: int = 36,
    turntable_resolution: int = 320,
    device: str = "auto",
    threads: int | None = None,
    blender: str | None = None,
    timeout: float = 900,
) -> dict:
    """Render `input_path` (.blend/.stl/.obj) into `out_dir`; return the manifest dict."""
    names = list(CANONICAL_VIEWS[: int(views)]) if isinstance(views, int) else list(views)
    unknown = set(names) - set(VIEW_DIRECTIONS)
    if unknown:
        raise ValueError(f"Unknown views {sorted(unknown)}; choose from {CANONICAL_VIEWS}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    args = [
        "--input", str(Path(input_path).resolve()),
        "--out", str(out.resolve()),
        "--views", ",".join(names),
        "--resolution", str(resolution),
        "--samples", str(samples),
        "--turntable", str(turntable_frames if turntable_mp4 else 0),
        "--turntable-resolution", str(turntable_resolution),
        "--device", device,
        "--threads", str(threads or default_threads()),
    ]  # fmt: skip
    proc = run_blender(Path(__file__).resolve(), args, blender=blender, timeout=timeout)
    (out / "blender.log").write_text(
        proc.stdout[-20000:] + "\n--- stderr ---\n" + proc.stderr[-20000:]
    )
    manifest = out / "manifest.json"
    if proc.returncode != 0 or not manifest.is_file():
        tail = (proc.stderr or proc.stdout)[-2000:]
        raise RenderError(f"Blender render failed (rc={proc.returncode}): {tail}")
    return json.loads(manifest.read_text())


def default_threads() -> int:
    raw = os.environ.get("CHAMBER_BLENDER_THREADS")
    if raw:
        return max(1, int(raw))
    return max(1, min(8, os.cpu_count() or 1))


# =========================================================================== in Blender


def _read_stl(path):
    import struct

    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) >= 84:
        (count,) = struct.unpack_from("<I", data, 80)
        if len(data) == 84 + 50 * count:
            tris = []
            for i in range(count):
                vals = struct.unpack_from("<12f", data, 84 + 50 * i)
                tris.append((vals[3:6], vals[6:9], vals[9:12]))
            return tris
    coords = [
        tuple(float(v) for v in line.split()[1:4])
        for line in data.decode("utf-8", "replace").splitlines()
        if line.strip().lower().startswith("vertex")
    ]
    return [tuple(coords[i : i + 3]) for i in range(0, len(coords) - 2, 3)]


def _read_obj(path):
    verts, tris = [], []
    with open(path, errors="replace") as fh:
        lines = fh.read().splitlines()
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append(tuple(float(v) for v in parts[1:4]))
        elif parts[0] == "f":
            idx = [int(p.split("/")[0]) for p in parts[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            for k in range(1, len(idx) - 1):
                tris.append((verts[idx[0]], verts[idx[k]], verts[idx[k + 1]]))
    return tris


def _mesh_object(bpy, name, tris):
    verts, faces, index = [], [], {}
    for tri in tris:
        face = []
        for v in tri:
            key = (round(v[0], 6), round(v[1], 6), round(v[2], 6))
            if key not in index:
                index[key] = len(verts)
                verts.append(key)
            face.append(index[key])
        if len(set(face)) == 3:
            faces.append(face)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _load_scene(bpy, path):
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".blend":
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        tris = _read_stl(path) if suffix == ".stl" else _read_obj(path)
        _mesh_object(bpy, os.path.splitext(os.path.basename(path))[0], tris)
    scene = bpy.context.scene
    for obj in list(scene.objects):
        if obj.type in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    return scene


def _default_material(bpy):
    mat = bpy.data.materials.new("ChamberDefault")
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*DEFAULT_COLOR, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    mat.diffuse_color = (*DEFAULT_COLOR, 1.0)
    return mat


def _renderable_meshes(scene):
    return [o for o in scene.objects if o.type == "MESH" and not o.hide_render]


def _bounds(meshes):
    from mathutils import Vector

    lo = Vector((math.inf,) * 3)
    hi = Vector((-math.inf,) * 3)
    for obj in meshes:
        for corner in obj.bound_box:
            world = obj.matrix_world @ Vector(corner)
            lo = Vector(map(min, lo, world))
            hi = Vector(map(max, hi, world))
    if not meshes:
        lo, hi = Vector((-1, -1, -1)), Vector((1, 1, 1))
    return lo, hi


def _setup_world(bpy, scene):
    world = bpy.data.worlds.new("ChamberWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*WORLD_COLOR, 1.0)
    bg.inputs["Strength"].default_value = 0.8
    scene.world = world
    sun_data = bpy.data.lights.new("ChamberKey", type="SUN")
    sun_data.energy = 4.0
    sun_data.angle = math.radians(8)
    sun = bpy.data.objects.new("ChamberKey", sun_data)
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(35))
    scene.collection.objects.link(sun)


def _setup_device(bpy, scene, want):
    scene.cycles.device = "CPU"
    if want == "cpu":
        return "CPU"
    if os.environ.get("CUDA_VISIBLE_DEVICES", "unset") == "":
        return "CPU"  # Sandbox without a leased GPU.
    prefs = bpy.context.preferences.addons["cycles"].preferences
    kinds = ["CUDA", "OPTIX"] if want == "auto" else [want.upper()]
    for kind in kinds:
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except Exception:  # noqa: BLE001 - backend not compiled in / no driver.
            continue
        gpus = [d for d in prefs.devices if d.type == kind]
        if not gpus:
            continue
        for d in prefs.devices:
            d.use = d.type == kind
        scene.cycles.device = "GPU"
        return kind
    return "CPU"


def _image_stats(bpy, path):
    import numpy as np

    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    rgb = px.reshape(h, w, 4)[:, :, :3]
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0)
    coverage = float((np.abs(rgb - bg).max(axis=2) > 0.04).mean())
    return {
        "width": int(w),
        "height": int(h),
        "mean": float(lum.mean()),
        "std": float(lum.std()),
        "min": float(lum.min()),
        "max": float(lum.max()),
        "background": [float(v) for v in bg],
        "coverage": coverage,
        "nonblack": bool(lum.mean() > 0.02 and lum.max() > 0.1),
    }


def _camera_rotation(direction):
    from mathutils import Euler, Vector

    if direction[0] == 0 and direction[1] == 0:
        return Euler((0.0, 0.0, 0.0)).to_quaternion()  # Top: look down -Z, +Y up.
    return (-Vector(direction)).to_track_quat("-Z", "Y")


def _render_views(bpy, scene, cam, names, center, distance, out_dir):
    from mathutils import Vector

    results = {}
    for name in names:
        d = Vector(VIEW_DIRECTIONS[name]).normalized()
        cam.location = center + d * distance
        cam.rotation_mode = "QUATERNION"
        cam.rotation_quaternion = _camera_rotation(tuple(d))
        path = os.path.join(out_dir, f"{name}.png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        results[name] = {"path": f"{name}.png", **_image_stats(bpy, path)}
    return results


def _turntable(bpy, scene, cam, center, distance, frames, resolution, out_dir):
    from mathutils import Vector

    pivot = bpy.data.objects.new("ChamberPivot", None)
    scene.collection.objects.link(pivot)
    pivot.location = center
    d = Vector(VIEW_DIRECTIONS["iso"]).normalized()
    cam.parent = pivot
    cam.location = d * distance
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = _camera_rotation(tuple(d))
    for i in range(frames):
        pivot.rotation_euler = (0.0, 0.0, 2 * math.pi * i / frames)
        pivot.keyframe_insert("rotation_euler", frame=i + 1)
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.fps = 12
    scene.render.resolution_x = scene.render.resolution_y = resolution
    scene.cycles.samples = max(4, scene.cycles.samples // 2)
    path = os.path.join(out_dir, "turntable.mp4")
    try:
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
        scene.render.filepath = os.path.join(out_dir, "turntable_")
        bpy.ops.render.render(animation=True)
        made = sorted(f for f in os.listdir(out_dir) if f.startswith("turntable_"))
        if not made:
            raise RuntimeError("no turntable output")
        os.replace(os.path.join(out_dir, made[-1]), path)
        return {"path": "turntable.mp4", "frames": frames, "bytes": os.path.getsize(path)}
    except Exception as exc:  # noqa: BLE001 - fall back to PNG frames + system ffmpeg.
        frames_dir = os.path.join(out_dir, "turntable_frames")
        os.makedirs(frames_dir, exist_ok=True)
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = os.path.join(frames_dir, "f_")
        bpy.ops.render.render(animation=True)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            return {"path": None, "frames": frames, "error": f"no ffmpeg ({exc})"}
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-framerate", "12", "-i",
             os.path.join(frames_dir, "f_%04d.png"), "-pix_fmt", "yuv420p", path],
            check=True,
        )  # fmt: skip
        shutil.rmtree(frames_dir, ignore_errors=True)
        return {"path": "turntable.mp4", "frames": frames, "bytes": os.path.getsize(path)}


def blender_main(argv):
    import bpy

    p = argparse.ArgumentParser(prog="render.py")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--views", default=",".join(CANONICAL_VIEWS))
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--turntable", type=int, default=0)
    p.add_argument("--turntable-resolution", type=int, default=320)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "optix"])
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args(argv[argv.index("--") + 1 :] if "--" in argv else [])
    os.makedirs(args.out, exist_ok=True)

    scene = _load_scene(bpy, args.input)
    meshes = _renderable_meshes(scene)
    default = None
    for obj in meshes:
        if not obj.material_slots or all(s.material is None for s in obj.material_slots):
            default = default or _default_material(bpy)
            obj.data.materials.clear()
            obj.data.materials.append(default)
    _setup_world(bpy, scene)
    lo, hi = _bounds(meshes)
    center = (lo + hi) / 2
    radius = max((hi - lo).length / 2, 1e-6)

    cam_data = bpy.data.cameras.new("ChamberCam")
    cam_data.lens = 50
    cam_data.sensor_fit = "AUTO"
    cam = bpy.data.objects.new("ChamberCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    fov = cam_data.angle
    distance = radius / math.sin(fov / 2) * 1.08
    cam_data.clip_start = max(distance - radius * 1.5, distance * 1e-3)
    cam_data.clip_end = distance + radius * 1.5

    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.seed = 0
    scene.render.threads_mode = "FIXED"
    scene.render.threads = args.threads
    scene.render.resolution_x = scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    names = [n for n in args.views.split(",") if n]
    device = _setup_device(bpy, scene, args.device)
    fallback = None
    try:
        views = _render_views(bpy, scene, cam, names, center, distance, args.out)
        if device != "CPU" and not all(v["nonblack"] for v in views.values()):
            raise RuntimeError(f"{device} render came out black")
    except Exception as exc:  # noqa: BLE001 - deterministic CPU fallback.
        if device == "CPU":
            raise
        fallback = f"{device} failed: {exc}"
        device = _setup_device(bpy, scene, "cpu")
        views = _render_views(bpy, scene, cam, names, center, distance, args.out)

    turntable = None
    if args.turntable > 0:
        turntable = _turntable(
            bpy, scene, cam, center, distance, args.turntable, args.turntable_resolution, args.out
        )
    manifest = {
        "input": args.input,
        "blender_version": bpy.app.version_string,
        "engine": "CYCLES",
        "device": device,
        "device_fallback": fallback,
        "samples": args.samples,
        "seed": 0,
        "bbox_min": list(lo),
        "bbox_max": list(hi),
        "mesh_objects": [o.name for o in meshes],
        "views": views,
        "turntable": turntable,
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("chamber-render: ok", device, {k: round(v["coverage"], 3) for k, v in views.items()})


if __name__ == "__main__":
    blender_main(sys.argv)
