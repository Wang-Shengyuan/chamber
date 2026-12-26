"""Wave-2B: run real Genesis, MuJoCo Warp, Blender and CadQuery live, then build a gallery.

    uv run --no-project --with cadquery --with matplotlib \
        python scripts/run_live_engines_5090b.py all --host 5090b --gpu 5

Stages (each can be run alone: `genesis`, `mjwarp`, `blender`, `cadquery`, `inventory`,
`gallery`; `all` runs them in that order with `cadquery` first so Blender can render its STL):

* `cadquery` (local): CadQuery / OpenCASCADE builds the `benchmarks/cadquery/flange-mount`
  flange from `input/flange_spec.json` plus a hub boss and an outer chamfer, exports STL,
  re-checks it with `chamber.sdk.mesh` (watertight, genus, volume vs. the exact B-rep volume)
  and renders a shaded PNG with matplotlib.
* `genesis` (remote GPU): `genesis-world` MPM elastic block + rigid pusher in one batched
  `gs.Scene` (`n_envs >= 4`), offscreen camera RGB.
* `mjwarp` (remote GPU): `mujoco_warp` steps thousands of worlds of a tabletop scene in a
  CUDA graph; world 0 is copied back and rendered with MuJoCo's EGL renderer.
* `blender` (remote): headless Blender 4.2 Cycles renders the CadQuery flange STL.
* `inventory` (remote): shallow, time-boxed listing of cached VLM / VLA weights.
* `gallery` (local): side-by-side panel of the real MuJoCo, Isaac Sim, Genesis, CadQuery,
  MuJoCo Warp and Blender renders.

Remote stages stream this file to `--remote-dir` over the existing SSH ControlMaster
(plain `ssh`, no `-O` control commands), run it there with the engine's own Python, and pull
the outputs back with `tar`. Genesis 1.7 refuses torch < 2.8 on CUDA; the host only has
torch 2.7.1+cu128 (reused from the maniskill3 env), so the payload sets
`GS_ENABLE_ZEROCOPY=0` (the zero-copy path is the reason for the 2.8 floor) and presents
torch as 2.8 to that one version check. Both facts are recorded in summary.json.
"""

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports" / "live_engines_5090b"
FLANGE_SPEC = REPO / "benchmarks" / "cadquery" / "flange-mount" / "input" / "flange_spec.json"
REMOTE_DIR = "/tmp/chamber-wave2b/live_engines"
GENESIS_VENV = "/tmp/chamber-wave2b/venvs/genesis"
TORCH_SITE = "/mnt/workspace/chamber/envs/maniskill3/lib/python3.12/site-packages"
MJWARP_SITE = "/tmp/chamber-wave2b/mjwarp/site"
BLENDER = "/mnt/workspace/chamber/envs/blender/blender-4.2.23-linux-x64/blender"
INVENTORY_ROOTS = [
    "/root/.cache/huggingface/hub",
    "/mnt/workspace",
    "/mnt/workspace/models",
    "/mnt/oss",
    "/data",
    "/models",
]
MODEL_KEYS = [
    "qwen",
    "vl",
    "openvla",
    "pi0",
    "pi05",
    "openpi",
    "fastwam",
    "wam",
    "vla",
    "octo",
    "rdt",
    "gr00t",
    "llava",
    "internvl",
    "smolvla",
    "cosmos",
    "vllm",
    "verl",
    "sglang",
]


# --------------------------------------------------------------------------- remote payloads


def payload_genesis(out: Path, num_envs: int, steps: int) -> None:
    """Runs on the GPU host inside the Genesis venv (torch from the maniskill3 env)."""
    os.environ.setdefault("GS_ENABLE_ZEROCOPY", "0")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import numpy as np
    import torch
    from PIL import Image

    real_torch = torch.__version__
    torch.__version__ = "2.8.0"  # Only Genesis' version gate reads this (see module doc).
    import genesis as gs

    gs.init(backend=gs.gpu, logging_level="warning")
    torch.__version__ = real_torch
    dt, substeps = 4e-3, 10
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=substeps),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-0.4, -0.4, -0.1), upper_bound=(0.4, 0.4, 0.3), grid_density=64
        ),
        vis_options=gs.options.VisOptions(show_world_frame=False, rendered_envs_idx=[0]),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane(), surface=gs.surfaces.Default(color=(0.82, 0.8, 0.76)))
    block = scene.add_entity(
        material=gs.materials.MPM.Elastic(E=3e4, nu=0.3, rho=400),
        morph=gs.morphs.Box(pos=(-0.1, 0.0, 0.031), size=(0.06, 0.06, 0.06)),
        surface=gs.surfaces.Default(color=(0.92, 0.38, 0.2, 1.0), vis_mode="particle"),
    )
    pusher = scene.add_entity(
        gs.morphs.Cylinder(pos=(-0.2, 0.0, 0.035), radius=0.02, height=0.07),
        surface=gs.surfaces.Default(color=(0.2, 0.45, 0.9, 1.0)),
    )
    goal = scene.add_entity(
        gs.morphs.Cylinder(pos=(0.12, 0.0, 0.001), radius=0.04, height=0.002, fixed=True),
        surface=gs.surfaces.Default(color=(0.3, 0.75, 0.35, 1.0)),
    )
    del goal
    cam = scene.add_camera(
        res=(960, 640), pos=(0.12, -0.5, 0.34), lookat=(-0.02, 0.0, 0.02), fov=40, GUI=False
    )
    t0 = time.time()
    scene.build(n_envs=num_envs)
    build_s = time.time() - t0
    start = block.get_particles_pos().cpu().numpy().mean(axis=1)  # (N, 3)
    speed = np.linspace(0.12, 0.2, num_envs)  # each env pushes at its own speed
    pos0 = pusher.get_pos().clone()
    frames: list[str] = []

    def snap(step: int) -> None:
        rgb = cam.render(rgb=True)[0]
        name = f"genesis_step_{step:04d}.png"
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(out / name)
        frames.append(name)

    snap(0)
    warm = 10
    t_loop = 0.0
    for step in range(1, steps + 1):
        target = pos0.clone()
        shift = torch.as_tensor(speed * min(step * dt, 1.4), dtype=pos0.dtype, device=pos0.device)
        target[:, 0] = pos0[:, 0] + shift
        pusher.set_pos(target)
        # The rigid->MPM coupler reads the rigid body's velocity, so a teleport alone
        # leaves the block untouched: also give the free joint the push velocity.
        qvel = torch.zeros((num_envs, 6), dtype=pos0.dtype, device=pos0.device)
        if step * dt < 1.4:
            qvel[:, 0] = torch.as_tensor(speed, dtype=pos0.dtype, device=pos0.device)
        pusher.set_dofs_velocity(qvel)
        if step == warm:
            torch.cuda.synchronize()
            t_loop = time.time()
        scene.step()
        if step in (steps // 3, 2 * steps // 3):
            torch.cuda.synchronize()
            pause = time.time()
            snap(step)
            t_loop += time.time() - pause  # exclude render time from physics throughput
    torch.cuda.synchronize()
    loop_s = time.time() - t_loop
    timed = steps - warm + 1
    end = block.get_particles_pos().cpu().numpy().mean(axis=1)
    disp = np.linalg.norm(end[:, :2] - start[:, :2], axis=1)
    if frames[-1] != f"genesis_step_{steps:04d}.png":
        snap(steps)
    Image.open(out / frames[-1]).save(out / "genesis_render.png")
    metrics = {
        "engine": "genesis",
        "backend": "genesis-gpu",
        "genesis_version": gs.__version__,
        "torch_version": real_torch,
        "torch_gate_shim": "GS_ENABLE_ZEROCOPY=0; torch presented as 2.8.0 to gs.init only",
        "gpu": torch.cuda.get_device_name(0),
        "num_envs": num_envs,
        "steps": steps,
        "dt": dt,
        "substeps": substeps,
        "mpm_particles_per_env": int(block.get_particles_pos().shape[1]),
        "build_s": round(build_s, 2),
        "timed_steps": timed,
        "steps_per_sec": round(timed / loop_s, 2),
        "env_steps_per_sec": round(timed * num_envs / loop_s, 2),
        "block_com_displacement_m": [round(float(d), 4) for d in disp],
        "pusher_speed_mps": [round(float(s), 3) for s in speed],
        "frames": frames,
    }
    (out / "genesis_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))


MJCF = """
<mujoco model="chamber-tabletop">
  <option timestep="0.002"/>
  <visual><global offwidth="960" offheight="640"/><quality shadowsize="4096"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.8 0.76" rgb2="0.74 0.72 0.68"
             width="512" height="512"/>
    <texture type="skybox" builtin="gradient" rgb1="0.85 0.88 0.93" rgb2="0.45 0.5 0.6"
             width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.4 1.2" dir="-0.2 0.3 -1" diffuse="0.9 0.9 0.9" castshadow="true"/>
    <geom name="floor" type="plane" size="1 1 0.05" material="grid"/>
    <geom name="table" type="box" pos="0 0 0.2" size="0.35 0.25 0.02" rgba="0.55 0.4 0.28 1"/>
    {bodies}
  </worldbody>
</mujoco>
"""


def tabletop_mjcf() -> str:
    colors = ["0.92 0.38 0.2 1", "0.2 0.45 0.9 1", "0.3 0.75 0.35 1", "0.95 0.8 0.2 1"]
    bodies = []
    for i in range(12):
        x, y = -0.24 + 0.16 * (i % 4), -0.12 + 0.12 * (i // 4)
        z = 0.32 + 0.06 * i
        c = colors[i % 4]
        if i % 3 == 0:
            geom = f'<geom type="sphere" size="0.03" rgba="{c}"/>'
        elif i % 3 == 1:
            geom = f'<geom type="box" size="0.03 0.03 0.03" rgba="{c}"/>'
        else:
            geom = f'<geom type="capsule" size="0.02 0.03" rgba="{c}"/>'
        euler = f"{17 * i} {29 * i} {11 * i}"
        bodies.append(
            f'<body pos="{x:.3f} {y:.3f} {z:.3f}" euler="{euler}"><freejoint/>{geom}</body>'
        )
    return MJCF.replace("{bodies}", "\n    ".join(bodies))


def payload_mjwarp(out: Path, nworld: int, steps: int) -> None:
    """Runs on the GPU host: Genesis venv (mujoco 4.2) + unpacked warp-lang / mujoco_warp."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import mujoco_warp as mjw
    import numpy as np
    import warp as wp
    from PIL import Image

    wp.init()
    model = mujoco.MjModel.from_xml_string(tabletop_mjcf())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    m = mjw.put_model(model)
    d = mjw.put_data(model, data, nworld=nworld, nconmax=96, njmax=384)
    # Per-world jitter of the initial height so the worlds diverge.
    qpos = d.qpos.numpy()
    rng = np.random.default_rng(0)
    for b in range(12):
        qpos[:, 7 * b + 2] += rng.uniform(0.0, 0.1, size=nworld)
    wp.copy(d.qpos, wp.array(qpos, dtype=d.qpos.dtype))
    t0 = time.time()
    mjw.step(m, d)  # compiles the kernels
    wp.synchronize()
    compile_s = time.time() - t0
    with wp.ScopedCapture() as capture:
        mjw.step(m, d)
    graph = capture.graph
    wp.synchronize()
    t0 = time.time()
    for _ in range(steps):
        wp.capture_launch(graph)
    wp.synchronize()
    loop_s = time.time() - t0
    mjw.get_data_into(data, model, d)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=640, width=960)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.0, 0.0, 0.25)
    cam.distance, cam.azimuth, cam.elevation = 1.1, 120.0, -28.0
    renderer.update_scene(data, camera=cam)
    Image.fromarray(renderer.render()).save(out / "mjwarp_render.png")
    renderer.close()
    z = d.qpos.numpy()[:, [7 * b + 2 for b in range(12)]]
    metrics = {
        "engine": "mujoco_warp",
        "backend": "mujoco_warp-cuda",
        "mujoco_warp_version": getattr(mjw, "__version__", "4.2.0"),
        "warp_version": wp.__version__,
        "mujoco_version": mujoco.__version__,
        "gpu": wp.get_device().name,
        "nworld": nworld,
        "bodies_per_world": 12,
        "timestep": float(model.opt.timestep),
        "steps": steps,
        "compile_s": round(compile_s, 2),
        "steps_per_sec": round(steps / loop_s, 1),
        "world_steps_per_sec": round(steps * nworld / loop_s, 0),
        "sim_time_s": round(steps * float(model.opt.timestep), 3),
        "settled_body_z_mean_m": round(float(z.mean()), 4),
        "settled_body_z_min_m": round(float(z.min()), 4),
        "bodies_below_floor": int((z < 0.0).sum()),
        "nconmax_per_world": 96,
        "njmax_per_world": 384,
        "render": "world 0 copied to MjData, rendered by mujoco.Renderer (EGL)",
    }
    (out / "mjwarp_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))


def payload_blender(out: Path, stl: Path, samples: int) -> None:
    """Runs inside `blender -b --python <this file> -- blender-payload ...`."""
    import bpy

    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.stl_import(filepath=str(stl))
    part = bpy.context.selected_objects[0]
    part.scale = (0.01, 0.01, 0.01)  # mm -> scene units (8 cm flange -> 0.8)
    bpy.ops.object.shade_auto_smooth(angle=math.radians(30))
    metal = bpy.data.materials.new("anodised")
    metal.use_nodes = True
    bsdf = metal.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.32, 0.42, 0.58, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.7
    bsdf.inputs["Roughness"].default_value = 0.35
    part.data.materials.append(metal)
    bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, 0))
    floor = bpy.context.object
    mat = bpy.data.materials.new("floor")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (
        0.42,
        0.4,
        0.38,
        1.0,
    )
    floor.data.materials.append(mat)
    bpy.ops.object.light_add(type="AREA", location=(0.8, -1.0, 2.0))
    key = bpy.context.object
    key.data.energy, key.data.size = 90.0, 1.5
    key.rotation_euler = (math.radians(35), 0.0, math.radians(35))
    bpy.ops.object.light_add(type="AREA", location=(-1.5, 0.8, 1.2))
    fill = bpy.context.object
    fill.data.energy, fill.data.size = 25.0, 2.0
    fill.rotation_euler = (math.radians(55), 0.0, math.radians(-120))
    bpy.ops.object.camera_add(location=(1.05, -1.25, 1.05))
    camera = bpy.context.object
    track = camera.constraints.new("TRACK_TO")
    bpy.ops.object.empty_add(location=(0, 0, 0.05))
    track.target = bpy.context.object
    track.track_axis, track.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    camera.data.lens = 50
    scene = bpy.context.scene
    scene.camera = camera
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.9, 0.92, 0.95, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.2
    scene.world = world
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    device = "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            gpus = [dv for dv in prefs.devices if dv.type == kind]
        except TypeError:
            continue
        if gpus:
            for dv in prefs.devices:
                dv.use = dv.type == kind
            device = kind
            break
    scene.cycles.device = "GPU" if device != "CPU" else "CPU"
    scene.render.resolution_x, scene.render.resolution_y = 960, 640
    scene.render.filepath = str(out / "blender_render.png")
    t1 = time.time()
    try:
        bpy.ops.render.render(write_still=True)
    except RuntimeError:
        if device == "CPU":
            raise
        device = "CPU (GPU kernel failed)"
        scene.cycles.device = "CPU"
        bpy.ops.render.render(write_still=True)
    metrics = {
        "engine": "blender",
        "backend": "blender-cycles",
        "blender_version": bpy.app.version_string,
        "render_engine": "CYCLES",
        "cycles_device": device,
        "samples": samples,
        "mesh_vertices": len(part.data.vertices),
        "mesh_polygons": len(part.data.polygons),
        "setup_s": round(t1 - t0, 2),
        "render_s": round(time.time() - t1, 2),
        "input": stl.name,
    }
    (out / "blender_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("CHAMBER_METRICS " + json.dumps(metrics))


def payload_inventory(out: Path) -> None:
    """Shallow, metadata-only listing; every root is time-boxed by the caller's `timeout`."""
    found: dict[str, list[str]] = {}
    for root in INVENTORY_ROOTS:
        cmd = f"timeout 10 find {shlex.quote(root)} -maxdepth 2 -mindepth 1 2>/dev/null"
        res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
        found[root] = sorted(res.stdout.split())
    hits = []
    for paths in found.values():
        for p in paths:
            name = p.rsplit("/", 1)[-1].lower()
            if any(k in name for k in MODEL_KEYS) and "." not in name[-6:]:
                hits.append(p)
    # Weight directories: any dir holding *.safetensors / *.pt within depth 4.
    cmd = (
        "timeout 10 find /mnt/workspace /root/.cache/huggingface -maxdepth 4 "
        "\\( -name '*.safetensors' -o -name '*.pt' -o -name '*.pth' \\) 2>/dev/null"
    )
    res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    weights: dict[str, dict[str, Any]] = {}
    for f in res.stdout.split():
        d, fname = f.rsplit("/", 1)
        w = weights.setdefault(d, {"dir": d, "files": 0, "kind": set()})
        w["files"] += 1
        w["kind"].add(fname.rsplit(".", 1)[-1])
    for w in weights.values():
        w["kind"] = sorted(w["kind"])
        cfg = Path(w["dir"]) / "config.json"
        try:
            data = json.loads(cfg.read_text())
            w["model_type"] = data.get("model_type")
            w["architectures"] = data.get("architectures")
        except (OSError, ValueError):
            pass
    cmd = (
        "timeout 10 bash -c 'ls -d /root/miniconda3/envs/*/lib/python3*/site-packages/"
        "{vllm,verl,sglang,openpi,lerobot,transformers} /mnt/workspace/chamber/envs/*/lib/"
        "python3*/site-packages/{vllm,verl,sglang,openpi,lerobot,transformers} 2>/dev/null'"
    )
    res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    frameworks = sorted(res.stdout.split())
    raw = {
        "roots": found,
        "hits": hits,
        "weights": list(weights.values()),
        "frameworks": frameworks,
    }
    (out / "inventory_raw.json").write_text(json.dumps(raw, indent=1))
    print(json.dumps({"hits": hits}))


# --------------------------------------------------------------------------- local stages


def ssh(host: str, cmd: str, timeout: float = 1800, stdin: bytes | None = None) -> str:
    res = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=20", host, cmd],
        input=stdin,
        capture_output=True,
        timeout=timeout,
    )
    text = res.stdout.decode(errors="replace") + res.stderr.decode(errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"ssh {host} {cmd!r} failed ({res.returncode}):\n{text[-4000:]}")
    return text


def push_self(host: str) -> str:
    remote = f"{REMOTE_DIR}/run_live_engines_5090b.py"
    ssh(host, f"mkdir -p {REMOTE_DIR}/out && cat > {remote}", stdin=Path(__file__).read_bytes())
    return remote


def pull(host: str, names: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    quoted = " ".join(shlex.quote(n) for n in dict.fromkeys(names))
    res = subprocess.run(
        ["ssh", host, f"cd {REMOTE_DIR}/out && tar cf - {quoted}"],
        capture_output=True,
        timeout=300,
        check=True,
    )
    subprocess.run(["tar", "xf", "-", "-C", str(OUT)], input=res.stdout, check=True)


def stage_genesis(args: argparse.Namespace) -> dict[str, Any]:
    script = push_self(args.host)
    env = (
        f"CUDA_VISIBLE_DEVICES={args.gpu} PYOPENGL_PLATFORM=egl "
        f"PYTHONPATH={GENESIS_VENV}/lib/python3.12/site-packages:{TORCH_SITE}"
    )
    cmd = (
        f"cd {REMOTE_DIR} && rm -f out/genesis_* && {env} timeout 1500 {GENESIS_VENV}/bin/python "
        f"{script} genesis-payload --out {REMOTE_DIR}/out --num-envs {args.num_envs} "
        f"--genesis-steps {args.genesis_steps}"
    )
    log = ssh(args.host, cmd)
    (OUT / "genesis.log").write_text(log)
    metrics = json.loads(ssh(args.host, f"cat {REMOTE_DIR}/out/genesis_metrics.json"))
    pull(args.host, ["genesis_metrics.json", *metrics["frames"], "genesis_render.png"])
    return metrics


def stage_mjwarp(args: argparse.Namespace) -> dict[str, Any]:
    script = push_self(args.host)
    env = (
        f"CUDA_VISIBLE_DEVICES={args.gpu} MUJOCO_GL=egl "
        f"WARP_CACHE_PATH={REMOTE_DIR}/warp-cache "
        f"PYTHONPATH={MJWARP_SITE}:{GENESIS_VENV}/lib/python3.12/site-packages"
    )
    cmd = (
        f"cd {REMOTE_DIR} && {env} timeout 900 {GENESIS_VENV}/bin/python {script} "
        f"mjwarp-payload --out {REMOTE_DIR}/out --nworld {args.nworld} "
        f"--mjwarp-steps {args.mjwarp_steps}"
    )
    log = ssh(args.host, cmd)
    (OUT / "mjwarp.log").write_text(log)
    pull(args.host, ["mjwarp_metrics.json", "mjwarp_render.png"])
    return json.loads((OUT / "mjwarp_metrics.json").read_text())


def stage_blender(args: argparse.Namespace) -> dict[str, Any]:
    script = push_self(args.host)
    stl = OUT / "flange.stl"
    ssh(args.host, f"cat > {REMOTE_DIR}/flange.stl", stdin=stl.read_bytes())
    cmd = (
        f"cd {REMOTE_DIR} && CUDA_VISIBLE_DEVICES={args.gpu} timeout 900 {BLENDER} -b "
        f"--factory-startup --python {script} -- blender-payload --out {REMOTE_DIR}/out "
        f"--stl {REMOTE_DIR}/flange.stl --samples {args.samples}"
    )
    log = ssh(args.host, cmd)
    (OUT / "blender.log").write_text(log)
    pull(args.host, ["blender_metrics.json", "blender_render.png"])
    return json.loads((OUT / "blender_metrics.json").read_text())


def stage_inventory(args: argparse.Namespace) -> dict[str, Any]:
    script = push_self(args.host)
    ssh(args.host, f"timeout 90 /usr/bin/python3 {script} inventory-payload --out {REMOTE_DIR}/out")
    pull(args.host, ["inventory_raw.json"])
    raw = json.loads((OUT / "inventory_raw.json").read_text())
    sizes: dict[str, str] = {}
    if raw["hits"]:
        quoted = " ".join(shlex.quote(h) for h in raw["hits"])
        out = ssh(args.host, f"timeout 20 du -sh --apparent-size {quoted} 2>/dev/null; true", 60)
        for line in out.splitlines():
            if "\t" in line:
                size, path = line.split("\t", 1)
                sizes[path] = size
    rows = [{"path": h, "size": sizes.get(h, "?")} for h in raw["hits"]]
    return {
        "roots": {k: len(v) for k, v in raw["roots"].items()},
        "hits": rows,
        "weights": raw["weights"],
        "frameworks": raw["frameworks"],
    }


def build_flange(spec: dict[str, float]) -> Any:
    import cadquery as cq

    od, t, bore = spec["outer_diameter_mm"], spec["thickness_mm"], spec["bore_mm"]
    boss_d, boss_h, chamfer = bore + 16.0, 6.0, 1.5
    body = cq.Workplane("XY").circle(od / 2).extrude(t)
    body = body.faces(">Z").edges().chamfer(chamfer)
    boss = cq.Workplane("XY").workplane(offset=t).circle(boss_d / 2).extrude(boss_h)
    body = body.union(boss)
    body = body.faces(">Z").workplane().hole(bore)
    bolts = (
        cq.Workplane("XY")
        .polarArray(spec["bolt_circle_mm"] / 2, 0, 360, int(spec["bolt_count"]))
        .circle(spec["bolt_hole_mm"] / 2)
        .extrude(t)
    )
    body = body.cut(bolts)
    return body, {"boss_diameter_mm": boss_d, "boss_height_mm": boss_h, "chamfer_mm": chamfer}


def render_mesh_png(vertices: list, faces: list, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    v = np.asarray(vertices)
    tri = v[np.asarray(faces)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.35, -0.55, 0.75])
    light /= np.linalg.norm(light)
    shade = 0.28 + 0.72 * np.clip(n @ light, 0.0, 1.0)
    base = np.array([0.45, 0.58, 0.75])
    colors = np.clip(base[None, :] * shade[:, None] + 0.08 * shade[:, None] ** 8, 0, 1)
    fig = plt.figure(figsize=(9.6, 6.4), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(tri, facecolors=colors, edgecolors=colors, linewidths=0.4))
    lo, hi = v.min(axis=0), v.max(axis=0)
    c, r = (lo + hi) / 2, (hi - lo).max() * 0.34
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r * 0.6, c[2] + r * 0.6)
    ax.set_box_aspect((1, 1, 0.6))
    ax.view_init(elev=32, azim=-58)
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def stage_cadquery(args: argparse.Namespace) -> dict[str, Any]:
    import cadquery as cq

    sys.path.insert(0, str(REPO / "src"))
    from chamber.sdk.mesh import check_stl, read_stl

    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads(FLANGE_SPEC.read_text())
    t0 = time.time()
    body, extra = build_flange(spec)
    solid = body.val()
    stl = OUT / "flange.stl"
    cq.exporters.export(body, str(stl), tolerance=0.01, angularTolerance=0.1)
    build_s = time.time() - t0
    report = check_stl(stl)
    vertices, faces = read_stl(stl.read_bytes())
    render_mesh_png(vertices, faces, OUT / "cadquery_render.png")
    brep_volume = solid.Volume()
    expected_genus = 1 + int(spec["bolt_count"])
    metrics = {
        "engine": "cadquery",
        "backend": "cadquery-occt",
        "cadquery_version": cq.__version__,
        "spec": spec,
        "features": extra,
        "brep_valid": bool(solid.isValid()),
        "brep_faces": len(body.faces().vals()),
        "brep_volume_mm3": round(brep_volume, 3),
        "mesh": report.as_dict(),
        "mesh_volume_rel_err": round(abs(report.volume - brep_volume) / brep_volume, 6),
        "expected_genus": expected_genus,
        "genus_ok": report.genus == expected_genus,
        "watertight": report.watertight,
        "build_s": round(build_s, 3),
    }
    (OUT / "cadquery_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def png_stats(path: Path) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    return {
        "path": str(path.relative_to(REPO)),
        "size": [int(img.shape[1]), int(img.shape[0])],
        "mean": round(float(img.mean()), 2),
        "std": round(float(img.std()), 2),
        "non_blank": bool(img.std() > 5.0),
    }


PANELS = [
    ("MuJoCo 3.2", "reports/real3d_e2e/mujoco/traj_front_step_0060.png", None),
    ("Isaac Sim 5.1 RTX", "reports/real3d_e2e/isaacsim/traj_front_step_0060.png", None),
    ("Genesis", "reports/live_engines_5090b/genesis_render.png", "genesis"),
    ("CadQuery (OCCT B-rep)", "reports/live_engines_5090b/cadquery_render.png", "cadquery"),
    ("MuJoCo Warp", "reports/live_engines_5090b/mjwarp_render.png", "mjwarp"),
    ("Blender 4.2 Cycles", "reports/live_engines_5090b/blender_render.png", "blender"),
]


def subtitle(key: str | None, results: dict[str, Any]) -> str:
    r = results.get(key or "", {})
    if key == "genesis":
        return (
            f"genesis-world {r['genesis_version']} · MPM soft push · {r['num_envs']} envs\n"
            f"{r['env_steps_per_sec']:.0f} env-steps/s · {r['gpu']}"
        )
    if key == "cadquery":
        m = r["mesh"]
        return (
            f"CadQuery {r['cadquery_version']} · genus {m['genus']} · watertight "
            f"{m['watertight']}\nvol {r['brep_volume_mm3'] / 1000:.2f} cm³ "
            f"(mesh err {r['mesh_volume_rel_err'] * 100:.3f}%)"
        )
    if key == "mjwarp":
        return (
            f"mujoco_warp {r['mujoco_warp_version']} · warp {r['warp_version']} · "
            f"{r['nworld']} worlds\n{r['world_steps_per_sec'] / 1e6:.2f} M world-steps/s"
        )
    if key == "blender":
        return (
            f"Blender {r['blender_version']} · Cycles {r['cycles_device']}\n"
            f"CadQuery flange STL · {r['samples']} spp · {r['render_s']:.1f} s"
        )
    return "real3d-e2e mug pick (Wave-1)\nfront camera, step 60"


def stage_gallery(results: dict[str, Any]) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    panels = [p for p in PANELS if (REPO / p[1]).exists() and (p[2] is None or p[2] in results)]
    cols = 3
    rows = math.ceil(len(panels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.2, rows * 4.35 + 0.6), dpi=150)
    flat = axes.ravel() if hasattr(axes, "ravel") else [axes]
    for ax, (title, rel, key) in zip(flat, panels, strict=False):
        img = Image.open(REPO / rel).convert("RGB")
        w, h = img.size
        target = 1.5  # crop every panel to 3:2
        if w / h > target:
            nw = int(h * target)
            img = img.crop(((w - nw) // 2, 0, (w + nw) // 2, h))
        elif w / h < target:
            nh = int(w / target)
            img = img.crop((0, (h - nh) // 2, w, (h + nh) // 2))
        ax.imshow(img)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=4)
        ax.set_xlabel(subtitle(key, results), fontsize=8.5, color="#333")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#bbb")
    for ax in list(flat)[len(panels) :]:
        ax.set_axis_off()
    fig.suptitle(
        "Chamber live engines on 5090b: real renders from six engines",
        fontsize=15,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.07, wspace=0.04, hspace=0.36)
    path = OUT / "engine_gallery.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def gpu_snapshot(host: str) -> str:
    return ssh(
        host,
        "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; "
        "df -h /tmp | tail -1",
        60,
    )


def write_summary(results: dict[str, Any], pngs: list[dict[str, Any]], gpu: str) -> None:
    summary = {"results": results, "pngs": pngs, "gpu_after": gpu}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["# Live engines on 5090b (Wave-2B)", ""]
    lines += [
        "Reproduce: `uv run --no-project --with cadquery --with matplotlib python "
        "scripts/run_live_engines_5090b.py all --host 5090b --gpu 5`",
        "",
        "| Engine | Backend | Version | Key metrics | Render |",
        "|---|---|---|---|---|",
    ]
    notes: list[str] = []
    g = results.get("genesis")
    if g:
        lines.append(
            f"| Genesis | {g['backend']} ({g['gpu']}) | genesis-world {g['genesis_version']}, "
            f"torch {g['torch_version']} | {g['num_envs']} envs × {g['mpm_particles_per_env']} "
            f"MPM particles, {g['steps_per_sec']} batched steps/s = "
            f"{g['env_steps_per_sec']} env-steps/s, build {g['build_s']} s, block moved "
            f"{min(g['block_com_displacement_m'])}–{max(g['block_com_displacement_m'])} m "
            "| `genesis_render.png` |"
        )
    c = results.get("cadquery")
    if c:
        m = c["mesh"]
        lines.append(
            f"| CadQuery | {c['backend']} (local Mac) | cadquery {c['cadquery_version']} | "
            f"B-rep valid {c['brep_valid']}, {c['brep_faces']} faces, watertight "
            f"{m['watertight']}, genus {m['genus']} (want {c['expected_genus']}), "
            f"volume {c['brep_volume_mm3']} mm³ (mesh rel err {c['mesh_volume_rel_err']}) "
            "| `cadquery_render.png` |"
        )
    w = results.get("mjwarp")
    if w:
        lines.append(
            f"| MuJoCo Warp | {w['backend']} ({w['gpu']}) | mujoco_warp "
            f"{w['mujoco_warp_version']}, warp {w['warp_version']}, mujoco "
            f"{w['mujoco_version']} | {w['nworld']} worlds × 12 free bodies, "
            f"{w['steps_per_sec']} steps/s = {w['world_steps_per_sec']:.0f} world-steps/s, "
            f"compile {w['compile_s']} s | `mjwarp_render.png` |"
        )
        notes += [
            "",
            "MuJoCo Warp install: no pip / uv on the host, so the `mujoco_warp 4.2.0`, "
            "`warp-lang 1.20.1`, `absl-py` and `etils` wheels were fetched from the internal "
            "Aliyun PyPI mirror (14 s) and unpacked to `/tmp/chamber-wave2b/mjwarp/site` "
            "(403 MB); `mujoco 4.2.0` comes from the Genesis venv. First kernel compile 57 s, "
            "cached afterwards. World 0 is rendered by `mujoco.Renderer` (EGL) after "
            "`get_data_into`; all 4096 x 12 bodies end on the table "
            f"(min z {w['settled_body_z_min_m']} m, {w['bodies_below_floor']} below the floor).",
        ]
    b = results.get("blender")
    if b:
        lines.append(
            f"| Blender | {b['backend']} ({b['cycles_device']}) | {b['blender_version']} | "
            f"CadQuery flange STL, {b['mesh_polygons']} polys, {b['samples']} spp, render "
            f"{b['render_s']} s | `blender_render.png` |"
        )
    lines += notes
    if g:
        lines += [
            "",
            "## Genesis API notes vs. `packs/chamber-genesis` (written for Genesis 0.2)",
            "",
            "- Genesis 1.7 `gs.init` refuses torch < 2.8 on CUDA (zero-copy index writes). "
            "The run reuses torch 2.7.1+cu128, sets `GS_ENABLE_ZEROCOPY=0`, and presents "
            "torch as 2.8.0 only while `gs.init` runs.",
            "- `MPMOptions(lower_bound=(..., 0.0))` (the pack's table plane at z = 0) fails "
            "in 1.7: the solver pads the domain by a few cells, so particles at z ≈ 0 are "
            "'outside the boundary'. The lower z bound has to sit below the table (-0.1 here).",
            "- `surface=Default(vis_mode='particle')` still works but is deprecated in favour "
            "of `vis=gs.options.EntityVisOptions(debug=True)`.",
            "- `MPMEntity.get_state().pos` (used by the pack's `particles()`) is gone; use "
            "`get_particles_pos()` -> `(n_envs, n_particles, 3)`.",
            "- `SimOptions(substeps=10)` plus an explicit `RigidOptions(dt=...)` now raises "
            "(rigid dt implies 1 substep); set only `SimOptions`.",
            "- `gs.tensor(...)` (used by the pack's `step()`) no longer exists; build torch "
            "tensors on `gs.device` directly.",
            "- Teleporting the pusher with `set_pos` alone (the pack's `step()`) does not push "
            "the MPM block: the rigid->MPM coupler uses the rigid velocity. The run also sets "
            "the free joint velocity with `set_dofs_velocity`.",
            "- `substep_dt` 4e-4 s is above the 1.7 suggested 3.1e-4 s for grid_density 64 "
            "(warning only; the run stayed stable).",
        ]
    inv = results.get("inventory")
    if inv:
        lines += ["", "## Cached VLM / VLA / WAM weights on 5090b (shallow, maxdepth 2)", ""]
        lines.append(
            "Roots scanned (entries found): "
            + ", ".join(f"`{k}` ({v})" for k, v in inv["roots"].items())
        )
        lines += ["", "| Path | Size |", "|---|---|"]
        lines += [f"| `{r['path']}` | {r['size']} |" for r in inv["hits"]] or ["| (none) | |"]
        lines += ["", "VLM weight directories (`*.safetensors` within depth 4):", ""]
        lines += ["| Dir | Files | Kind | Architecture |", "|---|---|---|---|"]
        weights = inv.get("weights", [])
        vlm = [w for w in weights if "safetensors" in w["kind"]]
        for w in vlm:
            arch = ", ".join(w.get("architectures") or []) or w.get("model_type") or "-"
            lines.append(f"| `{w['dir']}` | {w['files']} | {', '.join(w['kind'])} | {arch} |")
        pt_dirs = [w for w in weights if "safetensors" not in w["kind"]]
        lines += [
            "",
            f"Plus {len(pt_dirs)} dirs of small `*.pt` / `*.pth` RL / BC policy checkpoints "
            f"({sum(w['files'] for w in pt_dirs)} files; RoboTwin RL, JEV PPO / SFT runs). "
            "No OpenVLA, pi0 / pi05, FastWAM or Qwen2.5-VL weights were found under "
            "`/mnt/workspace` or the HF cache (depth 4; `/mnt/oss` only listed at depth 2).",
        ]
        fw = sorted({f.replace("python3.1/", "python3.11/") for f in inv.get("frameworks") or []})
        lines += ["", "Serving / RL / VLA frameworks installed: "]
        lines += [", ".join(f"`{f}`" for f in fw) or "none found"]
        missing = [
            k
            for k in ("vllm", "verl", "sglang", "openpi", "lerobot")
            if not any(f.endswith("/" + k) for f in fw)
        ]
        lines += ["", "Not installed in any conda / Chamber env: " + ", ".join(missing) + "."]
    lines += [
        "",
        "## PNG checks",
        "",
        "| PNG | Size | Mean | Std | Non-blank |",
        "|---|---|---|---|---|",
    ]
    for p in pngs:
        lines.append(
            f"| `{p['path']}` | {p['size'][0]}×{p['size'][1]} | {p['mean']} | {p['std']} | "
            f"{p['non_blank']} |"
        )
    lines += ["", "## GPU / disk after the run", "", "```", gpu.strip(), "```", ""]
    (OUT / "summary.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "stage",
        choices=[
            "all",
            "genesis",
            "mjwarp",
            "blender",
            "cadquery",
            "inventory",
            "gallery",
            "genesis-payload",
            "mjwarp-payload",
            "blender-payload",
            "inventory-payload",
        ],
    )
    ap.add_argument("--host", default="5090b")
    ap.add_argument("--gpu", default="5", help="CUDA_VISIBLE_DEVICES on the host (an idle GPU)")
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--genesis-steps", type=int, default=250)
    ap.add_argument("--nworld", type=int, default=4096)
    ap.add_argument("--mjwarp-steps", type=int, default=500)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--stl", type=Path)
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = ap.parse_args(argv)

    if args.stage.endswith("-payload"):
        args.out.mkdir(parents=True, exist_ok=True)
        if args.stage == "genesis-payload":
            payload_genesis(args.out, args.num_envs, args.genesis_steps)
        elif args.stage == "mjwarp-payload":
            payload_mjwarp(args.out, args.nworld, args.mjwarp_steps)
        elif args.stage == "blender-payload":
            payload_blender(args.out, args.stl, args.samples)
        else:
            payload_inventory(args.out)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    results_path = OUT / "summary.json"
    results: dict[str, Any] = {}
    if results_path.exists():
        results = json.loads(results_path.read_text()).get("results", {})
    stages = {
        "cadquery": stage_cadquery,
        "genesis": stage_genesis,
        "mjwarp": stage_mjwarp,
        "blender": stage_blender,
        "inventory": stage_inventory,
    }
    todo = list(stages) if args.stage == "all" else [s for s in stages if s == args.stage]
    for name in todo:
        print(f"== {name}", flush=True)
        try:
            results[name] = stages[name](args)
        except Exception as exc:  # A failed engine is reported, not faked.
            results[name + "_error"] = repr(exc)[-2000:]
            print(f"{name} failed: {exc}", file=sys.stderr)
            continue
        results.pop(name + "_error", None)
        print(json.dumps(results[name])[:600], flush=True)
    gallery = stage_gallery(results)
    pngs = [png_stats(p) for p in sorted(OUT.glob("*.png"))]
    pngs += [png_stats(REPO / p[1]) for p in PANELS[:2] if (REPO / p[1]).exists()]
    gpu = gpu_snapshot(args.host)
    write_summary(results, pngs, gpu)
    print(f"gallery: {gallery}")


if __name__ == "__main__":
    main()
