"""Author-facing files `chamber tasks init` scaffolds for a new Chamber task.

chamber/0.4 (what `chamber tasks init` / `chamber init` write; no generated files):

* `kind = "world"` on `dummy@*` (`task_files_v04`): the DummyWorld reach task as a concise
  native task (`kit:dummy/DummyWorld`), graded by a three-line `verify(ctx)`.
* `kind = "world"` on a physics engine (`native_task_files_v04`): a zero-pack, Tier-0
  declarative pick-and-place (no `entry`: the engine's native world; `world/scene.yaml`
  with a declarative `success:` and stage; no `verify/checks.py`).
* `kind = "build"` (`build_task_files_v04`): the `blender@4.2` coloured-box task, graded by
  `verify(ctx)` over `chamber.engines.blender.verify.BuildVerifier`.

chamber/0.3 (kept for the committed `examples/`):

* `kind = "world"` (`task_files`): a DummyWorld reach task. `examples/dummy-reach`
  is exactly these files followed by `chamber build`; `tests/unit/test_cli.py` keeps the
  two in sync.
"""

from string import Template

TASK_TOML = Template("""\
schema_version = "1.4"

[task]
name = "chamber/$name"
description = "Move the red square onto the green goal cell in DummyWorld, then finish."

[environment]
network_mode = "no-network"
cpus = 2
memory_mb = 4096

[agent]
network_mode = "no-network"
timeout_sec = 600.0

[verifier]
environment_mode = "separate"
network_mode = "no-network"
timeout_sec = 120.0

[metadata.chamber]
format = "chamber/0.3"
kind = "world"
engine = "$engine"

[metadata.chamber.source]
benchmark = "chamber-dummy"
task = "grid-reach"

[metadata.chamber.embodiment]
robot = "dummy_grid_agent"

[metadata.chamber.resources]
gpus = 0
cpus = 2
memory_mb = 4096

[metadata.chamber.capture]
rollout_mp4 = false
keyframes = 4

[metadata.chamber.verify]
entry = "verify/checks.py"
reward_keys = ["success", "progress"]

[metadata.chamber.world]
entry = "kit:dummy/DummyWorld"
clock = "step"
max_steps = 50
blind = true
world_port = 8765
proprio_layout = "dummy.grid.position/1"

[metadata.chamber.world.seeds]
allowed = [0, 1, 2, 3]
default = 3

[metadata.chamber.world.scene]
config = "world/scene.yaml"

[metadata.chamber.world.observe]
cameras = ["top"]
image_hw = [80, 80]

# Grid moves: `move` with dx, dy in {-1, 0, 1}.
[metadata.chamber.world.controls.grid]
interface = "ee_delta_pose"
convention = "dummy.grid.delta/1"
tools = ["move"]

[metadata.chamber.world.tracks.policy]
controls = ["grid"]
""")

INSTRUCTION_MD = """\
# Reach the goal

A simulated world is running next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`.
It shows a 5x5 grid from above: the red square is you, the green square is the goal.

Move the red square onto the green square, then call `finish`.

You can drive the world with:

* the MCP server `chamber-mcp-stdio` (tools `world_spec`, `world_observe`,
  `world_act`, `world_hold`, `world_finish`), or
* the Python client: `from chamber.runtime.client import WorldClient`.

`world_spec` lists the action tools (`move` with `direction` in
`up`/`down`/`left`/`right`). Observing never advances time; every action does.
You have a limited step budget, and the episode is graded only after `finish`.
"""

SCENE_YAML = """\
# DummyWorld scene: a 5x5 grid; the goal cell is drawn from the episode seed.
grid_size: 5
cell_px: 16
"""

VERIFIED_RECORD_LOADER = """\
try:  # Chamber installed in the verifier (bwrap): use the shared implementation.
    from chamber.runtime.signing import load_verified_record
except ImportError:  # Minimal verifier image: the same check, stdlib only.
    import hashlib
    import hmac

    def _track_violation(record, expected_track, allowed_tools, tracks):
        track, used = record.get("track"), record.get("used_tools")
        used = [str(t) for t in used] if isinstance(used, list) else []
        if expected_track is not None:
            wanted = {expected_track} if isinstance(expected_track, str) else set(expected_track)
            if track not in wanted:
                return f"track {track!r} is not the expected {sorted(wanted)}"
        if allowed_tools is not None and set(used) - set(allowed_tools):
            return f"used tool(s) {sorted(set(used) - set(allowed_tools))} not allowed"
        declared = (tracks or {}).get(track) if isinstance(track, str) else None
        tools = declared.get("tools") if isinstance(declared, dict) else None
        if tools is not None and set(used) - set(tools):
            return f"used tool(s) {sorted(set(used) - set(tools))} not allowed on {track!r}"
        return None

    def load_verified_record(
        artifacts,
        *,
        secret=None,
        require_signature=True,
        expected_track=None,
        allowed_tools=None,
        tracks=None,
    ):
        secret = secret or os.environ.get("CHAMBER_RECORD_SECRET") or None
        path = Path(artifacts) / "episode_record.json"
        if not path.is_file():
            return None, "no episode_record.json: finish() was never called"
        raw = path.read_bytes()
        if require_signature:
            if not secret:
                return None, "no CHAMBER_RECORD_SECRET in the verifier: cannot authenticate"
            sig = Path(artifacts) / "episode_record.sig"
            if not sig.is_file():
                return None, "episode_record.sig missing: unsigned record rejected"
            digest = hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
            expected = b"hmac-sha256:" + digest.encode()
            if not hmac.compare_digest(sig.read_bytes().strip(), expected):
                return None, "episode_record.sig mismatch: tampered or signed with another key"
        try:
            record = json.loads(raw)
        except ValueError as exc:
            return None, f"episode_record.json is not valid JSON: {exc}"
        if not isinstance(record, dict):
            return None, "episode_record.json is not a JSON object"
        if tracks is None:
            try:
                tracks = json.loads(os.environ.get("CHAMBER_TRACKS") or "{}")
            except ValueError:
                tracks = {}
        violation = _track_violation(record, expected_track, allowed_tools, tracks)
        if violation is not None:
            return None, f"track violation: {violation}"
        return record, "ok"
"""

CHECKS_PY = (
    """\
\"\"\"Grade one DummyWorld episode from the record the world wrote at `finish`.

Runs in the separate verifier. Harbor copies the agent sandbox's
`/logs/artifacts` in, so the record is at `$CHAMBER_ARTIFACTS_DIR/episode_record.json`.
The agent can write that dir, so the record only counts when `episode_record.sig`
is a valid HMAC-SHA256 under the trial's `$CHAMBER_RECORD_SECRET` (which only the
world and this verifier hold). Writes `$CHAMBER_REWARD_PATH`
(`/logs/verifier/reward.json`). Stdlib only.
\"\"\"

import json
import os
import sys
from pathlib import Path

"""
    + VERIFIED_RECORD_LOADER
    + """

ARTIFACTS = Path(os.environ.get("CHAMBER_ARTIFACTS_DIR", "/logs/artifacts"))
REWARD_PATH = Path(os.environ.get("CHAMBER_REWARD_PATH", "/logs/verifier/reward.json"))


def grade(artifacts: Path) -> tuple[dict[str, float], str]:
    record, reason = load_verified_record(artifacts)
    if record is None:
        return {"success": 0.0, "progress": 0.0}, reason
    metrics = record.get("metrics", {})
    if not record.get("finished"):
        return {"success": 0.0, "progress": 0.0}, "episode not finished"
    success = 1.0 if metrics.get("reached_goal") else 0.0
    progress = max(0.0, min(1.0, float(metrics.get("progress", 0.0))))
    note = (
        f"steps={record.get('total_steps')} final={metrics.get('final_position')} "
        f"goal={metrics.get('goal')} frames={len(record.get('frames_saved', []))}"
    )
    return {"success": success, "progress": progress}, note


def main() -> int:
    reward, note = grade(ARTIFACTS)
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.write_text(json.dumps(reward) + "\\n")
    print(f"reward={reward} ({note})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
)

SOLVE_SH = """\
#!/usr/bin/env bash
# Oracle: read the top camera, locate the red agent and the green goal, walk to
# the goal, then finish. Uses only the Chamber client (no privileged world info).
set -euo pipefail
exec python3 - <<'PY'
import base64

from chamber.runtime.client import WorldClient
from chamber.runtime.png import decode_png

AGENT, GOAL = (220, 40, 40), (40, 170, 70)

client = WorldClient()
client.wait_ready(timeout_s=60)
spec = client.spec()
camera = spec.cameras[0].name
obs = client.observe(cameras=[camera])
width, height, channels, pixels = decode_png(base64.b64decode(obs.images_png_b64[camera]))


def box(color):
    xs, ys = [], []
    for y in range(height):
        row = y * width * channels
        for x in range(width):
            i = row + x * channels
            if tuple(pixels[i : i + 3]) == color:
                xs.append(x)
                ys.append(y)
    if not xs:
        raise SystemExit(f"color {color} not found in the {camera!r} image")
    return min(xs), min(ys), max(xs), max(ys)


ax0, ay0, ax1, ay1 = box(AGENT)
gx0, gy0, gx1, gy1 = box(GOAL)
cell = (ax1 - ax0 + 1) + 2  # Cell interior plus its two grid lines.
dx = round(((gx0 + gx1) - (ax0 + ax1)) / 2 / cell)
dy = round(((gy0 + gy1) - (ay0 + ay1)) / 2 / cell)
print(f"world={spec.world_id} cell={cell}px move dx={dx} dy={dy}")
for _ in range(abs(dx)):
    client.act("move", {"direction": "right" if dx > 0 else "left"})
for _ in range(abs(dy)):
    client.act("move", {"direction": "down" if dy > 0 else "up"})
print("finish:", client.finish().model_dump())
PY
"""


def task_files(name: str, engine: str) -> dict[str, tuple[str, int]]:
    """`{relative path: (content, mode)}` for a fresh `kind = "world"` task."""
    return {
        "task.toml": (TASK_TOML.substitute(name=name, engine=engine), 0o644),
        "instruction.md": (INSTRUCTION_MD, 0o644),
        "world/scene.yaml": (SCENE_YAML, 0o644),
        "verify/checks.py": (CHECKS_PY, 0o644),
        "solution/solve.sh": (SOLVE_SH, 0o755),
    }


# --------------------------------------------------------------------------- kind = "build"
# The coloured-box files `build_task_files_v04` writes (besides its task.toml / checks).

BUILD_INSTRUCTION_MD = """\
# Blender: model a coloured box

You have a headless **Blender 4.2 LTS** (`blender -b ...`, Cycles, bundled `bpy`) and a
Python with `numpy`, `trimesh` and `PyYAML` on your `PATH`. There is no display and no
network.

**Model the box specified in `$CHAMBER_TASK_WORLD_DIR/spec.yaml` and save it as
`box.blend` and `box.stl` in `$CHAMBER_BUILD_OUTPUT_DIR` (`/app/output`).**

The spec (metres, z up) fixes the object name, the size of the axis-aligned solid box,
its centre and its colour (the Principled BSDF base colour of its first material).
`box.blend` must contain exactly this one renderable mesh object; `box.stl` is the same
object in world coordinates.

A separate verifier, which you cannot reach, opens `box.blend` in its own Blender
(scripts disabled), measures the mesh, compares `box.stl` and renders six views. You are
not told the score.
"""

BUILD_SPEC_YAML = """\
# One axis-aligned solid box resting on the ground plane. Units: metres, z up.
units: m
deliverables:
  blend: box.blend   # exactly one renderable mesh object
  stl: box.stl       # the same object, world coordinates
box:
  name: Box
  size: [0.40, 0.30, 0.20]       # x, y, z
  center: [0.0, 0.0, 0.10]       # bbox centre (the box stands on z = 0)
  color: [0.80, 0.10, 0.10]      # Principled BSDF base colour (linear RGB)
tolerance:
  size: 0.003        # m, per box dimension
  volume: 0.03       # relative (the box must be solid)
  placement: 0.005   # m, bbox centre
  color: 0.15        # RGB distance
"""

BUILD_SOLVE_SH = """\
#!/usr/bin/env bash
# Oracle: build the box of world/spec.yaml in headless Blender; save box.blend + box.stl.
set -euo pipefail
OUT="${CHAMBER_BUILD_OUTPUT_DIR:-/app/output}"
SPEC="${CHAMBER_TASK_WORLD_DIR:-/chamber/task/world}/spec.yaml"
mkdir -p "$OUT"
python3 -c 'import json, sys, yaml; json.dump(yaml.safe_load(open(sys.argv[1])), sys.stdout)' \\
  "$SPEC" > /tmp/box-spec.json
cat > /tmp/build_box.py <<'PY'
import json, os, struct, sys

import bmesh
import bpy

spec_path, out = sys.argv[sys.argv.index("--") + 1 :]
spec = json.load(open(spec_path))
box, names = spec["box"], spec["deliverables"]
bpy.ops.wm.read_factory_settings(use_empty=True)
bm = bmesh.new()
for vert in bmesh.ops.create_cube(bm, size=1.0)["verts"]:
    vert.co = [c + x * s for c, x, s in zip(box["center"], vert.co, box["size"])]
mesh = bpy.data.meshes.new(box["name"])
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new(box["name"], mesh)
bpy.context.scene.collection.objects.link(obj)
mat = bpy.data.materials.new("box-mat")
mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*box["color"], 1.0)
mesh.materials.append(mat)
mesh.calc_loop_triangles()
tris = []
for tri in mesh.loop_triangles:
    a, b, c = (mesh.vertices[i].co for i in tri.vertices)
    tris.append(struct.pack("<12fH", *(b - a).cross(c - a).normalized(), *a, *b, *c, 0))
with open(os.path.join(out, names["stl"]), "wb") as fh:
    fh.write(b"chamber oracle box".ljust(80, b" ") + struct.pack("<I", len(tris)))
    fh.writelines(tris)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, names["blend"]))
PY
blender -b --factory-startup --python /tmp/build_box.py -- /tmp/box-spec.json "$OUT"
ls -l "$OUT"
"""


# --------------------------------------------------------------------------- chamber/0.4

TASK_TOML_V04 = Template("""\
schema_version = "1.4"

[task]
name = "chamber/$name"
description = "Move the red square onto the green goal cell in DummyWorld, then finish."

[agent]
timeout_sec = 600.0

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
engine = "$engine"
entry = "kit:dummy/DummyWorld"
robot = "dummy_grid_agent"
max_steps = 50
observe = { cameras = ["top"], image_hw = [80, 80] }

[metadata.chamber.verify]
reward_keys = ["success", "progress"]
""")

CHECKS_PY_V04 = """\
\"\"\"Grade one DummyWorld episode from its verified record (`ctx.metrics`).

`chamber.runtime.verify_runner` has already authenticated the signed episode record and
checked the agent track; this only scores it.
\"\"\"


def verify(ctx) -> dict[str, float]:
    ctx.note("final_position", ctx.metrics.get("final_position"))
    return {
        "success": float(bool(ctx.metrics.get("reached_goal"))),
        "progress": float(ctx.metrics.get("progress", 0.0)),
    }
"""


def task_files_v04(name: str, engine: str) -> dict[str, tuple[str, int]]:
    """`{relative path: (content, mode)}` for a fresh chamber/0.4 `kind = "world"` task."""
    return {
        "task.toml": (TASK_TOML_V04.substitute(name=name, engine=engine), 0o644),
        "instruction.md": (INSTRUCTION_MD, 0o644),
        "world/scene.yaml": (SCENE_YAML, 0o644),
        "verify/checks.py": (CHECKS_PY_V04, 0o644),
        "solution/solve.sh": (SOLVE_SH, 0o755),
    }


BUILD_TASK_TOML_V04 = Template("""\
schema_version = "1.4"

[task]
name = "chamber/$name"
description = "3D physical coding: model the box of world/spec.yaml in headless Blender."

[agent]
timeout_sec = 900.0

[verifier]
timeout_sec = 600.0

[metadata.chamber]
format = "chamber/0.4"
kind = "build"
engine = "$engine"

[metadata.chamber.verify]
reward_keys = [
    "object_count", "dims_score", "placement_score", "color_score",
    "consistency_score", "render_score", "success",
]

[metadata.chamber.build]
deliverables = ["box.blend", "box.stl"]
scene = { config = "world/spec.yaml" }
""")

BUILD_CHECKS_PY_V04 = """\
\"\"\"Grade the box by re-measuring the agent's `box.blend` / `box.stl` in the verifier.

`BuildVerifier` re-opens the `.blend` in the verifier's own Blender (scripts disabled) and
collects the sub-scores; `success` = 1.0 only when every sub-score is 1.0.
\"\"\"

import numpy as np

from chamber.engines.blender import geometry as g
from chamber.engines.blender.verify import BuildVerifier, dumped_meshes, tol_score


def verify(ctx) -> dict[str, float]:
    v = BuildVerifier(
        output_dir=ctx.deliverables_dir, reward_path=ctx.reward_path, reward_keys=ctx.reward_keys
    )
    spec = ctx.scene
    box, tol, names = spec["box"], spec["tolerance"], spec["deliverables"]
    dump = v.blend(names["blend"])
    meshes = dumped_meshes(dump)
    ctx.note("objects", sorted(meshes))
    v.score("object_count", 1.0 if list(meshes) == [box["name"]] else 0.0)
    mesh = meshes.get(box["name"])
    if mesh is None:
        raise ValueError(f"no renderable mesh object named {box['name']!r}")
    rep = g.inspect_mesh(mesh)
    size = np.asarray(box["size"], float)
    vol_err = (rep["volume"] - size.prod()) / size.prod()
    dims = [tol_score(e, tol["size"]) for e in np.asarray(rep["extents"]) - size]
    watertight = 1.0 if rep["watertight"] else 0.0
    v.score("dims_score", min(watertight, tol_score(vol_err, tol["volume"]), *dims))
    center = (np.asarray(rep["bbox_min"]) + np.asarray(rep["bbox_max"])) / 2
    perr = float(np.linalg.norm(center - box["center"]))
    v.score("placement_score", tol_score(perr, tol["placement"]))
    obj = next(o for o in dump["objects"] if o["name"] == box["name"])
    color = obj.get("base_color")
    cerr = float(np.linalg.norm(np.asarray(color) - box["color"])) if color else float("inf")
    v.score("color_score", tol_score(cerr, tol["color"]))
    stl = v.mesh(names["stl"])
    box_err = float(np.abs(np.asarray(stl.bounds) - np.asarray(mesh.bounds)).max())
    v.score("consistency_score", tol_score(box_err, tol["size"]))
    v.render(v.deliverable(names["blend"]), views=6, turntable_mp4=False)
    ctx.notes.update(v.details)
    return v.rewards()
"""


def build_task_files_v04(name: str, engine: str) -> dict[str, tuple[str, int]]:
    """`{relative path: (content, mode)}` for a fresh chamber/0.4 `kind = "build"` task."""
    return {
        "task.toml": (BUILD_TASK_TOML_V04.substitute(name=name, engine=engine), 0o644),
        "instruction.md": (BUILD_INSTRUCTION_MD, 0o644),
        "world/spec.yaml": (BUILD_SPEC_YAML, 0o644),
        "verify/checks.py": (BUILD_CHECKS_PY_V04, 0o644),
        "solution/solve.sh": (BUILD_SOLVE_SH, 0o755),
    }


NATIVE_TASK_TOML_V04 = Template("""\
schema_version = "1.4"

[task]
name = "chamber/$name"
description = "Pick up the red cube and place it on the green plate."

[agent]
timeout_sec = 900.0

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
engine = "$engine"
robot = "franka_panda"
controller = "osc_pose"
max_steps = 120
observe = { cameras = ["agentview", "robot0_eye_in_hand"], image_hw = [128, 128] }

[metadata.chamber.verify]
reward_keys = ["success", "grasped_cube"]
""")

NATIVE_INSTRUCTION_MD = """\
# Pick and place

A simulated Franka Panda arm is running next to you at
`http://127.0.0.1:$CHAMBER_WORLD_PORT`. A red cube and a green plate sit on a table.

Pick up the red cube and place it on the green plate, then call `finish`.

The `step` tool takes a 7-d action `(dx, dy, dz, drx, dry, drz, gripper)` in [-1, 1]
(end-effector deltas of up to 5 cm and 0.5 rad per step; gripper `+1` closes, `-1` opens).
Observations show the `agentview` and `robot0_eye_in_hand` cameras and the end-effector
pose (`robot0_eef_pos`). You can use the MCP server `chamber-mcp-stdio` or the Python
client `chamber.runtime.client.WorldClient`. The episode is graded only after `finish`.
"""

NATIVE_SCENE_YAML = """\
# A chamber/0.4 native scene: the engine's built-in world runs it (no pack, no Python).
# Units: metres, z up. Box sizes are half extents.
instruction: Pick up the red cube and place it on the green plate.
control_freq: 20
objects:
  table: {aabb: [[-0.4, -0.4, 0.0], [0.4, 0.4, 0.4]], fixed: true, rgba: [0.55, 0.45, 0.35, 1]}
  cube: {shape: box, size: [0.02, 0.02, 0.02], pos: [0.0, -0.1, 0.42], rgba: [0.85, 0.15, 0.15, 1]}
  plate: {shape: cylinder, size: [0.06, 0.005], pos: [0.12, 0.12, 0.405], fixed: true,
          rgba: [0.2, 0.7, 0.3, 1]}
init_state:
  ee: [0.0, 0.0, 0.6]
cameras:
  agentview: {pos: [0.9, 0.0, 1.0], lookat: [0.0, 0.0, 0.42], fovy: 45}
stages:
  - name: grasped_cube
    when: {grasped: cube}
success: {all: [on(cube, plate), {not: {grasped: cube}}]}
"""

NATIVE_SOLVE_SH = """\
#!/usr/bin/env bash
# Oracle: move the end effector over the cube, grasp, carry it over the plate, release.
# Uses only the agent-visible end-effector pose and the layout of the instruction.
set -euo pipefail
exec python3 - <<'PY'
from chamber.runtime.client import WorldClient

CUBE, PLATE = (0.0, -0.1, 0.42), (0.12, 0.12, 0.44)
client = WorldClient()
client.wait_ready(timeout_s=120)


def ee():
    return client.observe(cameras=[]).proprio["robot0_eef_pos"]


def move(target, gripper):
    for _ in range(40):
        delta = [t - p for t, p in zip(target, ee())]
        if max(abs(d) for d in delta) < 1e-4:
            return
        action = [max(-1.0, min(1.0, d / 0.05)) for d in delta] + [0.0, 0.0, 0.0, gripper]
        client.act("step", {"action": action})


def hold(gripper, steps=3):
    client.act("step", {"action": [0.0] * 6 + [gripper], "repeat": steps})


above = (CUBE[0], CUBE[1], 0.5)
move(above, -1.0)
move(CUBE, -1.0)
hold(1.0)
move(above, 1.0)
move((PLATE[0], PLATE[1], 0.5), 1.0)
move(PLATE, 1.0)
hold(-1.0)
move((PLATE[0], PLATE[1], 0.55), -1.0)
print("finish:", client.finish().model_dump())
PY
"""


def native_task_files_v04(name: str, engine: str) -> dict[str, tuple[str, int]]:
    """`{relative path: (content, mode)}` for a fresh zero-pack chamber/0.4 world task on a
    physics engine's native world (no `entry`, no `verify/checks.py`)."""
    return {
        "task.toml": (NATIVE_TASK_TOML_V04.substitute(name=name, engine=engine), 0o644),
        "instruction.md": (NATIVE_INSTRUCTION_MD, 0o644),
        "world/scene.yaml": (NATIVE_SCENE_YAML, 0o644),
        "solution/solve.sh": (NATIVE_SOLVE_SH, 0o755),
    }


__all__ = [
    "VERIFIED_RECORD_LOADER",
    "build_task_files_v04",
    "native_task_files_v04",
    "task_files",
    "task_files_v04",
]
