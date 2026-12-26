"""`MujocoNativeWorld`: any chamber/0.4 MuJoCo task, with no pack (`mujoco@3.2`'s default).

* Real MuJoCo (`MujocoBackend`, when `mujoco` is installed and `physics != "reference"`):
  loads `world/<scene_file>` (MJCF; a `scene_file` whose first path component names a
  read-only asset, e.g. `demo-assets/demo_spatial/0/scene.xml`, resolves inside that
  asset: a declared scene asset's mount, else the host store's `$CHAMBER_ASSET_<NAME>`,
  so large meshes / textures never ship in the task), or
  composes one from the declarative `scene.yaml`
  (`compose_mjcf`: floor, objects, AABB sites, slide-jointed handles (a fixed box centred
  on a handle, e.g. a button cap, rides its joint), a mocap-welded
  floating gripper or pusher, cameras). It applies `init_state` / `init_states`
  (`qpos` / `qvel`), drives the robot with the standard controllers over `n_substeps`
  physics steps per control step, extracts the exact `WorldState` (body poses, geom-derived
  AABBs, joint positions and ranges, contact-based grasps) and renders with
  `mujoco.Renderer`. A scene file's sibling `init_states.json` (`{"init_states": [{qpos,
  qvel}, ...]}`, e.g. dataset init states) seeds episodes the scene does not
  set `qpos` for (`init_states[seed % n]`).

  Scene files that follow robosuite's naming (`robot0_joint1`, `gripper0_grip_site`,
  `gripper0_leftfinger`, ...) are matched to the robot preset without overrides; grasps
  are contacts of one object with both finger sides (each side: the finger body and its
  sub-bodies, e.g. the finger pads). Like robosuite's renderer, frames hide geom group 0
  when it holds only collision geoms and group 1 the visual meshes.

  Robot drive modes, picked from the model: a `<prefix>_mocap` body (floating gripper /
  pusher) follows the kinematic targets; arm joints with motor actuators get Operational
  Space Control torques (`OSCPose.torques`, re-computed every substep); position-servo arm
  actuators (or `controller: ik`) get damped-least-squares IK joint targets; joint-space
  robots get PD torques or position targets. Torques are recomputed on fresh kinematics
  every substep (`mj_step1` / `mj_step2`) and the gripper ramps linearly over the substeps.
  `controller_params` select robosuite's `OSC_POSE` semantics: `goal_from_ee` (each delta
  applies to the measured EE pose, the orientation goal is kept when the rotation delta
  is zero), `uncouple` (separate position / orientation task inertias), `null_home`
  (nullspace posture = the arm joints at reset) and `gripper_rate` (closed fraction per
  control step).
* Without the scene file's asset mount (`physics: auto`), or without `mujoco`, the
  deterministic reference backend (`chamber.engines.reference`).

`MujocoBackend` and `compose_mjcf` are shared with `chamber.engines.mjwarp.native`.
The real path is written against the MuJoCo 3.x Python API and is not exercised by
Chamber's CPU-only CI (which has no `mujoco`).
"""

import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import numpy as np

from chamber.engines.controllers import (
    ArmTarget,
    ControlCommand,
    IKController,
    KinematicTargets,
    OSCPose,
    dls_ik,
    mat_to_quat,
    orientation_error,
    quat_normalize,
)
from chamber.engines.native_world import (
    EpisodeInit,
    JointDecl,
    NativeBackend,
    NativeScene,
    NativeTask,
    NativeWorld,
    choose_physics,
    reference_backend,
)

FINGER_TRAVEL = 0.03
# Composed collision bits: joint handles (contype 2, conaffinity 0) touch only the end
# effectors (conaffinity 3 = the default bit 1 plus bit 2), never the fixed housing they sit
# in. (MuJoCo's parent filter exempts the world body, so a handle body would otherwise
# collide with the static box it slides into.)
HANDLE_CONTACT = ' contype="2" conaffinity="0"'
EE_CONTACT = ' conaffinity="3"'
INIT_STATES_FILE = "init_states.json"
_FMT = "{:.6g}"


def _v(values: Sequence[float]) -> str:
    return " ".join(_FMT.format(float(v)) for v in values)


def _attr(name: str) -> str:
    return quoteattr(name)


def _xyaxes(pos: Sequence[float], lookat: Sequence[float]) -> str:
    forward = np.asarray(lookat, float) - np.asarray(pos, float)
    forward /= np.linalg.norm(forward) or 1.0
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(forward @ up)) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(forward, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, forward)
    return _v([*x, *y])


def _geom(shape: str, size: Sequence[float], rgba: Sequence[float], extra: str = "") -> str:
    return f'<geom type="{shape}" size="{_v(size)}" rgba="{_v(rgba)}"{extra}/>'


def slide_travel(joint: JointDecl) -> float:
    """Metres of the composed slide joint for the joint's full declared range."""
    return (joint.range[1] - joint.range[0]) / joint.effective_gain


def joint_riders(scene: NativeScene) -> dict[str, Any]:
    """`{joint: object}` for each fixed, unrotated box object centred exactly on a joint's
    `handle` (e.g. a button cap): `compose_mjcf` makes that object the joint's moving part,
    so the end effector presses the visible object instead of a fixed box in front of a
    hidden handle. The reference backend is unchanged (it drives the joint by `reach`)."""
    out: dict[str, Any] = {}
    taken: set[str] = set()
    for joint in scene.joints:
        if joint.handle is None:
            continue
        for obj in scene.objects:
            if (
                obj.fixed
                and obj.name not in taken
                and obj.shape == "box"
                and obj.mesh is None
                and np.allclose(obj.quat, (1.0, 0.0, 0.0, 0.0))
                and np.allclose(obj.pos, joint.handle, atol=1e-9)
            ):
                out[joint.name] = obj
                taken.add(obj.name)
                break
    return out


def compose_mjcf(scene: NativeScene, *, handles: bool = True, mocap: bool = True) -> str:
    """An MJCF model of a declarative scene (no `scene_file`).

    `handles = False` leaves the articulated scene joints out (backends that move them
    kinematically); `mocap = False` makes each end effector a plain free body (engines
    without mocap / weld support drive it through its free joint).
    """
    dt = scene.control_dt / max(1, scene.n_substeps)
    body, equality, actuators = [], [], []
    riders = joint_riders(scene) if handles else {}
    riding = {obj.name for obj in riders.values()}
    for obj in scene.objects:
        if obj.name in riding:
            continue  # Composed as its joint's handle below.
        rgba = obj.rgba if obj.visible else (*obj.rgba[:3], 0.0)
        geom = _geom(obj.shape, obj.size, rgba, f' mass="{_FMT.format(obj.mass)}"')
        free = "" if obj.fixed else f"<freejoint name={_attr(obj.name + '_free')}/>"
        pose = f'pos="{_v(obj.pos)}" quat="{_v(obj.quat)}"'
        body.append(f"<body name={_attr(obj.name)} {pose}>{free}{geom}</body>")
    for region in scene.regions:
        if region.lo is None or region.hi is None:
            continue
        center = region.center or (0, 0, 0)
        half = [(b - a) / 2 for a, b in zip(region.lo, region.hi, strict=True)]
        alpha = region.rgba if region.visible else (0, 0, 0, 0)
        box = f'pos="{_v(center)}" size="{_v(half)}" rgba="{_v(alpha)}"'
        body.append(f'<site name={_attr(region.name)} type="box" {box}/>')
    for joint in scene.joints if handles else ():
        if joint.handle is None:
            continue
        travel = slide_travel(joint)
        rider = riders.get(joint.name)
        if rider is not None:  # The object at the handle is the part that moves.
            name = rider.name
            rgba = rider.rgba if rider.visible else (*rider.rgba[:3], 0.0)
            extra = f' mass="{_FMT.format(rider.mass)}"' + HANDLE_CONTACT
            geom = _geom(rider.shape, rider.size, rgba, extra)
        else:
            name = joint.name + "_handle"
            extra = ' mass="0.05"' + HANDLE_CONTACT
            geom = _geom("box", (0.015, 0.015, 0.015), (0.8, 0.7, 0.2, 1), extra)
        body.append(
            f'<body name={_attr(name)} pos="{_v(joint.handle)}">'
            f'<joint name={_attr(joint.name)} type="slide" axis="{_v(joint.drive)}" '
            f'range="0 {_FMT.format(travel)}" damping="5" limited="true"/>' + geom + "</body>"
        )
    robot = scene.robot
    for arm in robot.arms:
        mocap_body = f"{arm.prefix}_mocap"
        if mocap:
            body.append(f'<body name={_attr(mocap_body)} mocap="true" pos="0 0 1"/>')
            equality.append(
                f"<weld body1={_attr(mocap_body)} body2={_attr(arm.ee_body)} solref='0.01 1'/>"
            )
        if robot.pusher:
            r = robot.ee_radius
            body.append(
                f'<body name={_attr(arm.ee_body)} pos="0 0 1"><freejoint/>'
                + _geom("cylinder", (r, r), (0.2, 0.25, 0.65, 1), ' mass="1"' + EE_CONTACT)
                + "</body>"
            )
            continue
        fingers = []
        for side, sign in (("left", 1.0), ("right", -1.0)):
            finger = f"{arm.prefix}_{side}_finger"
            jname = f"{finger}_joint"
            fingers.append(
                f'<body name={_attr(finger)} pos="0 {_FMT.format(sign * FINGER_TRAVEL)} -0.03">'
                f'<joint name={_attr(jname)} type="slide" axis="0 {_FMT.format(-sign)} 0" '
                f'range="0 {FINGER_TRAVEL}" limited="true"/>'
                + _geom(
                    "box",
                    (0.008, 0.008, 0.025),
                    (0.25, 0.25, 0.3, 1),
                    ' mass="0.05" friction="2 0.05 0.01"' + EE_CONTACT,
                )
                + "</body>"
            )
            actuators.append(
                f'<position name={_attr(jname + "_act")} joint={_attr(jname)} kp="400" '
                f'ctrlrange="0 {FINGER_TRAVEL}" ctrllimited="true"/>'
            )
        body.append(
            f'<body name={_attr(arm.ee_body)} pos="0 0 1"><freejoint/>'
            f'<site name={_attr(arm.ee_site)} size="0.005"/>'
            + _geom(
                "box",
                (0.012, FINGER_TRAVEL + 0.01, 0.008),
                (0.3, 0.3, 0.35, 1),
                ' mass="0.5" pos="0 0 0.01"' + EE_CONTACT,
            )
            + "".join(fingers)
            + "</body>"
        )
    for cam in scene.cameras.values():
        if cam.pos is None:
            continue
        look = cam.lookat or (0.0, 0.0, 0.0)
        body.append(
            f'<camera name={_attr(cam.name)} pos="{_v(cam.pos)}" xyaxes="{_xyaxes(cam.pos, look)}" '
            f'fovy="{_FMT.format(cam.fovy)}"/>'
        )
    # The floor lies under every declared object (Meta-World's table top is at z = 0; a
    # floor in that plane z-fights with it).
    floor_z = min([0.0, *(o.pos[2] - o.half[2] for o in scene.objects)])
    return (
        '<mujoco model="chamber-native">\n'
        f'  <option timestep="{_FMT.format(dt)}"/>\n'
        '  <visual><global offwidth="1280" offheight="1280"/></visual>\n'
        "  <worldbody>\n"
        '    <light pos="0 0 3" dir="0 0 -1" directional="true"/>\n'
        f'    <geom name="floor" type="plane" pos="0 0 {_FMT.format(floor_z)}" size="5 5 0.1" '
        'rgba="0.59 0.55 0.5 1"/>\n'
        + "".join(f"    {b}\n" for b in body)
        + "  </worldbody>\n"
        + (f"  <equality>{''.join(equality)}</equality>\n" if equality else "")
        + (f"  <actuator>{''.join(actuators)}</actuator>\n" if actuators else "")
        + "</mujoco>\n"
    )


def resolve_scene_file(
    scene: NativeScene,
    assets: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path | None:
    """The scene file on this machine: `world/<scene_file>`, else, when its first path
    component names a read-only asset, that asset's root joined with the rest. The root is
    the declared scene asset's mount (`WorldConfig.assets`, e.g. inside a sandbox) when it
    exists here, else the host store's `$CHAMBER_ASSET_<NAME>` (an in-process run on the
    host, where the mount path does not exist), else the declared mount as is."""
    path = scene.scene_file
    if path is None or path.exists():
        return path
    rel = path.relative_to(scene.world_dir) if scene.world_dir is not None else path
    head, *rest = rel.parts
    if not rest:
        return path
    env = os.environ if environ is None else environ
    roots = [
        root
        for root in (
            (assets or {}).get(head),
            env.get("CHAMBER_ASSET_" + re.sub(r"[^A-Za-z0-9]", "_", head).upper()),
        )
        if root
    ]
    if not roots:
        return path
    root = next((r for r in roots if Path(r).exists()), roots[0])
    return Path(root).joinpath(*rest)


def load_model(scene: NativeScene, assets: Mapping[str, str] | None = None) -> tuple[Any, bool]:
    """`(MjModel, composed)` for a scene: its `scene_file`, else `compose_mjcf`."""
    import mujoco

    path = resolve_scene_file(scene, assets)
    if path is not None:
        return mujoco.MjModel.from_xml_path(str(path)), False
    return mujoco.MjModel.from_xml_string(compose_mjcf(scene)), True


def file_init_states(path: Path | None) -> list[dict[str, Any]]:
    """The `init_states` of a scene file's sibling `init_states.json` (else `[]`)."""
    if path is None or not (path.parent / INIT_STATES_FILE).is_file():
        return []
    data = json.loads((path.parent / INIT_STATES_FILE).read_text())
    return [dict(s) for s in data.get("init_states") or []]


class MujocoModelIndex:
    """Name lookups and `WorldState` extraction shared by MuJoCo and MuJoCo Warp."""

    def __init__(self, task: NativeTask, model: Any, composed: bool) -> None:
        import mujoco

        self.mj = mujoco
        self.task = task
        self.scene = task.scene
        self.robot = task.robot
        self.model = model
        self.composed = composed
        obj = mujoco.mjtObj
        self._obj = obj

        def find(kind: Any, name: str | None) -> int:
            return -1 if not name else int(mujoco.mj_name2id(model, kind, name))

        def first(kind: Any, *names: str) -> int:
            return next((i for i in (find(kind, n) for n in names) if i >= 0), -1)

        self.find = find
        names = [o.name for o in self.scene.objects] + list(self.scene.tracked_bodies)
        self.bodies = {n: find(obj.mjOBJ_BODY, n) for n in dict.fromkeys(names)}
        self.bodies = {n: i for n, i in self.bodies.items() if i >= 0}
        self.free_adr = {}
        for name, bid in self.bodies.items():
            jnt = int(model.body_jntadr[bid])
            if jnt >= 0 and int(model.jnt_type[jnt]) == int(mujoco.mjtJoint.mjJNT_FREE):
                self.free_adr[name] = int(model.jnt_qposadr[jnt])
        self.joints = {j.name: find(obj.mjOBJ_JOINT, j.joint or j.name) for j in self.scene.joints}
        self.mocap = {}
        for arm in self.robot.arms:
            bid = find(obj.mjOBJ_BODY, f"{arm.prefix}_mocap")
            if bid >= 0 and int(model.body_mocapid[bid]) >= 0:
                self.mocap[arm.prefix] = int(model.body_mocapid[bid])
        # robosuite names an arm's parts `<prefix>_joint1` / `gripper<k>_grip_site`.
        grippers = {
            a.prefix: "gripper" + (re.findall(r"\d+$", a.prefix) or ["0"])[0]
            for a in self.robot.arms
        }
        self.ee_sites = {
            arm.prefix: first(
                obj.mjOBJ_SITE,
                arm.ee_site,
                f"{grippers[arm.prefix]}_{arm.ee_site}",
                f"{arm.prefix}_{arm.ee_site}",
            )
            for arm in self.robot.arms
        }
        self.ee_bodies = {arm.prefix: find(obj.mjOBJ_BODY, arm.ee_body) for arm in self.robot.arms}
        self.arm_joints = {
            arm.prefix: [first(obj.mjOBJ_JOINT, j, f"{arm.prefix}_{j}") for j in arm.joints]
            for arm in self.robot.arms
        }
        self.robot_joints = [find(obj.mjOBJ_JOINT, j) for j in task.joint_names]
        self.joint_actuator = {}
        for a in range(model.nu):
            if int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                self.joint_actuator[int(model.actuator_trnid[a, 0])] = a
        # Finger sides: each finger body and its sub-bodies (pads) -> (arm prefix, side).
        roots: dict[int, tuple[str, int]] = {}
        for arm in self.robot.arms:
            composed_names = (f"{arm.prefix}_left_finger", f"{arm.prefix}_right_finger")
            names = arm.finger_bodies or composed_names
            for side, name in enumerate(names):
                rs = f"{grippers[arm.prefix]}_{name.replace('_', '')}"
                cname = composed_names[side] if side < 2 else name
                bid = first(obj.mjOBJ_BODY, name, cname, rs)
                if bid >= 0:
                    roots[bid] = (arm.prefix, side)
        self.finger_side: dict[int, tuple[str, int]] = {}
        for b in range(model.nbody):
            a = b
            while a > 0 and a not in roots:
                a = int(model.body_parentid[a])
            if a in roots:
                self.finger_side[b] = roots[a]
        self.fingers = set(self.finger_side)
        self.gripper_actuators = {}
        for arm in self.robot.arms:
            acts = [
                a
                for a in (
                    *(find(obj.mjOBJ_ACTUATOR, n) for n in arm.gripper_actuators),
                    find(obj.mjOBJ_ACTUATOR, f"{arm.prefix}_left_finger_joint_act"),
                    find(obj.mjOBJ_ACTUATOR, f"{arm.prefix}_right_finger_joint_act"),
                )
                if a >= 0
            ]
            if not acts:  # The joint actuators of the finger bodies (robosuite grippers).
                for jnt, a in sorted(self.joint_actuator.items(), key=lambda kv: kv[1]):
                    side = self.finger_side.get(int(model.jnt_bodyid[jnt]))
                    if side is not None and side[0] == arm.prefix:
                        acts.append(a)
            self.gripper_actuators[arm.prefix] = acts
        self.cameras = {name: find(obj.mjOBJ_CAMERA, name) for name in task.config.cameras}

    # ------------------------------------------------------------------ state

    def body_aabb(self, data: Any, bid: int) -> tuple[list[float], list[float]] | None:
        model = self.model
        lows, highs = [], []
        start, count = int(model.body_geomadr[bid]), int(model.body_geomnum[bid])
        for g in range(start, start + count) if start >= 0 else ():
            if int(model.geom_type[g]) == int(self.mj.mjtGeom.mjGEOM_PLANE):
                continue
            rot = np.asarray(data.geom_xmat[g]).reshape(3, 3)
            center = np.asarray(data.geom_xpos[g]) + rot @ np.asarray(model.geom_aabb[g, :3])
            half = np.abs(rot) @ np.asarray(model.geom_aabb[g, 3:])
            lows.append(center - half)
            highs.append(center + half)
        if not lows:
            return None
        return np.min(lows, axis=0).tolist(), np.max(highs, axis=0).tolist()

    def site_aabb(self, data: Any, sid: int) -> tuple[list[float], list[float]]:
        rot = np.asarray(data.site_xmat[sid]).reshape(3, 3)
        half = np.abs(rot) @ np.asarray(self.model.site_size[sid])
        pos = np.asarray(data.site_xpos[sid])
        return (pos - half).tolist(), (pos + half).tolist()

    def joint_q(self, data: Any, decl: JointDecl, jid: int) -> float:
        q = float(data.qpos[int(self.model.jnt_qposadr[jid])])
        if self.composed and decl.handle is not None:
            return decl.range[0] + q * decl.effective_gain
        return q

    def set_joint_q(self, data: Any, decl: JointDecl, jid: int, q: float) -> None:
        value = (q - decl.range[0]) / decl.effective_gain if self.composed else q
        data.qpos[int(self.model.jnt_qposadr[jid])] = value

    def grasped(self, data: Any) -> list[str]:
        """Bodies in contact with two finger sides of one arm (one side for one-finger arms)."""
        touching: dict[int, set[tuple[str, int]]] = {}
        for i in range(int(data.ncon)):
            contact = data.contact[i]
            b1 = int(self.model.geom_bodyid[contact.geom1])
            b2 = int(self.model.geom_bodyid[contact.geom2])
            for finger, other in ((b1, b2), (b2, b1)):
                side = self.finger_side.get(finger)
                if side is not None and other not in self.finger_side:
                    touching.setdefault(other, set()).add(side)
        sides: dict[str, set[int]] = {}
        for prefix, side in self.finger_side.values():
            sides.setdefault(prefix, set()).add(side)

        def held(bid: int) -> bool:
            got = touching.get(bid, set())
            return any(
                len({s for p, s in got if p == prefix}) >= min(2, len(all_sides))
                for prefix, all_sides in sides.items()
            )

        return sorted(n for n, bid in self.bodies.items() if held(bid))

    def ee_pose(self, data: Any, prefix: str) -> tuple[np.ndarray, np.ndarray]:
        sid = self.ee_sites.get(prefix, -1)
        if sid >= 0:
            pos = np.asarray(data.site_xpos[sid], float).copy()
            quat = mat_to_quat(np.asarray(data.site_xmat[sid]).reshape(3, 3))
            return pos, quat
        bid = self.ee_bodies.get(prefix, -1)
        if bid >= 0:
            return np.asarray(data.xpos[bid], float).copy(), np.asarray(
                data.xquat[bid], float
            ).copy()
        return np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])

    def state(self, data: Any) -> dict[str, Any]:
        bodies: dict[str, dict[str, Any]] = {}
        for name, bid in self.bodies.items():
            entry: dict[str, Any] = {
                "pos": np.asarray(data.xpos[bid], float).tolist(),
                "quat": np.asarray(data.xquat[bid], float).tolist(),
            }
            box = self.body_aabb(data, bid)
            if box is not None:
                entry["aabb"] = [box[0], box[1]]
            bodies[name] = entry
        for region in self.scene.regions:
            if region.lo is not None and region.hi is not None:
                bodies[region.name] = {"aabb": [list(region.lo), list(region.hi)]}
            elif region.site:
                sid = self.find(self._obj.mjOBJ_SITE, region.site)
                if sid >= 0:
                    lo, hi = self.site_aabb(data, sid)
                    bodies[region.name] = {"aabb": [lo, hi]}
        r = self.robot.ee_radius
        for arm in self.robot.arms:
            pos, quat = self.ee_pose(data, arm.prefix)
            bodies[arm.ee_body] = {
                "pos": pos.tolist(),
                "quat": quat.tolist(),
                "aabb": [(pos - r).tolist(), (pos + r).tolist()],
            }
        joints: dict[str, Any] = {}
        for decl in self.scene.joints:
            jid = self.joints[decl.name]
            if jid >= 0:
                joints[decl.name] = {"q": self.joint_q(data, decl, jid), "range": list(decl.range)}
        for name, jid in zip(self.task.joint_names, self.robot_joints, strict=True):
            if jid >= 0:
                rng = np.asarray(self.model.jnt_range[jid], float).tolist()
                joints[name] = {
                    "q": float(data.qpos[int(self.model.jnt_qposadr[jid])]),
                    "range": rng,
                }
        return {"bodies": bodies, "joints": joints, "grasped": self.grasped(data)}


class MujocoBackend:
    """A `NativeBackend` on one real `mujoco.MjData` (see the module docstring)."""

    name = "mujoco"

    def __init__(self, task: NativeTask) -> None:
        import mujoco

        self.mj = mujoco
        self.task = task
        self.scene = task.scene
        self.robot = task.robot
        assets = dict(getattr(task.config, "assets", None) or {})
        self.model, composed = load_model(task.scene, assets)
        self.data = mujoco.MjData(self.model)
        self.index = MujocoModelIndex(task, self.model, composed)
        self.file_states = (
            [] if composed else file_init_states(resolve_scene_file(task.scene, assets))
        )
        self.substeps = max(1, int(task.scene.n_substeps))
        self.model.opt.timestep = task.control_dt / self.substeps
        # `mj_step1` / `mj_step2` (fresh kinematics for the control law) need a non-RK4 model.
        self.split_step = int(self.model.opt.integrator) != int(mujoco.mjtIntegrator.mjINT_RK4)
        self.targets: KinematicTargets | None = None
        self.null_home: dict[str, np.ndarray] = {}
        self._gripper_from: list[float] = []
        self._renderers: dict[tuple[int, int], Any] = {}
        hw = [task.config.hw(c) for c in task.config.cameras]
        vis = self.model.vis.global_
        vis.offheight = max(int(vis.offheight), *(h for h, _ in hw))
        vis.offwidth = max(int(vis.offwidth), *(w for _, w in hw))

    def prewarm(self) -> None:
        self.mj.mj_forward(self.model, self.data)

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()

    # ------------------------------------------------------------------ reset

    def reset(self, init: EpisodeInit) -> None:
        mj, model, data, idx = self.mj, self.model, self.data, self.index
        mj.mj_resetData(model, data)
        for obj in self.scene.objects:
            bid = idx.bodies.get(obj.name, -1)
            if bid < 0:
                continue
            pos, quat = init.objects[obj.name]
            if obj.name in idx.free_adr:
                adr = idx.free_adr[obj.name]
                data.qpos[adr : adr + 3] = pos
                data.qpos[adr + 3 : adr + 7] = quat
            elif int(model.body_jntnum[bid]) == 0 and idx.composed:
                # A scene file owns its fixed bodies (the declared objects approximate them).
                model.body_pos[bid] = pos
                model.body_quat[bid] = quat
        for decl in self.scene.joints:
            jid = idx.joints[decl.name]
            if jid >= 0:
                idx.set_joint_q(data, decl, jid, init.joints[decl.name])
        for arm in self.robot.arms:
            jids = [j for j in idx.arm_joints[arm.prefix] if j >= 0]
            for jid, q in zip(jids, arm.home_qpos, strict=False):
                data.qpos[int(model.jnt_qposadr[jid])] = q
        if init.robot_joints is not None:
            for jid, q in zip(idx.robot_joints, init.robot_joints, strict=False):
                if jid >= 0:
                    data.qpos[int(model.jnt_qposadr[jid])] = q
        qpos, qvel = init.qpos, init.qvel
        if qpos is None and self.file_states:
            chosen = self.file_states[int(init.seed) % len(self.file_states)]
            qpos, qvel = chosen.get("qpos"), chosen.get("qvel", qvel)
        if qpos is not None:
            data.qpos[: len(qpos)] = qpos
        if qvel is not None:
            data.qvel[: len(qvel)] = qvel
        arms = []
        for arm, (pos, quat, gripper) in zip(self.robot.arms, init.ee, strict=False):
            if arm.prefix in idx.mocap:
                mid = idx.mocap[arm.prefix]
                data.mocap_pos[mid] = pos
                data.mocap_quat[mid] = quat
                bid = idx.ee_bodies.get(arm.prefix, -1)
                jnt = int(model.body_jntadr[bid]) if bid >= 0 else -1
                if jnt >= 0:  # The welded floating gripper starts at the mocap pose.
                    adr = int(model.jnt_qposadr[jnt])
                    data.qpos[adr : adr + 3] = pos
                    data.qpos[adr + 3 : adr + 7] = quat
            arms.append(ArmTarget(np.array(pos, float), quat_normalize(quat), float(gripper)))
        mj.mj_forward(model, data)
        self.null_home = {}
        for arm, target in zip(self.robot.arms, arms, strict=False):
            if arm.prefix not in idx.mocap:  # An articulated arm starts where it is.
                target.pos, target.quat = idx.ee_pose(data, arm.prefix)
                jids = [j for j in idx.arm_joints[arm.prefix] if j >= 0]
                self.null_home[arm.prefix] = np.array(
                    [float(data.qpos[int(model.jnt_qposadr[j])]) for j in jids]
                )
        joints = None
        if self.task.joint_names:
            joints = np.array(
                [
                    float(data.qpos[int(model.jnt_qposadr[j])]) if j >= 0 else 0.0
                    for j in idx.robot_joints
                ]
            )
        self.targets = KinematicTargets(
            arms=arms,
            workspace=self.scene.workspace,
            base=np.array(init.base, float),
            torso=init.torso,
            joints=joints,
            joint_range=self.robot.joint_range,
            gripper_rate=float(self.task.controller.params.get("gripper_rate", 0.5)),
        )
        self._gripper_from = [a.gripper for a in arms]

    # ------------------------------------------------------------------ control

    def apply(self, command: ControlCommand) -> None:
        assert self.targets is not None
        mj, model, data = self.mj, self.model, self.data
        self._goal_from_ee(command)
        self._gripper_from = [a.gripper for a in self.targets.arms]
        self.targets.apply(command, self.task.control_dt)
        self._set_mocap_and_grippers(1.0 / self.substeps)
        ik_targets = self._ik_targets()
        for k in range(self.substeps):
            if self.split_step:
                mj.mj_step1(model, data)  # Kinematics / dynamics of the current state.
            self._set_grippers((k + 1) / self.substeps)
            self._arm_forces(ik_targets)
            self._joint_forces()
            if self.split_step:
                mj.mj_step2(model, data)
            else:
                mj.mj_step(model, data)
        data.qfrc_applied[:] = 0.0
        # Kinematics, contacts and sensors of the stepped state (`mj_step` leaves them one
        # substep behind `qpos`), so state, proprio and frames describe the same instant.
        mj.mj_forward(model, data)

    def _goal_from_ee(self, command: ControlCommand) -> None:
        """robosuite `OSC_POSE` goals: deltas apply to the measured EE pose (`goal_from_ee`);
        the orientation goal only moves when the rotation delta is non-zero."""
        assert self.targets is not None
        if not self.task.controller.params.get("goal_from_ee"):
            return
        self.mj.mj_forward(self.model, self.data)
        for arm, target, sub in zip(self.robot.arms, self.targets.arms, command.arms, strict=False):
            if arm.prefix in self.index.mocap or all(
                j < 0 for j in self.index.arm_joints[arm.prefix]
            ):
                continue
            pos, quat = self.index.ee_pose(self.data, arm.prefix)
            target.pos = pos
            if sub.delta_rot is not None and np.any(np.asarray(sub.delta_rot) != 0.0):
                target.quat = quat

    def _gripper_ctrl(self, arm: Any, actuator: int, closed: float) -> float:
        lo, hi = (float(v) for v in self.model.actuator_ctrlrange[actuator])
        if self.index.composed:  # Composed fingers: ctrl = closing travel.
            return lo + closed * (hi - lo)
        preset = arm.gripper_open is not None and lo <= arm.gripper_open <= hi
        if preset:
            open_v = arm.gripper_open
            closed_v = arm.gripper_closed if arm.gripper_closed is not None else lo
        elif int(self.model.actuator_trntype[actuator]) == int(self.mj.mjtTrn.mjTRN_JOINT):
            # A finger joint servo (robosuite): open is the ctrlrange end away from 0.
            open_v, closed_v = (hi, lo) if abs(hi) >= abs(lo) else (lo, hi)
        else:  # Menagerie-style tendon gripper: hi = open.
            open_v, closed_v = hi, lo
        return open_v + closed * (closed_v - open_v)

    def _set_mocap_and_grippers(self, fraction: float) -> None:
        assert self.targets is not None
        idx, data = self.index, self.data
        for arm, target in zip(self.robot.arms, self.targets.arms, strict=True):
            if arm.prefix in idx.mocap:
                mid = idx.mocap[arm.prefix]
                data.mocap_pos[mid] = target.pos
                data.mocap_quat[mid] = target.quat
        self._set_grippers(fraction)

    def _set_grippers(self, fraction: float) -> None:
        """Gripper ctrl ramped linearly from the last control step's target (`fraction`)."""
        assert self.targets is not None
        for i, (arm, target) in enumerate(zip(self.robot.arms, self.targets.arms, strict=True)):
            start = self._gripper_from[i] if i < len(self._gripper_from) else target.gripper
            closed = start + min(1.0, fraction) * (target.gripper - start)
            for a in self.index.gripper_actuators[arm.prefix]:
                self.data.ctrl[a] = self._gripper_ctrl(arm, a, closed)

    def _is_servo(self, actuator: int) -> bool:
        return int(self.model.actuator_biastype[actuator]) == int(self.mj.mjtBias.mjBIAS_AFFINE)

    def _jacobian(self, prefix: str, dofs: list[int]) -> tuple[np.ndarray, np.ndarray]:
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        sid = self.index.ee_sites[prefix]
        self.mj.mj_jacSite(self.model, self.data, jp, jr, sid)
        return jp[:, dofs], jr[:, dofs]

    def _arm_dofs(self, prefix: str) -> list[int]:
        return [int(self.model.jnt_dofadr[j]) for j in self.index.arm_joints[prefix] if j >= 0]

    def _ik_targets(self) -> dict[str, np.ndarray]:
        """Position-servo arms (or `controller: ik`): DLS IK joint targets for this step."""
        assert self.targets is not None
        out: dict[str, np.ndarray] = {}
        ctrl = self.task.controller
        if not isinstance(ctrl, OSCPose):
            return out
        for arm, target in zip(self.robot.arms, self.targets.arms, strict=True):
            jids = [j for j in self.index.arm_joints[arm.prefix] if j >= 0]
            acts = [self.index.joint_actuator.get(j, -1) for j in jids]
            if arm.prefix in self.index.mocap or not jids or self.index.ee_sites[arm.prefix] < 0:
                continue
            servo = all(a >= 0 and self._is_servo(a) for a in acts)
            if not (servo or isinstance(ctrl, IKController)):
                continue
            dofs = self._arm_dofs(arm.prefix)
            jp, jr = self._jacobian(arm.prefix, dofs)
            pos, quat = self.index.ee_pose(self.data, arm.prefix)
            orient = ctrl.name not in ("osc_position",)
            error = target.pos - pos
            jac = jp
            if orient:
                error = np.concatenate([error, orientation_error(target.quat, quat)])
                jac = np.vstack([jp, jr])
            dq = dls_ik(jac, error, float(ctrl.params.get("damping", 0.05)))
            q = np.array([self.data.qpos[int(self.model.jnt_qposadr[j])] for j in jids])
            out[arm.prefix] = q + np.clip(dq, -0.2, 0.2)
        return out

    def _arm_forces(self, ik_targets: dict[str, np.ndarray]) -> None:
        assert self.targets is not None
        model, data = self.model, self.data
        ctrl = self.task.controller
        if not isinstance(ctrl, OSCPose):  # joint_pos arms: `_joint_forces`.
            return
        for arm, target in zip(self.robot.arms, self.targets.arms, strict=True):
            jids = [j for j in self.index.arm_joints[arm.prefix] if j >= 0]
            if not jids or arm.prefix in self.index.mocap:
                continue
            acts = [self.index.joint_actuator.get(j, -1) for j in jids]
            if arm.prefix in ik_targets:
                for a, q in zip(acts, ik_targets[arm.prefix], strict=True):
                    if a >= 0:
                        data.ctrl[a] = q
                continue
            dofs = self._arm_dofs(arm.prefix)
            jp, jr = self._jacobian(arm.prefix, dofs)
            full = np.zeros((model.nv, model.nv))
            self.mj.mj_fullM(model, full, data.qM)
            mass = full[np.ix_(dofs, dofs)]
            qd = np.asarray(data.qvel[dofs], float)
            q = np.array([data.qpos[int(model.jnt_qposadr[j])] for j in jids])
            pos, quat = self.index.ee_pose(data, arm.prefix)
            vel = np.concatenate([jp @ qd, jr @ qd])
            orient = ctrl.name != "osc_position"
            home = np.asarray(arm.home_qpos) if len(arm.home_qpos) == len(q) else None
            if ctrl.params.get("null_home") and arm.prefix in self.null_home:
                home = self.null_home[arm.prefix]
            tau = ctrl.torques(
                jp,
                jr if orient else None,
                mass,
                pos,
                quat,
                vel,
                target.pos,
                target.quat if orient else None,
                qd=qd,
                q=q,
                q_home=home,
                null_kp=float(ctrl.params.get("null_kp", 10.0)),
                bias=np.asarray(data.qfrc_bias[dofs], float),
                uncouple=bool(ctrl.params.get("uncouple", 0.0)),
            )
            for k, (a, dof) in enumerate(zip(acts, dofs, strict=True)):
                if a >= 0:
                    data.ctrl[a] = tau[k]
                else:
                    data.qfrc_applied[dof] = tau[k]

    def _joint_forces(self) -> None:
        assert self.targets is not None
        if self.targets.joints is None:
            return
        model, data = self.model, self.data
        ctrl = self.task.controller
        kp = float(ctrl.params.get("kp", 40.0))
        kd = float(ctrl.params.get("kd", 1.0))
        for jid, target in zip(self.index.robot_joints, self.targets.joints, strict=True):
            if jid < 0:
                continue
            a = self.index.joint_actuator.get(jid, -1)
            adr, dof = int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
            if a >= 0 and self._is_servo(a):
                data.ctrl[a] = target
                continue
            tau = kp * (target - float(data.qpos[adr])) - kd * float(data.qvel[dof])
            if a >= 0:
                data.ctrl[a] = tau
            else:
                data.qfrc_applied[dof] = tau

    # ------------------------------------------------------------------ observation

    def state(self) -> dict[str, Any]:
        return self.index.state(self.data)

    def proprio(self) -> dict[str, Any]:
        assert self.targets is not None
        out: dict[str, Any] = {}
        if self.robot.pusher:
            pos, _ = self.index.ee_pose(self.data, self.robot.arms[0].prefix)
            out["pusher_pos"] = pos.tolist()
            return out
        for arm, target in zip(self.robot.arms, self.targets.arms, strict=True):
            pos, quat = self.index.ee_pose(self.data, arm.prefix)
            out[f"{arm.prefix}_eef_pos"] = pos.tolist()
            out[f"{arm.prefix}_eef_quat"] = quat.tolist()
            out[f"{arm.prefix}_gripper_qpos"] = [target.gripper]
            jids = [j for j in self.index.arm_joints[arm.prefix] if j >= 0]
            if jids:
                out[f"{arm.prefix}_joint_pos"] = [
                    float(self.data.qpos[int(self.model.jnt_qposadr[j])]) for j in jids
                ]
        if self.task.joint_names:
            ids = [j for j in self.index.robot_joints if j >= 0]
            out["joint_pos"] = [float(self.data.qpos[int(self.model.jnt_qposadr[j])]) for j in ids]
            out["joint_vel"] = [float(self.data.qvel[int(self.model.jnt_dofadr[j])]) for j in ids]
            out["base_pos"] = np.asarray(self.data.qpos[:3], float).tolist()
            out["base_quat"] = np.asarray(self.data.qpos[3:7], float).tolist()
        return out

    def render(self, camera: str, hw: tuple[int, int]) -> np.ndarray:
        return render_camera(self, self.data, camera, hw)


def collision_group_hidden(model: Any) -> bool:
    """robosuite convention: geom group 0 holds only collision geoms and group 1
    the visual meshes (non-colliding); their renderer hides group 0, and so does this one."""
    group = np.asarray(model.geom_group)
    collides = (np.asarray(model.geom_contype) | np.asarray(model.geom_conaffinity)) != 0
    g0, g1 = group == 0, group == 1
    return bool(g0.any() and g1.any() and collides[g0].all() and (~collides[g1]).any())


def render_camera(backend: Any, data: Any, camera: str, hw: tuple[int, int]) -> np.ndarray:
    """RGB of `camera` (a model camera, else a free camera framing the workspace)."""
    mj = backend.mj
    key = (int(hw[0]), int(hw[1]))
    renderer = backend._renderers.get(key)
    if renderer is None:
        renderer = mj.Renderer(backend.model, height=key[0], width=key[1])
        backend._renderers[key] = renderer
    option = None
    if not backend.index.composed and collision_group_hidden(backend.model):
        option = mj.MjvOption()
        option.geomgroup[0] = 0
    cam_id = backend.index.cameras.get(camera, -1)
    if cam_id >= 0:
        renderer.update_scene(data, camera=cam_id, scene_option=option)
    else:
        free = mj.MjvCamera()
        lo, hi = backend.scene.workspace
        free.lookat[:] = (lo + hi) / 2
        free.distance = float(np.max(hi - lo)) * 1.2
        free.azimuth = 90.0 if camera in ("sideview", "side") else 180.0
        free.elevation = -89.0 if camera in ("top", "birdview", "overhead") else -30.0
        renderer.update_scene(data, camera=free, scene_option=option)
    return np.asarray(renderer.render(), dtype=np.uint8)


class MujocoNativeWorld(NativeWorld):
    """The `mujoco@3.2` native world (`default_adapter`)."""

    engine = "mujoco"
    native_module = "mujoco"

    def native_backend(self) -> NativeBackend:
        return MujocoBackend(self.task)

    def make_backend(self) -> NativeBackend:
        """The reference backend also when `physics: auto` and the scene file's asset
        mount is absent here (e.g. a CPU-only CI machine with `mujoco` but no assets)."""
        scene = self.task.scene
        native = choose_physics(scene.physics, self.native_module) == "native"
        if native and scene.physics == "auto" and scene.scene_file is not None:
            path = resolve_scene_file(scene, getattr(self.task.config, "assets", None))
            if path is None or not path.exists():
                return reference_backend(self.task)
        return super().make_backend()


__all__ = [
    "MujocoBackend",
    "MujocoModelIndex",
    "MujocoNativeWorld",
    "collision_group_hidden",
    "compose_mjcf",
    "file_init_states",
    "joint_riders",
    "load_model",
    "render_camera",
    "resolve_scene_file",
    "slide_travel",
]
