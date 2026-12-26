"""Wave D1, step 1 (runs on 5090b in the `mujoco` venv, which has LIBERO + robosuite).

Extracts LIBERO-Spatial task 0 into Chamber's read-only asset store and records the
Original-LIBERO side of the parity check:

* `<store>/files/{robosuite,libero}/...`: every mesh / texture the compiled MJCF names
  (copied once, read-only; never committed to git).
* `<store>/libero_spatial/0/scene.xml`: the MJCF LIBERO compiles (`env.env.model.get_xml()`;
  `env.sim.model.get_xml()`, MuJoCo's `mj_saveLastXML`, drops `inertiagrouprange` and with
  it the objects' real masses)
  with file paths made relative to `<store>/files` and the four task objects renamed to
  the `world/scene.yaml` names (`black_bowl`, `black_bowl_2`, `plate`, `ramekin`).
* `<store>/libero_spatial/0/init_states.json`: LIBERO's 50 benchmark init states
  (`qpos` / `qvel`) plus the dataset demos' first states.
* `<store>/MANIFEST.json`: relative path, size and SHA-256 of every file.
* `<out>/libero_ref_{agentview,eye_in_hand}.png` (demo_0 initial state, 256x256) and
  `<out>/libero_replay{,_fresh}.json` (Original LIBERO replays of the demos' actions).

    LIBERO_CONFIG_PATH=... MUJOCO_GL=egl python extract_libero.py --store ... --out ...
"""

import argparse
import hashlib
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

TASK = "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"
RENAME = {
    "akita_black_bowl_1_main": "black_bowl",
    "akita_black_bowl_2_main": "black_bowl_2",
    "plate_1_main": "plate",
    "glazed_rim_porcelain_ramekin_1_main": "ramekin",
}
CAMERAS = {"agentview": "agentview", "eye_in_hand": "robot0_eye_in_hand"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel_source(path: str) -> str:
    """`robosuite/...` or `libero/...` for an absolute asset path of the venv."""
    for marker, prefix in (
        ("/site-packages/robosuite/", "robosuite/"),
        ("/libero/libero/", "libero/"),
    ):
        if marker in path:
            return prefix + path.split(marker, 1)[1]
    raise ValueError(f"unknown asset source {path}")


def export_scene(xml: str, store: Path, model) -> tuple[str, list[str]]:
    """`xml` with relative asset paths, renamed task objects and the runtime poses of the
    jointless bodies (LIBERO re-samples its fixtures, e.g. cabinet and stove, on every
    `env.reset()` and keeps them out of the init states)."""
    import mujoco

    root = ET.fromstring(xml)
    for body in root.iter("body"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body.get("name") or "")
        if bid > 0 and int(model.body_jntnum[bid]) == 0:
            for key in ("euler", "axisangle", "xyaxes", "zaxis"):
                body.attrib.pop(key, None)
            body.set("pos", " ".join(f"{v:.9g}" for v in model.body_pos[bid]))
            body.set("quat", " ".join(f"{v:.9g}" for v in model.body_quat[bid]))
    for site in root.iter("site"):  # robosuite hides its visualization sites at runtime.
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site.get("name") or "")
        if sid >= 0:
            site.set("rgba", " ".join(f"{v:.9g}" for v in model.site_rgba[sid]))
    files = store / "files"
    used = []
    for el in root.iter():
        src = el.get("file")
        if not src:
            continue
        rel = rel_source(src)
        dst = files / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        el.set("file", rel)
        used.append(rel)
    compiler = root.find("compiler")
    compiler.set("meshdir", "../../files")
    compiler.set("texturedir", "../../files")
    for body in root.iter("body"):
        if body.get("name") in RENAME:
            body.set("name", RENAME[body.get("name")])
    ET.indent(root)
    return ET.tostring(root, encoding="unicode"), sorted(set(used))


def split_state(flat: np.ndarray, nq: int, nv: int) -> dict:
    flat = np.asarray(flat, float)
    return {
        "qpos": [round(float(v), 8) for v in flat[1 : 1 + nq]],
        "qvel": [round(float(v), 8) for v in flat[1 + nq : 1 + nq + nv]],
    }


def render(env, camera: str) -> np.ndarray:
    # robosuite renders OpenGL-style (origin bottom-left): flip to image order.
    return np.asarray(env.sim.render(camera_name=camera, height=256, width=256))[::-1].copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--demos", type=int, default=5)
    args = ap.parse_args()

    import mujoco
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    assert task.name == TASK, task.name
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(0)
    env.reset()
    model = env.sim.model._model
    nq, nv = model.nq, model.nv

    dataset = Path(get_libero_path("datasets")) / "libero_spatial" / f"{TASK}_demo.hdf5"
    demos = {}
    with h5py.File(dataset, "r") as f:
        names = sorted(f["data"].keys(), key=lambda n: int(n.split("_")[1]))[: args.demos]
        for name in names:
            demos[name] = {
                "states": np.asarray(f["data"][name]["states"]),
                "actions": np.asarray(f["data"][name]["actions"]),
            }
    # The scene is LIBERO's model as reset for demo_0 (fixture poses of that reset), the same
    # reset that renders the reference frames below.
    env.reset()
    scene_dir = args.store / "libero_spatial" / "0"
    scene_dir.mkdir(parents=True, exist_ok=True)
    model = env.sim.model._model  # robosuite's hard reset builds a new MjSim / MjModel.
    xml, used = export_scene(env.env.model.get_xml(), args.store, model)
    (scene_dir / "scene.xml").write_text(xml)
    check = mujoco.MjModel.from_xml_path(str(scene_dir / "scene.xml"))
    assert (check.nq, check.nv, check.nu, check.nbody) == (nq, nv, model.nu, model.nbody)
    for field in (
        "body_pos",
        "body_quat",
        "body_mass",
        "body_inertia",
        "geom_size",
        "geom_pos",
        "geom_rgba",
        "geom_friction",
        "geom_matid",
        "mat_rgba",
        "mat_texid",
        "tex_data",
        "mesh_vert",
        "jnt_range",
        "dof_damping",
        "dof_armature",
        "actuator_gainprm",
        "light_pos",
        "light_dir",
        "cam_pos",
        "cam_fovy",
        "site_size",
        "site_rgba",
    ):  # The exported scene compiles to LIBERO's own model.
        mine, theirs = np.asarray(getattr(check, field)), np.asarray(getattr(model, field))
        assert mine.shape == theirs.shape and np.allclose(mine, theirs, atol=1e-6), field
    massive = model.body_mass > 0  # Mass-less bodies' inertial frames are arbitrary.
    assert np.allclose(check.body_ipos[massive], model.body_ipos[massive], atol=1e-6)
    init_states = suite.get_task_init_states(0)
    (scene_dir / "init_states.json").write_text(
        json.dumps(
            {
                "source": f"LIBERO libero_spatial task 0 ({TASK}); [time, qpos, qvel] split",
                "nq": nq,
                "nv": nv,
                "init_states": [split_state(s, nq, nv) for s in init_states],
                "demos": {n: split_state(d["states"][0], nq, nv) for n, d in demos.items()},
            }
        )
    )

    manifest = []
    for path in sorted(
        p for p in args.store.rglob("*") if p.is_file() and p.name != "MANIFEST.json"
    ):
        manifest.append(
            {
                "path": str(path.relative_to(args.store)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    (args.store / "MANIFEST.json").write_text(json.dumps({"files": manifest}, indent=1))

    # ------------------------------------------------ Original LIBERO reference frames + replay
    args.out.mkdir(parents=True, exist_ok=True)
    grip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
    bowl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "akita_black_bowl_1_main")
    plate = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "plate_1_main")
    # Two Original-LIBERO replays of each demo: `as_is` (LIBERO's own `set_init_state` +
    # `step`, whose OSC controller still holds the EE pose cached at `env.reset()` for the
    # first goal) and `fresh_controller` (that cache refreshed after `set_init_state`, the
    # one change, to isolate controller fidelity from robosuite's stale first goal).
    for variant, suffix in (("as_is", ""), ("fresh_controller", "_fresh")):
        replay = {"nq": nq, "nv": nv, "variant": variant, "demos": {}}
        for k, (name, demo) in enumerate(demos.items()):
            if k > 0 or variant != "as_is":  # demo_0 keeps the exported reset.
                env.reset()
            env.set_init_state(demo["states"][0])
            if variant == "fresh_controller":
                ctrl = env.env.robots[0].controller
                ctrl.update(force=True)
                ctrl.goal_pos, ctrl.goal_ori = np.array(ctrl.ee_pos), np.array(ctrl.ee_ori_mat)
            if k == 0 and variant == "as_is":
                for tag, cam in CAMERAS.items():
                    Image.fromarray(render(env, cam)).save(args.out / f"libero_ref_{tag}.png")
            gripper = env.env.robots[0].gripper
            bowl_obj = env.env.objects_dict["akita_black_bowl_1"]
            data = env.sim.data._data
            scratch = mujoco.MjData(env.sim.model._model)
            ee, bowl_pos, qpos, grasp, success = [], [], [], [], []
            first_success = None
            for t, action in enumerate(demo["actions"]):
                env.step(action.tolist())
                # Kinematics of the stepped qpos on a scratch MjData (LIBERO's own data is
                # left untouched: even `mj_forward` would change its solver warm start).
                scratch.qpos[:] = data.qpos
                mujoco.mj_kinematics(env.sim.model._model, scratch)
                ee.append(scratch.site_xpos[grip].tolist())
                bowl_pos.append(scratch.xpos[bowl].tolist())
                qpos.append(data.qpos[:9].tolist())
                grasp.append(bool(env.env._check_grasp(gripper=gripper, object_geoms=bowl_obj)))
                ok = bool(env.env._check_success())
                success.append(ok)
                if ok and first_success is None:
                    first_success = t
            recorded = demo["states"][:, 1 : 1 + nq]
            replay["demos"][name] = {
                "actions": demo["actions"].tolist(),
                "ee": ee,
                "bowl": bowl_pos,
                "plate": data.xpos[plate].tolist(),
                "arm_qpos": qpos,
                "grasped": grasp,
                "success": success,
                "first_success_step": first_success,
                "success_final": success[-1],
                "recorded_bowl": recorded[:, 9:12].tolist(),
            }
            print(variant, name, len(ee), "success_final", success[-1], "first", first_success)
        (args.out / f"libero_replay{suffix}.json").write_text(json.dumps(replay))
    print("files", len(used), "manifest", len(manifest))


if __name__ == "__main__":
    main()
