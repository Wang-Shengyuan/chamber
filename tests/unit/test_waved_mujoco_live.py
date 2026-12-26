"""Wave D1: the MuJoCo native world's real-scene plumbing, checked without `mujoco`.

The live half (LIBERO's real MJCF on real MuJoCo vs Original LIBERO, Meta-World on real
MuJoCo) runs on a GPU host: `reports/waved/d1/scripts/`, results in `reports/waved/d1/`.
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from chamber.engines.controllers import damped_inverse, make_controller, osc_torques
from chamber.engines.mjwarp.native import robot_asset_name, robot_model_path
from chamber.engines.mujoco.native import (
    MujocoNativeWorld,
    compose_mjcf,
    file_init_states,
    joint_riders,
    resolve_scene_file,
)
from chamber.engines.native_world import NativeScene
from chamber.engines.robots import get_robot
from chamber.sdk.config import WorldConfig

REPO = Path(__file__).resolve().parents[2]
SPATIAL_0 = REPO / "benchmarks" / "libero-spatial" / "spatial-0"
SCENE_XML = "libero-assets/libero_spatial/0/scene.xml"
BUTTON_PRESS = REPO / "benchmarks" / "metaworld" / "button-press"


def test_scene_file_resolves_inside_a_declared_asset(tmp_path: Path) -> None:
    world = tmp_path / "world"
    world.mkdir()
    scene = NativeScene.parse({"scene_file": SCENE_XML}, world_dir=world)
    assert resolve_scene_file(scene, environ={}) == world / SCENE_XML  # no asset: as declared
    store = tmp_path / "store"
    path = resolve_scene_file(scene, {"libero-assets": str(store)}, environ={})
    assert path == store / "libero_spatial" / "0" / "scene.xml"
    env = {"CHAMBER_ASSET_LIBERO_ASSETS": str(tmp_path / "host")}
    assert (
        resolve_scene_file(scene, environ=env)
        == tmp_path / "host" / "libero_spatial" / "0" / "scene.xml"
    )
    local = world / "scene.xml"
    local.write_text("<mujoco/>")
    scene = NativeScene.parse({"scene_file": "scene.xml"}, world_dir=world)
    assert resolve_scene_file(scene, {"scene.xml": str(store)}, environ={}) == local


def test_file_init_states_are_the_scene_files_siblings(tmp_path: Path) -> None:
    xml = tmp_path / "scene.xml"
    assert file_init_states(xml) == [] and file_init_states(None) == []
    states = [{"qpos": [0.1, 0.2], "qvel": [0.0, 0.0]}, {"qpos": [0.3, 0.4]}]
    (tmp_path / "init_states.json").write_text(json.dumps({"init_states": states}))
    assert file_init_states(xml) == states


def test_spatial_0_falls_back_to_reference_without_the_asset(monkeypatch, tmp_path) -> None:
    """`mujoco` "installed" but no `libero-assets` mount here: the reference backend runs."""
    monkeypatch.setattr(MujocoNativeWorld, "native_module", "json")  # any importable module
    monkeypatch.setenv("CHAMBER_ASSET_LIBERO_ASSETS", str(tmp_path / "missing"))
    config = WorldConfig(
        scene_config=str(SPATIAL_0 / "world" / "scene.yaml"),
        cameras=("agentview", "robot0_eye_in_hand"),
        image_hw=(64, 64),
        robot="franka_panda",
        controller="osc_pose",
    )
    world = MujocoNativeWorld.from_config(
        config, seed=0, max_steps=5, blind=True, artifacts_dir=str(tmp_path / "artifacts")
    )
    assert world.backend.name == "reference"
    scene = world.task.scene
    assert scene.scene_file == SPATIAL_0 / "world" / SCENE_XML and scene.n_substeps == 25
    params = world.task.controller.params
    assert (params["goal_from_ee"], params["uncouple"], params["null_home"]) == (1, 1, 1)
    assert params["gripper_rate"] == 0.125
    world.close()


def test_osc_pose_accepts_the_robosuite_semantics_params() -> None:
    robot = get_robot("franka_panda")
    ctrl = make_controller("osc_pose", robot)
    assert ctrl.params["goal_from_ee"] == 0.0 and ctrl.params["gripper_rate"] == 0.5
    with pytest.raises(ValueError, match="unknown parameter"):
        make_controller("osc_pose", robot, {"goal_from_ee_typo": 1})


def test_uncoupled_osc_uses_separate_task_inertias() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(7, 7))
    mass = a @ a.T + 7 * np.eye(7)
    jac = rng.normal(size=(6, 7))
    error, vel = rng.normal(size=6), rng.normal(size=6)
    tau = osc_torques(jac, mass, error, vel, 150.0, 24.5, uncouple=True)
    m_inv = np.linalg.inv(mass)
    wrench = 150.0 * error - 24.5 * vel
    jp, jr = jac[:3], jac[3:]
    force = damped_inverse(jp @ m_inv @ jp.T, 1e-6) @ wrench[:3]
    torque = damped_inverse(jr @ m_inv @ jr.T, 1e-6) @ wrench[3:]
    assert np.allclose(tau, jac.T @ np.concatenate([force, torque]))
    assert not np.allclose(tau, osc_torques(jac, mass, error, vel, 150.0, 24.5))


def test_composed_floor_lies_under_a_table_whose_top_is_at_z0() -> None:
    scene = NativeScene.parse(
        {"objects": {"table": {"aabb": [[-0.5, 0.35, -0.05], [0.5, 1.0, 0.0]], "fixed": True}}}
    )
    assert '<geom name="floor" type="plane" pos="0 0 -0.05"' in compose_mjcf(scene)


def test_a_missing_declared_mount_falls_back_to_the_host_store(tmp_path: Path) -> None:
    """In-process on a host: the sandbox mount path does not exist, the host store does."""
    world = tmp_path / "world"
    world.mkdir()
    scene = NativeScene.parse({"scene_file": SCENE_XML}, world_dir=world)
    mount = {"libero-assets": "/opt/chamber/assets/libero-assets/8f1084e"}
    host = tmp_path / "host"
    host.mkdir()
    env = {"CHAMBER_ASSET_LIBERO_ASSETS": str(host)}
    assert resolve_scene_file(scene, mount, environ=env) == host / "libero_spatial/0/scene.xml"
    present = {"libero-assets": str(tmp_path)}  # An existing mount wins over the host store.
    found = resolve_scene_file(scene, present, environ=env)
    assert found == tmp_path / "libero_spatial/0/scene.xml"


def test_spatial_0_declares_libero_assets_and_lowers_its_mount() -> None:
    from chamber.format.runtime_spec import lower_task_dir

    spec = lower_task_dir(SPATIAL_0, write_lock=False).runtime_spec
    (asset,) = spec.readonly_assets
    assert (asset.name, asset.version, asset.optional) == ("libero-assets", "8f1084e", True)
    assert asset.mount_path == "/opt/chamber/assets/libero-assets/8f1084e"


def test_button_cap_rides_the_button_joint_on_real_mujoco() -> None:
    """The red cap sticks out of the box and is the composed joint's moving body, so the
    palm presses the cap in (not a fixed cap in front of a hidden handle)."""
    import yaml

    scene_yaml = BUTTON_PRESS / "world" / "scene.yaml"
    scene = NativeScene.parse(yaml.safe_load(scene_yaml.read_text()), world_dir=scene_yaml.parent)
    assert {j: o.name for j, o in joint_riders(scene).items()} == {"button": "button_cap"}
    root = ET.fromstring(compose_mjcf(scene))
    bodies = {b.get("name"): b for b in root.iter("body")}
    cap = bodies["button_cap"]
    (joint,) = cap.findall("joint")
    assert joint.get("name") == "button" and joint.get("type") == "slide"
    assert "button_handle" not in bodies  # No hidden handle cube.
    box = next(o for o in scene.objects if o.name == "button_box")
    cap_obj = next(o for o in scene.objects if o.name == "button_cap")
    front = cap_obj.pos[1] - cap_obj.half[1]
    box_face = box.pos[1] - box.half[1]
    (button,) = scene.joints
    # Pressed to `success` (travel 0.035), the cap's front face is still outside the box, so
    # the composed palm (leading the hand by 0.04 m) never meets the box first.
    assert front + 0.035 < box_face
    # The reference backend drives the joint from the cap's first contact with the palm.
    assert button.reach == pytest.approx(cap_obj.half[1] + 0.04)
    # Without handles (MuJoCo Warp moves joints kinematically) the cap stays a fixed body.
    fixed = ET.fromstring(compose_mjcf(scene, handles=False))
    assert fixed.find(".//body[@name='button_cap']/joint") is None


def test_g1_model_comes_from_the_declared_asset_then_the_legacy_env(tmp_path: Path) -> None:
    assert robot_asset_name("unitree_g1") == "unitree-g1"
    store = tmp_path / "unitree-g1" / "g1_29dof_rev_1_0"
    store.mkdir(parents=True)
    (store / "g1_29dof_rev_1_0.urdf").write_text("<robot/>")
    (store / "g1_29dof_with_hand_rev_1_0.urdf").write_text("<robot/>")
    legacy = tmp_path / "legacy.urdf"
    legacy.write_text("<robot/>")
    mount = {"unitree-g1": "/opt/chamber/assets/unitree-g1/g1_29dof_rev_1_0"}
    both = {"CHAMBER_ASSET_UNITREE_G1": str(store), "CHAMBER_ROBOT_MODEL_UNITREE_G1": str(legacy)}
    assert robot_model_path("unitree_g1", mount, both) == store / "g1_29dof_rev_1_0.urdf"
    assert robot_model_path("unitree_g1", {"unitree-g1": str(store)}, {}) == (
        store / "g1_29dof_rev_1_0.urdf"
    )
    legacy_only = {"CHAMBER_ROBOT_MODEL_UNITREE_G1": str(legacy)}
    assert robot_model_path("unitree_g1", mount, legacy_only) == legacy
    assert robot_model_path("unitree_g1", mount, {}) is None
