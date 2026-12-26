"""`isaacsim@5.1` USD scenes without Isaac Sim: RoboDojo layout composition
(`chamber.engines.isaacsim.robodojo_layout`), robot preset scoping (`usd_loader.usd_robot`),
the fail-fast error on unsupported presets, and the pure scene / camera / lighting / rendering
helpers of `chamber.engines.isaacsim.usd_loader`."""

import json
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
yaml = pytest.importorskip("yaml")

from chamber.engines.controllers import quat_to_mat  # noqa: E402
from chamber.engines.isaacsim import robodojo_layout as rl  # noqa: E402
from chamber.engines.isaacsim import usd_loader as ul  # noqa: E402
from chamber.engines.isaacsim.native import IsaacSimUsdBackend  # noqa: E402
from chamber.engines.mujoco.base import WorldConfig  # noqa: E402
from chamber.engines.native_world import NativeScene, NativeTask  # noqa: E402

CUBE = {"shape": "box", "size": [0.02, 0.02, 0.02], "pos": [0.0, 0.0, 0.42]}
ROBOTS = [
    {"robot_name": "x5", "default_root_pos": [0.0, -0.3, 0.75], "default_root_rot": [1, 0, 0, 0]},
    {"robot_name": "x5", "default_root_pos": [0.0, 0.3, 0.75], "default_root_rot": [0, 0, 0, 1]},
]
LAYOUT = {
    "Room": {"default": "Studio"},
    "Table": {"default": "Wood", "default_pos": [0.5, 0.0, 0.375], "scale": [1.2, 0.8, 0.75]},
    "Ground": {"materials": {"default": "Floor"}, "thickness": 0.1, "default_pos": [0, 0, 0]},
    "Background": {"category_name": "sky.hdr", "intensity": 750},
    "Rigid": {
        "mug": [
            {
                "category_idx": 3,
                "default_pos": [0.4, 0.1, 0.8],
                "default_ori": [1, 0, 0, 0],
                "physics": {"mass": 0.25, "friction": 0.9},
            }
        ],
    },
    "Geometry": {
        "shelf": [
            {"category_idx": 0, "default_pos": [1, 0, 0], "default_ori": [1, 0, 0, 0]},
            {
                "category_idx": 1,
                "default_pos": [2, 0, 0],
                "default_ori": [1, 0, 0, 0],
                "type": "cluttered",
            },
        ],
    },
}


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A RoboDojo checkout with just the files a layout names."""
    root = tmp_path / "RoboDojo"
    assets = root / "Assets"
    for rel in (
        "Material/Wood/Mahogany.mdl",
        "Material/Floor/Concrete.mdl",
        "Room/Studio/studio.usd",
        "Background/sky.hdr",
        "Object/RoboDojo/Rigid/mug/00003/object.usd",
        "Object/RoboDojo/Geometry/shelf/00000/object.usdz",
        "Object/RoboDojo/Clutter/shelf/00001/object.usd",
    ):
        (assets / rel).parent.mkdir(parents=True, exist_ok=True)
        (assets / rel).write_text("x")
    (root / "env_cfg/robot").mkdir(parents=True)
    (root / "env_cfg/robot/dual_x5.yml").write_text(yaml.safe_dump({"robots": ROBOTS}))
    (root / "env_cfg/sim").mkdir(parents=True)
    (root / "env_cfg/sim/sim_config.yml").write_text(yaml.safe_dump({"scene": {"env_spacing": 5}}))
    layout = assets / "Eval_Layout/RoboDojo/arx_x5/0/general_pickup_33.json"
    layout.parent.mkdir(parents=True)
    layout.write_text(json.dumps(LAYOUT))
    return root


def _layout_path(repo: Path) -> Path:
    return repo / "Assets/Eval_Layout/RoboDojo/arx_x5/0/general_pickup_33.json"


# --------------------------------------------------------------------------- robodojo_layout


def test_layout_detection_repo_root_and_configs(repo: Path, tmp_path: Path) -> None:
    layout = _layout_path(repo)
    assert rl.is_layout(layout) and not rl.is_layout(tmp_path / "scene.json")
    assert not rl.is_layout(repo / "Assets/Eval_Layout/x.usda")
    assert rl.robodojo_repo_root(layout) == repo
    assert rl.robodojo_robots(repo) == ROBOTS
    assert rl.robodojo_env_spacing(repo) == 5.0
    assert rl.robodojo_env_spacing(tmp_path) == rl.ROBODOJO_ENV_SPACING == 7.0


def test_layout_objects_carry_group_pose_physics_and_usd(repo: Path) -> None:
    out = rl.robodojo_layout_usda(LAYOUT, repo, ROBOTS)
    by_name = {o.name: o for o in out.objects}
    assert list(by_name) == ["mug", "shelf_0", "shelf_1"]
    objects = repo / "Assets/Object/RoboDojo"
    mug = by_name["mug"]
    assert (mug.group, mug.dynamic, mug.mass, mug.friction) == ("Rigid", True, 0.25, 0.9)
    assert mug.pos == (0.4, 0.1, 0.8) and mug.quat == (1.0, 0.0, 0.0, 0.0)
    assert mug.usd == objects / "Rigid/mug/00003/object.usd"
    assert by_name["shelf_0"].usd == objects / "Geometry/shelf/00000/object.usdz"
    assert by_name["shelf_1"].usd == objects / "Clutter/shelf/00001/object.usd"  # cluttered
    assert not by_name["shelf_0"].dynamic and by_name["shelf_0"].mass is None
    assert out.robots == ("robot0", "robot1")
    assert out.meta["table_top"] == pytest.approx(0.375 + 0.75 / 2)


def test_layout_usda_references_the_repo_assets(repo: Path) -> None:
    usda = rl.robodojo_layout_usda(LAYOUT, repo, ROBOTS, ground_size=5.0).usda
    assets = repo / "Assets"
    assert usda.startswith("#usda 1.0") and 'defaultPrim = "World"' in usda
    for path in (
        assets / "Room/Studio/studio.usd",
        assets / "Material/Wood/Mahogany.mdl",
        assets / "Material/Floor/Concrete.mdl",
        assets / "Background/sky.hdr",
        assets / "Robots/x5/ARX.usd",
        assets / "Object/RoboDojo/Rigid/mug/00003/object.usd",
    ):
        assert f"@{path}@" in usda, path
    for prim in ('def Mesh "Table"', 'def Mesh "Ground"', 'def DomeLight "Background"'):
        assert prim in usda
    assert usda.count('def Material "') == 2
    assert "rel material:binding = </World/Looks/TableMat>" in usda
    assert "float inputs:intensity = 750.0" in usda
    # RoboDojo's ground scale op comes first: its translation is scaled (half 2.5, 2.5, 0.05).
    assert "double3 xformOp:translate = (0.0, 0.0, -0.0025000000000000005)" in usda
    assert "double3 xformOp:scale = (2.5, 2.5, 0.05)" in usda
    assert "quatd xformOp:orient = (0.0, 0.0, 0.0, 1.0)" in usda  # robot1's root rotation


def test_layout_without_table_or_materials(tmp_path: Path) -> None:
    out = rl.robodojo_layout_usda({}, tmp_path, [])
    assert out.objects == () and out.robots == () and out.meta == {"table_top": None}
    assert 'def Mesh "Table"' not in out.usda and 'def DomeLight "Background"' in out.usda


def test_kit_cube_and_ground_meshes() -> None:
    cube = rl.kit_cube_mesh()
    assert len(cube["faceVertexCounts"]) == 6 * 10 * 10
    assert len(cube["faceVertexIndices"]) == len(cube["st"]) == len(cube["normals"]) == 2400
    assert len(cube["points"]) == 6 * 10 * 10 + 2  # Welded edges: a closed grid.
    assert max(abs(c) for p in cube["points"] for c in p) == pytest.approx(0.5)
    assert all(0.0 <= c <= 1.0 for uv in cube["st"] for c in uv)
    ground = rl.robodojo_ground_mesh()
    assert len(ground["points"]) == 8 and ground["faceVertexCounts"] == [4] * 6
    assert sorted(set(ground["faceVertexIndices"])) == list(range(8))


# --------------------------------------------------------------------------- robot presets


def test_arx_x5_dual_is_the_only_usd_robot() -> None:
    from chamber.engines.isaacsim.robots import USD_ROBOTS as REGISTRY
    from chamber.engines.isaacsim.robots.arx_x5 import ARX_X5_DUAL

    robot = ul.usd_robot("arx_x5_dual")
    assert robot is ul.ARX_X5_DUAL is ARX_X5_DUAL
    assert set(ul.USD_ROBOTS) == set(REGISTRY) == {"arx_x5_dual"}
    assert robot.drives["joint1"] == (4400.0, 40.0, 100.0)
    assert robot.drives["joint7"] == (2300.0, 100.0, 100.0)
    assert robot.disable_gravity and robot.solver_position_iterations == 8
    assert robot.arm_joints == tuple(f"joint{i}" for i in range(1, 7))
    assert robot.gripper_joints == ("joint7", "joint8")
    assert robot.finger_open > 0 > robot.finger_closed
    assert robot.wrist_focal == 13.0 and robot.wrist_h_aperture == pytest.approx(20.955)
    assert isinstance(robot.kinematics(np.eye(4)), ul.X5Kinematics)


@pytest.mark.parametrize("preset", ["franka_panda", "aloha_dual", "unitree_g1", "nope"])
def test_unsupported_robot_presets_fail_fast(preset: str) -> None:
    with pytest.raises(ValueError, match=f"not {preset!r}"):
        ul.usd_robot(preset)


def _scene(robot: str, **extra) -> NativeScene:
    return NativeScene.parse({"robot": robot, "objects": {"cube": CUBE}, **extra})


def test_loader_scopes_physics_to_the_scene_robot(tmp_path: Path) -> None:
    loader = ul.UsdSceneLoader(_scene("arx_x5_dual"), {}, cameras=(), work_dir=tmp_path)
    assert loader.robot is ul.ARX_X5_DUAL
    with pytest.raises(ul.UsdSceneError, match="franka_panda"):
        ul.UsdSceneLoader(_scene("franka_panda"), {}, cameras=(), work_dir=tmp_path)


def test_usd_backend_rejects_an_unsupported_robot_before_kit(tmp_path: Path) -> None:
    world = tmp_path / "world"
    world.mkdir()
    (world / "scene.yaml").write_text(
        yaml.safe_dump({"robot": "franka_panda", "objects": {"cube": CUBE}})
    )
    config = WorldConfig.from_mapping({"scene_config": str(world / "scene.yaml")})
    task = NativeTask.from_config(config, "isaacsim")
    with pytest.raises(ValueError, match="franka_panda"):
        IsaacSimUsdBackend(task, 1, {})


def test_loader_composes_a_layout_scene_without_kit(repo: Path, tmp_path: Path) -> None:
    scene_file = "@robodojo-repo/Assets/Eval_Layout/RoboDojo/arx_x5/0/general_pickup_33.json"
    scene = _scene("arx_x5_dual", scene_file=scene_file, lighting={"dome": {"intensity": 900}})
    loader = ul.UsdSceneLoader(
        scene, {"robodojo-repo": str(repo)}, cameras=("head",), work_dir=tmp_path / "w"
    )
    assert loader.scene_path == _layout_path(repo)
    assert loader.look == {"lighting": {"dome": {"intensity": 900}}, "rendering": {}}
    usd = loader._scene_usd()
    assert usd == tmp_path / "w" / "general_pickup_33.usda"
    assert usd.read_text() == loader.layout.usda
    assert [o.name for o in loader.layout.objects] == ["mug", "shelf_0", "shelf_1"]
    # The ground comes from the repo's sim config (env_spacing 5 m).
    assert "double3 xformOp:scale = (2.5, 2.5, 0.05)" in loader.layout.usda
    look = {"lighting": {}, "rendering": {"isaacsim": {"/rtx/x": 1}}}
    loader = ul.UsdSceneLoader(_scene("arx_x5_dual"), {}, cameras=(), work_dir=tmp_path, look=look)
    assert loader.look == look


def test_loader_reports_an_invisible_scene_file(tmp_path: Path) -> None:
    scene = _scene("arx_x5_dual", scene_file="missing.usda")
    loader = ul.UsdSceneLoader(scene, {}, cameras=(), work_dir=tmp_path)
    with pytest.raises(ul.UsdSceneError, match="not visible"):
        loader._scene_usd()
    assert (
        ul.UsdSceneLoader(_scene("arx_x5_dual"), {}, cameras=(), work_dir=tmp_path)._scene_usd()
        is None
    )


# --------------------------------------------------------------------------- scene files


def test_scene_file_refs_and_resolution(tmp_path: Path) -> None:
    assert ul.scene_file_ref(None) is None and ul.scene_file_ref("") is None
    assert ul.scene_file_ref("scene.usda") == (None, "scene.usda")
    assert ul.scene_file_ref("@m2a/layers/a.usda") == ("m2a", "layers/a.usda")
    for bad in ("@m2a", "@/a.usda", "@m2a/../x.usda", "@m2a//abs.usda"):
        with pytest.raises(ul.UsdSceneError, match="@<asset>"):
            ul.scene_file_ref(bad)
    assets = {"m2a": str(tmp_path / "m2a")}
    assert ul.resolve_scene_file("@m2a/a.usda", None, assets) == tmp_path / "m2a" / "a.usda"
    assert ul.resolve_scene_file("a.usda", tmp_path, {}) == tmp_path / "a.usda"
    assert ul.resolve_scene_file("a.usda", None, {}) == Path("a.usda")
    assert ul.resolve_scene_file(None, tmp_path, {}) is None
    with pytest.raises(ul.UsdSceneError, match="declares: m2a"):
        ul.resolve_scene_file("@other/a.usda", None, assets)


def test_scene_kind(tmp_path: Path) -> None:
    for suffix in (".usd", ".usda", ".USDC", ".usdz"):
        assert ul.scene_kind(tmp_path / f"s{suffix}") == "usd"
    assert ul.scene_kind(tmp_path / "Assets/Eval_Layout/x/0.json") == "robodojo_layout"
    for bad in ("scene.json", "scene.obj"):
        with pytest.raises(ul.UsdSceneError, match="neither USD"):
            ul.scene_kind(tmp_path / bad)


def test_bind_name_prefers_exact_then_a_unique_suffix() -> None:
    prims = ["Worktable", "Mug", "RedMug", "Bowl_01"]
    assert ul.bind_name("mug", prims) == "Mug"
    assert ul.bind_name("table", prims) == "Worktable"
    assert ul.bind_name("01", prims) == "Bowl_01"
    assert ul.bind_name("ug", prims) is None  # Ambiguous suffix.
    assert ul.bind_name("plate", prims) is None


# --------------------------------------------------------------------------- cameras + look


def test_camera_apertures_give_the_vertical_fov() -> None:
    h_ap, v_ap = ul.camera_apertures(90.0, (480, 640))
    assert v_ap == pytest.approx(2 * ul.DEFAULT_FOCAL)
    assert h_ap == pytest.approx(v_ap * 640 / 480)
    h_ap, v_ap = ul.camera_apertures(60.0, (100, 100), focal=13.0)
    assert h_ap == v_ap == pytest.approx(2 * 13.0 * math.tan(math.radians(30.0)))


def test_light_specs_put_the_dome_first_and_map_kinds() -> None:
    lighting = {
        "lights": [{"name": "key", "type": "rect"}, {"name": "sun"}, {"type": "SphereLight"}],
        "dome": {"intensity": 900, "hdr": "@repo/sky.hdr"},
    }
    specs = ul.light_specs(lighting)
    assert [s["type"] for s in specs] == ["DomeLight", "RectLight", "DistantLight", "SphereLight"]
    assert specs[0] == {"type": "DomeLight", "intensity": 900, "hdr": "@repo/sky.hdr"}
    assert ul.light_specs(None) == [] and ul.light_specs({}) == []
    with pytest.raises(ul.UsdSceneError, match="unknown type 'laser'"):
        ul.light_specs({"lights": [{"name": "x", "type": "laser"}]})


def test_rendering_settings_are_carb_paths() -> None:
    table = {
        "isaacsim": {"/rtx/post/aa/op": 3, "/rtx/directLighting/sampledLighting/enabled": True}
    }
    assert ul.rendering_settings(table) == table["isaacsim"]
    assert ul.rendering_settings(None) == {} and ul.rendering_settings({"mujoco": {}}) == {}
    with pytest.raises(ul.UsdSceneError, match="carb path"):
        ul.rendering_settings({"isaacsim": {"rtx/post": 1}})
    with pytest.raises(ul.UsdSceneError, match="must map"):
        ul.rendering_settings({"isaacsim": ["/rtx/a"]})


@pytest.mark.parametrize("direction", [(0, 0, -1), (0, 0, 1), (1, 0, 0), (1, -2, -3)])
def test_direction_quat_turns_minus_z_onto_the_direction(direction) -> None:
    q = ul.direction_quat(direction)
    assert np.linalg.norm(q) == pytest.approx(1.0)
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    assert quat_to_mat(q) @ np.array([0.0, 0.0, -1.0]) == pytest.approx(d)
    assert ul.direction_quat(None) == (1.0, 0.0, 0.0, 0.0)


# --------------------------------------------------------------------------- ARX X5 IK


def test_x5_ik_recovers_a_reachable_tool_pose() -> None:
    base = np.eye(4)
    base[:3, 3] = (0.1, -0.3, 0.75)
    kin = ul.ARX_X5_DUAL.kinematics(base)
    goal_q = np.asarray(ul.X5_REST) + np.array([0.2, 0.1, -0.1, 0.1, 0.2, 0.1])
    pos, rot = kin.tool(goal_q)
    q, err = kin.ik(pos, rot, ul.X5_REST)
    assert err < 1e-3
    assert np.all(q >= kin.lo) and np.all(q <= kin.hi)
    got, _ = kin.tool(q)
    assert got == pytest.approx(pos, abs=1e-3)


def test_ee_flange_frames_round_trip() -> None:
    quat = np.array([0.0, 1.0, 0.0, 0.0])  # Chamber's default top-down `ee_quat`.
    rot = ul.ee_to_flange(quat)
    assert rot @ rot.T == pytest.approx(np.eye(3))
    back = ul.flange_to_ee(rot)
    assert abs(float(np.dot(back, quat))) == pytest.approx(1.0)
