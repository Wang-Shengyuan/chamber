"""`PolicyIO` transforms (LIBERO image orientation, 8-d state, gripper) and the msgpack codec."""

import base64
import math
import struct

import numpy as np
import pytest

from chamber.agents.msgpack_lite import MsgpackError, NDArray, packb, unpackb
from chamber.agents.policy_client import PolicyResponse, openpi_observation
from chamber.agents.policy_io import (
    OpenPILiberoIO,
    PolicyImage,
    PolicyIOError,
    get_policy_io,
    quat_to_axis_angle,
    registered_policy_io,
)
from chamber.runtime.png import encode_png
from chamber.runtime.world import Observation, WorldSpec


def _image(h: int = 5, w: int = 4, c: int = 3, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(h, w, c), dtype=np.uint8)


def _b64(frame: np.ndarray) -> str:
    h, w, c = frame.shape
    return base64.b64encode(encode_png(w, h, frame.tobytes(), c)).decode()


def _arr(img: PolicyImage) -> np.ndarray:
    return np.frombuffer(img.pixels, np.uint8).reshape(img.shape)


def _spec(dim: int = 7, low: float = -1.0, high: float = 1.0) -> WorldSpec:
    return WorldSpec(
        world_id="w",
        task_text="t",
        max_steps=10,
        action_schema={"type": "control_vector", "dim": dim, "low": low, "high": high},
    )


def test_registry_covers_required_pairs():
    assert set(registered_policy_io()) >= {
        ("robosuite.osc_pose.delta/1", "openpi_libero"),
        ("chamber.joint_pos.abs/1", "raw"),
        ("chamber.joint_pos.delta/1", "raw"),
        ("chamber.planar.delta/1", "raw"),
        ("dummy.grid.delta/1", "raw"),
    }
    with pytest.raises(PolicyIOError, match="No PolicyIO"):
        get_policy_io("robosuite.osc_pose.delta/1", "openvla")


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_image_flips_match_numpy(channels):
    frame = _image(c=channels)
    img = PolicyImage.from_png_b64(_b64(frame))
    assert img.shape == frame.shape
    np.testing.assert_array_equal(_arr(img.flip_vertical()), frame[::-1])
    np.testing.assert_array_equal(_arr(img.flip_horizontal()), frame[:, ::-1])
    np.testing.assert_array_equal(_arr(img.rotate180()), frame[::-1, ::-1])
    assert PolicyImage.from_png_b64(img.to_png_b64()) == img


def test_openpi_libero_image_is_robosuite_raw_rotated_180():
    """OpenPI feeds `raw[::-1, ::-1]`; Chamber's LIBERO frame is `raw[::-1]`."""
    raw = _image(h=6, w=6, seed=1)  # What robosuite renders (bottom-up).
    chamber_frame = raw[::-1]  # chamber.engines.mujoco.libero: `image[::-1]`.
    io = get_policy_io("robosuite.osc_pose.delta/1", "openpi_libero")
    obs = Observation(
        step=0,
        sim_time_s=0.0,
        images_png_b64={"agentview": _b64(chamber_frame), "robot0_eye_in_hand": _b64(raw)},
        proprio={
            "eef_pos": [0.1, 0.2, 0.3],
            "eef_quat": [0.0, 0.0, 0.0, 1.0],
            "gripper_qpos": [0.04, -0.04],
        },
    )
    out = io.encode(obs, "pick up the bowl")
    np.testing.assert_array_equal(_arr(out["observation/image"]), raw[::-1, ::-1])
    # Not just a vertical flip of Chamber's frame (that would undo Chamber's own flip).
    assert not np.array_equal(_arr(out["observation/image"]), chamber_frame[::-1])
    np.testing.assert_array_equal(_arr(out["observation/wrist_image"]), raw[:, ::-1])
    assert out["observation/state"] == [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.04, -0.04]
    assert out["prompt"] == "pick up the bowl"
    assert io.observe_cameras() == ["agentview", "robot0_eye_in_hand"]


def _robosuite_quat2axisangle(quat):
    """robosuite.utils.transform_utils.quat2axisangle, verbatim semantics (xyzw)."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


@pytest.mark.parametrize(
    "quat",
    [
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)],  # 90 deg about z.
        [0.9999, 0.01, -0.005, 0.0],  # LIBERO's typical gripper-down pose.
        [0.2, -0.4, 0.5, 0.7416198487095663],
    ],
)
def test_quat_to_axis_angle_matches_robosuite(quat):
    np.testing.assert_allclose(quat_to_axis_angle(quat), _robosuite_quat2axisangle(quat))


def test_quat_to_axis_angle_known_value():
    out = quat_to_axis_angle([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
    np.testing.assert_allclose(out, [0.0, 0.0, math.pi / 2])


def test_openpi_libero_state_requires_layout():
    with pytest.raises(PolicyIOError, match="eef_quat"):
        OpenPILiberoIO.state({"eef_pos": [0, 0, 0], "gripper_qpos": [0, 0]})


def test_openpi_libero_actions_gripper_normalization():
    spec = _spec()
    io = get_policy_io("robosuite.osc_pose.delta/1", "openpi_libero")
    # OpenPI pads action dims; the extra dims are dropped and the gripper clipped to [-1, 1].
    chunk = io.decode([[0.1, 0, 0, 0, 0, 0, 1.7, 9.0], [2.0, 0, 0, 0, 0, 0, -0.3]], spec)
    assert chunk == [[0.1, 0, 0, 0, 0, 0, 1.0], [1.0, 0, 0, 0, 0, 0, -0.3]]
    binary = get_policy_io("robosuite.osc_pose.delta/1", "openpi_libero", binarize_gripper=True)
    assert [a[6] for a in binary.decode([[0] * 6 + [0.2], [0] * 6 + [-0.2]], spec)] == [1.0, -1.0]
    unit = get_policy_io("robosuite.osc_pose.delta/1", "openpi_libero", gripper="unit")
    # [0, 1] gripper with 1 = open (OpenVLA style) -> LIBERO's -1 open / +1 close.
    assert [a[6] for a in unit.decode([[0] * 6 + [1.0], [0] * 6 + [0.0]], spec)] == [-1.0, 1.0]
    with pytest.raises(PolicyIOError, match=">= 7"):
        io.decode([[0.0] * 6], spec)


def test_raw_decode_checks_dims_bounds_and_values():
    io = get_policy_io("chamber.joint_pos.delta/1")
    spec = _spec(dim=4)
    assert io.decode([[0.5, -3, 0, 1]], spec) == [[0.5, -1.0, 0.0, 1.0]]
    with pytest.raises(PolicyIOError, match="4"):
        io.decode([[0.0] * 7], spec)
    with pytest.raises(PolicyIOError, match="finite"):
        io.decode([[float("nan")] * 4], spec)
    with pytest.raises(PolicyIOError):
        io.decode("nope", spec)
    (action,) = io.world_actions([[0.0] * 4], ["base_camera"])
    assert action.tool == "step_chunk" and action.args == {"actions": [[0.0] * 4]}
    assert action.cameras == ["base_camera"]


def test_raw_encode_is_canonical_passthrough():
    frame = _image()
    io = get_policy_io("chamber.planar.delta/1")
    obs = Observation(
        step=3, sim_time_s=0.1, images_png_b64={"corner": _b64(frame)}, proprio={"eef_pos": [1]}
    )
    out = io.encode(obs, "reach")
    np.testing.assert_array_equal(_arr(out["images"]["corner"]), frame)
    assert out["proprio"] == {"eef_pos": [1]} and out["prompt"] == "reach"


def test_dummy_grid_lowers_to_one_move_per_step():
    io = get_policy_io("dummy.grid.delta/1")
    chunk = io.decode([[1, 0], [0.6, -2], [0, 0]], _spec(dim=2))
    assert chunk == [[1.0, 0.0], [1.0, -1.0], [0.0, 0.0]]
    actions = io.world_actions(chunk, None)
    assert [a.args for a in actions] == [
        {"dx": 1, "dy": 0},
        {"dx": 1, "dy": -1},
        {"dx": 0, "dy": 0},
    ]
    assert [a.cameras for a in actions] == [[], [], None]  # Only the last step renders.


# --------------------------------------------------------------------------- msgpack


@pytest.mark.parametrize(
    ("value", "encoded"),
    [
        (None, b"\xc0"),
        (True, b"\xc3"),
        (5, b"\x05"),
        (-3, b"\xfd"),
        (200, b"\xcc\xc8"),
        (70000, b"\xce\x00\x01\x11\x70"),
        (-200, b"\xd3" + struct.pack(">q", -200)),
        (1.5, b"\xcb" + struct.pack(">d", 1.5)),
        ("ab", b"\xa2ab"),
        (b"\x01\x02", b"\xc4\x02\x01\x02"),
        ([1, 2], b"\x92\x01\x02"),
        ({"a": 1}, b"\x81\xa1a\x01"),
    ],
)
def test_builtin_msgpack_matches_spec(value, encoded):
    assert packb(value, builtin=True) == encoded
    assert unpackb(encoded, builtin=True) == value


def test_builtin_msgpack_roundtrip_large_and_nested():
    value = {"s" * 40: ["x" * 300, list(range(20)), {"k": b"\x00" * 70000}], "f": -0.25}
    assert unpackb(packb(value, builtin=True), builtin=True) == value
    assert unpackb(b"\xca" + struct.pack(">f", 0.5), builtin=True) == 0.5
    with pytest.raises(MsgpackError):
        unpackb(b"\x92\x01", builtin=True)
    with pytest.raises(MsgpackError):
        unpackb(b"\xc1", builtin=True)


def test_openpi_ndarray_convention():
    frame = _image(h=3, w=2)
    img = PolicyImage(2, 3, 3, frame.tobytes())
    payload = openpi_observation({"observation/image": img, "observation/state": [1.0, 2.0]})
    data = unpackb(packb(payload, builtin=True), builtin=True)
    image = data["observation/image"]
    assert isinstance(image, NDArray) and image.dtype == "|u1" and image.shape == (3, 2, 3)
    np.testing.assert_array_equal(np.frombuffer(image.data, np.uint8).reshape(3, 2, 3), frame)
    assert data["observation/state"].tolist() == [1.0, 2.0]
    # The wire keys are msgpack *bin* (b"__ndarray__"), as in openpi's msgpack_numpy.
    raw = packb({"a": NDArray.from_values([1.0], "<f4")}, builtin=True)
    assert b"\xc4\x0b__ndarray__" in raw
    actions = NDArray(np.arange(6, dtype="<f4").tobytes(), "<f4", (2, 3))
    resp = PolicyResponse.from_payload({"actions": actions, "server_timing": {"infer_ms": 3}})
    assert resp.actions == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert resp.metadata == {"server_timing": {"infer_ms": 3}}
