"""Calibrated optical-axis depth. All poses are XYZ metres followed by WXYZ."""

import numpy as np


def rotation(wxyz):
    q = np.asarray(wxyz, dtype=float)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("invalid quaternion")
    w, x, y, z = q / norm
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * skew + skew @ skew)


def calibration(meta, shape):
    if shape != (meta["height"], meta["width"]):
        raise ValueError("unaligned depth")
    k = np.asarray(meta["intrinsics"], dtype=float)
    pose = np.asarray(meta["extrinsics"], dtype=float)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
        or np.linalg.det(pose[:3, :3]) < 0
    ):
        raise ValueError("invalid calibration")
    if meta["convention"] == "world_to_cam":
        pose = np.linalg.inv(pose)
    elif meta["convention"] != "cam_to_world":
        raise ValueError("unknown convention")
    if meta["axes"] == "opengl":
        pose = pose @ np.diag([1, -1, -1, 1])
    elif meta["axes"] != "opencv":
        raise ValueError("unknown camera axes")
    return np.linalg.inv(k), pose


def calibrated_cameras(snapshot):
    names = []
    for name, depth in snapshot.get("depths", {}).items():
        try:
            calibration(snapshot["cameras_meta"][name], np.shape(depth))
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
            continue
        names.append(name)
    return sorted(names)


def inspect_depth(snapshot, camera, u, v):
    """Read a pixel in the current exposure, with no world or renderer calls."""
    result = dict(valid=False, depth_m=None, world_xyz=None, base_xyz=None, reason=None)
    try:
        z = np.asarray(snapshot["depths"][camera])
        if (
            type(u) is not int
            or type(v) is not int
            or z.ndim != 2
            or not 0 <= v < z.shape[0]
            or not 0 <= u < z.shape[1]
        ):
            return dict(result, reason="invalid pixel")
        depth = float(z[v, u])
        if not np.isfinite(depth) or depth <= 0:
            return dict(result, reason="invalid depth")
        inv, pose = calibration(snapshot["cameras_meta"][camera], z.shape)
        point = pose[:3, :3] @ (inv @ [u, v, 1] * depth) + pose[:3, 3]
        base = snapshot.get("robot_state", {}).get("base_pose")
        if base is not None:
            base = np.asarray(base, dtype=float)
            if base.shape != (7,) or not np.isfinite(base).all():
                raise ValueError("invalid base")
            result["base_xyz"] = (rotation(base[3:]).T @ (point - base[:3])).tolist()
        return dict(result, valid=True, depth_m=depth, world_xyz=point.tolist())
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        return dict(result, reason="missing or invalid calibration")
