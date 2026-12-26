"""Grade the upstream 3DCodeBench ArmChair_seed0 reconstruction (offline: code never run).

Inputs: the agent's `armchair.obj` and `generate.py` and the hidden `ground_truth.json`
(2048 surface points of the upstream ground-truth factory's mesh, evaluated in Blender
4.2.23, plus its bounding box). Sub-scores in [0, 1] (`success` = all of them 1.0):

* `mesh_valid`: `armchair.obj` has >= 100 triangles and a non-degenerate bounding box.
* `bbox_score`: worst |log(size ratio)| over the sorted horizontal sizes and the height
  (full <= 0.05, zero >= 0.5).
* `chamfer_score`: upstream `shape_chamfer.py`: unit-sphere normalised, symmetric squared
  Chamfer, min over yaw 0/90/180/270 (full <= 0.006, zero >= 0.06). Re-sampling the
  ground truth gives 0.003; its own bounding box as a mesh 0.089.
* `code_score`: `generate.py` parses, imports bpy and has >= 30 code lines.
"""

import ast
import json

import numpy as np

N_POINTS = 2048


def tol(error: float, full: float, zero: float) -> float:
    if error <= full:
        return 1.0
    return max(0.0, 1.0 - (error - full) / (zero - full))


def load_obj(text: str) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append([float(x) for x in parts[1:4]])
        elif parts[0] == "f":
            idx = [int(p.split("/")[0]) for p in parts[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.asarray(verts, float), np.asarray(faces, int).reshape(-1, 3)


def sample_surface(verts: np.ndarray, faces: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    tri = verts[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(faces), n, p=area / area.sum())
    u, v = rng.random((2, n))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[pick]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def unit_sphere(points: np.ndarray) -> np.ndarray:
    points = points - points.mean(0)
    radius = np.linalg.norm(points, axis=1).max()
    return points / radius if radius > 1e-9 else points


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return float(d.min(1).mean() + d.min(0).mean())


def yaw(points: np.ndarray, deg: float) -> np.ndarray:
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    return points @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T


def sizes(lo, hi) -> np.ndarray:
    ext = np.asarray(hi, float) - np.asarray(lo, float)
    return np.array([*sorted(ext[:2]), ext[2]])


def verify(ctx) -> dict[str, float]:
    truth = json.loads(ctx.task_file("ground_truth.json").read_text())
    gt = unit_sphere(np.asarray(truth["points"], float))
    scores: dict[str, float] = {}
    try:
        verts, faces = load_obj(ctx.text("armchair.obj"))
        ext = verts.max(0) - verts.min(0)
        if len(faces) < 100 or (ext <= 1e-6).any():
            raise ValueError(f"{len(faces)} triangles, extents {ext.tolist()}")
        scores["mesh_valid"] = 1.0
        ctx.note("mesh", {"vertices": len(verts), "triangles": len(faces)})
        mine, want = sizes(verts.min(0), verts.max(0)), sizes(truth["bbox_min"], truth["bbox_max"])
        log_err = float(np.abs(np.log(mine / want)).max())
        ctx.note("bbox_log_error", log_err)
        scores["bbox_score"] = tol(log_err, 0.05, 0.5)
        points = unit_sphere(sample_surface(verts, faces, N_POINTS))
        cds = {deg: chamfer(gt, yaw(points, deg)) for deg in (0, 90, 180, 270)}
        ctx.note("chamfer_by_yaw", cds)
        scores["chamfer_score"] = tol(min(cds.values()), 0.006, 0.06)
    except (OSError, ValueError, IndexError) as exc:
        ctx.note("mesh", f"unusable: {exc}")
    try:
        source = ctx.text("generate.py")
        tree = ast.parse(source)
        imports = {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import | ast.ImportFrom)
            for alias in (
                node.names if isinstance(node, ast.Import) else [ast.alias(node.module or "")]
            )
        }
        lines = [ln for ln in source.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        ctx.note("code_lines", len(lines))
        scores["code_score"] = float("bpy" in imports and len(lines) >= 30)
    except (OSError, SyntaxError, ValueError) as exc:
        ctx.note("code", f"unusable: {exc}")
    return scores
