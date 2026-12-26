"""Compose a session `.usda` from an evaluation layout and its original USD assets.

A JSON eval layout (`<repo>/Assets/Eval_Layout/**.json`) names the room, the MDL table
and floor, the HDR dome and every rigid / clutter / geometry object with its pose, mass and
friction. `layout_usda` composes it, with both ARX X5 robots of
`env_cfg/robot/dual_x5.yml` (`layout_robots`), into one `.usda` that references the repo's
own assets; `chamber.engines.isaacsim.usd_loader.UsdSceneLoader` loads it on Isaac Sim.

The table and the ground are authored as meshes exactly as the simulator's EvalEnv builds them
(`kit_cube_mesh`: Kit's 10-patch unit cube; `ground_mesh`: a +-1 cube), so their
MDL materials get the same UVs and the render matches EvalEnv's.

Pure: needs neither Isaac Sim, `pxr` nor numpy (`yaml` only to read the simulator's configs).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LAYOUT_SUFFIX = ".json"
LAYOUT_DIR = "Eval_Layout"  # `<repo>/Assets/Eval_Layout/...`
# the simulator's ground is `env_cfg/sim/sim_config.yml` `scene.env_spacing` wide (metres).
DEFAULT_ENV_SPACING = 7.0


def is_layout(path: Path) -> bool:
    """`path` is a JSON eval layout (`.json` under an `Eval_Layout` dir)."""
    return path.suffix.lower() == LAYOUT_SUFFIX and LAYOUT_DIR in path.parts


# --------------------------------------------------------------------------- USDA authoring


def _usd_path(path: Path | str) -> str:
    return "@" + str(path).replace("@", "") + "@"


def _quat(q: Sequence[float]) -> str:
    w, x, y, z = (float(v) for v in q)
    return f"({w!r}, {x!r}, {y!r}, {z!r})"


def _vec(v: Sequence[float]) -> str:
    return "(" + ", ".join(repr(float(x)) for x in v) + ")"


def _mdl_material(name: str, mdl: Path) -> list[str]:
    out = f"</World/Looks/{name}/Shader.outputs:out>"
    return [
        f'        def Material "{name}"',
        "        {",
        *(f"            token outputs:mdl:{k}.connect = {out}" for k in ("surface", "volume")),
        f"            token outputs:mdl:displacement.connect = {out}",
        '            def Shader "Shader"',
        "            {",
        '                uniform token info:implementationSource = "sourceAsset"',
        f"                uniform asset info:mdl:sourceAsset = {_usd_path(mdl)}",
        f'                uniform token info:mdl:sourceAsset:subIdentifier = "{mdl.stem}"',
        "                token outputs:out",
        "            }",
        "        }",
    ]


def _xform(
    name: str,
    pos,
    quat,
    scale=(1.0, 1.0, 1.0),
    *,
    ref: str | None = None,
    schemas: Sequence[str] = (),
    body: Sequence[str] = (),
    indent: str = "    ",
    kind: str = "Xform",
) -> list[str]:
    meta = []
    if ref is not None:
        meta.append(f"prepend references = {ref}")
    if schemas:
        meta.append("prepend apiSchemas = [" + ", ".join(f'"{s}"' for s in schemas) + "]")
    head = f'{indent}def {kind} "{name}"' + (
        " (\n" + "".join(f"{indent}    {m}\n" for m in meta) + f"{indent})" if meta else ""
    )
    return [
        head,
        f"{indent}{{",
        f"{indent}    double3 xformOp:translate = {_vec(pos)}",
        f"{indent}    quatd xformOp:orient = {_quat(quat)}",
        f"{indent}    double3 xformOp:scale = {_vec(scale)}",
        f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", '
        '"xformOp:scale"]',
        *(f"{indent}    {line}" for line in body),
        f"{indent}}}",
    ]


def _plane(origin, half: float, nu: int, nv: int, up: str):
    """Kit's `omni.kit.primitive.mesh` `generate_plane` (points, sts, face indices)."""
    x, y, z = origin
    pts = []
    for i in range(nv + 1):
        for j in range(nu + 1):
            if up == "Y":
                pts.append((x - half + j * 2 * half / nu, y, z - half + i * 2 * half / nv))
            elif up == "Z":
                pts.append((x - half + j * 2 * half / nu, y - half + i * 2 * half / nv, z))
            else:
                pts.append((x, y - half + j * 2 * half / nu, z - half + i * 2 * half / nv))

    def index(i: int, j: int) -> int:
        return (j if j <= nv else 0) * (nu + 1) + (i if i <= nu else 0)

    def uv(i: int, j: int) -> tuple[float, float]:
        u = i / nu if i <= nu else 1.0
        v = (1 - j / nv if j <= nv else 0.0) if up == "Y" else (j / nv if j <= nv else 1.0)
        return (u, v)

    sts: list[tuple[float, float]] = []
    faces: list[int] = []
    for j in range(nv):
        for i in range(nu):
            corners = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            if up != "Z":  # Kit's right-hand order for the Y / X planes: 00, 01, 11, 10
                corners = (corners[0], corners[3], corners[2], corners[1])
            sts += [uv(*c) for c in corners]
            faces += [index(*c) for c in corners]
    return pts, sts, faces


def _rewind(items: list, counts: int) -> list:
    """Kit's `modify_winding_order` (quads): keep each face's first item, reverse the rest."""
    out = list(items)
    for f in range(counts):
        out[4 * f + 1 : 4 * f + 4] = out[4 * f + 1 : 4 * f + 4][::-1]
    return out


def kit_cube_mesh(patches: int = 10, half: float = 0.5) -> dict[str, list]:
    """The cube the simulator's `Table` is: Kit's `CreateMeshPrimCommand(prim_type="Cube",
    u/v/w_patches=10)` on a metre stage (points +-0.5, a 0..1 UV square on every face,
    faceVarying normals), ported from `omni.kit.primitive.mesh` 1.0.17 `CubeEvaluator`.
    Pure: Isaac Sim is not needed."""
    h, n = float(half), int(patches)
    planes = (
        _plane((0.0, 0.0, h), h, n, n, "Z"),
        _plane((0.0, -h, 0.0), h, n, n, "Y"),
        _plane((-h, 0.0, 0.0), h, n, n, "X"),
    )
    nf = n * n
    points: list[tuple[float, float, float]] = []
    sts: list[tuple[float, float]] = []
    faces: list[int] = []
    normals: list[tuple[float, float, float]] = []

    def add(pts, st, idx, normal, shift=(0.0, 0.0, 0.0), rewind=False) -> None:
        base = len(points)
        points.extend((p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]) for p in pts)
        idx = [k + base for k in idx]
        faces.extend(_rewind(idx, nf) if rewind else idx)
        sts.extend(st)
        normals.extend([normal] * len(st))

    (xy, xy_st, xy_f), (xz, xz_st, xz_f), (yz, yz_st, yz_f) = planes
    add(xy, xy_st, xy_f, (0.0, 0.0, 1.0))
    add(xy, [(1 - u, v) for u, v in _rewind(xy_st, nf)], xy_f, (0.0, 0.0, -1.0),
        (0.0, 0.0, -2 * h), True)  # fmt: skip
    add(xz, xz_st, xz_f, (0.0, 1.0, 0.0), (0.0, 2 * h, 0.0))
    add(xz, [(u, 1 - v) for u, v in _rewind(xz_st, nf)], xz_f, (0.0, -1.0, 0.0), rewind=True)
    add(yz, [(v, u) for u, v in yz_st], yz_f, (-1.0, 0.0, 0.0))
    add(yz, [(1 - v, u) for u, v in _rewind(yz_st, nf)], yz_f, (1.0, 0.0, 0.0),
        (2 * h, 0.0, 0.0), True)  # fmt: skip
    # Kit welds the cube's edges: coincident points share one index.
    welded: dict[tuple[int, int, int], int] = {}
    remap, kept = [], []
    for p in points:
        key = tuple(round(c * 1e6) for c in p)
        if key not in welded:
            welded[key] = len(kept)
            kept.append(p)
        remap.append(welded[key])
    return {
        "points": kept,
        "normals": normals,
        "st": sts,
        "faceVertexIndices": [remap[k] for k in faces],
        "faceVertexCounts": [4] * (len(faces) // 4),
    }


def ground_mesh() -> dict[str, list]:
    """the simulator's `Ground` cube (`env/scene_manager/objects/ground.py`): points +-1, one 0..1
    UV square per face, uniform normals."""
    pts = [(x, y, z) for z in (-1.0, 1.0) for y in (-1.0, 1.0) for x in (-1.0, 1.0)]
    return {
        "points": pts,
        "normals": [(0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0)],
        "st": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] * 6,
        # +Z, -Z, +Y, -Y, +X, -X
        "faceVertexIndices": [4, 5, 7, 6, 1, 0, 2, 3, 2, 6, 7, 3]
        + [0, 1, 5, 4, 5, 1, 3, 7, 0, 4, 6, 2],
        "faceVertexCounts": [4] * 6,
    }


def _mesh_prim(
    name: str, pos, quat, scale, mesh: Mapping[str, list], material: str | None, normals: str
) -> list[str]:
    body = [
        "int[] faceVertexCounts = [" + ", ".join(map(str, mesh["faceVertexCounts"])) + "]",
        "int[] faceVertexIndices = [" + ", ".join(map(str, mesh["faceVertexIndices"])) + "]",
        "point3f[] points = [" + ", ".join(_vec(p) for p in mesh["points"]) + "]",
        "normal3f[] normals = [" + ", ".join(_vec(v) for v in mesh["normals"]) + "] (",
        f'    interpolation = "{normals}"',
        ")",
        "texCoord2f[] primvars:st = [" + ", ".join(_vec(u) for u in mesh["st"]) + "] (",
        '    interpolation = "faceVarying"',
        ")",
        'uniform token subdivisionScheme = "none"',
    ]
    if material:
        body.append(f"rel material:binding = </World/Looks/{material}>")
    return _xform(
        name,
        pos,
        quat,
        scale,
        kind="Mesh",
        body=body,
        schemas=["PhysicsCollisionAPI", "MaterialBindingAPI"],
    )


# --------------------------------------------------------------------------- layouts


@dataclass(frozen=True)
class LayoutObject:
    name: str
    group: str  # Rigid / Geometry / ...
    usd: Path
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    mass: float | None = None
    friction: float | None = None

    @property
    def dynamic(self) -> bool:
        return self.group != "Geometry"


@dataclass(frozen=True)
class EvalLayout:
    """A JSON eval layout resolved against the repo's original assets."""

    usda: str
    objects: tuple[LayoutObject, ...]
    robots: tuple[str, ...]
    meta: Mapping[str, Any] = field(default_factory=dict)


def _object_usd(objects: Path, group: str, cat: str, idx: int, cluttered: bool) -> Path:
    base = objects / ("Clutter" if cluttered else group) / cat / f"{idx:05d}"
    usdz = base / "object.usdz"
    return usdz if usdz.exists() or not (base / "object.usd").exists() else base / "object.usd"


def layout_usda(
    layout: Mapping[str, Any],
    repo: Path,
    robots: Sequence[Mapping[str, Any]],
    *,
    benchmark: str | None = None,
    ground_size: float = DEFAULT_ENV_SPACING,
) -> EvalLayout:
    """Compose a JSON eval layout into a `.usda` of the repo's original USD assets.

    `robots` are the simulator's `env_cfg/robot/<cfg>.yml` entries (`robot_name`,
    `default_root_pos`, `default_root_rot` as w, x, y, z). Pure: reads only `os.path`.
    """
    assets = repo / "Assets"
    if benchmark is None:
        roots = [p.name for p in (assets / "Object").glob("*") if p.is_dir()]
        if len(roots) > 1:
            raise ValueError("multiple object collections: specify benchmark")
        benchmark = roots[0] if roots else repo.name
    objects_root = assets / "Object" / benchmark
    lines = [
        "#usda 1.0",
        '(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n)',
        "",
        'def Xform "World"',
        "{",
        '    def Scope "Looks"',
        "    {",
    ]
    table, ground = layout.get("Table") or {}, layout.get("Ground") or {}
    materials = assets / "Material"
    mats: dict[str, Path] = {}
    for key, cfg in (
        ("TableMat", table.get("default")),
        ("GroundMat", (ground.get("materials") or {}).get("default")),
    ):
        if cfg:
            found = sorted((materials / str(cfg)).glob("*.mdl"))
            if found:
                mats[key] = found[0]
                lines += _mdl_material(key, found[0])
    lines.append("    }")
    room = layout.get("Room") or {}
    if room.get("default"):
        room_dir = assets / "Room" / str(room["default"])
        usds = sorted(room_dir.glob("*.usd")) or [room_dir / f"{str(room['default']).lower()}.usd"]
        lines += _xform(
            "Room",
            room.get("default_pos", (0, 0, 0)),
            room.get("default_rot", (1, 0, 0, 0)),
            room.get("scale", (1, 1, 1)),
            ref=_usd_path(usds[0]),
        )
    if table:
        # the simulator's `Table`: Kit's 10-patch unit cube scaled to the table, so its MDL wood
        # spans one 0..1 UV square per face (`kit_cube_mesh`).
        lines += _mesh_prim(
            "Table",
            table.get("default_pos", (0, 0, 0)),
            table.get("default_ori", (1, 0, 0, 0)),
            table.get("scale", (1, 1, 1)),
            kit_cube_mesh(),
            "TableMat" if "TableMat" in mats else None,
            "faceVarying",
        )
    if ground:
        # the simulator's `Ground`: a +-1 cube scaled to env_spacing x env_spacing x thickness. Its
        # scale op is authored before its translate, so EvalEnv's translation is scaled too
        # (probed: z = -0.0025 for the default thickness 0.1).
        t = float(ground.get("thickness", 0.1))
        pos = [float(v) for v in ground.get("default_pos", (0, 0, 0))]
        half = (ground_size / 2.0, ground_size / 2.0, t / 2.0)
        pos = [pos[0] * half[0], pos[1] * half[1], (pos[2] - t / 2.0) * half[2]]
        lines += _mesh_prim(
            "Ground",
            pos,
            (1, 0, 0, 0),
            half,
            ground_mesh(),
            "GroundMat" if "GroundMat" in mats else None,
            "uniform",
        )
    background = layout.get("Background") or {}
    hdr = background.get("category_name") or background.get("default")
    dome = [f"float inputs:intensity = {float(background.get('intensity', 1000))!r}"]
    if hdr:
        dome.append(f"asset inputs:texture:file = {_usd_path(assets / 'Background' / hdr)}")
        dome.append('token inputs:texture:format = "latlong"')
    lines += ['    def DomeLight "Background"', "    {", *(f"        {d}" for d in dome), "    }"]
    robot_names = []
    lines += ['    def Xform "Robots"', "    {"]
    for i, robot in enumerate(robots):
        name = f"robot{i}"
        robot_names.append(name)
        usd = assets / "Robots" / str(robot.get("robot_name", "x5")) / "ARX.usd"
        lines += _xform(
            name,
            robot.get("default_root_pos", (0, 0, 0)),
            robot.get("default_root_rot", (1, 0, 0, 0)),
            ref=_usd_path(usd),
            indent="        ",
        )
    lines += ["    }", '    def Xform "Objects"', "    {"]
    placed = []
    for group in ("Rigid", "Dynamic", "Geometry"):
        for cat, insts in (layout.get(group) or {}).items():
            for k, inst in enumerate(insts):
                name = cat if len(insts) == 1 else f"{cat}_{k}"
                usd = _object_usd(
                    objects_root,
                    group,
                    cat,
                    int(inst.get("category_idx", 0)),
                    inst.get("type") == "cluttered",
                )
                phys = inst.get("physics") or {}
                obj = LayoutObject(
                    name=name,
                    group=group,
                    usd=usd,
                    pos=tuple(float(v) for v in inst["default_pos"]),  # type: ignore[arg-type]
                    quat=tuple(float(v) for v in inst["default_ori"]),  # type: ignore[arg-type]
                    mass=float(phys["mass"]) if "mass" in phys else None,
                    friction=float(phys["friction"]) if "friction" in phys else None,
                )
                placed.append(obj)
                lines += _xform(
                    name,
                    obj.pos,
                    obj.quat,
                    inst.get("scale", (1, 1, 1)),
                    ref=_usd_path(usd),
                    indent="        ",
                )
    lines += ["    }", "}", ""]
    return EvalLayout(
        usda="\n".join(lines),
        objects=tuple(placed),
        robots=tuple(robot_names),
        meta={
            "table_top": float(table.get("default_pos", (0, 0, 0))[2])
            + float(table.get("scale", (1, 1, 1))[2]) / 2
            if table
            else None
        },
    )


def layout_robots(repo: Path, cfg: str = "dual_x5") -> list[dict[str, Any]]:
    import yaml

    data = yaml.safe_load((repo / "env_cfg" / "robot" / f"{cfg}.yml").read_text())
    return list(data["robots"])


def env_spacing(repo: Path) -> float:
    """the simulator's `env_cfg/sim/sim_config.yml` `scene.env_spacing` (its ground's width)."""
    import yaml

    path = repo / "env_cfg" / "sim" / "sim_config.yml"
    if not path.is_file():
        return DEFAULT_ENV_SPACING
    data = yaml.safe_load(path.read_text()) or {}
    return float((data.get("scene") or {}).get("env_spacing", DEFAULT_ENV_SPACING))


def repo_root(layout_path: Path) -> Path:
    """`<repo>/Assets/Eval_Layout/...json` -> `<repo>`."""
    parts = layout_path.parts
    i = parts.index("Assets")
    return Path(*parts[:i])


from chamber.spec.compat.aliases import aliases  # noqa: E402

for _name, _symbol in aliases("symbol", __name__).items():
    globals()[_name] = globals()[_symbol]

__all__ = [
    "LAYOUT_DIR",
    "LAYOUT_SUFFIX",
    "DEFAULT_ENV_SPACING",
    "LayoutObject",
    "EvalLayout",
    "is_layout",
    "kit_cube_mesh",
    "env_spacing",
    "ground_mesh",
    "layout_usda",
    "repo_root",
    "layout_robots",
]
