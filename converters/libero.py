"""LIBERO-Spatial (MuJoCo, Franka Panda) -> the chamber/0.4 `libero-spatial` suite.

    python -m converters libero --out benchmarks

Each task is a Tier-0 native scene (`world/scene.yaml`): LIBERO's table, plate, ramekin and
two identical black bowls laid out so the instruction's spatial relation picks out one bowl
(`black_bowl`). `mujoco@3.2`'s built-in `MujocoNativeWorld` runs it (no pack, no `entry`),
and `chamber.runtime.verify_runner` grades the scene's declarative `success:` (that bowl
`on` the plate and released) and `stages:` (no `verify/checks.py`). The oracle
(`solution/solve.sh`) is a scripted pick-and-place over the scene's layout that pinches the
bowl's near (-y) wall: LIBERO's bowl (~0.106 m wide) does not fit the Panda's 0.08 m
opening, so a real contact grasp must take the rim (the reference backend's grasp box
accepts the same pose).

A task with `real_scene` also names LIBERO's own compiled MJCF (real Franka Panda, scanned
meshes, textures; `reports/waved/d1/scripts/extract_libero.py` writes it) in the host's
read-only asset store (`$CHAMBER_ASSET_LIBERO_ASSETS`), declared in `task.toml` as an optional
scene asset (mounted read-only in sandboxes when the host has it): on such a host real MuJoCo
runs it with robosuite `OSC_POSE` semantics at LIBERO's 500 Hz physics and its 50 benchmark
init states; elsewhere the declarative objects run on the reference backend. Its layout is
then LIBERO's benchmark init state 0 (object centres after settling), so the one oracle
trajectory solves both backends.
"""

from dataclasses import dataclass

from converters.base import Converter, SuiteSpec, TaskSpec, plain

UPSTREAM_REF = "8f1084e"
TABLE_TOP = 0.9
PLATE_HALF_H = 0.008
RAMEKIN_HALF_H = 0.022
BOWL_HALF_H = 0.03
# Oracle grasp: the grip site 0.05 m from the bowl centre on its -y side (on the wall of
# LIBERO's bowl, inside the reference grasp box) and 0.04 m above the table top (below the
# rim); it releases 4 mm above the grasp height plus the plate's thickness.
RIM_OFFSET = 0.05
GRASP_H = 0.04
RELEASE_CLEARANCE = 0.004
ASSET = "libero-assets"
REAL_SCENE = """\
# Real engine scene: LIBERO's compiled MJCF (Franka Panda, scanned meshes and textures) in
# the host's read-only `{asset}` store ($CHAMBER_ASSET_LIBERO_ASSETS), seeded by its
# `init_states.json`; without it (CPU CI) the objects below run on the reference backend.
scene_file: {asset}/libero_spatial/{task_id}/scene.xml
n_substeps: 25
controller_params: {{goal_from_ee: 1, uncouple: 1, null_home: 1, gripper_rate: 0.125}}
"""
# `task.toml`: the store asset `scene_file` names, declared so sandboxes mount it read-only
# at /opt/chamber/assets/libero-assets/<ref> (host: $CHAMBER_ASSET_LIBERO_ASSETS, else
# $CHAMBER_ASSETS_DIR/libero-assets/<ref>); `optional`: a host without it (CPU CI) skips the
# mount and the task runs on the reference backend.
REAL_SCENE_ASSET = (
    'world = {{ scene = {{ assets = [{{ name = "{asset}", version = "{ref}", format = "mjcf", '
    "optional = true }}] }} }}\n"
)
SUITE = SuiteSpec(
    name="libero-spatial",
    description="LIBERO-Spatial (MuJoCo, Franka Panda): pick the black bowl a spatial "
    "relation names and place it on the plate; native chamber/0.4 scenes.",
    kind="world",
    engines=("mujoco@3.2",),
    default_agent="policy",
)
FILES = {
    "task.toml": "libero/task.toml.tmpl",
    "instruction.md": "libero/instruction.md.tmpl",
    "world/scene.yaml": "libero/scene.yaml.tmpl",
    "solution/solve.sh": "libero/solve.sh.tmpl",
}


@dataclass(frozen=True)
class LiberoTask:
    name: str  # `<suite>/<task>`
    task_id: int  # index in LIBERO's libero_spatial suite
    problem: str  # LIBERO's BDDL problem name
    instruction: str  # LIBERO's language instruction (no trailing period)
    plate: tuple[float, float]  # table-top (x, y) of each object
    ramekin: tuple[float, float]
    bowl: tuple[float, float]  # the bowl the instruction names
    bowl_2: tuple[float, float]  # the other black bowl
    max_steps: int = 220
    real_scene: bool = False  # LIBERO's compiled MJCF in the `libero-assets` store asset


TASKS = (
    LiberoTask(
        name="libero-spatial/spatial-0",
        task_id=0,
        problem="pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
        instruction="pick up the black bowl between the plate and the ramekin and place it on "
        "the plate",
        # LIBERO's init state 0 (`libero-assets` init_states.json[0], settled).
        plate=(0.053, 0.205),
        ramekin=(-0.197, 0.189),
        bowl=(-0.063, 0.202),
        bowl_2=(-0.189, 0.32),
        real_scene=True,
    ),
    LiberoTask(
        name="libero-spatial/spatial-1",
        task_id=1,
        problem="pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
        instruction="pick up the black bowl next to the ramekin and place it on the plate",
        plate=(0.05, 0.24),
        ramekin=(-0.1, -0.2),
        bowl=(0.02, -0.2),
        bowl_2=(-0.16, 0.06),
    ),
)


def num(value: float) -> str:
    """A YAML / Python number: shortest round-trip, never `-0`."""
    value = round(float(value), 6) + 0.0
    return repr(value)


def vec(values: tuple[float, ...] | list[float]) -> str:
    """A `[x, y, z]` flow list (valid YAML and Python)."""
    return "[" + ", ".join(num(v) for v in values) + "]"


def on_table(xy: tuple[float, float], half_h: float, base: float = TABLE_TOP) -> list[float]:
    return [xy[0], xy[1], base + half_h]


def spec(t: LiberoTask) -> TaskSpec:
    bowl = on_table(t.bowl, BOWL_HALF_H)
    grasp_z = TABLE_TOP + GRASP_H
    # The grip site's release height: the grasp height on top of the plate, plus clearance.
    place_z = grasp_z + 2 * PLATE_HALF_H + RELEASE_CLEARANCE
    sentence = t.instruction[0].upper() + t.instruction[1:] + "."
    params = {
        "name": plain(t.name),
        "description": plain(f"LIBERO-Spatial task {t.task_id}: {t.instruction}."),
        "upstream_ref": UPSTREAM_REF,
        "task_id": t.task_id,
        "problem": plain(t.problem),
        "instruction": plain(t.instruction),
        "instruction_sentence": plain(sentence),
        "max_steps": t.max_steps,
        "plate_pos": vec(on_table(t.plate, PLATE_HALF_H)),
        "ramekin_pos": vec(on_table(t.ramekin, RAMEKIN_HALF_H)),
        "bowl_pos": vec(bowl),
        "bowl_2_pos": vec(on_table(t.bowl_2, BOWL_HALF_H)),
        "bowl_xy": "(" + vec(t.bowl)[1:-1] + ")",
        "plate_xy": "(" + vec(t.plate)[1:-1] + ")",
        "rim_offset": num(RIM_OFFSET),
        "grasp_z": num(grasp_z),
        "place_z": num(place_z),
        "real_scene": REAL_SCENE.format(asset=ASSET, task_id=t.task_id) if t.real_scene else "",
        "real_scene_asset": (
            REAL_SCENE_ASSET.format(asset=ASSET, ref=UPSTREAM_REF) if t.real_scene else ""
        ),
    }
    return TaskSpec(t.name, FILES, params)


class LiberoConverter(Converter):
    name = "libero"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}
