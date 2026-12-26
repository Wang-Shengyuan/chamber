"""Mind2Act World Mini (dual ARX X5 on Isaac Sim) -> the chamber/0.4 `mind2act` suite.

    python -m converters mind2act --out benchmarks

Each task is a declarative `world/scene.yaml` on Chamber's native Isaac Sim world
(`isaacsim@5.1`, `arx_x5_dual` + `bimanual_ee`) plus a Tier-2 task-local `world/hooks.py`
for the non-physical logic (PR1: the rheostat's resistance from its carriage joint), which
sets the `resistance_in_range` flag the scene's `success:` reads. No pack, no
`verify/checks.py`, nothing imported from Mind2Act.
"""

from dataclasses import dataclass

from converters.base import Converter, SuiteSpec, TaskSpec, plain, str_list

# mind2act-dev release the PR1 spec comes from.
MIND2ACT_VERSION = "1.0.7"
# The extracted Mini World assets, a read-only scene asset (host: $CHAMBER_ASSET_MIND2ACT_MINI).
MIND2ACT_ASSET = "mind2act-mini"
OHM_PER_M = 100.0  # 40 ohm over the 0.4 m guide bar
SUITE = SuiteSpec(
    name="mind2act",
    description="Mind2Act World Mini dual-arm ARX X5 instrument tasks on Chamber's native "
    "Isaac Sim 5.1 world, with task-local virtual-circuit hooks.",
    kind="world",
    engines=("isaacsim@5.1",),
    default_agent="policy",
)
FILES = {
    "task.toml": "mind2act/task.toml.tmpl",
    "instruction.md": "mind2act/instruction.md.tmpl",
    "world/scene.yaml": "mind2act/scene.yaml.tmpl",
    "world/hooks.py": "mind2act/hooks.py.tmpl",
    "solution/solve.sh": "mind2act/solve.sh.tmpl",
}


@dataclass(frozen=True)
class RheostatTask:
    name: str
    spec_id: str  # Mind2Act instance spec (specs/PR1/medium/clean/<spec_id>.json)
    start_ohm: float
    target_ohm: float
    station: str  # Mind2Act station USD in the `mind2act-mini` asset
    tolerance_ohm: float = 0.15
    max_steps: int = 300


TASKS = (
    RheostatTask(
        "mind2act/pr1",
        "PR1_medium_04b867fb0d33c0b3",
        10.0,
        28.5,
        "layers/PR1/medium/station/station-relocation/0000.usda",
    ),
)


def spec(t: RheostatTask) -> TaskSpec:
    params = {
        "name": plain(t.name),
        "description": plain(
            f"Mind2Act World Mini PR1 linear resistor adjustment (dual ARX X5, Isaac Sim 5.1): "
            f"slide a rheostat's carriage from {t.start_ohm:g} to {t.target_ohm:g} ohm, graded "
            "by a task-local virtual-circuit hook."
        ),
        "upstream_ref": f"mind2act-dev=={MIND2ACT_VERSION}",
        "asset": MIND2ACT_ASSET,
        "asset_version": MIND2ACT_VERSION,
        "scene_file": f"@{MIND2ACT_ASSET}/{t.station}",
        "source_task": plain(t.spec_id),
        "max_steps": int(t.max_steps),
        "reward_keys": str_list(["success", "carriage_moved"]),
        "start_ohm": f"{t.start_ohm:g}",
        "target_ohm": f"{t.target_ohm:g}",
        "tolerance_ohm": f"{t.tolerance_ohm:g}",
        "ohm_per_m": f"{OHM_PER_M:.1f}",
        "start_q": f"{t.start_ohm / OHM_PER_M:g}",
        "moved_q": f"{(t.start_ohm + (t.target_ohm - t.start_ohm) / 2) / OHM_PER_M:g}",
    }
    return TaskSpec(t.name, FILES, params)


class Mind2ActConverter(Converter):
    name = "mind2act"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}
