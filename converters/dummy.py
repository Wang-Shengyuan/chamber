"""DummyWorld (Chamber's built-in grid world) -> Chamber world tasks."""

from dataclasses import dataclass

from converters.base import Converter, TaskSpec, plain


@dataclass(frozen=True)
class DummyTask:
    name: str
    description: str
    grid_size: int
    max_steps: int


TASKS = (
    DummyTask(
        "dummy-reach",
        "Move the red square onto the green goal cell in DummyWorld, then finish.",
        5,
        50,
    ),
)

FILES = {
    "task.toml": "dummy/task.toml.tmpl",
    "instruction.md": "dummy/instruction.md.tmpl",
    "world/scene.yaml": "dummy/scene.yaml.tmpl",
    "verify/checks.py": "dummy/checks.py.tmpl",
    "solution/solve.sh": "dummy/solve.sh.tmpl",
}


def spec(t: DummyTask) -> TaskSpec:
    params = {
        "name": plain(t.name),
        "description": plain(t.description),
        "grid_size": int(t.grid_size),
        "max_steps": int(t.max_steps),
    }
    return TaskSpec(t.name, FILES, params)


class DummyConverter(Converter):
    name = "dummy"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}
