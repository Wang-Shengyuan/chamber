"""Which role (agent or separate verifier) a Harbor environment plays for a task.

Harbor builds one environment per role from a directory of the task (`harbor.trial`):
the agent environment from `TaskPaths.environment_dir` (`<task>/environment`) and a
separate verifier from `TaskPaths.tests_dir` (`<task>/tests`) when that dir holds its own
`Dockerfile` / `docker-compose.yaml` (`resolve_verifier_environment_definition`), which is
what `chamber build` renders. Both sandbox backends (`ChamberDockerEnvironment`,
`BwrapEnvironment`) and the GPU demand read the role from here, and
`tests/unit/test_harbor_contract.py` pins the mapping against the installed Harbor.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

from harbor.models.task.paths import TaskPaths

Role: TypeAlias = Literal["agent", "verifier"]  # noqa: UP040


@dataclass(frozen=True)
class EnvironmentRole:
    """An environment dir resolved against its task (`role` None: neither role dir)."""

    task_dir: Path
    role: Role | None

    @property
    def paths(self) -> TaskPaths:
        return TaskPaths(self.task_dir)

    @property
    def has_task_config(self) -> bool:
        return self.paths.config_path.is_file()


def resolve_role(environment_dir: Path | str) -> EnvironmentRole:
    """`agent` for `<task>/environment`, `verifier` for `<task>/tests`, else None."""
    env_dir = Path(environment_dir).resolve()
    task_dir = env_dir.parent
    paths = TaskPaths(task_dir)
    role: Role | None = None
    if env_dir == paths.environment_dir.resolve():
        role = "agent"
    elif env_dir == paths.tests_dir.resolve():
        role = "verifier"
    return EnvironmentRole(task_dir=task_dir, role=role)


def environment_role(environment_dir: Path | str) -> Role | None:
    """The role of the environment built from `environment_dir` (None: neither)."""
    return resolve_role(environment_dir).role


__all__ = ["EnvironmentRole", "Role", "environment_role", "resolve_role"]
