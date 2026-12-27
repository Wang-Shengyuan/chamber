"""Native benchmark adapters: an upstream benchmark's own environment as a Chamber world.

A native adapter task (`[metadata.chamber.world] adapter = ...`, no `world/scene.yaml`, no
engine manifest; `chamber.spec.schema`) is served by `python -m
chamber.rollout.adapters.worker` over the standard `chamber.rollout.wire` pipe, so the same
`task.toml` runs under `WarmWorldPool` (`--mode rl`, `-a mini-swe-agent`, SkyRL) and
cold per-episode workers (`--mode eval`). Chamber never names the benchmark:

* `adapter = "gymnasium"`: zero glue. `gymnasium.make(env_id, **env_kwargs)`
  (`chamber.rollout.adapters.gymnasium.GymnasiumAdapter`), imported in the worker only.
* `adapter = "<path>.py:factory"`: one thin adapter per benchmark. Only trusted
  local launch overrides may select an installed `pkg.mod:factory`.
  A file path is relative to the task dir and must stay inside the dataset root (the
  nearest ancestor with a `dataset.toml`), so a suite ships ONE `adapter.py` at its root
  and every task says `adapter = "../adapter.py:make_world"` with its own
  `adapter_kwargs`. The factory (a function or class) is called with `**adapter_kwargs`.

The adapter protocol requires `reset` and either `step` or `step_chunk`.

* `reset(seed, options=None)` -> an observation: `{"images": {cam: HxWx3 uint8 | PNG
  bytes}, "proprio": [...], "state": {...}, "info": {...}, "instruction": str}` (any
  subset), a raw Gymnasium observation (dict or array), or a `(obs, info)` tuple.
* `step(action)` -> `(obs, reward, terminated, truncated, info)` (or the 4-tuple of old
  Gym), or `{"obs": ..., "reward": ..., "terminated": ..., "truncated": ..., "info": ...}`.
* Optional `step(action, render=True)` may omit images when false. Always advance
  physics and success checks. `render()` must then refresh the current cameras.
  Alternatively implement `step_chunk(actions, *, stop_on_success)` returning one
  aggregate step with current images and `applied_steps` in the result or info.
* `render()` -> `{cam: image}` or one image (named after the task's first camera,
  `agentview` by default); used when an observation carries no images.
* `grade()` -> `{"success": bool, "reward": float, "raw_score": optional number}`. Success
  pays 1, otherwise use normalized official credit in [0, 1]. Without grade use the last
  step's `info["success"]` / `info["is_success"]` (reward 1.0 / 0.0), else zero with the
  return in the breakdown.
* optional `replayable = False` disables seed-based trajectory replay. Submitting
  the current execution without a replay still works.
* optional `action_space_info()` (or an `action_space` attribute), and `close()`.
  Return dim, scalar or per-axis low/high, optional ordered fields, control_mode,
  description and observation_spec. Called at boot and after each reset.

Multi-env factories receive `num_envs=N` for N > 1. Declare `max_envs` and
`vram_per_env_gb` in dataset [runtime] or [metadata.chamber.world]. Provide one contract:

* `reset_batch(seeds, options)`, `step_batch(actions)`, `verify_batch()` return N
  observations, step tuples and grade mappings respectively. A None action retires
  a row for the rest of the batch. All live rows advance in lockstep. A grade of
  None uses that row's scalar info/return. Optional `render_lane(i)` supplies RGB.
  Optional `step_batch(actions, render=True)` and `render_batch()` skip intermediate
  captures. A mutating grader should implement `verify_lanes(indices)` returning
  grades indexed by original lane, applying final checks only to the selected rows.
* `reset_lane(i, seed, options)`, `step_lane(i, action)`, `grade_lane(i)` work like
  their scalar counterparts and must leave every other lane's physics, observations
  and grade undisturbed. Each lane supports a separate session on the same wire.

Stdlib only (numpy is used when present): this package imports inside any benchmark venv.
"""

import hashlib
import importlib
import importlib.util
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

GYMNASIUM = "gymnasium"
#: The marker of a dataset root (a suite's shared `adapter.py` lives at or below it).
DATASET_FILE = "dataset.toml"


class AdapterError(ValueError):
    """An adapter reference cannot be loaded (bad path, missing factory, escapes its root)."""


@runtime_checkable
class NativeAdapter(Protocol):
    """The duck-typed adapter protocol (see the module docstring)."""

    def reset(self, seed: int, options: dict[str, Any] | None = None) -> Any: ...

    def step(self, action: Any) -> Any: ...


def dataset_root(task_dir: str | os.PathLike[str], *, levels: int | None = None) -> Path:
    """Nearest manifest, without importing the host's schema in the worker."""
    task = Path(task_dir).resolve()
    return next((p for p in task.parents[:levels] if (p / DATASET_FILE).is_file()), task)


def split_ref(spec: str) -> tuple[str, str]:
    """`"<module or path>:<attr>"` -> `(target, attr)`; raises `AdapterError`."""
    target, sep, attr = spec.rpartition(":")
    if not sep or not target or not attr.isidentifier():
        raise AdapterError(
            f"adapter {spec!r} must be `gymnasium`, `pkg.mod:factory` or `<path>.py:factory`"
        )
    return target, attr


def adapter_file(
    spec: str,
    task_dir: str | os.PathLike[str],
    root: str | os.PathLike[str] | None = None,
    *,
    allow_module: bool = False,
) -> Path | None:
    """The file of a `<path>.py:factory` reference (checked inside `root`), else None."""
    if spec == GYMNASIUM:
        return None
    target, _ = split_ref(spec)
    if not target.endswith(".py"):
        if not allow_module or not all(part.isidentifier() for part in target.split(".")):
            raise AdapterError(f"adapter {spec!r}: module imports require a trusted local override")
        return None
    if os.path.isabs(target):
        raise AdapterError(f"adapter {spec!r}: the file path must be relative to the task dir")
    task = Path(task_dir).resolve()
    boundary = Path(root).resolve() if root is not None else dataset_root(task)
    path = (task / target).resolve()
    if path != boundary and boundary not in path.parents:
        raise AdapterError(
            f"adapter {spec!r} resolves to {path}, outside the dataset root {boundary}"
        )
    return path


def _load_file(path: Path) -> Any:
    if not path.is_file():
        raise AdapterError(f"adapter file {path} does not exist")
    name = "chamber_native_adapter_" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AdapterError(f"cannot import adapter file {path}")
    module = importlib.util.module_from_spec(spec)
    # Sibling helper modules of a suite's adapter.py stay importable (appended: never shadowing).
    if str(path.parent) not in sys.path:
        sys.path.append(str(path.parent))
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_adapter(
    spec: str,
    *,
    task_dir: str | os.PathLike[str],
    kwargs: Mapping[str, Any] | None = None,
    num_envs: int = 1,
    vector_kwargs: Mapping[str, Any] | None = None,
    env_id: str | None = None,
    env_kwargs: Mapping[str, Any] | None = None,
    root: str | os.PathLike[str] | None = None,
    allow_module: bool = False,
) -> Any:
    """Instantiate the adapter `spec` names (see the module docstring)."""
    if spec == GYMNASIUM:
        if not env_id:
            raise AdapterError('adapter = "gymnasium" needs an env_id')
        from chamber.rollout.adapters.gymnasium import GymnasiumAdapter

        return GymnasiumAdapter(
            env_id, env_kwargs=env_kwargs, num_envs=num_envs, vector_kwargs=vector_kwargs
        )
    target, attr = split_ref(spec)
    path = adapter_file(spec, task_dir, root, allow_module=allow_module)
    module = _load_file(path) if path is not None else importlib.import_module(target)
    try:
        factory = getattr(module, attr)
    except AttributeError:
        raise AdapterError(f"adapter {spec!r}: {target} has no {attr!r}") from None
    if not callable(factory):
        raise AdapterError(f"adapter {spec!r}: {attr!r} is not callable")
    args = dict(kwargs or {})
    if num_envs > 1:
        return factory(**(args | {"num_envs": num_envs}))
    adapter = factory(**args)
    missing = [] if callable(getattr(adapter, "reset", None)) else ["reset"]
    if not any(callable(getattr(adapter, m, None)) for m in ("step", "step_chunk")):
        missing.append("step or step_chunk")
    if missing:
        raise AdapterError(f"adapter {spec!r} returned {type(adapter).__name__} without {missing}")
    return adapter


__all__ = [
    "DATASET_FILE",
    "GYMNASIUM",
    "AdapterError",
    "NativeAdapter",
    "adapter_file",
    "dataset_root",
    "load_adapter",
    "split_ref",
]
