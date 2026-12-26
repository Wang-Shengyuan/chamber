"""`BatchedWorldAdapter`: the protocol of GPU-vectorized worlds, and its two bridges.

A vectorized engine (`EngineCapabilities.parallelism = "vectorized"`: GPU-batched
physics such as MJX-style MuJoCo or ManiSkill3's GPU sim) steps `num_envs` environments
in lockstep, one control step per call, like Gymnasium's `VectorEnv`:

* `reset_batch(seeds)`: one seed per env; `None` leaves that env as it is (partial reset).
* `step_batch(actions)`: one control vector per env; `None` means the env is not driven
  this tick (an engine that must advance every env applies its hold action).
* `observe_batch()`: the cached per-env `EnvState` (frames, proprio, info); no physics.
* `is_success_batch()`: per-env task success (cheap, for RL rewards and done flags).
* `metrics_batch()`: per-env trusted ground-truth metrics for the episode record.

The static description reuses `VectorControlWorld`'s vocabulary (`world_id`, `task_text`,
`control_dt`, `action_dim`, `action_low`, `action_high`, `action_names`, `config`), and an
engine with a one-time JIT cost also implements `EngineLifecycle.prewarm()`.

Two bridges make every engine usable by every consumer, with no engine-specific code:

* `BatchedToSingleView`: env `index` of a batched world as a full single-env
  `WorldAdapter` (a `VectorControlWorld`: `step` / `step_chunk` / `hold`, step budget,
  keyframes, the signed episode record). A pack's world entry is a three-line subclass
  that names its batched class, so a Harbor eval trial runs a vectorized engine unchanged.
* `SingleToBatchedBridge`: N single-env `VectorControlWorld`s as one `BatchedWorldAdapter`,
  so a rollout pool drives MuJoCo, SAPIEN or Isaac packs through the same batched API.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol, runtime_checkable

from chamber.sdk.config import WorldConfig
from chamber.sdk.lifecycle import EngineLifecycle
from chamber.sdk.vector_world import STEP_TOOL, VectorControlWorld
from chamber.sdk.world import Action, InvalidActionError


@dataclass(frozen=True)
class EnvState:
    """What one env of a batch shows: upright `H x W x 3` frames by camera, proprio, info."""

    frames: Mapping[str, Any]
    proprio: Mapping[str, Any] = field(default_factory=dict)
    info: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class BatchedWorldAdapter(Protocol):
    world_id: str
    task_text: str
    control_dt: float
    action_dim: int
    action_low: float
    action_high: float
    action_names: tuple[str, ...]
    config: WorldConfig

    @property
    def num_envs(self) -> int: ...

    def reset_batch(self, seeds: Sequence[int | None]) -> list[EnvState]: ...

    def observe_batch(self) -> list[EnvState]: ...

    def step_batch(self, actions: Sequence[Sequence[float] | None]) -> list[EnvState]: ...

    def is_success_batch(self) -> list[bool]: ...

    def metrics_batch(self) -> list[dict[str, Any]]: ...

    def close(self) -> None: ...


def check_batch(values: Sequence[Any], num_envs: int, what: str) -> None:
    """Raise `InvalidActionError` unless `values` has one entry per env."""
    if len(values) != num_envs:
        raise InvalidActionError(
            f"{what} needs {num_envs} entries (one per env), got {len(values)}"
        )


def only(index: int, value: Any, num_envs: int) -> list[Any]:
    """`[None, ..., value, ..., None]`: drive (or reset) env `index` alone."""
    batch: list[Any] = [None] * num_envs
    batch[index] = value
    return batch


class BatchedToSingleView(VectorControlWorld):
    """Env `index` of a `BatchedWorldAdapter` as a single-env `WorldAdapter`.

    Subclasses name the batched class (any `(config, *, num_envs)` factory)::

        class PushWorld(BatchedToSingleView):
            batched_world = BatchedPushAdapter

    `from_config` (what the world process calls) builds a one-env batch; a pool can wrap
    env `i` of a shared batch with `cls(config, world=batch, index=i)`.
    """

    batched_world: ClassVar[Callable[..., BatchedWorldAdapter] | None] = None

    def __init__(
        self,
        config: WorldConfig,
        *,
        world: BatchedWorldAdapter | None = None,
        index: int = 0,
        **kwargs: Any,
    ) -> None:
        if world is None:
            factory = type(self).batched_world
            if factory is None:
                raise TypeError(f"{type(self).__name__} must set batched_world or pass world=")
            world = factory(config, num_envs=1)
        if not 0 <= index < world.num_envs:
            raise ValueError(f"index {index} is outside the batch of {world.num_envs} envs")
        self.world = world
        self.index = int(index)
        # The control space is the batched world's (instance attributes shadow the base's).
        self.action_dim = world.action_dim
        self.action_low = world.action_low
        self.action_high = world.action_high
        self.action_names = tuple(world.action_names)
        super().__init__(config, **kwargs)

    @property
    def world_id(self) -> str:
        return self.world.world_id

    @property
    def task_text(self) -> str:
        return self.world.task_text

    @property
    def control_dt(self) -> float:
        return self.world.control_dt

    def _setup(self) -> None:
        if isinstance(self.world, EngineLifecycle):
            self.world.prewarm()

    def _load(self, seed: int) -> None:
        self._state = self.world.reset_batch(only(self.index, seed, self.world.num_envs))[
            self.index
        ]
        self._success_ever = False
        self._first_success_step: int | None = None
        self._track_success()

    def _control(self, action: list[float]) -> None:
        states = self.world.step_batch(only(self.index, action, self.world.num_envs))
        self._state = states[self.index]

    def _after_control(self) -> None:
        self._track_success()

    def _track_success(self) -> None:
        if self.world.is_success_batch()[self.index] and not self._success_ever:
            self._success_ever = True
            self._first_success_step = self.step

    def _frames(self) -> dict[str, Any]:
        return dict(self._state.frames)

    def _proprio(self) -> dict[str, Any]:
        return dict(self._state.proprio)

    def _info(self) -> dict[str, Any]:
        return dict(self._state.info)

    def _metrics(self) -> dict[str, Any]:
        """The batched world's metrics; `success` is always `is_success_batch()` at finish."""
        metrics = dict(self.world.metrics_batch()[self.index])
        metrics |= {
            "success": 1.0 if self.world.is_success_batch()[self.index] else 0.0,
            "success_at_finish": bool(self.world.is_success_batch()[self.index]),
            "success_ever": self._success_ever,
            "first_success_step": self._first_success_step,
        }
        return metrics

    def close(self) -> None:
        self.world.close()


class SingleToBatchedBridge:
    """N single-env `VectorControlWorld`s behind the `BatchedWorldAdapter` API.

    Each env keeps its own step budget, records and signed `finish()` (`worlds[i]`); the
    bridge only fans calls out, so any control-vector pack joins a batched rollout pool.
    """

    def __init__(self, worlds: Sequence[VectorControlWorld]) -> None:
        if not worlds:
            raise ValueError("SingleToBatchedBridge needs at least one world")
        first = worlds[0]
        if any(w.action_dim != first.action_dim for w in worlds):
            raise ValueError("every world of a batch needs the same action_dim")
        self.worlds = list(worlds)
        self.world_id = first.world_id
        self.task_text = first.task_text
        self.control_dt = first.control_dt
        self.action_dim = first.action_dim
        self.action_low = first.action_low
        self.action_high = first.action_high
        self.action_names = tuple(first.action_names)
        self.config = first.config

    @classmethod
    def of(
        cls, factory: Callable[[], VectorControlWorld], num_envs: int
    ) -> "SingleToBatchedBridge":
        return cls([factory() for _ in range(int(num_envs))])

    @property
    def num_envs(self) -> int:
        return len(self.worlds)

    @staticmethod
    def _state(world: VectorControlWorld) -> EnvState:
        return EnvState(frames=world._frames(), proprio=world._proprio(), info=world._info())

    def reset_batch(self, seeds: Sequence[int | None]) -> list[EnvState]:
        check_batch(seeds, self.num_envs, "reset_batch")
        for world, seed in zip(self.worlds, seeds, strict=True):
            if seed is not None:
                world.reset(seed)
        return self.observe_batch()

    def observe_batch(self) -> list[EnvState]:
        return [self._state(w) for w in self.worlds]

    def step_batch(self, actions: Sequence[Sequence[float] | None]) -> list[EnvState]:
        check_batch(actions, self.num_envs, "step_batch")
        for world, action in zip(self.worlds, actions, strict=True):
            if action is not None:
                # `cameras=[]`: no PNG encoding; the batch reads raw frames.
                world.act(Action(tool=STEP_TOOL, args={"action": list(action)}, cameras=[]))
        return self.observe_batch()

    def is_success_batch(self) -> list[bool]:
        return [bool(w._metrics().get("success")) for w in self.worlds]

    def metrics_batch(self) -> list[dict[str, Any]]:
        return [dict(w._metrics()) for w in self.worlds]

    def close(self) -> None:
        for world in self.worlds:
            world.close()


__all__ = [
    "BatchedToSingleView",
    "BatchedWorldAdapter",
    "EnvState",
    "SingleToBatchedBridge",
    "check_batch",
    "only",
]
