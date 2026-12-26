"""The built-in zero-glue adapter: any registered Gymnasium environment as a Chamber world.

    [metadata.chamber.world]
    adapter = "gymnasium"
    env_id = "PickCube-v1"
    env_kwargs = { obs_mode = "rgb" }

`gymnasium.make(env_id, render_mode="rgb_array", **env_kwargs)` (an explicit
`render_mode` wins). `gymnasium` and numpy are imported when the adapter is built, inside
the worker's own interpreter, never on the host. The adapter returns raw Gymnasium
observations; `chamber.rollout.adapters.worker` turns them into Chamber observations
(image-shaped entries become cameras, numeric ones `proprio`) and derives the grade from
`info["success"]` / `info["is_success"]` (no `grade()` here).
For multiple rows the default is synchronous `make_vec`. Setting dataset
`[runtime].vector_kwargs` (even an empty table) selects an environment's own
`make(..., num_envs=N)` and overrides its scalar kwargs only at widths above one.
"""

from collections.abc import Mapping
from typing import Any


class GymnasiumAdapter:
    """`reset` / `step` / `render` / `action_space_info` / `close` over one Gymnasium env."""

    def __init__(
        self,
        env_id: str,
        *,
        env_kwargs: Mapping[str, Any] | None = None,
        num_envs: int = 1,
        vector_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        import gymnasium

        kwargs = dict(env_kwargs or {})
        kwargs.setdefault("render_mode", "rgb_array")
        self.env_id = env_id
        self.num_envs = num_envs
        if num_envs == 1:
            self.env = gymnasium.make(env_id, **kwargs)
            self.space = self.env.action_space
        else:
            if vector_kwargs is not None:
                self.env = gymnasium.make(
                    env_id, num_envs=num_envs, **(kwargs | dict(vector_kwargs))
                )
            else:
                self.env = gymnasium.make_vec(
                    env_id, num_envs=num_envs, vectorization_mode="sync", **kwargs
                )
            self.space = self.env.unwrapped.single_action_space
        self._original_space = self.space
        self._unflatten = None
        # A Dict of continuous controls uses Gymnasium's own key order and shapes.
        parts = getattr(self.space, "spaces", None)
        if isinstance(parts, Mapping) and parts:
            from gymnasium.spaces import Box, flatten_space, unflatten

            if all(isinstance(part, Box) for part in parts.values()):
                self.space = flatten_space(self.space)
                self._unflatten = unflatten

    def reset(self, seed: int, options: dict[str, Any] | None = None) -> Any:
        out = self.env.reset(seed=int(seed), options=options or None)
        obs, info = out if isinstance(out, tuple) and len(out) == 2 else (out, {})
        return {"observation": obs, "info": info}

    def step(self, action: Any) -> Any:
        return self.env.step(self._action(action))

    def reset_batch(self, seeds, options=None):
        obs, info = self.env.reset(seed=list(seeds), options=options or None)
        self._frames = None
        return [(_row(obs, i), _row(info, i)) for i in range(self.num_envs)]

    def step_batch(self, actions):
        import numpy as np

        values = [
            self._action(a if a is not None else [0] * self.action_space_info()["dim"])
            for a in actions
        ]
        batch = (
            {k: np.stack([v[k] for v in values]) for k in values[0]}
            if isinstance(values[0], Mapping)
            else np.stack(values)
        )
        result = self.env.step(batch)
        self._frames = None
        return [tuple(_row(v, i) for v in result) for i in range(self.num_envs)]

    def verify_batch(self):
        # Use each row's last info/return, just as for the scalar adapter.
        return [None] * self.num_envs

    def render_lane(self, i):
        if self._frames is None:
            self._frames = self.env.render()
        return None if self._frames is None else self._frames[i]

    def render(self) -> Any:
        return self.env.render()

    def action_space_info(self) -> dict[str, Any]:
        return space_info(self.space)

    def close(self) -> None:
        self.env.close()

    def _action(self, action: Any) -> Any:
        space = self.space
        values = action.tolist() if hasattr(action, "tolist") else action
        if hasattr(space, "n") and not hasattr(space, "nvec"):  # Discrete
            scalar = values[0] if isinstance(values, list | tuple) else values
            return int(round(float(scalar)))
        import numpy as np

        dtype = getattr(space, "dtype", None) or np.float32
        array = np.asarray(values, dtype=dtype)
        if self._unflatten is not None:
            return self._unflatten(self._original_space, array.reshape(space.shape))
        shape = getattr(space, "shape", None)
        return array.reshape(shape) if shape and array.size == int(np.prod(shape)) else array


def _row(value, i):
    if isinstance(value, Mapping):
        return {k: _row(v, i) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_row(v, i) for v in value)
    if isinstance(value, list) or getattr(value, "ndim", 0):
        return value[i]
    return value


def space_info(space: Any) -> dict[str, Any]:
    """`{"dim", "low", "high"}` of a Gymnasium space (Box: flattened; Discrete: one index)."""
    if hasattr(space, "n") and not hasattr(space, "nvec"):
        return {"dim": 1, "low": 0.0, "high": float(int(space.n) - 1), "discrete": int(space.n)}
    import math

    shape = tuple(getattr(space, "shape", None) or ())
    dim = 1
    for n in shape:
        dim *= int(n)

    def bounds(key: str, default: float) -> list[float]:
        value = getattr(space, key, default)
        flat = value.ravel().tolist() if hasattr(value, "ravel") else value
        if not isinstance(flat, list | tuple):
            flat = [flat] * dim
        return [float(x) for x in flat]

    low, high = bounds("low", -1.0), bounds("high", 1.0)
    # Retain the finite side of half-bounded axes and a finite sampling interval.
    for i, (lo, hi) in enumerate(zip(low, high, strict=True)):
        if not math.isfinite(lo):
            low[i] = min(-1.0, hi - 1) if math.isfinite(hi) else -1.0
        if not math.isfinite(hi):
            high[i] = max(1.0, low[i] + 1)
    return {
        "dim": dim,
        "low": low[0] if len(set(low)) == 1 else low,
        "high": high[0] if len(set(high)) == 1 else high,
    }


__all__ = ["GymnasiumAdapter", "space_info"]
