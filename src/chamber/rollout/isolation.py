"""Seed and isolate simulator lanes at reset, before any sensor captures.

Adapters opt in via [runtime.isolation]. The factory receives an Isolation object.
Use its spacing for the cloner only, keeping local scene dimensions unchanged.
Wrap the per-lane scene builder so recreated lights are linked before rendering.
"""

import random
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import wraps
from importlib import import_module
from threading import RLock

from chamber.rollout.adapters.isolation import SceneResetMixin
from chamber.spec.dataset import isolation_options

_rng_lock = RLock()


@contextmanager
def lane_rng_scope(seed, lane_salt=0):
    """Temporarily seed process RNGs. A salt identifies a stream, never a lane index.

    Scopes serialize with each other. Other threads must not draw from the same
    global generators concurrently. Explicit generator objects remain caller-owned.
    """
    with _rng_lock, ExitStack() as stack:
        stack.callback(random.setstate, random.getstate())
        try:
            import numpy as np
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            np = None
        else:
            stack.callback(np.random.set_state, np.random.get_state())

        generators = import_module("chamber.plugins.torch_policy").lane_generators()
        value = (int(seed) + int(lane_salt) * 0x9E3779B97F4A7C15) % (1 << 64)
        random.seed(value)
        if np is not None:
            np.random.seed(value % (1 << 32))
        for generator in generators:
            stack.callback(generator.set_state, generator.get_state())
            generator.manual_seed(value)
        yield


def determinize_lane_calls(call, seed_for_lane):
    """Wrap a synchronous lane-first callback. Resolve seeds anew on every reset."""

    @wraps(call)
    def run(lane, *args, **kwargs):
        with lane_rng_scope(seed_for_lane(lane)):
            return call(lane, *args, **kwargs)

    return run


@dataclass(frozen=True)
class Isolation(SceneResetMixin):
    """Opt-in reset policy. Only declare children fully rebuilt by the lane callback."""

    spacing_m: float | None = None
    reset_subtrees: tuple[str, ...] = ()

    @classmethod
    def from_config(cls, config):
        return cls(*isolation_options(config))

    def wrap_reset(self, reset, seed_for_lane, get_stage, env_roots):
        """Wrap an adapter's lane builder. Fetch the live stage after simulator launch."""

        @wraps(reset)
        def rebuild(lane, *args, **kwargs):
            stage = get_stage()
            root = _root(stage, env_roots[lane])
            for name in self.reset_subtrees:
                path = root.GetPath().AppendChild(name)
                if stage.GetPrimAtPath(path):
                    stage.RemovePrim(path)
                    if stage.GetPrimAtPath(path):
                        raise RuntimeError(f"cannot clear composed fixture {path}")
            result = reset(lane, *args, **kwargs)
            isolate_usd_environments(stage, [env_roots[lane]])
            return result

        return determinize_lane_calls(rebuild, seed_for_lane)


def _root(stage, path):
    from pxr import Sdf

    path = Sdf.Path(path)
    if not path.IsAbsolutePath() or not path.IsPrimPath() or not stage.GetPrimAtPath(path):
        raise ValueError(f"missing or invalid environment root {path}")
    return stage.GetPrimAtPath(path)


def isolate_usd_environments(stage, env_roots):
    """Restrict light receivers and shadow casters to disjoint USD subtrees.

    Global lights outside these roots remain shared. Renderer support for USD
    collections varies. Verify RGB traces before admitting a vector width.
    """
    from pxr import Usd, UsdLux

    roots = [_root(stage, path) for path in env_roots]
    paths = [prim.GetPath() for prim in roots]
    if any(p.HasPrefix(q) for i, p in enumerate(paths) for j, q in enumerate(paths) if i != j):
        raise ValueError("overlapping environment roots")
    for root in roots:
        for prim in Usd.PrimRange(root):
            if not prim.HasAPI(UsdLux.LightAPI):
                continue
            light = UsdLux.LightAPI(prim)
            for link in (light.GetLightLinkCollectionAPI(), light.GetShadowLinkCollectionAPI()):
                link.CreateIncludeRootAttr().Set(False)
                link.CreateExpansionRuleAttr().Set(Usd.Tokens.expandPrims)
                link.CreateIncludesRel().SetTargets([root.GetPath()])
                link.CreateExcludesRel().SetTargets([])
