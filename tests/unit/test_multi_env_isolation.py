"""Isolation is optional even on workers with no simulator installed."""

import asyncio
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from chamber.rollout.equivalence import probe_vector_equivalence, probe_workers
from chamber.rollout.isolation import (
    determinize_lane_calls,
    isolate_usd_environments,
    lane_rng_scope,
)


def test_rng_follows_seed_and_restores_even_on_failure():
    def draw():
        return random.random(), np.random.random()

    with lane_rng_scope(13):
        expected = draw(), draw()
    with lane_rng_scope(13):
        assert draw() == expected[0]
        with pytest.raises(RuntimeError), lane_rng_scope(91):
            draw()
            raise RuntimeError
        assert draw() == expected[1]

    seeds = [4, 7, 4]
    reset = determinize_lane_calls(lambda lane: draw(), seeds.__getitem__)
    assert reset(2) == reset(0) != reset(1)
    seeds[1] = 4
    with lane_rng_scope(4):
        scalar = draw()
    assert reset(1) == scalar
    with lane_rng_scope(4, lane_salt=1):
        assert draw() != scalar


def test_usd_links_are_local_and_idempotent():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateInMemory()
    roots = ["/World/env_0", "/World/env_1"]
    dome = UsdLux.DomeLight.Define(stage, "/World/sky")
    for root in roots:
        UsdGeom.Xform.Define(stage, root)
        UsdGeom.Cube.Define(stage, root + "/cube")
        UsdLux.RectLight.Define(stage, root + "/room/light")
    for _ in range(2):
        isolate_usd_environments(stage, roots)
    for root in roots:
        api = UsdLux.LightAPI(stage.GetPrimAtPath(root + "/room/light"))
        for link in (api.GetLightLinkCollectionAPI(), api.GetShadowLinkCollectionAPI()):
            assert not link.GetIncludeRootAttr().Get()
            assert link.GetExpansionRuleAttr().Get() == Usd.Tokens.expandPrims
            assert list(map(str, link.GetIncludesRel().GetTargets())) == [root]
            query = link.ComputeMembershipQuery()
            for target in roots:
                assert query.IsPathIncluded(target + "/cube") == (target == root)
    sky = UsdLux.LightAPI(dome.GetPrim())
    assert not sky.GetLightLinkCollectionAPI().GetIncludesRel().GetTargets()


def test_current_cuda_only(monkeypatch):
    class Generator:
        def __init__(self):
            self.state = 42

        def get_state(self):
            return self.state

        def set_state(self, state):
            self.state = state

        manual_seed = set_state

    cpu, other, gpu = Generator(), Generator(), Generator()
    cuda = SimpleNamespace(
        is_initialized=lambda: True, current_device=lambda: 1, default_generators=[other, gpu]
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(default_generator=cpu, cuda=cuda))
    with lane_rng_scope(8):
        assert (cpu.state, other.state, gpu.state) == (8, 42, 8)
    assert (cpu.state, other.state, gpu.state) == (42, 42, 42)
    cuda.is_initialized = lambda: False
    with lane_rng_scope(5):
        assert (cpu.state, gpu.state) == (5, 42)


def test_reset_rebuilds_only_declared_subtree_before_relinking():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdLux

    from chamber.rollout.isolation import Isolation

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/lane")
    UsdGeom.Cube.Define(stage, "/lane/floor")
    UsdGeom.Cube.Define(stage, "/other/fixtures/keep")
    lights = []

    def rebuild(lane):
        light = UsdLux.RectLight.Define(stage, f"/lane/fixtures/l{len(lights)}")
        lights.append(light)
        return random.random()

    policy = Isolation.from_config({"reset_subtrees": ["fixtures"]})
    reset = policy.wrap_reset(rebuild, lambda i: 123, lambda: stage, ["/lane"])
    assert reset(0) == reset(0)
    assert stage.GetPrimAtPath("/lane/floor") and stage.GetPrimAtPath("/other/fixtures/keep")
    assert not lights[0] and lights[1]
    api = UsdLux.LightAPI(lights[1].GetPrim())
    assert api.GetLightLinkCollectionAPI().GetIncludesRel().GetTargets() == ["/lane"]


def test_isolation_contract(tmp_path):
    from chamber.rollout.adapters.task import native_world_config
    from chamber.rollout.adapters.worker import build_handler
    from chamber.spec.dataset import runtime_defaults
    from tests.unit.test_wave3_multienv_and_prefetch import recipe

    task = recipe(tmp_path, "Batch").task_dir
    path = tmp_path / "dataset.toml"
    path.write_text(path.read_text() + "[runtime.isolation]\nspacing_m=32\n")
    adapter = tmp_path / "adapter.py"
    adapter.write_text(
        adapter.read_text().replace(
            "def __init__(self, num_envs):",
            "def __init__(self, num_envs, isolation):\n        self.policy = isolation",
        )
    )
    config = native_world_config(task)
    assert build_handler(dict(config, num_envs=2)).adapter.policy.spacing_m == 32
    for invalid in (True, {"spacing_m": -1}, {"reset_subtrees": ["../shared"]}, {"bad": 0}):
        with pytest.raises(ValueError, match="runtime.isolation"):
            runtime_defaults({"runtime": {"isolation": invalid}}, path)


def test_measured_noise_is_a_bound_not_an_extra_allowance():
    def frame(pixel, pose=0):
        return [{"proprio": [pose], "front": np.full((2, 2, 3), pixel, dtype=np.uint8)}]

    def gate(test, **kwargs):
        return probe_vector_equivalence(frame(0), {0: frame(1), 7: test}, num_envs=8, **kwargs)

    assert gate(frame(2), native_reference=frame(2))["passed"]
    result = gate(frame(3), native_pixel_noise_255=2)
    assert not result["passed"]
    assert result["mean_abs_pixel_diff_255"] == 3
    assert result["excess_pixel_diff_255"] == 1
    assert result["lanes"][0]["excess_pixel_diff_255"] == 0
    assert not gate(frame(0, 2e-5), native_reference=frame(2))["passed"]
    with pytest.raises(ValueError):
        gate(frame(0), native_reference=frame(2, 2e-5))
    with pytest.raises(ValueError):
        gate(frame(0), native_pixel_noise_255=float("nan"))


def test_worker_baseline_replays_same_actions():
    class Worker:
        capabilities = SimpleNamespace(num_envs=2)

        def __init__(self, offset):
            self.offset = offset

        async def reset(self, seed):
            return dict(proprio=[seed], rgb=np.full((1, 1, 3), seed + self.offset, np.uint8))

        async def step(self, action):
            return SimpleNamespace(done=False, observation=await self.reset(action))

        async def reset_batch(self, seeds):
            return [await self.reset(seed) for seed in seeds]

        async def step_batch(self, actions):
            return [await self.step(action) for action in actions]

    result = asyncio.run(probe_workers(Worker(0), Worker(2), 5, [3, 4], native_single=Worker(2)))
    assert result["passed"] and result["native_pixel_noise_255"] == 2


@pytest.mark.parametrize("lifecycle", ["cold", "warm"])
def test_eval_workers_are_scalar(tmp_path, lifecycle):
    from chamber.cli.rollout import _world_pool, _world_specs
    from chamber.cli.run_config import RolloutJobConfig
    from chamber.gpu.pool import GpuDevice, GpuPool
    from tests.unit.test_wave3_multienv_and_prefetch import recipe

    task = recipe(tmp_path).task_dir
    manifest = tmp_path / task / "task.toml"
    manifest.write_text(manifest.read_text().replace("max_envs=2\n", ""))
    dataset = tmp_path / "dataset.toml"
    dataset.write_text(dataset.read_text().replace("max_envs=4", "max_envs=8"))
    config = RolloutJobConfig(mode="eval", eval_lifecycle=lifecycle, num_envs=8, sandbox="local")
    opts = config.rollout_opts(tmp_path, world_mode=config.mode)
    specs = _world_specs([task], opts)
    assert specs[0].max_envs == 8
    pool = _world_pool(specs, opts, GpuPool([GpuDevice(0, None, 32)]), tmp_path)
    assert pool.cold == (lifecycle == "cold")
    assert pool.spec.num_envs == pool.spec.max_envs == 1
