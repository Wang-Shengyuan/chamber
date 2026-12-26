"""GRPO on any Chamber world task: warm VRAM-packed workers + an overlapped async pipeline.

    uv run python examples/rl_grpo/train_grpo.py benchmarks/maniskill3/push-cube --steps 5

The policy is a tiny Gaussian over actions trained with REINFORCE on GRPO advantages; swap
in `OpenAICompatVlmPolicy` / `LocalTorchVlmPolicy` / `VlaPolicyClient` and make
`train_step` your trainer's backward + optimizer step (veRL, FSDP, ...).
"""

import argparse
import asyncio

import numpy as np

from chamber.gpu.pool import GpuDiscoveryError, GpuPool
from chamber.rollout import AsyncGrpoPipeline, AsyncRolloutPool, CallablePolicy, GrpoGroupRequest
from chamber.rollout.warm_pool import WarmWorldPool, WorkerSpec, subprocess_worker_factory


class GaussianPolicy:
    def __init__(self, sigma: float = 0.3, seed: int = 0) -> None:
        self.mu: np.ndarray | None = None
        self.sigma, self.rng = sigma, np.random.default_rng(seed)

    def act(self, request) -> np.ndarray:  # `CallablePolicy` fn: one turn of one episode
        if self.mu is None:  # The task worker's reset observation carries the action spec.
            self.mu = np.zeros(int(request.observation["action_dim"]))
        return np.clip(self.mu + self.sigma * self.rng.normal(size=self.mu.shape), -1, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--physics", default="auto")  # auto | native | reference
    args = ap.parse_args()

    spec = WorkerSpec.from_task(args.task, physics=args.physics)  # task_worker cmd + VRAM demand
    try:
        gpus = GpuPool.discover()
    except GpuDiscoveryError:  # No GPU here: an empty pool runs the workers on CPU.
        gpus = GpuPool([])
    worlds = WarmWorldPool.auto_size(spec, subprocess_worker_factory(), gpus, max_workers=8)
    gauss = GaussianPolicy()
    policy = CallablePolicy(gauss.act, version="step-0",
                            on_reload=lambda version, mu: setattr(gauss, "mu", mu))  # fmt: skip
    pool = AsyncRolloutPool(worlds, policy, max_turns=args.max_turns, max_staleness=1)

    def groups(step: int) -> list[GrpoGroupRequest]:
        return [GrpoGroupRequest(args.task, seed=step * 100 + g, group_size=args.group_size)
                for g in range(args.groups)]  # fmt: skip

    def train_step(batch, step: int):  # REINFORCE on group-relative advantages
        mu = gauss.mu.copy()
        grads = [s.advantage * (np.asarray(t.action).reshape(-1, mu.size) - mu).mean(0)
                 for s in batch.samples for t in s.trajectory.turns]  # fmt: skip
        if grads:
            mu = np.clip(mu + 0.1 * np.mean(grads, axis=0) / gauss.sigma**2, -1, 1)
        print(f"step {step}: reward={batch.mean_reward:.3f} success={batch.success_rate:.2f} "
              f"versions={batch.policy_versions}")  # fmt: skip
        return f"step-{step + 1}", mu  # hot-reloaded into the policy; no simulator restarts

    async def run() -> None:
        async with pool:
            report = await AsyncGrpoPipeline(pool, groups, prefetch_steps=1).run(
                train_step, steps=args.steps
            )
        print(report.to_dict() | {"steps": len(report.steps)})

    asyncio.run(run())


if __name__ == "__main__":
    main()
