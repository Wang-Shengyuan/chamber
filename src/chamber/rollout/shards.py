"""One process per disjoint device group, with a shared host capacity budget."""

import asyncio
import json
import signal
import sys
from contextlib import suppress
from dataclasses import asdict, replace
from pathlib import Path

from chamber.gpu.pool import GpuPool, parse_gpu_ids
from chamber.rollout.packing import host_worker_limit
from chamber.rollout.placement import shares
from chamber.rollout.server_config import IsolationConfig, ResourceLimits, ServerConfig
from chamber.rollout.worker_group import wait_cleanup


def partition(config: ServerConfig) -> list[ServerConfig]:
    n = config.shards
    if n == 1:
        return [config]
    devices = parse_gpu_ids(config.gpu_ids) or list(GpuPool.discover().devices)
    if len(devices) < n:
        raise ValueError("each shard needs a distinct GPU")
    limits = config.limits
    auto = limits.workers in (None, "auto")
    cap = host_worker_limit(limits.per_episode_ram_gb) if auto else limits.workers
    if cap < n:
        raise ValueError("insufficient host worker capacity for all shards")

    def share(total, index):
        if total is None:
            return None
        return total // n + (index < total % n)

    workers = (
        shares(cap, config.shard_weights)
        if config.shard_weights
        else tuple(share(cap, i) for i in range(n))
    )
    resets = limits.max_parallel_resets
    reset_limits = (
        shares(resets, workers)
        if config.shard_weights and resets
        else tuple(share(resets, i) for i in range(n))
    )
    children = []
    start = 0
    for i in range(n):
        end = start + share(len(devices), i)
        budget = replace(
            limits,
            workers="auto" if auto else workers[i],
            auto_worker_cap=workers[i] if auto else None,
            max_queue=share(limits.max_queue, i),
            max_parallel_boots=max(1, share(limits.max_parallel_boots, i)),
            max_parallel_resets=reset_limits[i],
            max_parallel_harness_starts=share(limits.max_parallel_harness_starts, i),
        )
        children.append(
            replace(
                config,
                port=config.port + i,
                gpu_ids=tuple(devices[start:end]),
                limits=budget,
                shards=1,
                shard_weights=None,
            )
        )
        start = end
    return children


async def _shutdown(children):
    # The shard owns its workers (including their separate process groups).
    # Give its normal server shutdown a chance to cancel episodes and reap them.
    for child in children:
        if child.returncode is None:
            with suppress(ProcessLookupError):
                child.terminate()
    try:
        async with asyncio.timeout(60):
            await asyncio.gather(*(p.wait() for p in children))
    except TimeoutError:
        for child in children:
            if child.returncode is None:
                with suppress(ProcessLookupError):
                    child.kill()
        await asyncio.gather(*(p.wait() for p in children))


async def supervise(config: ServerConfig):
    shards = partition(config)
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    signals = (signal.SIGINT, signal.SIGTERM)
    children = []
    for sig in signals:
        loop.add_signal_handler(sig, stop.set)
    try:
        for shard in shards:
            if stop.is_set():
                return
            child = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "chamber.rollout.shards",
                stdin=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            children.append(child)
            # Keep credentials off argv and out of the URL announcement.
            child.stdin.write(json.dumps(asdict(shard), default=str).encode())
            child.stdin.close()
            await child.stdin.wait_closed()
        print(json.dumps({"remote_rollout_urls": config.urls}), flush=True)
        async with asyncio.TaskGroup() as group:
            waits = [group.create_task(child.wait()) for child in children]
            stopped = group.create_task(stop.wait())
            await asyncio.wait([stopped, *waits], return_when=asyncio.FIRST_COMPLETED)
            for task in [stopped, *waits]:
                task.cancel()
        if not stop.is_set():
            index = next(i for i, child in enumerate(children) if child.returncode is not None)
            raise RuntimeError(f"rollout shard {index} exited with {children[index].returncode}")
    finally:
        try:
            await wait_cleanup(asyncio.create_task(_shutdown(children)))
        finally:
            for sig in signals:
                loop.remove_signal_handler(sig)


if __name__ == "__main__":
    from chamber.rollout.remote import serve_rollout

    data = json.load(sys.stdin)
    data["registry"] = Path(data["registry"])
    data["gpu_ids"] = tuple(data["gpu_ids"])
    data["limits"] = ResourceLimits(**data["limits"])
    data["isolation"]["callback_allowlist"] = tuple(data["isolation"]["callback_allowlist"])
    data["isolation"] = IsolationConfig(**data["isolation"])
    asyncio.run(serve_rollout(ServerConfig(**data)))
