"""Compare scalar resets and lockstep observations, including recorded NPZ traces."""

import argparse
import asyncio
import json
import math
from contextlib import asynccontextmanager, suppress
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

from chamber.rollout.lease import WorldSession
from chamber.rollout.protocol import RolloutRequest


async def _reset_trace(session: WorldSession, actions):
    # In-process workers may reuse their observation buffers or mutate an action.
    trace = [(deepcopy(session.initial_observation), None)]
    for action in actions:
        step = await session.step(deepcopy(action))
        outcome = (
            step.reward,
            step.terminated,
            step.truncated,
            step.end_reason,
            step.applied_steps,
        )
        observation = deepcopy(step.observation)
        if "receipt" in step.info:
            observation["receipt"] = deepcopy(step.info["receipt"])
        trace.append((observation, outcome))
        if step.done:
            break
    trace[-1][0]["verify"] = asdict(await session.verify())
    return trace


def _first_difference(reference, trace):
    import numpy as np

    for index, ((left, a), (right, b)) in enumerate(zip(reference, trace, strict=False)):
        if a != b:
            return {"step": index, "field": "outcome"}
        # Snapshot IDs count captures over the worker's entire lifetime.
        for field in sorted((left.keys() | right.keys()) - {"snapshot_id"}):
            try:
                np.testing.assert_equal(left[field], right[field])
            except (AssertionError, KeyError):
                return {"step": index, "field": field}
    if len(reference) != len(trace):
        return {"step": min(len(reference), len(trace)), "field": "length"}
    return None


async def probe_reset_equivalence(
    cold,
    warm,
    seed: int,
    other_seed: int,
    actions,
    *,
    reset_options: dict[str, Any] | None = None,
    other_init_state_idx: int | None = None,
) -> dict[str, Any]:
    """Check exact replay against a fresh scalar pool, reporting the first drift per case.

    Use a dedicated one-slot warm pool for the same task. Step zero is the reset
    observation. A speculative reset must actually finish before we displace it.
    """
    actions = tuple(actions)
    if not cold.cold or warm.cold or warm.size != 1:
        raise ValueError("need a cold pool and a single warm scalar slot")
    if cold.spec.num_envs != 1 or warm.spec.num_envs != 1:
        raise ValueError("reset replay requires scalar workers")
    task = warm.spec.task_dir or warm.spec.name
    target = RolloutRequest(task, seed, reset_options=reset_options)
    alternate = target.physical_options
    if other_init_state_idx is not None or "init_state_idx" in alternate:
        alternate["init_state_idx"] = (
            other_seed if other_init_state_idx is None else other_init_state_idx
        )
    other = RolloutRequest(task, other_seed, reset_options=alternate)
    if not actions or target.physical_options.get("init_state_idx", seed) == alternate.get(
        "init_state_idx", other_seed
    ):
        raise ValueError("need distinct seeds or initial states and a nonempty action sequence")
    async with cold.lease_session(target) as session:
        reference = await _reset_trace(session, actions)
        cold_pid = getattr(session._checkout.worker, "pid", None)

    identity = None

    @asynccontextmanager
    async def reuse(request):
        nonlocal identity
        async with warm.lease_session(request) as session:
            worker = session._checkout.worker
            pid = getattr(worker, "pid", None)
            current = (worker.worker_id, pid)
            if pid is not None and pid == cold_pid:
                raise RuntimeError("cold and warm probes share a worker process")
            if identity is not None and identity != current:
                raise RuntimeError("warm worker or PID changed during replay")
            identity = current
            yield session

    async def replay(request):
        async with reuse(request) as session:
            return await _reset_trace(session, actions)

    async def prepare(request):
        if not await warm.prefetch(task, request.seed, request.physical_options):
            raise RuntimeError("could not schedule speculative reset")
        (intent,) = warm.prefetch_queue.items
        await asyncio.shield(intent.owner.pending)

    cases = {}
    await replay(target)
    cases["warm"] = _first_difference(reference, await replay(target))
    await replay(other)
    cases["out_of_order"] = _first_difference(reference, await replay(target))
    await prepare(other)
    cases["prefetch_miss"] = _first_difference(reference, await replay(target))
    hits = warm.counters.prefetched_resets
    await prepare(target)
    cases["prefetch_hit"] = _first_difference(reference, await replay(target))
    if warm.counters.prefetched_resets != hits + 1:
        raise RuntimeError("prepared reset was not consumed")

    class CallerAbort(Exception):
        pass

    with suppress(CallerAbort):
        async with reuse(target) as session:
            if (await session.step(deepcopy(actions[0]))).done:
                raise ValueError("first action must leave the episode open for the abort probe")
            raise CallerAbort
    cases["after_abort"] = _first_difference(reference, await replay(target))
    return {"passed": not any(cases.values()), "differences": cases, "warm_pid": identity[1]}


def probe_vector_equivalence(
    reference,
    lanes,
    *,
    num_envs,
    proprio_tol=1e-5,
    pixel_tol_255=1.0,
    native_pixel_noise_255=None,
    native_reference=None,
):
    """Compare identical action replays. A paired scalar MAE is a ceiling, never a bonus."""
    import numpy as np

    if num_envs < 2 or not reference or not 0 <= proprio_tol <= 1e-5 or not 0 <= pixel_tol_255 <= 1:
        raise ValueError("need traces, width >=2 and tolerances in [0, 1e-5] and [0, 1]")
    if native_pixel_noise_255 is not None and (
        native_reference is not None
        or not math.isfinite(native_pixel_noise_255)
        or not 0 <= native_pixel_noise_255 <= 255
    ):
        raise ValueError("supply one native baseline, in pixel units 0..255")

    def cameras(obs):
        return {
            k: np.asarray(v)
            for k, v in obs.get("images", obs).items()
            if getattr(v, "ndim", 0) == 3
        }

    def compare(trace):
        if len(trace) != len(reference):
            raise ValueError("different trace lengths")
        max_diff, total, count = 0.0, 0.0, 0
        for a, b in zip(reference, trace, strict=True):
            x, y = (np.asarray(o["proprio"], dtype=float) for o in (a, b))
            if x.shape != y.shape or not x.size or not np.isfinite(x - y).all():
                raise ValueError("incompatible proprioception")
            max_diff = max(max_diff, float(np.max(abs(x - y))))
            left, right = cameras(a), cameras(b)
            if not left or left.keys() != right.keys():
                raise ValueError("missing or mismatched cameras")
            for k, image in left.items():
                other = right[k]
                if (
                    image.shape != other.shape
                    or not image.size
                    or image.dtype != np.uint8
                    or other.dtype != np.uint8
                ):
                    raise ValueError("expected matching uint8 frames")
                total += float(np.abs(image.astype(float) - other).sum())
                count += image.size
        return dict(max_abs_proprio_diff=max_diff, mean_abs_pixel_diff_255=total / count)

    if native_reference is not None:
        baseline = compare(native_reference)
        if baseline["max_abs_proprio_diff"] > proprio_tol:
            raise ValueError("native replay diverged in proprioception")
        native_pixel_noise_255 = baseline["mean_abs_pixel_diff_255"]

    def excess(value):
        return None if native_pixel_noise_255 is None else max(0.0, value - native_pixel_noise_255)

    results = {lane: compare(lanes[lane]) for lane in (0, num_envs - 1)}
    for result in results.values():
        result["excess_pixel_diff_255"] = excess(result["mean_abs_pixel_diff_255"])
    pose = max(r["max_abs_proprio_diff"] for r in results.values())
    pixels = max(r["mean_abs_pixel_diff_255"] for r in results.values())
    limit = max(pixel_tol_255, native_pixel_noise_255 or 0.0)
    ok = pose <= proprio_tol and pixels <= limit
    return dict(
        passed=ok,
        num_envs=num_envs if ok else 1,
        requested_num_envs=num_envs,
        max_abs_proprio_diff=pose,
        mean_abs_pixel_diff_255=pixels,
        native_pixel_noise_255=native_pixel_noise_255,
        excess_pixel_diff_255=excess(pixels),
        pixel_limit_255=limit,
        lanes=results,
        proprio_tol=proprio_tol,
        pixel_tol_255=pixel_tol_255,
    )


async def probe_workers(single, vector, seed, actions, *, native_single=None, **tolerances):
    """Exercise started workers before admitting a vector width to a pool."""
    n = vector.capabilities.num_envs
    reference = [await single.reset(seed)]
    if native_single is not None:
        if native_single is single:
            raise ValueError("noise calibration requires an independent scalar worker")
        native = [await native_single.reset(seed)]
        tolerances["native_reference"] = native
    initial = await vector.reset_batch([seed] * n)
    lanes = {i: [initial[i]] for i in (0, n - 1)}
    for action in actions:
        scalar = await single.step(action)
        if native_single is not None:
            paired = await native_single.step(action)
            if scalar.done != paired.done:
                raise ValueError("different scalar terminal steps")
            native.append(paired.observation)
        batch = await vector.step_batch([action] * n)
        reference.append(scalar.observation)
        for i, trace in lanes.items():
            if scalar.done != batch[i].done:
                raise ValueError("different terminal steps")
            trace.append(batch[i].observation)
        if scalar.done:
            break
    return probe_vector_equivalence(reference, lanes, num_envs=n, **tolerances)


def main():
    """Read <prefix>-<lane>-<step>.npz observations for identical action replays."""
    import numpy as np

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("scalar")
    parser.add_argument("vector")
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--proprio-tol", type=float, default=1e-5)
    parser.add_argument("--pixel-tol-255", type=float, default=1.0)
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--native-scalar", help="paired scalar trace prefix")
    calibration.add_argument("--native-pixel-noise-255", type=float)
    args = parser.parse_args()

    def trace(prefix, lane):
        observations = []
        for i in range(args.steps):
            with np.load(Path(f"{prefix}-{lane}-{i}.npz"), allow_pickle=False) as data:
                observations.append(dict(data))
        return observations

    result = probe_vector_equivalence(
        trace(args.scalar, 0),
        {i: trace(args.vector, i) for i in (0, args.num_envs - 1)},
        num_envs=args.num_envs,
        proprio_tol=args.proprio_tol,
        pixel_tol_255=args.pixel_tol_255,
        native_reference=trace(args.native_scalar, 0) if args.native_scalar else None,
        native_pixel_noise_255=args.native_pixel_noise_255,
    )
    print(json.dumps(result))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
