"""Pure batch planning. No sampling, seed selection or changes to admission order."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from heapq import heapify, heappop, heappush

# Remote selectors are (dataset including version, task_id) or a task directory.
TaskKey = tuple[str, str] | str


def shares(total: int, weights: Sequence[float]) -> tuple[int, ...]:
    """Largest remainder with a minimum of one per shard and an exact hard total."""
    if not weights or any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("shard weights must be finite and positive")
    if type(total) is not int or total < len(weights):
        raise ValueError("insufficient capacity for all shards")
    scale = total / sum(weights)
    targets = [w * scale for w in weights]
    result = [max(1, math.floor(x)) for x in targets]
    while sum(result) < total:
        result[max(range(len(result)), key=lambda i: targets[i] - result[i])] += 1
    while sum(result) > total:
        eligible = (i for i, x in enumerate(result) if x > 1)
        result[max(eligible, key=lambda i: result[i] - targets[i])] -= 1
    return tuple(result)


@dataclass(frozen=True)
class SlotPlan:
    capacities: tuple[int, ...]
    # Each task has one or more homes, with a separate slot count on each.
    placement: dict[TaskKey, dict[int, int]]

    @property
    def slots(self) -> dict[TaskKey, int]:
        return {key: sum(homes.values()) for key, homes in self.placement.items()}


def plan_slots(
    tasks: Mapping[TaskKey, tuple[float, int]],
    capacity: int,
    *,
    floor: int = 1,
    shard_weights: Sequence[float] = (1,),
) -> SlotPlan:
    """Allocate (estimated seconds per episode, remaining episodes) by work per slot.

    Exact capacity counts are also valid weights. Break ties in input order. Leave
    excess capacity idle and reject infeasible floors instead of starving a task.
    """
    capacities = shares(capacity, shard_weights)
    if type(floor) is not int or floor < 1:
        raise ValueError("floor must be a positive integer")
    slots = {}
    queue = []
    for index, (key, (seconds, count)) in enumerate(tasks.items()):
        if type(count) is not int or count < 0 or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("expected positive finite duration and nonnegative episode count")
        if count:
            slots[key] = min(floor, count)
            if count > floor:
                queue.append((-seconds * count / floor, index, key))
    if sum(slots.values()) > capacity:
        raise ValueError("insufficient capacity for task floors")
    heapify(queue)
    for _ in range(capacity - sum(slots.values())):
        if not queue:
            break
        _, index, key = heappop(queue)
        slots[key] += 1
        seconds, count = tasks[key]
        if slots[key] < count:
            heappush(queue, (-seconds * count / slots[key], index, key))
    return SlotPlan(capacities, _place(slots, capacities))


def _place(slots, capacities):
    """Prefer whole tasks. Bound the packing search, then allow splits if needed."""
    keys = sorted(slots, key=slots.get, reverse=True)
    free = list(capacities)
    placement = {}
    attempts = 4096
    visited = set()

    def pack(index):
        nonlocal attempts
        if index == len(keys):
            return True
        state = tuple(sorted(free))
        if not attempts or state in visited:
            return False
        visited.add(state)
        attempts -= 1
        key = keys[index]
        seen = set()
        for node in sorted(range(len(free)), key=free.__getitem__):
            if free[node] < slots[key] or free[node] in seen:
                continue
            seen.add(free[node])
            free[node] -= slots[key]
            if pack(index + 1):
                placement[key] = {node: slots[key]}
                return True
            free[node] += slots[key]
        return False

    if len(keys) <= 128 and pack(0):
        return placement
    for key in keys:
        homes = placement[key] = {}
        remaining = slots[key]
        while remaining:
            node = max(range(len(free)), key=free.__getitem__)
            homes[node] = min(free[node], remaining)
            remaining -= homes[node]
            free[node] -= homes[node]
    return placement
