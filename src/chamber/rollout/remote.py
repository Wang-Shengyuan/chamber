"""JSON control plane for trusted rollout nodes. Policy traffic goes directly to capture."""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import signal
import time
import uuid
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from http import HTTPStatus
from pathlib import Path
from weakref import WeakValueDictionary

from pydantic import TypeAdapter

from chamber.rollout.admission import CapacityError, LiveAdmission
from chamber.rollout.coalescing import EpisodePool
from chamber.rollout.episode import EpisodeConfig
from chamber.rollout.episode import run_episode as run_skycap_episode
from chamber.rollout.harnesses import DIRECT_HARNESSES, controller_options, run_agent_episode
from chamber.rollout.placement import SlotPlan, TaskKey
from chamber.rollout.prefetch import Foreground
from chamber.rollout.protocol import PolicyError, RolloutRequest
from chamber.rollout.remote_client import task_node
from chamber.rollout.server_config import IsolationConfig, ResourceLimits, ServerConfig
from chamber.rollout.transport import post_json as post_json
from chamber.rollout.v1 import (
    DETAILS,
    METRICS,
    OPTIONS,
    TIMESTAMPS,
    HealthResult,
    PrefetchInput,
    PrefetchResult,
    ProfiledTimings,
    RequestId,
    RolloutInput,
    RolloutOutput,
    StatsResult,
    Timings,
    Trace,
    WarmInput,
    WarmResult,
    WorkerInfo,
    failure,
    origin,
)
from chamber.rollout.v1 import RemoteError as RemoteError
from chamber.rollout.warm_pool import MultiTaskWorldPool
from chamber.rollout.worker_group import wait_cleanup
from chamber.sdk.subprocess_env import subprocess_env


class RemoteClient:
    def __init__(
        self,
        cfg,
        *,
        placement: Mapping[TaskKey, int] | SlotPlan | None = None,
        pin_prefetch: bool = True,
        max_active_sessions: int | None = None,
    ):
        """Pin selectors to URL indices, optionally enforcing a batch plan per client."""
        self.cfg = cfg
        self.urls = cfg.remote_rollout_urls
        if not self.urls:
            raise ValueError("remote_rollout_urls must include a rollout node")
        if max_active_sessions is not None and (
            type(max_active_sessions) is not int or max_active_sessions < 1
        ):
            raise ValueError("max_active_sessions must be a positive integer")
        self._max_active_sessions = max_active_sessions
        # Capture routes may be unique per trajectory. Retain only live limiters.
        self._sessions = WeakValueDictionary()
        self.inflight = [0] * len(self.urls)
        self.available_at = [0.0] * len(self.urls)
        self.next = 0
        self._pin_prefetch = pin_prefetch
        self._pins = {}
        self._homes = {}
        self._limits = {}
        if isinstance(placement, SlotPlan):
            if len(placement.capacities) != len(self.urls):
                raise ValueError("expected one URL per planned shard")
            for key, homes in placement.placement.items():
                self._homes[key] = dict(homes)
                for node, slots in homes.items():
                    self._check_node(node)
                    if type(slots) is not int or slots < 1:
                        raise ValueError("invalid planned slot count")
                    self._limits[key, node] = asyncio.Semaphore(slots)
        elif placement:
            self._pins = dict(placement)
            for node in self._pins.values():
                self._check_node(node)

    def _check_node(self, node):
        if type(node) is not int or not 0 <= node < len(self.urls):
            raise ValueError("invalid rollout node")

    @staticmethod
    def _key(task):
        return task.get("task_dir") or (task["dataset"], task["task_id"])

    def _home(self, task):
        key = self._key(task)
        if key in self._pins:
            return self._pins[key]
        if homes := self._homes.get(key):
            # Only split tasks depend on the seed. No mutable round-robin cursor:
            # a retry or an independently constructed client must agree.
            offset = task.get("seed", 0) % sum(homes.values())
            for node, count in homes.items():
                if offset < count:
                    return node
                offset -= count
        return task_node(task, len(self.urls))

    def _episode_options(self):
        options = {k: getattr(self.cfg, k) for k in OPTIONS}
        # Older v1 nodes reject unknown options. Only send explicit opt-ins.
        if options["codex_multi_agent"] is False:
            del options["codex_multi_agent"]
        if options["reasoning_effort"] is None:
            del options["reasoning_effort"]
        if options["profile_steps"] is False:
            del options["profile_steps"]
        if options["harness_options"] is None:
            del options["harness_options"]
        return options

    def group_tasks(self, tasks):
        groups = {}
        for task in tasks:
            node = self._home(task)
            groups.setdefault(node, []).append(task)
        return groups

    async def warmup(self, tasks):
        """Warm requested selector counts, bounded by the same plan as rollout."""
        from chamber.rollout.remote_client import warmup

        groups = {}
        for target in WarmInput(tasks=tasks).tasks:
            task = target.model_dump()
            homes = self._homes.get(self._key(task)) or {self._home(task): target.count}
            left = target.count
            for node, budget in homes.items():
                count = min(left, budget)
                groups.setdefault(node, []).append({**task, "count": count})
                left -= count
                if not left:
                    break
        token = self.cfg.remote_rollout_token or os.getenv("CHAMBER_ROLLOUT_TOKEN")
        results = await asyncio.gather(
            *(
                warmup(
                    self.urls[i],
                    WarmInput(tasks=group),
                    token=token,
                    timeout_s=self.cfg.request_timeout_s,
                )
                for i, group in groups.items()
            )
        )
        return WarmResult(started=sum(r.started for r in results))

    async def prefetch(self, tasks, *, node=None, warmup=False, **options):
        """By default an explicit node pins these selectors for this client's lifetime."""
        from chamber.rollout.remote_client import prefetch
        from chamber.rollout.remote_client import warmup as boot

        if warmup:
            options["queue"] = True

        payload = PrefetchInput(tasks=tasks, config=self._episode_options(), **options)
        token = self.cfg.remote_rollout_token or os.getenv("CHAMBER_ROLLOUT_TOKEN")
        targets = [t.model_dump() for t in payload.tasks]
        if node is not None:
            self._check_node(node)
            keys = {self._key(t) for t in targets}
            if any(
                self._home(t) != node
                for t in targets
                if self._key(t) in self._homes or self._key(t) in self._pins
            ):
                raise ValueError("prefetch node conflicts with placement")
            if self._pin_prefetch:
                self._pins.update({k: node for k in keys if k not in self._homes})
        groups = self.group_tasks(targets) if node is None else {node: targets}

        async def submit(index, targets):
            url = self.urls[index]
            part = PrefetchInput(tasks=targets, config=payload.config, **options)
            result = await prefetch(url, part, token=token, timeout_s=self.cfg.request_timeout_s)
            if warmup and result.queued:
                counts = Counter((t.dataset, t.task_id) for t in part.tasks)
                warm = WarmInput(
                    tasks=[
                        dict(
                            dataset=d,
                            task_id=t,
                            count=min(n, self._homes.get((d, t), {}).get(index, n)),
                        )
                        for (d, t), n in counts.items()
                    ]
                )
                await boot(url, warm, token=token, timeout_s=self.cfg.request_timeout_s)
            return result

        results = await asyncio.gather(*(submit(i, group) for i, group in groups.items()))
        return PrefetchResult(
            **{
                key: sum(getattr(result, key) for result in results)
                for key in PrefetchResult.model_fields
            }
        )

    async def run_episode(
        self,
        request,
        policy_base_url,
        model,
        api_key=None,
        cache_salt=None,
        *,
        sampling_params=None,
    ):
        cfg = self.cfg
        token = cfg.remote_rollout_token or os.getenv("CHAMBER_ROLLOUT_TOKEN")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        task = {"task_dir": str(request.task_dir)}
        if request.metadata.get("dataset") and request.metadata.get("task_id"):
            task = {key: request.metadata[key] for key in ("dataset", "task_id")}
        payload = dict(
            **task,
            seed=request.seed,
            request_id=request.metadata.get("request_id") or uuid.uuid4().hex,
            attempt=request.metadata.get("attempt", 0),
            policy_base_url=policy_base_url,
            api_key=api_key,
            model_name=model,
            cache_salt=cache_salt,
            config=self._episode_options(),
        )
        for key in ("temperature", "max_tokens"):
            if sampling_params and key in sampling_params:
                payload["config"][key] = sampling_params[key]
        if cfg.harness == "direct-vlm" and "harness_options" in request.metadata:
            payload["config"]["harness_options"] = {
                **(cfg.harness_options or {}),
                **request.metadata["harness_options"],
            }
        if self._max_active_sessions is None:
            status, data = await self._post(payload, headers)
        else:
            route = policy_base_url.rstrip("/")
            limit = self._sessions.setdefault(route, asyncio.Semaphore(self._max_active_sessions))
            async with limit:
                status, data = await self._post(payload, headers)
        if not isinstance(data, dict):
            raise RemoteError("protocol", True)
        if status != 200 or data.get("error"):
            kind = data.get("error_kind")
            raise RemoteError(
                kind if isinstance(kind, str) and kind in DETAILS else f"http_{status}",
                data.get("retryable", status >= 500 or status == 408),
                metadata=data,
                detail=data.get("detail"),
            )
        try:
            return RolloutOutput.model_validate(data).episode()
        except (ValueError, TypeError):
            raise RemoteError("protocol", False) from None

    async def _post(self, payload, headers):
        key = self._key(payload)
        home = self._home(payload)
        if limiter := self._limits.get((key, home)):
            async with limiter:
                return await self._send(payload, headers, home, pinned=True)
        return await self._send(payload, headers, home, pinned=key in self._pins)

    async def _send(self, payload, headers, home, *, pinned):
        # Only a rejection before admission can safely replay the same capture route.
        n = len(self.urls)
        attempted = set()
        overload = None
        while True:
            now = time.monotonic()
            ready = [
                i
                for i, when in enumerate(self.available_at)
                if when <= now and i not in attempted and (not pinned or i == home)
            ]
            if not ready:
                if overload is not None:
                    raise overload
                await asyncio.sleep(
                    (self.available_at[home] if pinned else min(self.available_at)) - now
                )
                continue
            index = min(ready, key=lambda i: (i != home, self.inflight[i], (i - self.next) % n))
            self.next = (index + 1) % n
            self.inflight[index] += 1
            try:
                status, data = await post_json(
                    self.urls[index].rstrip("/") + "/v1/rollout",
                    payload,
                    headers,
                    self.cfg.episode_timeout_s + self.cfg.request_timeout_s + 600,
                )
            except Exception as exc:
                raise RemoteError("transport", True) from exc
            finally:
                self.inflight[index] -= 1
            if status != 429 or not isinstance(data, dict) or data.get("admitted") is not False:
                return status, data
            attempted.add(index)
            data = data if isinstance(data, dict) else {}
            retry_after = data.get("retry_after")
            if not isinstance(retry_after, int) or retry_after < 0:
                retry_after = 1
            overload = RemoteError(
                "overloaded",
                True,
                retry_after=retry_after,
                detail=data.get("detail"),
                metadata=data,
            )
            self.available_at[index] = time.monotonic() + retry_after


def registry_tasks(registry):
    path = Path(registry).resolve()
    if path.is_dir():
        path = path / "registry.json"
    root = path.parent
    entries = json.loads(path.read_text())
    tasks = {}
    for entry in entries:
        for task in entry["tasks"]:
            target = (root / task["path"]).resolve()
            if not target.is_relative_to(root):
                raise ValueError("registry task outside root")
            key = (entry["name"], task["name"], entry.get("version"))
            if key in tasks and tasks[key] != target:
                raise ValueError("ambiguous registry identity")
            tasks[key] = target
    return tasks


class _ObservedWorker:
    """Count acknowledged steps, even on partial episodes. A lost reply is unknown."""

    def __init__(self, worker, trace):
        self.worker = worker
        self.trace = trace

    def __getattr__(self, name):
        return getattr(self.worker, name)

    async def reset(self, seed, options=None):
        obs = await self.worker.reset(seed, options)
        if self.trace.reset_wait_ms is None:
            self.trace.reset_wait_ms = getattr(self.worker, "reset_wait_ms", 0.0)
        return obs

    async def _apply(self, method, actions):
        previous = self.trace.steps
        self.trace.steps = None
        try:
            result = await method(actions)
        except BaseException as exc:
            if previous is not None and hasattr(exc, "applied_steps"):
                self.trace.steps = previous + exc.applied_steps
            raise
        if previous is not None:
            self.trace.steps = previous + getattr(result, "applied_steps", result.steps)
        return result

    async def step(self, action):
        return await self._apply(self.worker.step, action)

    async def step_chunk(self, actions):
        return await self._apply(self.worker.step_chunk, actions)


def _reset_options(cfg):
    options = {"_chamber_stop_on_success": cfg.stop_on_success, **controller_options(cfg)}
    if cfg.harness in DIRECT_HARNESSES:
        return options
    from chamber.rollout.session_bridge import agent_options

    return agent_options(options, stop_on_success=cfg.stop_on_success)


class RolloutServer:
    def __init__(
        self,
        pool,
        tasks,
        *,
        token=None,
        gpus=(),
        limits: ResourceLimits | None = None,
        isolation: IsolationConfig | None = None,
        max_queue=None,
        lease_timeout_s=900,
        strict=False,
        callback_allowlist=(),
        max_parallel_harness_starts=None,
    ):
        self.pool = pool
        limits = limits or ResourceLimits(
            max_queue=max_queue,
            lease_timeout_s=lease_timeout_s,
            max_parallel_harness_starts=max_parallel_harness_starts,
        )
        isolation = isolation or IsolationConfig(
            strict=strict, callback_allowlist=tuple(callback_allowlist)
        )
        max_parallel_harness_starts = limits.max_parallel_harness_starts
        self.max_parallel_harness_starts = max_parallel_harness_starts
        self.start_limiter = (
            asyncio.Semaphore(max_parallel_harness_starts) if max_parallel_harness_starts else None
        )
        self.prefetch_requests = {}
        self.prefetch_lock = asyncio.Lock()
        self.episodes = EpisodePool(pool)
        self.strict = isolation.strict
        self.origins = {origin(item, allow_path=False) for item in isolation.callback_allowlist}
        self.tasks = {}
        self.versions = {}
        for key, path in tasks.items():
            version = key[2] if len(key) > 2 else None
            self.tasks.setdefault(key[:2], {})[version] = path
            self.versions.setdefault(path, set()).add(version)
        self.paths = {str(v): v for v in tasks.values()}
        # Hosts may mount the registry under different absolute paths.
        self.names = {}
        for path in set(tasks.values()):
            self.names[path.name] = None if path.name in self.names else path
        self.token = token or os.getenv("CHAMBER_ROLLOUT_TOKEN")
        self.gpus = list(gpus)
        self.effective_workers = pool.size
        self.max_queue = 2 * pool.size if limits.max_queue is None else limits.max_queue
        self.lease_timeout_s = limits.lease_timeout_s
        self.slots = asyncio.Semaphore(pool.size)
        self.foreground = pool.foreground if isinstance(pool, MultiTaskWorldPool) else Foreground()
        self.rejected_overload = 0
        self.cancelled_disconnect = 0
        self.completed = 0
        self.failed = 0
        self.harness = None
        self.clients = set()

    @property
    def active(self):
        return self.foreground.active

    @property
    def admitted(self):
        return self.foreground.admitted

    @property
    def queued(self):
        # A request may still be waiting for its task's worker after admission.
        return self.foreground.queued

    def stats(self):
        return dict(
            effective_workers=self.effective_workers,
            max_queue=self.max_queue,
            active_episodes=self.active,
            queued_episodes=self.queued,
            rejected_overload=self.rejected_overload,
            cancelled_disconnect=self.cancelled_disconnect,
            completed=self.completed,
            failed=self.failed,
            gpus=self.gpus,
        )

    def _resolve(self, data):
        if data.get("task_dir"):
            if self.strict and (data.get("dataset") is not None or data.get("task_id") is not None):
                raise ValueError("conflicting selectors")
            path = Path(data["task_dir"])
            task = self.paths.get(str(path))
            if task is None and not self.strict:
                task = self.names.get(path.name)
            if task is None or (self.strict and len(self.versions[task]) != 1):
                raise ValueError("unknown or ambiguous path")
            versions = self.versions[task]
            return task, next(iter(versions)) if len(versions) == 1 else None
        name, sep, version = (data.get("dataset") or "").partition("@")
        choices = self.tasks.get((name, data.get("task_id")), {})
        if sep and version and version in choices:
            return choices[version], version
        if len(choices) != 1 or (self.strict and sep):
            raise ValueError("unknown version or ambiguous selector")
        actual, task = next(iter(choices.items()))
        return task, actual

    def resolve(self, data):
        return self._resolve(data)[0]

    def _check_session(self, task, cfg):
        # The service plans its pool before it learns the harness for each request.
        # Agents may rewind one world while its siblings are still running.
        scalar = getattr(self.pool, "scalar_hint", None)
        if cfg.harness not in DIRECT_HARNESSES and scalar and scalar(task) is False:
            raise ValueError("agent sessions require serve-rollout --scalar")

    def _validate(self, payload):
        if {"adapter", "adapter_kwargs", "reset_options"} & payload.keys():
            raise ValueError("local worker options are not accepted over HTTP")
        if self.strict and "task_dir" in payload and ({"dataset", "task_id"} & payload.keys()):
            raise ValueError("conflicting selectors")
        if self.strict and payload.keys() - RolloutInput.model_fields.keys():
            raise ValueError("unknown field")
        data = RolloutInput.model_validate(payload)
        task, version = self._resolve(payload)
        cfg = self._episode_config(data.config)
        self._check_session(task, cfg)
        target = origin(data.policy_base_url)
        if self.origins and target not in self.origins:
            raise ValueError("callback rejected")
        return data, task, version, cfg

    @staticmethod
    def _episode_config(config):
        cfg = EpisodeConfig(**config.model_dump())
        if (
            min(cfg.request_timeout_s, cfg.harness_command_timeout_s) <= 0
            or (cfg.max_tokens is not None and cfg.max_tokens <= 0)
            or cfg.temperature < 0
            or (
                cfg.harness == "open-rua"
                and cfg.harness_runtime not in (None, "codex", "claude", "claude-code", "opencode")
            )
        ):
            raise ValueError("invalid episode option")
        return cfg

    async def rollout(self, payload, trace=None):
        if trace is None:
            trace = Trace()
            payload = self._validate(payload)
        data, task, version, cfg = payload
        trace.request_id = data.request_id or trace.request_id
        request = RolloutRequest(
            task,
            data.seed,
            max_turns=cfg.max_turns,
            metadata=_reset_options(cfg),
        )
        kwargs = dict(
            base_url=data.policy_base_url,
            model=data.model_name,
            api_key=data.api_key,
            cache_salt=data.cache_salt,
        )
        running = False

        async def episode(worker):
            nonlocal running
            running = True
            self.foreground.active += 1
            worker = _ObservedWorker(worker, trace)
            if cfg.harness not in DIRECT_HARNESSES:
                return await run_agent_episode(
                    worker,
                    request,
                    cfg=cfg,
                    harness_install=self.harness,
                    start_limiter=self.start_limiter,
                    **kwargs,
                )
            return await run_skycap_episode(worker, request, config=cfg, **kwargs)

        try:
            async with asyncio.timeout(cfg.episode_timeout_s):
                if cfg.harness == "mini-swe-agent":
                    from chamber.rollout.harness import EphemeralHarnessInstall, HarnessSpec

                    if self.harness is None:
                        self.harness = EphemeralHarnessInstall(HarnessSpec.from_config(cfg))
                    await self.harness.ensure()
                trace.stage = "lock"
                ep = await self.episodes.run(request, episode, trace=trace)
        finally:
            if running:
                self.foreground.active -= 1

        trace.stage = "response"
        trace.steps = ep.sim_steps
        now = time.monotonic()
        ep.request_id = trace.request_id
        if trace.request_bytes is not None:
            ep.bytes = {"control_request": trace.request_bytes}
        ep.attempt = data.attempt
        ep.resolved_dataset_version = version
        if trace.boot_ms is not None:
            ep.worker = WorkerInfo(
                worker_id=trace.worker_id, reused=trace.boot_ms == 0, cold_boot=trace.boot_ms > 0
            ).model_dump()
        timing_type = ProfiledTimings if cfg.profile_steps else Timings
        ep.timings_ms = timing_type(
            admission_ms=trace.admission_ms,
            lock_wait_ms=trace.lock_wait_ms,
            slot_wait_ms=trace.slot_wait_ms,
            boot_ms=trace.boot_ms,
            reset_ms=ep.reset_sec * 1000 if ep.reset_done_at else None,
            reset_wait_ms=trace.reset_wait_ms,
            verify_ms=ep.verify_sec * 1000 if ep.finished_at else None,
            sim_step_ms=ep.sim_step_sec * 1000 if ep.agent_done_at else None,
            **{
                k: v
                for k, v in (ep.timings_ms or {}).items()
                if k in timing_type.model_fields and k not in Timings.model_fields
            },
            harness_ready_ms=(ep.timings_ms or {}).get("harness_ready_ms"),
            harness_start_wait_ms=(ep.timings_ms or {}).get("harness_start_wait_ms"),
            harness_launch_ms=(ep.timings_ms or {}).get("harness_launch_ms"),
            harness_first_req_ms=(ep.timings_ms or {}).get("harness_first_req_ms"),
            policy_http_ms=(ep.timings_ms or {}).get("policy_http_ms"),
            cleanup_ms=(now - trace.cleanup_started) * 1000
            + ((ep.timings_ms or {}).get("cleanup_ms") or 0)
            if trace.cleanup_started
            else None,
            total_ms=(now - trace.started) * 1000,
        ).model_dump()
        ep.effective_config_summary = {
            k: getattr(cfg, k)
            for k in (
                "max_turns",
                "max_tokens",
                "chunk",
                "max_history_images",
                "harness",
                "episode_timeout_s",
                "stop_on_length",
                "stop_on_success",
                "temperature",
            )
        }
        # Never return policy messages or agent workspaces over the control plane.
        breakdown = {k: v for k, v in ep.breakdown.items() if isinstance(v, (int, float))}
        return RolloutOutput.model_validate(
            {
                **{k: getattr(ep, k) for k in METRICS},
                "exit_code": ep.harness_exit_code,
                **{k: getattr(ep, k).isoformat() for k in TIMESTAMPS if getattr(ep, k)},
                "breakdown": breakdown,
                "valid_agent_turns": ep.turns - ep.format_errors,
                "raw_score": breakdown.get("raw_score"),
                "policy_calls": ep.turns,
                "error": None,
                "error_kind": None,
            }
        ).model_dump()

    async def _admit(self, payload, trace):
        trace.stage = "admission"
        if self.admitted >= self.effective_workers + self.max_queue:
            self.rejected_overload += 1
            return failure(429, "overloaded", trace)
        trace.admitted = True
        self.foreground.admitted += 1
        try:
            async with asyncio.timeout(self.lease_timeout_s), self.slots:
                trace.admission_ms = (time.monotonic() - trace.started) * 1000
                trace.stage = "harness"
                return 200, await self.rollout(payload, trace)
        finally:
            self.foreground.admitted -= 1
            if isinstance(self.pool, MultiTaskWorldPool):
                self.pool.drain_intents()

    async def _connected_rollout(self, reader, payload, trace):
        # One request per connection. No further bytes are expected after the body.
        episode = asyncio.create_task(self._admit(payload, trace))
        disconnect = asyncio.create_task(reader.read(1))
        try:
            await asyncio.wait((episode, disconnect), return_when=asyncio.FIRST_COMPLETED)
            if not episode.done():
                self.cancelled_disconnect += 1
                raise asyncio.CancelledError
            return episode.result()
        finally:
            disconnect.cancel()
            # A second cancellation could interrupt the harness while it reaps its children.
            if not episode.done() and not episode.cancelling():
                episode.cancel()
            await asyncio.gather(episode, disconnect, return_exceptions=True)

    async def handle(self, reader, writer):
        client = asyncio.current_task()
        self.clients.add(client)
        try:
            try:
                trace = Trace()
                status, body = await self.dispatch(reader, trace)
                encoded = json.dumps(body, allow_nan=False).encode()
                if status == 200 and "reward" in body:
                    self.completed += 1
            except Exception as exc:
                self.failed += 1
                from chamber.rollout.harness import HarnessError

                if isinstance(exc, CapacityError):
                    status, body = failure(429, "capacity", trace)
                    body["capacity"] = exc.capacity
                elif isinstance(exc, TimeoutError):
                    status, body = failure(504, "timeout", trace)
                elif trace.stage == "validation" and isinstance(
                    exc,
                    (
                        ValueError,
                        TypeError,
                        KeyError,
                        asyncio.IncompleteReadError,
                        asyncio.LimitOverrunError,
                    ),
                ):
                    status, body = failure(400, "invalid_request", trace)
                elif isinstance(exc, PolicyError) and not isinstance(exc, HarnessError):
                    trace.stage = "callback"
                    status, body = failure(502, "policy", trace)
                else:
                    if isinstance(exc, HarnessError):
                        trace.stage = "harness"
                    status, body = failure(500, "worker", trace)
                encoded = json.dumps(body).encode()
            retry = "Retry-After: 1\r\n" if status == 429 else ""
            header = (
                f"HTTP/1.1 {status} {HTTPStatus(status).phrase}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(encoded)}\r\n{retry}Connection: close\r\n\r\n"
            )
            writer.write(header.encode() + encoded)
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()
            self.clients.discard(client)

    async def dispatch(self, reader, trace):
        async with asyncio.timeout(15):
            raw = await reader.readuntil(b"\r\n\r\n")
            start, *lines = raw.decode("latin1").strip().split("\r\n")
            method, path, _ = start.split()
            headers = {}
            for line in lines:
                key, value = line.split(":", 1)
                key = key.lower()
                if key in headers or key == "transfer-encoding":
                    raise ValueError("unsupported header")
                headers[key] = value.strip()
            if self.token and not hmac.compare_digest(
                headers.get("authorization", ""), f"Bearer {self.token}"
            ):
                trace.stage = "auth"
                return failure(401, "auth", trace)
            if (method, path) == ("GET", "/healthz"):
                trace.stage = "health"
                return 200, HealthResult(ok=True, **self.stats()).model_dump()
            if (method, path) == ("GET", "/v1/stats"):
                trace.stage = "stats"
                stats = self.pool.summary()
                stats.pop("per_task", None)
                stats["max_parallel_harness_starts"] = self.max_parallel_harness_starts
                return 200, StatsResult.model_validate({**stats, **self.stats()}).model_dump()
            if method != "POST" or path not in ("/v1/rollout", "/v1/warmup", "/v1/prefetch"):
                trace.stage = "route"
                return failure(404, "route", trace)
            if path in ("/v1/warmup", "/v1/prefetch") and not self.token:
                trace.stage = "auth"
                return failure(401, "auth", trace)
            length = int(headers["content-length"])
            if not 0 < length <= 1048576:
                raise ValueError("invalid body size")
            trace.request_bytes = length
            payload = json.loads(await reader.readexactly(length))
            if not isinstance(payload, dict):
                raise ValueError("expected object")
        if path == "/v1/prefetch":
            data = PrefetchInput.model_validate(payload)
            cfg = self._episode_config(data.config)
            options = _reset_options(cfg)
            # Resolve the whole batch before scheduling any side effects.
            targets = [(self.resolve(item.model_dump()), item.seed) for item in data.tasks]
            for task, _ in targets:
                self._check_session(task, cfg)
            async with self.prefetch_lock:
                key = data.request_id
                if key:
                    now = time.monotonic()
                    self.prefetch_requests = {
                        k: v for k, v in self.prefetch_requests.items() if v[0] > now
                    }
                    digest = hashlib.sha256(data.model_dump_json().encode()).digest()
                    if key in self.prefetch_requests:
                        _, prior, result = self.prefetch_requests[key]
                        if prior != digest:
                            raise ValueError("conflicting prefetch request_id")
                        return 200, result
                trace.stage = "prefetch"
                counts = await self.pool.prefetch_batch(
                    targets,
                    options,
                    queue=data.queue,
                    ttl_s=data.ttl_s,
                    replace=data.replace,
                    batch_id=data.batch_id,
                )
                result = PrefetchResult(**counts).model_dump()
                if key:
                    if len(self.prefetch_requests) >= 1024:
                        self.prefetch_requests.pop(next(iter(self.prefetch_requests)))
                    self.prefetch_requests[key] = (now + data.ttl_s, digest, result)
                return 200, result
        if path == "/v1/warmup":
            targets = {}
            for item in WarmInput.model_validate(payload).tasks:
                task = self.resolve(item.model_dump())
                if task in targets:
                    raise ValueError("duplicate warm target")
                targets[task] = item.count
            trace.stage = "warmup"
            async with asyncio.timeout(self.lease_timeout_s):
                started = 0 if self.admitted else await self.pool.warmup(targets)
            live = getattr(self.pool, "live", None)
            capacity = live.limit if live else None
            return 200, WarmResult(started=started, capacity=capacity).model_dump(exclude_none=True)
        if payload.get("request_id") is not None:
            trace.request_id = TypeAdapter(RequestId).validate_python(payload["request_id"])
        return await self._connected_rollout(reader, self._validate(payload), trace)

    async def close(self):
        await wait_cleanup(asyncio.create_task(self._shutdown()))

    async def _shutdown(self):
        clients = list(self.clients)
        for client in clients:
            client.cancel()
        await asyncio.gather(*clients, return_exceptions=True)
        await self.pool.close()
        if self.harness:
            self.harness.close()


def _worker_pool(specs, factory, gpus, limits: ResourceLimits):
    from chamber.rollout.packing import host_worker_limit

    live = LiveAdmission(limits.per_episode_ram_gb, limits.calibrate_vram)
    if limits.scalar:
        specs = [replace(spec, max_envs=1) for spec in specs]
    options = dict(
        live=live,
        max_parallel_boots=limits.max_parallel_boots,
        max_parallel_boots_per_gpu=limits.max_parallel_boots_per_gpu,
        max_parallel_resets=limits.max_parallel_resets,
        lease_timeout_s=limits.lease_timeout_s,
    )
    if limits.workers in ("auto", None):
        return MultiTaskWorldPool.auto_size(
            specs,
            factory,
            gpus,
            topology="disaggregated",
            sim_gpus=list(gpus.devices),
            max_resident_workers=limits.auto_worker_cap
            or host_worker_limit(limits.per_episode_ram_gb),
            **options,
        )
    return MultiTaskWorldPool(
        specs, factory, gpus, sizes=limits.workers, max_resident_workers=limits.workers, **options
    )


async def serve_rollout(config: ServerConfig):
    from chamber.gpu.pool import GpuPool
    from chamber.rollout.warm_pool import WorkerSpec, subprocess_worker_factory
    from chamber.spec.resolve import AdapterWorld, BuildTask, resolution_scope, resolve_task

    if config.shards > 1:
        from chamber.rollout.shards import supervise

        return await supervise(config)

    sandbox = config.isolation.sandbox
    tasks = registry_tasks(config.registry)
    gpus = GpuPool.discover(config.gpu_ids or None)
    specs = {}
    interpreters = (
        json.loads(os.getenv("CHAMBER_WORLD_PYTHON_MAP", "{}")) if sandbox == "local" else {}
    )
    with resolution_scope():
        for path in set(tasks.values()):
            task = resolve_task(path)
            if isinstance(task, BuildTask):
                continue
            if sandbox == "oci" and not isinstance(task, AdapterWorld):
                raise ValueError(f"{path}: OCI workers require a native adapter task")
            specs[path] = WorkerSpec.from_task(
                task,
                sandbox=sandbox,
                unshare_net=sandbox == "oci",
                world_python_map=interpreters,
                stop_on_success=True,
            )
    pool = _worker_pool(
        list(specs.values()),
        subprocess_worker_factory(
            base_env=subprocess_env(), private_shm=config.isolation.private_shm
        ),
        gpus,
        config.limits,
    )
    app = RolloutServer(
        pool,
        {k: v for k, v in tasks.items() if v in specs},
        token=config.auth_token,
        gpus=list(gpus.devices),
        limits=config.limits,
        isolation=config.isolation,
    )
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    # HTTP client access/debug logs can include per-trajectory paths and headers.
    loggers = [logging.getLogger(name) for name in ("httpx", "httpcore")]
    levels = {logger: logger.level for logger in loggers}
    try:
        for logger in loggers:
            logger.setLevel(max(logging.WARNING, logger.getEffectiveLevel()))
        async with await asyncio.start_server(app.handle, config.host, config.port):
            await stop.wait()
    finally:
        try:
            await app.close()
        finally:
            for logger, level in levels.items():
                logger.setLevel(level)
