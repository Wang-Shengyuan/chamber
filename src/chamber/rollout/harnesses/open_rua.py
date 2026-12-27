"""Open-RUA Direct integration. The child runs the unmodified upstream Session.

The host owns model credentials, the worker and grading. Only this file and the
stdlib session client are needed in the isolated agent interpreter.
"""

import asyncio
import contextlib
import functools
import io
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

REVISION = "96c72ba9dc6f840deac8ff5cba001c91f4100bd2"
ARCHIVE = f"https://github.com/Open-RUA/uni-robot-agent/archive/{REVISION}.tar.gz"
OPENCODE_VERSION = "1.19.6"
_CACHE_LOCK = threading.Lock()


def _session_client():
    if __package__:
        from chamber.rollout import chamber_session

        return chamber_session
    # Standalone child sees only the copy installed in its private workspace.
    from importlib import import_module

    return import_module("chamber_session")


def _optical_to_world(camera):
    transform = np.asarray(camera["extrinsics"], dtype=float)
    if camera["axes"] != "opencv" or transform.shape != (4, 4):
        raise ValueError("Expected 4x4 OpenCV camera calibration")
    match camera["convention"]:
        case "world_to_cam":
            return np.linalg.inv(transform)
        case "cam_to_world":
            return transform
        case _:
            raise ValueError("Unknown extrinsic convention")


def _rotation(q):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.roll(q, -1))


def _tcp(arm, spec):
    pose = arm["ee_pose"]
    rotation = _rotation(pose[3:])
    return np.array(pose[:3]) + rotation.apply(spec["tcp_offset"]), rotation


def _difference(target, current):
    return np.r_[target[0] - current[0], (target[1] * current[1].inv()).as_rotvec()]


class _Controller:
    """Translate one upstream waypoint at a time. Open-RUA owns the waypoint loop."""

    def __init__(self, client):
        self.client = client
        self._load(client.state())

    def reset(self):
        self._load(self.client.reset())

    def _load(self, state):
        self.state = state
        self.arms = {
            name: {"tcp_offset": [0.0, 0.0, 0.0], **arm}
            for name, arm in state["robot_spec"]["arms"].items()
        }
        spec = state["action_spec"]
        self.mode = spec["control_mode"]
        if self.mode not in ("joint_abs", "pose_delta") or state["robot_state"]["frame"] != "world":
            raise ValueError("Expected world-frame poses with joint_abs or pose_delta control")
        self.frame = spec.get("frame")
        if self.mode == "pose_delta" and (
            self.frame not in ("world", "base") or spec["rotation_rep"] != "axis_angle"
        ):
            raise ValueError("Expected world or base frame axis-angle deltas")
        scale = spec.get("scale")
        self.low, self.high, self.scale = [
            np.broadcast_to(np.asarray(value, dtype=float), (spec["dim"],))
            for value in (spec["low"], spec["high"], 1.0 if scale is None else scale)
        ]
        if not np.all(np.isfinite(self.scale) & (self.scale > 0)):
            raise ValueError("Invalid action scale")
        fields = {}
        start = 0
        for field in spec["fields"]:
            if field["name"] in fields or field["size"] < 1:
                raise ValueError("Expected unique nonempty action fields")
            end = start + field["size"]
            fields[field["name"]] = np.arange(start, end)
            start = end
        if start != spec["dim"]:
            raise ValueError("Action fields must cover each dimension exactly once")
        self.indices = {}
        self.grips = {}
        self.endpoints = {}
        self.jacobians = {}
        for name, arm in self.arms.items():
            if arm.get("tcp_frame", "ee") != "ee":
                raise ValueError("Expected an EE-relative TCP offset")
            prefix = name + "_"

            def field_indices(key, size=None, prefix=prefix):
                keys = [prefix + key]
                if len(self.arms) == 1:
                    keys.append(key)
                for candidate in keys:
                    if candidate in fields and (size is None or len(fields[candidate]) == size):
                        return fields.pop(candidate)
                raise ValueError(f"Missing action field {prefix}{key} of size {size}")

            if self.mode == "pose_delta":
                motion = np.r_[field_indices("translation", 3), field_indices("rotation", 3)]
            else:
                key = "arm" if prefix + "arm" in fields or "arm" in fields else "joints"
                motion = field_indices(key, arm["dof"])
            grip = field_indices("gripper")
            self.indices[name] = motion, grip
            closed, opened = (
                np.broadcast_to(np.asarray(arm["gripper"][key], dtype=float), grip.shape)
                for key in ("close", "open")
            )
            self.endpoints[name] = closed, opened - closed
            self.grips[name] = self.opening(name, default=1.0)

        # Hold uncommanded axes at reset. Only use proprioception with a declared layout.
        measured = {}
        start = 0
        for item in state.get("observation_spec", {}).get("proprio_fields", []):
            if not isinstance(item, dict) or not item.get("size") or state.get("proprio") is None:
                break
            end = start + item["size"]
            measured[item["name"]] = state["proprio"][start:end]
            start = end
        self.neutral = np.zeros(spec["dim"])
        for field in spec["fields"]:
            key = field["name"]
            if key in fields:
                value = field.get("neutral")
                if value is None:
                    value = state["robot_state"].get(key, measured.get(key, 0.0))
                self.neutral[fields[key]] = value
        self.neutral = np.clip(self.neutral, self.low, self.high)

    def measured(self, name):
        return self.state["robot_state"]["arms"][name]

    def opening(self, name, default):
        value = np.atleast_1d(self.measured(name)["gripper_position"])
        closed, span = self.endpoints[name]
        if value.shape != span.shape or not np.any(span):
            # Finger positions in metres have no calibrated width in the public spec.
            return default
        return float(np.clip((value - closed) @ span / (span @ span), 0, 1))

    def pose(self, name):
        return _tcp(self.measured(name), self.arms[name])

    def _row(self):
        row = self.neutral.copy()
        for name, (idx, g) in self.indices.items():
            if self.mode == "joint_abs":
                row[idx] = self.measured(name)["joint_positions"]
            closed, span = self.endpoints[name]
            row[g] = closed + self.grips[name] * span
        return row

    def _apply(self, row):
        self.state = self.client.step(np.clip(row, self.low, self.high).tolist())

    def _estimate(self, name):
        """Probe only the moving arm. Every finite difference is a real, counted step."""
        idx, _ = self.indices[name]
        base = self._row()
        origin = self.pose(name)
        joints, displacements = [], []
        for i in idx:
            probe = base.copy()
            probe[i] += 0.025 if self.high[i] - base[i] >= 0.025 else -0.025
            self._apply(probe)
            if self.state["done"]:
                return
            joints.append(self._row()[idx] - base[idx])
            displacements.append(_difference(self.pose(name), origin))
        self.jacobians[name] = np.linalg.lstsq(joints, displacements, rcond=0.01)[0].T

    def advance(self, commands):
        if set(commands) != set(self.arms):
            raise ValueError("Expected one command per arm")
        self.grips = {name: target.gripper for name, target in commands.items()}
        targets = {
            name: (np.array(target.pose.position), _rotation(target.pose.quaternion))
            for name, target in commands.items()
            if hasattr(target, "pose")
        }
        if self.mode == "joint_abs":
            for name, target in targets.items():
                if (
                    name not in self.jacobians
                    and np.linalg.norm(_difference(target, self.pose(name))) > 1e-5
                ):
                    self._estimate(name)
                    if self.state["done"]:
                        return
        row = self._row()
        before = {}
        for name, command in commands.items():
            idx, _ = self.indices[name]
            if name not in targets:
                if self.mode != "joint_abs":
                    raise ValueError("Joint targets require joint_abs")
                row[idx] = command.joints
                continue
            position, rotation = targets[name]
            current = self.pose(name)
            if self.mode == "pose_delta":
                # The controller acts at the EE, while the requested site may be offset.
                position = position - rotation.apply(self.arms[name]["tcp_offset"])
                ee = np.array(self.measured(name)["ee_pose"][:3])
                delta = _difference((position, rotation), (ee, current[1]))
                if self.frame == "base":
                    base = _rotation(self.state["robot_state"]["base_pose"][3:])
                    delta = base.inv().apply(delta.reshape(2, 3)).ravel()
                row[idx] = delta / self.scale[idx]
            elif name in self.jacobians:
                jac = self.jacobians[name]
                error = _difference(targets[name], current)
                delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.0025 * np.eye(6), error)
                before[name] = row[idx].copy(), current
                row[idx] += np.clip(delta, -0.15, 0.15)
        self._apply(row)
        # Broyden update from measured motion, without repeating the initial probes.
        for name, (joints, pose) in before.items():
            dq = np.asarray(self.measured(name)["joint_positions"]) - joints
            if dq @ dq > 1e-8:
                jac = self.jacobians[name]
                jac += np.outer(_difference(self.pose(name), pose) - jac @ dq, dq) / (dq @ dq)


class _Backend(_Controller):
    """Open-RUA EnvironmentBackend over a single checked-out Chamber session."""

    def __init__(self, client):
        from uni_robot_agent.services.environment import contracts as c

        super().__init__(client)
        self.description = c.EnvironmentDescription(
            arms=[
                c.ArmDescription(
                    name=name,
                    control_frame="tcp",
                    grasp_site_description="TCP",
                    rotation_radius_m=float(np.linalg.norm(spec["tcp_offset"])),
                    control=c.ArmControlCapabilities(commands=["pose"]),
                )
                for name, spec in self.arms.items()
            ],
            cameras=[c.CameraDescription(name=k) for k in self.state["cameras"]],
            control_frequency_hz=self.state["observation_spec"].get("control_hz")
            or self.state["info"].get("control_hz")
            or 1,
            max_episode_steps=self.state["max_steps"] or sys.maxsize,
            metadata={"scene_geometry": True},
        )

    def read_state(self):
        from uni_robot_agent.services.environment import contracts as c

        arms = {}
        for name in self.arms:
            pos, rot = self.pose(name)
            arms[name] = c.ArmState(
                control_pose=c.Pose(
                    position=pos.tolist(), quaternion=np.roll(rot.as_quat(), 1).tolist()
                ),
                joints=self.measured(name)["joint_positions"],
                gripper=self.opening(name, self.grips[name]),
                gripper_command=self.grips[name],
            )
        return c.EnvironmentState(
            arms=arms,
            state_version=self.state["snapshot_id"],
            native_steps=self.state["executed_steps"],
            ended=self.state["done"],
        )

    def capture(self, cameras=None, *, high_resolution=False):
        from PIL import Image
        from uni_robot_agent.services.environment.snapshots import CameraFrame, CapturedObservation

        decode_png = _session_client().decode_png
        snapshot = self.client.snapshot()
        frames = {}
        for image in self.client.render(inline=False):
            name = image["camera"]
            if cameras and name not in cameras:
                continue
            if not image["snapshot_id"] == snapshot["snapshot_id"] == self.state["snapshot_id"]:
                raise ValueError("Camera and depth belong to different steps")
            meta = snapshot["cameras_meta"][name]
            rgb = np.array(Image.open(io.BytesIO(decode_png(image["data_url"]))).convert("RGB"))
            frames[name] = CameraFrame(
                rgb, snapshot["depths"][name], np.array(meta["intrinsics"]), _optical_to_world(meta)
            )
        self.state = snapshot
        state = self.read_state()
        return CapturedObservation(
            "chamber",
            state.state_version,
            time.time(),
            state.model_dump(mode="json"),
            frames,
            terminated=state.ended,
        )

    def step_pose(self, command):
        from uni_robot_agent.services.environment.contracts import StepReceipt

        self.advance(command.arms)
        return StepReceipt(accepted=True, state=self.read_state())

    def finish(self, reason, status=None):
        if not self.client.state()["submitted"]:
            self.client.submit()
        return {"task_success": None, "reason": reason, "status": status}

    def close(self):
        pass


def get_integration_spec():
    from uni_robot_agent.integrations.gripper import DIRECT_TOOLS
    from uni_robot_agent.integrations.simulation import build_simulation_spec

    return build_simulation_spec("chamber", tool_profiles={"direct": DIRECT_TOOLS})


def _session_exit_code(result):
    # The SDK returns 1 when a budgeted turn ends without an agent finish call.
    # Chamber grades a submitted episode independently of agent completion.
    record = result.record
    if (
        result.exit_code == 1
        and record.get("accepted") is True
        and record.get("agent_stop_reason") == record.get("failure_category") == "max_turns"
        and not any(record.get(k) for k in ("retryable", "error", "storage_errors", "train_error"))
    ):
        return 0
    return result.exit_code


def _configure_codex(session_dir, multi_agent):
    if multi_agent:
        return
    # The pinned Open-RUA SDK sets CODEX_HOME here when run_agent starts.
    home = session_dir / ".codex"
    home.mkdir(exist_ok=True)
    (home / "config.toml").write_text("[features]\nmulti_agent = false\n", encoding="utf-8")


def _run_session(settings):
    from uni_robot_agent.artifacts.store import ArtifactStore
    from uni_robot_agent.config import AgentConfig, SessionConfig
    from uni_robot_agent.services.environment.contracts import EpisodeInfo
    from uni_robot_agent.services.environment.routes import build_router
    from uni_robot_agent.services.environment.service import EnvironmentService
    from uni_robot_agent.services.hosting import HttpServer, create_app
    from uni_robot_agent.session import Session

    # The pinned loader imports integrations from this namespace.
    sys.modules["uni_robot_agent.integrations.chamber"] = sys.modules[__name__]
    backend = _Backend(_session_client().connect())
    info = EpisodeInfo(
        episode_id=secrets.token_hex(16),
        task=backend.state["instruction"],
        integration="chamber",
        environment=backend.description,
        capabilities=["pose", "published_observations"],
    )
    service = EnvironmentService(backend, info, ArtifactStore(Path("sensors")))
    server = HttpServer(create_app(build_router(service)))
    try:
        service.initialize()
        server.start_background()
        multi_agent = settings.pop("codex_multi_agent", False)
        config = SessionConfig(
            integration="chamber",
            env_url=server.url,
            no_sam3=True,
            tool_profile="direct",
            tool_return_mode="immediate",
            episode_timeout_s=settings.pop("timeout"),
            agent=AgentConfig(**settings),
        )
        with Session(config) as session:
            if settings["agent_backend"] == "codex":
                _configure_codex(session.session_dir, multi_agent)
            # The upstream Codex turn counter excludes tool-only responses. The
            # host also counts model calls and requests a normal SDK shutdown.
            # Session.cancel() labels a cut as a user interruption; the pinned
            # Agent.cancel(reason) distinguishes a budget cut from transport failure.
            signal.signal(signal.SIGUSR1, lambda *_: session._agent.cancel("max_turns"))
            result = session.run_agent()
        if result.exit_code:
            print(str(result.record)[-2000:], file=sys.stderr)
        return _session_exit_code(result)
    finally:
        server.stop()
        service.close()


def _blocks(value):
    if isinstance(value, str):
        return [{"type": "text", "text": value}]
    return value or []


def _chat_parts(blocks):
    parts = []
    for block in _blocks(blocks):
        if block["type"] == "text":
            parts.append({"type": "text", "text": block["text"]})
        elif block["type"] == "image":
            src = block["source"]
            url = src.get("url") or f"data:{src['media_type']};base64,{src['data']}"
            parts.append({"type": "image_url", "image_url": {"url": url}})
        else:
            raise ValueError(f"Unsupported message block {block['type']}")
    if all(p["type"] == "text" for p in parts):
        return "\n".join(p["text"] for p in parts)
    return parts


def _messages_to_chat(body):
    messages = []
    if body.get("system"):
        messages.append({"role": "system", "content": _chat_parts(body["system"])})
    for message in body["messages"]:
        parts, calls = [], []
        for block in _blocks(message["content"]):
            match block["type"]:
                case "tool_use":
                    calls.append(
                        {
                            "id": block["id"],
                            "type": "function",
                            "function": {
                                "name": block["name"],
                                "arguments": json.dumps(block["input"]),
                            },
                        }
                    )
                case "tool_result":
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            "content": _chat_parts(block.get("content")),
                        }
                    )
                case "thinking" | "redacted_thinking":
                    continue
                case _:
                    parts.append(block)
        if parts or calls:
            out = {"role": message["role"], "content": _chat_parts(parts)}
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["input_schema"],
            },
        }
        for tool in body.get("tools", [])
    ]
    return {"messages": messages, "tools": tools}


def _anthropic_reply(body):
    choice = body["choices"][0]
    message = choice["message"]
    blocks = _blocks(message.get("content") or [])
    for call in message.get("tool_calls") or []:
        f = call["function"]
        blocks.append(
            {
                "type": "tool_use",
                "id": call["id"],
                "name": f["name"],
                "input": json.loads(f["arguments"]),
            }
        )
    usage = body.get("usage", {})
    return {
        "type": "message",
        "role": "assistant",
        "id": body["id"],
        "model": body["model"],
        "content": blocks,
        "stop_sequence": None,
        "stop_reason": {"length": "max_tokens", "tool_calls": "tool_use"}.get(
            choice["finish_reason"], "end_turn"
        ),
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


def _messages_stream(message):
    def event(kind, **data):
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n"

    yield event("message_start", message={**message, "content": [], "stop_reason": None})
    for i, block in enumerate(message["content"]):
        if block["type"] == "tool_use":
            start = {**block, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        else:
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        yield event("content_block_start", index=i, content_block=start)
        yield event("content_block_delta", index=i, delta=delta)
        yield event("content_block_stop", index=i)
    yield event(
        "message_delta",
        delta={"stop_reason": message["stop_reason"], "stop_sequence": None},
        usage=message["usage"],
    )
    yield event("message_stop")


def _camera_history(messages, initial, limit):
    """Direct has no initial RGB. Keep at least one exposure on each VLM forward."""
    from chamber.rollout.episode import bound_history_images

    # Qwen's template accepts just one system turn. Preserve all instructions.
    systems = [m["content"] for m in messages if m["role"] in ("system", "developer")]
    if systems:
        messages[:] = [{"role": "system", "content": "\n\n".join(systems)}] + [
            m for m in messages if m["role"] not in ("system", "developer")
        ]
    # The shared history helper considers only user messages. Tool outputs also
    # carry images, so restore their roles after applying the same window.
    history = [{**m, "role": "user"} for m in messages if m["role"] in ("user", "tool")]
    if not history:
        raise ValueError("Missing user input")
    first = history[0]
    first["content"] = [*_blocks(first["content"]), *initial]
    bound_history_images(history, max(1, limit))
    for m, h in zip((m for m in messages if m["role"] in ("user", "tool")), history, strict=True):
        m["content"] = h["content"]


def _transcript(messages):
    from chamber.rollout.harness import _strip_images

    for m in messages:
        content = _strip_images(m.get("content"))
        if calls := m.get("tool_calls"):
            content = [
                *_blocks(content),
                {"type": "text", "text": json.dumps(calls, ensure_ascii=False)},
            ]
        yield {"role": m["role"], "content": content}


def _record(episode, payload, choice):
    import jsonschema

    reply = choice["message"]
    episode.turns += 1
    episode.texts.append(reply.get("content") or "")
    episode.reasoning.append(reply.get("reasoning_content") or "")
    episode.messages = list(_transcript([*payload["messages"], reply]))
    # Only malformed, undeclared or truncated calls count towards format shaping.
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in payload.get("tools", [])}
    try:
        for call in reply.get("tool_calls") or []:
            f = call["function"]
            jsonschema.validate(json.loads(f["arguments"]), schemas[f["name"]])
    except (KeyError, ValueError, TypeError, jsonschema.ValidationError):
        episode.format_errors += 1
    else:
        episode.format_errors += int(choice["finish_reason"] == "length")


@contextlib.asynccontextmanager
async def _gateway(bridge, episode, cfg, base_url, api_key, model, cache_salt, startup=None):
    """Responses (including SSE) is converted by Open-RUA's own provider adapter."""
    from aiohttp import ClientTimeout, web

    from chamber.rollout.transport import _is_context_length, proxy_post, proxy_session

    token = secrets.token_urlsafe(32)
    initial = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + i["png_base64"]}}
        for i in (await asyncio.to_thread(bridge.render))["images"]
    ]
    limit = asyncio.Event()
    stopped = asyncio.Event()
    lock = asyncio.Lock()

    async def end_budget(reason):
        # The SDK cancels this request while the host drains the child. Never
        # fabricate a reply or send a partial tool call back to the agent.
        episode.stop_reason = reason
        limit.set()
        await stopped.wait()
        return web.Response(status=204)

    async with proxy_session(timeout=ClientTimeout(total=cfg.request_timeout_s)) as client:

        async def forward(request):
            if startup:
                startup.release(first_request=True)
            body = await request.json()
            anthropic = request.path.endswith("/messages")
            payload = _messages_to_chat(body) if anthropic else body
            _camera_history(payload["messages"], initial, cfg.max_history_images)
            payload.update(
                model=model, stream=False, max_tokens=cfg.max_tokens, temperature=cfg.temperature
            )
            for key in ("stream_options", "enable_thinking", "reasoning_effort"):
                payload.pop(key, None)
            if cache_salt is not None:
                payload["cache_salt"] = cache_salt
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            async with lock:
                if limit.is_set():
                    return web.Response(status=204)
                if episode.turns >= cfg.max_turns:
                    episode.messages = list(_transcript(payload["messages"]))
                    return await end_budget("max_turns")
                started = time.monotonic()
                try:
                    async with proxy_post(
                        client,
                        base_url.rstrip("/") + "/chat/completions",
                        headers=headers,
                        json=payload,
                        allow_redirects=False,
                    ) as response:
                        if response.status != 200:
                            episode.stop_reason = (
                                "context_length"
                                if _is_context_length(response.status, await response.text())
                                else "model_error"
                            )
                            limit.set()
                            raise web.HTTPBadGateway(text=f"Model returned HTTP {response.status}")
                        data = await response.json()
                    choice = data["choices"][0]
                    _record(episode, payload, choice)
                except web.HTTPException:
                    raise
                except Exception as exc:
                    episode.stop_reason = (
                        "callback_timeout" if isinstance(exc, TimeoutError) else "model_error"
                    )
                    limit.set()
                    raise web.HTTPBadGateway(text="Policy callback failed") from None
                finally:
                    if episode.timings_ms is None:
                        episode.timings_ms = {}
                    elapsed = (time.monotonic() - started) * 1000
                    episode.timings_ms["policy_http_ms"] = (
                        episode.timings_ms.get("policy_http_ms", 0) + elapsed
                    )
                if cfg.stop_on_length and choice["finish_reason"] == "length":
                    return await end_budget("max_tokens")
            if anthropic:
                data = _anthropic_reply(data)
                if body.get("stream"):
                    return web.Response(
                        text="".join(_messages_stream(data)), content_type="text/event-stream"
                    )
            return web.json_response(data)

        @web.middleware
        async def private_errors(request, handler):
            # aiohttp otherwise logs the request path (including the session token)
            # and exception text, which may contain the caller's model input.
            try:
                return await handler(request)
            except web.HTTPException:
                raise
            except Exception:
                raise web.HTTPInternalServerError(text="Gateway request failed") from None

        app = web.Application(client_max_size=64 << 20, middlewares=[private_errors])
        for path in ("chat/completions", "messages"):
            app.router.add_post(f"/{token}/v1/{path}", forward)
        runner = web.AppRunner(app, access_log=None, handler_cancellation=True, shutdown_timeout=1)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            yield f"http://127.0.0.1:{runner.addresses[0][1]}/{token}/v1", limit
        finally:
            stopped.set()
            await runner.cleanup()


@functools.lru_cache(maxsize=1)
def _temporary_cache():
    return tempfile.TemporaryDirectory(prefix="chamber-rua-")


def _install(runtime):
    """SDK wheels contain the pinned official Codex and Claude Code executables."""
    import fcntl

    from chamber.rollout.harness import CACHE_ENV, HarnessError

    with _CACHE_LOCK:
        cache = Path(os.getenv(CACHE_ENV) or _temporary_cache().name)
    root = cache.expanduser().resolve() / f"open-rua-{REVISION}"
    root.mkdir(parents=True, exist_ok=True)
    venv = root / "venv"
    python = venv / "bin/python"
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if not python.is_file():
                subprocess.run(["uv", "venv", "--python", sys.executable, venv], check=True)
            agent_installed = (venv / "bin/uni-robot-agent").is_file()
            # Older cached SDK installs may predate the controller's SciPy dependency.
            scipy_installed = any(venv.glob("lib/python*/site-packages/scipy/__init__.py"))
            if not agent_installed or not scipy_installed:
                subprocess.run(
                    [
                        "uv",
                        "pip",
                        "install",
                        "--python",
                        python,
                        *([] if agent_installed else [f"uni-robot-agent @ {ARCHIVE}"]),
                        "scipy>=1.12",
                    ],
                    check=True,
                )
            if runtime == "opencode" and not (root / "node_modules/.bin/opencode").is_file():
                subprocess.run(
                    [
                        "npm",
                        "install",
                        "--prefix",
                        root,
                        "--no-audit",
                        "--no-fund",
                        f"opencode-ai@{OPENCODE_VERSION}",
                    ],
                    check=True,
                )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise HarnessError(f"Cannot provision Open-RUA: {exc}") from exc
    return python


def _runtime(name):
    from chamber.rollout.harness import HarnessError

    if name in (None, "codex"):
        return "codex"
    if name in ("claude", "claude-code"):
        return "claude_code"
    if name == "opencode":
        return name
    raise HarnessError(f"Unsupported Open-RUA runtime: {name!r}")


async def _launch(
    python, runtime, workspace, bridge, cfg, episode, endpoint, model, limit, startup=None
):
    from chamber.rollout.harness import HarnessStart

    startup = startup or HarnessStart()
    from chamber.rollout.harness import LOG_TAIL_BYTES, HarnessError, _kill_group, _safe_host_env
    from chamber.rollout.session_bridge import install_client

    install_client(workspace)
    tmp = workspace / "tmp"
    tmp.mkdir()
    env = {
        **_safe_host_env(),
        **bridge.env(),
        "HOME": str(workspace),
        "TMPDIR": str(tmp),
        "PYTHONPATH": str(workspace),
        "CUDA_VISIBLE_DEVICES": "",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NO_PROXY": "127.0.0.1,localhost",
    }
    path = [str(python.parent), env.get("PATH", os.defpath)]
    if cfg.guard_host_processes:
        guard = workspace / ".guard"
        guard.mkdir()
        blocker = shutil.which("false", path=os.defpath)
        if not blocker:
            raise HarnessError("host process guard needs false")
        for name in ("pkill", "killall", "pgrep"):
            (guard / name).symlink_to(blocker)
        path.insert(0, str(guard))
    env["PATH"] = os.pathsep.join(path)
    settings = dict(
        agent_backend=runtime,
        model=model,
        provider_url=endpoint,
        api_key="episode",
        provider_profile="passthrough.messages"
        if runtime == "claude_code"
        else "aliyun.chat_completions",
        reasoning_effort="none",
        max_turns=cfg.max_turns,
        provider_retries=0,
        timeout=max(1, int(cfg.episode_timeout_s)),
        provider_timeout_s=max(1, int(cfg.request_timeout_s)),
    )
    if runtime == "codex":
        settings.update(
            codex_web_search="disabled",
            agent_python=str(python),
            codex_multi_agent=cfg.codex_multi_agent,
        )
    if runtime == "opencode":
        settings.update(
            opencode_binary=str(python.parents[2] / "node_modules/.bin/opencode"),
            opencode_version=OPENCODE_VERSION,
        )
    log = workspace / "agent.log"
    env["CHAMBER_RUA_SETTINGS"] = json.dumps(settings)
    with log.open("wb") as stream:
        proc = await startup.spawn(
            episode,
            python,
            Path(__file__).resolve(),
            cwd=workspace,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        wait = asyncio.create_task(proc.wait())
        limited = asyncio.create_task(limit.wait())
        try:
            done, _ = await asyncio.wait(
                (wait, limited), timeout=cfg.episode_timeout_s, return_when=asyncio.FIRST_COMPLETED
            )
            if not done:
                episode.stop_reason = "agent_timeout"
        finally:
            startup.release()
            limited.cancel()
            try:
                if proc.returncode is None:
                    # Let OpenCode's manager terminate its separate session.
                    with contextlib.suppress(TimeoutError, ProcessLookupError):
                        budget = episode.stop_reason in ("max_turns", "max_tokens")
                        proc.send_signal(signal.SIGUSR1 if budget else signal.SIGINT)
                        await asyncio.wait_for(asyncio.shield(wait), 6)
            finally:
                # A disconnect can arrive during the graceful shutdown above.
                _kill_group(proc)
                episode.harness_exit_code = await asyncio.shield(wait)
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - LOG_TAIL_BYTES))
        tail = stream.read().decode(errors="replace")
        episode.harness_log = tail.replace(bridge.token, "***").replace(endpoint, "***")


async def run_open_rua_episode(
    worker, request, *, cfg, base_url, api_key, model, cache_salt=None, start_limiter=None
):
    from chamber.rollout.chamber_session import connect
    from chamber.rollout.episode import EpisodeResult
    from chamber.rollout.harness import (
        HarnessCallbackTimeoutError,
        HarnessError,
        HarnessExitError,
        HarnessModelError,
        HarnessStart,
        _now,
    )
    from chamber.rollout.harnesses.session import finish_session
    from chamber.rollout.session_bridge import WarmWorldBridge, agent_options
    from chamber.rollout.wire import WorkerCallError, WorkerCrashedError

    install_start = time.monotonic()
    runtime = _runtime(cfg.harness_runtime)
    python = await asyncio.to_thread(_install, runtime)
    install_sec = time.monotonic() - install_start
    episode = EpisodeResult(started_at=_now())
    start = time.monotonic()
    try:
        obs = await worker.reset(request.seed, agent_options(request.physical_options))
    except WorkerCallError as exc:
        raise WorkerCrashedError(f"reset failed: {exc}") from exc
    episode.reset_sec = time.monotonic() - start
    episode.reset_done_at = _now()
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="chamber-rua-episode-") as tmp:
        workspace = Path(tmp).resolve()
        episode.workspace = str(workspace)
        async with WarmWorldBridge(
            worker,
            seed=request.seed,
            observation=obs,
            workspace=workspace,
            options=agent_options(request.physical_options),
        ) as bridge:
            startup = HarnessStart(start_limiter)
            async with _gateway(
                bridge, episode, cfg, base_url, api_key, model, cache_salt, startup
            ) as route:
                endpoint, limit = route
                episode.timings_ms = {
                    "harness_ready_ms": (install_sec + time.monotonic() - start) * 1000
                }
                await _launch(
                    python,
                    runtime,
                    workspace,
                    bridge,
                    cfg,
                    episode,
                    endpoint,
                    model,
                    limit,
                    startup,
                )
                cleanup_start = time.monotonic()
            if bridge.crash is None and bridge.submitted is None:
                await asyncio.to_thread(connect(bridge.url, bridge.token).submit)
    episode.timings_ms["cleanup_ms"] = (time.monotonic() - cleanup_start) * 1000
    if isinstance(bridge.crash, WorkerCallError):
        raise bridge.crash
    if bridge.crash:
        raise WorkerCrashedError(str(bridge.crash)) from bridge.crash
    if episode.stop_reason == "callback_timeout":
        raise HarnessCallbackTimeoutError("Open-RUA callback timed out", episode)
    if episode.stop_reason == "model_error":
        raise HarnessModelError("Open-RUA model request failed", episode)
    # Only the gateway or host timer may justify interrupting a running child.
    # Reaching the last turn alone cannot explain a non-zero exit.
    host_stop = episode.stop_reason in (
        "max_turns",
        "max_tokens",
        "agent_timeout",
        "context_length",
    )
    if episode.harness_exit_code not in (None, 0) and not host_stop:
        episode.stop_reason = "harness_crash"
    elif episode.stop_reason == "complete" and episode.turns >= cfg.max_turns:
        episode.stop_reason = "max_turns"
    if episode.stop_reason == "harness_crash":
        message = f"Open-RUA exited unexpectedly (exit code {episode.harness_exit_code})"
        if not episode.turns:
            raise HarnessExitError(message, episode)
        try:
            await finish_session(episode, bridge, worker, cfg, start)
        except Exception as exc:
            raise HarnessExitError(message, episode) from exc
        raise HarnessExitError(message, episode, verified=True)
    if not episode.turns and episode.stop_reason not in ("context_length", "agent_timeout"):
        raise HarnessError("Open-RUA produced no model calls")
    return await finish_session(episode, bridge, worker, cfg, start)


if __name__ == "__main__":
    sys.exit(_run_session(json.loads(os.environ.pop("CHAMBER_RUA_SETTINGS"))))
