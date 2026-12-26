"""`PolicyServerAgent`: a host-side Harbor agent driving a Chamber world with a VLA/WAM policy.

Mode 1 ("policy as a service"): the policy runs outside the trial sandbox and
is reached from the Harbor host process over HTTP or OpenPI's WebSocket
protocol (`chamber.agents.policy_client`). The sandbox stays `no-network`;
the policy URL and API key never enter it.

Per action chunk the agent makes exactly one `environment.exec()`: a tiny
stdlib bridge (`python3 -S`, raw-socket HTTP, no Chamber import) POSTs the chunk's world
`Action`s to `127.0.0.1:$CHAMBER_WORLD_PORT/act` and prints the resulting
`Observation` from the same `act` response (1 chunk = 1 exec). `PolicyIO`
(`chamber.agents.policy_io`) maps observations to the policy's inputs and
its action chunks back to the world's action space.

`chamber run --agent policy` runs it on the `policy` track: the world only
accepts the track's allowlisted tools and signs `track = "policy"` into the
episode record.

Mode 2 (`chamber run --policy-model ...` / `--policy-serve-cmd ...`): the CLI
starts one `ManagedPolicyHost` per job (`chamber.agents.policy_host`) and runs
this agent with `policy_managed=True`; the agent then reads the server's
per-job bearer token from the host's in-process registry, so the token is in
neither the job config nor any sandbox.

WAM (world-action models): predicted frames / rollouts a policy server returns
are saved under the trial's agent logs (`policy_trajectory.json`,
`policy_frames/*.png`) with `graded: false, trusted: false`. They are a
visualization only and never used for scoring.
"""

import json
import shlex
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from chamber.agents.policy_client import (
    PolicyClient,
    PolicyClientError,
    PolicyRequest,
    decode_frame,
    make_policy_client,
)
from chamber.agents.policy_io import PolicyIO, PolicyIOError, get_policy_io
from chamber.sdk.world import DEFAULT_WORLD_PORT, Action, Observation, WorldSpec

AGENT_NAME = "chamber-policy"
AGENT_VERSION = "0.1.0"
TRAJECTORY_NAME = "policy_trajectory.json"
FRAMES_DIR = "policy_frames"
BRIDGE_MARK = "CHAMBER_BRIDGE"
HEREDOC = "CHAMBER_POLICY_EOF"
WAM_NOTE = "visualization only, never used for scoring"

# Runs inside the sandbox: `python3 -S` (no site-packages) and only `json` / `socket` / `sys` /
# `time` imports. A raw HTTP/1.1 request skips `urllib` / `http.client`, whose imports (email,
# ssl) alone cost ~30-40 ms per exec; see docs/benchmarks.md.
BRIDGE_SCRIPT = r"""
import json, socket, sys, time
req = json.loads(sys.stdin.read())
port, timeout = req["port"], req.get("timeout", 300)
status, body, done, t0 = 0, b"null", 0, time.perf_counter()
for call in req["calls"]:
    data = b"" if call.get("body") is None else json.dumps(call["body"]).encode()
    head = "%s %s HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n" \
        "Content-Length: %d\r\nConnection: close\r\n\r\n" % (
            "GET" if call.get("body") is None else "POST", call["path"], len(data))
    try:
        s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.sendall(head.encode() + data)
        parts = []
        while True:
            chunk = s.recv(1 << 20)
            if not chunk:
                break
            parts.append(chunk)
        s.close()
        raw = b"".join(parts)
        header, _, body = raw.partition(b"\r\n\r\n")
        status = int(header.split(b" ", 2)[1])
    except (OSError, ValueError, IndexError) as exc:
        status, body = 599, json.dumps({"error": "bridge: %s" % exc}).encode()
    if status >= 300:
        break
    done += 1
ms = (time.perf_counter() - t0) * 1000
sys.stdout.write("%s %d %d %.3f\n" % (sys.argv[1], status, done, ms))
sys.stdout.write(body.decode())
"""


class BridgeError(RuntimeError):
    def __init__(self, status: int, payload: Any, message: str) -> None:
        super().__init__(f"[{status}] {message}")
        self.status = status
        self.payload = payload


def bridge_command(port: int, calls: list[dict[str, Any]], timeout_sec: int) -> str:
    payload = json.dumps({"port": port, "calls": calls, "timeout": timeout_sec})
    return (
        f"python3 -S -c {shlex.quote(BRIDGE_SCRIPT)} {BRIDGE_MARK} <<'{HEREDOC}'\n"
        f"{payload}\n{HEREDOC}"
    )


def parse_bridge_output(stdout: str) -> tuple[int, int, float, Any]:
    """`(status, n_calls_done, world_ms, payload)` from the bridge's stdout."""
    head, _, body = (stdout or "").partition("\n")
    parts = head.split()
    if len(parts) != 4 or parts[0] != BRIDGE_MARK:
        raise BridgeError(0, None, f"bad bridge output: {(stdout or '')[:300]!r}")
    try:
        payload = json.loads(body) if body.strip() else None
    except json.JSONDecodeError:
        payload = {"error": body[:500]}
    return int(parts[1]), int(parts[2]), float(parts[3]), payload


def _error_text(payload: Any) -> str:
    if isinstance(payload, dict):
        return str(payload.get("error") or payload)
    return str(payload)


def _runtime_world(environment: BaseEnvironment) -> dict[str, Any]:
    """Host-side `RuntimeSpec.world` of the task (action_space, port), if it is a Chamber task."""
    spec = getattr(environment, "runtime_spec", None)
    if spec is None:
        env_dir = getattr(environment, "environment_dir", None)
        if env_dir is None:
            return {}
        try:
            from chamber.format.build import load_runtime_spec

            spec, _ = load_runtime_spec(Path(env_dir).resolve().parent)
        except Exception:  # noqa: BLE001 - not a built Chamber task
            return {}
    world = getattr(spec, "world", None)
    return world.model_dump(mode="json") if world is not None else {}


class PolicyServerAgent(BaseAgent):
    """Closed-loop policy agent for `kind = "world"` Chamber tasks (host side)."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *args: Any,
        policy_url: str | None = None,
        policy_protocol: str = "http",
        policy_family: str = "raw",
        policy_api_key_env: str | None = None,
        policy_timeout_sec: float = 120.0,
        policy_client_kwargs: dict[str, Any] | None = None,
        chunk_size: int | None = None,
        max_chunks: int = 100,
        action_space: str | None = None,
        proprio_layout: str | None = None,
        cameras: list[str] | None = None,
        io_kwargs: dict[str, Any] | None = None,
        prompt_source: str = "world",
        world_port: int | None = None,
        exec_timeout_sec: int = 300,
        save_predicted_frames: bool = True,
        client: PolicyClient | None = None,
        policy_managed: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir, model_name, *args, **kwargs)
        if client is None and not policy_url:
            raise ValueError("PolicyServerAgent needs policy_url (or a client)")
        if max_chunks < 1:
            raise ValueError("max_chunks must be >= 1")
        if chunk_size is not None and chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if prompt_source not in {"world", "instruction"}:
            raise ValueError("prompt_source must be 'world' (WorldSpec.task_text) or 'instruction'")
        self.policy_url = policy_url
        self.policy_protocol = policy_protocol
        self.policy_family = policy_family
        self.policy_api_key_env = policy_api_key_env
        self.chunk_size = chunk_size
        self.max_chunks = int(max_chunks)
        self.action_space = action_space
        self.proprio_layout = proprio_layout
        self.cameras = cameras
        self.io_kwargs = dict(io_kwargs or {})
        self.prompt_source = prompt_source
        self.world_port = world_port
        self.exec_timeout_sec = int(exec_timeout_sec)
        self.save_predicted_frames = bool(save_predicted_frames)
        self.policy_managed = bool(policy_managed)
        self._client = client
        self._client_kwargs = {"timeout_sec": policy_timeout_sec, **(policy_client_kwargs or {})}
        if policy_api_key_env:
            self._client_kwargs["api_key_env"] = policy_api_key_env
        self.trajectory: dict[str, Any] = {}
        self.n_execs = 0

    @staticmethod
    def name() -> str:
        return AGENT_NAME

    def version(self) -> str | None:
        return AGENT_VERSION

    @property
    def client(self) -> PolicyClient:
        if self._client is None:
            assert self.policy_url is not None
            kwargs = dict(self._client_kwargs)
            if self.policy_managed:
                from chamber.agents.policy_host import managed_token

                token = managed_token(self.policy_url)
                if token is None:
                    raise PolicyClientError(
                        f"no managed policy server is running at {self.policy_url} in this process"
                    )
                kwargs["api_key"] = token
                if self.policy_protocol == "http" and self.policy_url.endswith("/act"):
                    kwargs.setdefault("reset_url", self.policy_url[: -len("/act")] + "/reset")
            self._client = make_policy_client(self.policy_protocol, self.policy_url, **kwargs)
        return self._client

    async def setup(self, environment: BaseEnvironment) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        _ = self.client  # Fail fast on a bad protocol / URL / missing API key.

    # ------------------------------------------------------------------ world bridge

    async def _bridge(
        self, environment: BaseEnvironment, port: int, calls: list[dict[str, Any]]
    ) -> tuple[Any, dict[str, float]]:
        started = time.perf_counter()
        result = await environment.exec(
            bridge_command(port, calls, self.exec_timeout_sec),
            timeout_sec=self.exec_timeout_sec + 30,
        )
        exec_ms = (time.perf_counter() - started) * 1000
        self.n_execs += 1
        if result.return_code != 0:
            raise BridgeError(
                0,
                None,
                f"bridge exec failed rc={result.return_code}: "
                f"{(result.stderr or result.stdout or '')[-500:]}",
            )
        status, done, world_ms, payload = parse_bridge_output(result.stdout or "")
        timing = {"exec_ms": round(exec_ms, 3), "world_ms": round(world_ms, 3)}
        if status >= 300:
            raise BridgeError(status, payload, f"{calls[done]['path']}: {_error_text(payload)}")
        return payload, timing

    # ------------------------------------------------------------------ WAM

    def _save_wam(self, chunk_index: int, response: Any) -> dict[str, Any] | None:
        if not response.predicted_frames and response.predicted_rollout is None:
            return None
        entry: dict[str, Any] = {
            "chunk_index": chunk_index,
            "graded": False,
            "trusted": False,
            "note": WAM_NOTE,
            "n_predicted_frames": len(response.predicted_frames),
            "frames": [],
            "predicted_rollout": response.predicted_rollout,
        }
        if self.save_predicted_frames:
            out = self.logs_dir / FRAMES_DIR
            for i, frame in enumerate(response.predicted_frames):
                try:
                    raw = decode_frame(frame)
                except PolicyClientError as exc:
                    entry["frames"].append({"index": i, "error": str(exc)})
                    continue
                out.mkdir(parents=True, exist_ok=True)
                rel = f"{FRAMES_DIR}/chunk_{chunk_index:04d}_frame_{i:03d}.png"
                (self.logs_dir / rel).write_bytes(raw)
                entry["frames"].append({"index": i, "path": rel, "bytes": len(raw)})
        return entry

    def _write_trajectory(self) -> Path:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        path = self.logs_dir / TRAJECTORY_NAME
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.trajectory, indent=2, default=str) + "\n")
        tmp.replace(path)
        return path

    # ------------------------------------------------------------------ loop

    def _make_io(self, action_space: str) -> PolicyIO:
        kwargs = dict(self.io_kwargs)
        if self.cameras is not None:
            kwargs["cameras"] = self.cameras
        return get_policy_io(action_space, self.policy_family, **kwargs)

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        started = time.monotonic()
        world_rt = _runtime_world(environment)
        action_space = self.action_space or world_rt.get("action_space")
        proprio_layout = self.proprio_layout or world_rt.get("proprio_layout")
        port = int(self.world_port or world_rt.get("world_port") or DEFAULT_WORLD_PORT)
        self.trajectory = t = {
            "agent": {"name": AGENT_NAME, "version": AGENT_VERSION},
            "mode": "policy_server",
            "policy": {
                "protocol": self.policy_protocol,
                "url": self.policy_url,  # The URL is host-side config; no secret in it.
                "family": self.policy_family,
                "api_key_env": self.policy_api_key_env,
                "managed": self.policy_managed,
            },
            "action_space": action_space,
            "proprio_layout": proprio_layout,
            "world_port": port,
            "config": {"chunk_size": self.chunk_size, "max_chunks": self.max_chunks},
            "world_spec": None,
            "chunks": [],
            "wam": {"graded": False, "trusted": False, "note": WAM_NOTE, "chunks": []},
            "stop_reason": None,
            "error": None,
            "finish": None,
            "totals": {"chunks": 0, "control_steps": 0, "policy_ms": 0.0, "exec_ms": 0.0},
        }
        client: PolicyClient | None = None
        try:
            if not action_space:
                raise PolicyIOError(
                    "no action_space: set [metadata.chamber.world].action_space (format "
                    "chamber/0.2) or pass --ak action_space=..."
                )
            io = self._make_io(action_space)
            cameras = io.observe_cameras()
            spec_payload, _ = await self._bridge(environment, port, [{"path": "/spec"}])
            spec = WorldSpec.model_validate(spec_payload)
            payload, _ = await self._bridge(
                environment, port, [{"path": "/observe", "body": {"cameras": cameras}}]
            )
            obs = Observation.model_validate(payload)
            t["world_spec"] = {
                "world_id": spec.world_id,
                "max_steps": spec.max_steps,
                "action_schema": spec.action_schema,
                "tools": [tool.name for tool in spec.tools],
                "cameras": [c.name for c in spec.cameras],
            }
            prompt = spec.task_text if self.prompt_source == "world" else instruction.strip()
            t["prompt"] = prompt
            client = self.client
            await client.reset()
            for index in range(self.max_chunks):
                if obs.done:
                    t["stop_reason"] = "world_done"
                    break
                request = PolicyRequest(
                    observation=io.encode(obs, prompt),
                    instruction=prompt,
                    action_space=action_space,
                    policy_family=self.policy_family,
                    proprio_layout=proprio_layout,
                    chunk_index=index,
                    step=obs.step,
                )
                response = await client.infer(request)
                chunk = io.decode(response.actions, spec)
                if self.chunk_size is not None:
                    chunk = chunk[: self.chunk_size]
                record: dict[str, Any] = {
                    "chunk_index": index,
                    "step_before": obs.step,
                    "n_actions": len(chunk),
                    "policy_ms": round(response.latency_ms, 3),
                    "policy_metadata": response.metadata,
                }
                t["chunks"].append(record)
                wam = self._save_wam(index, response)
                if wam is not None:
                    t["wam"]["chunks"].append(wam)
                if not chunk:
                    t["stop_reason"] = "empty_chunk"
                    break
                actions: list[Action] = io.world_actions(chunk, cameras)
                # cameras=None (all) is dropped; cameras=[] (none) is kept.
                calls = [
                    {"path": "/act", "body": a.model_dump(mode="json", exclude_none=True)}
                    for a in actions
                ]
                try:
                    payload, timing = await self._bridge(environment, port, calls)
                except BridgeError as exc:
                    record["error"] = str(exc)
                    if exc.status == 403:
                        t["stop_reason"] = "tool_not_allowed"
                    elif exc.status == 409:
                        t["stop_reason"] = "world_rejected"
                    else:
                        raise
                    t["error"] = str(exc)
                    break
                obs = Observation.model_validate(payload)
                record |= timing | {"step_after": obs.step}
                t["totals"]["chunks"] += 1
                t["totals"]["control_steps"] = obs.step
                t["totals"]["policy_ms"] += response.latency_ms
                t["totals"]["exec_ms"] += timing["exec_ms"]
            else:
                t["stop_reason"] = "max_chunks"
        except Exception as exc:
            t["error"] = f"{type(exc).__name__}: {exc}"
            t["stop_reason"] = t["stop_reason"] or "error"
            raise
        finally:
            try:
                finish, _ = await self._bridge(environment, port, [{"path": "/finish", "body": {}}])
                t["finish"] = finish
            except Exception as exc:  # noqa: BLE001 - record and keep the original error
                t["finish"] = {"error": f"{type(exc).__name__}: {exc}"}
            finally:
                if client is not None:
                    await client.close()
                self._finalize(t, context, started)

    def _finalize(self, t: dict[str, Any], context: AgentContext, started: float) -> None:
        totals = t["totals"]
        n = max(totals["chunks"], 1)
        totals["policy_ms"] = round(totals["policy_ms"], 3)
        totals["exec_ms"] = round(totals["exec_ms"], 3)
        totals["mean_exec_ms_per_chunk"] = round(totals["exec_ms"] / n, 3)
        totals["mean_policy_ms_per_chunk"] = round(totals["policy_ms"] / n, 3)
        totals["n_execs"] = self.n_execs
        t["wall_time_s"] = round(time.monotonic() - started, 3)
        path = self._write_trajectory()
        context.metadata = {
            **(context.metadata or {}),
            "agent": AGENT_NAME,
            "policy_protocol": self.policy_protocol,
            "policy_family": self.policy_family,
            "action_space": t["action_space"],
            "chunks": totals["chunks"],
            "control_steps": totals["control_steps"],
            "mean_exec_ms_per_chunk": totals["mean_exec_ms_per_chunk"],
            "stop_reason": t["stop_reason"],
            "wam_chunks": len(t["wam"]["chunks"]),
            "trajectory_path": str(path),
        }


__all__ = [
    "AGENT_NAME",
    "BRIDGE_SCRIPT",
    "TRAJECTORY_NAME",
    "BridgeError",
    "PolicyServerAgent",
    "bridge_command",
    "parse_bridge_output",
]
