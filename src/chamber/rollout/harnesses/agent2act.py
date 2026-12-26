"""Agent2Act in an episode process with an isolated CoRobot socket.

The model transport is a pipe to the host. Only the host owns the API key and
the world verifier. No policy dependencies are imported on the direct path.
"""

import asyncio
import base64
import fcntl
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

_REV = "ae14ebbae2ddaef81ad304ae8ec702c56c105a95"
_REPO = "https://github.com/AgibotTech/genie_sim.git"
_SIDES = ("left", "right")


def _provision(workspace):
    if root := os.getenv("CHAMBER_AGENT2ACT_ROOT"):
        return Path(root).resolve(strict=True), sys.executable
    cache = Path(os.environ.get("CHAMBER_HARNESS_CACHE_DIR") or workspace).expanduser().resolve()
    cache.mkdir(exist_ok=True, parents=True)
    dest = cache / f"agent2act-{_REV}-py{sys.version_info.minor}"
    with (cache / ".agent2act.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        python = dest / "venv/bin/python"
        if not (dest / "ready").exists():
            dest.mkdir(exist_ok=True)
            repo = dest / "repo"

            def run(*cmd):
                subprocess.run(cmd, cwd=dest, check=True, timeout=600, stdout=subprocess.DEVNULL)

            run("git", "init", "-q", str(repo))
            run("git", "-C", str(repo), "sparse-checkout", "set", "source/agent2act")
            run("git", "-C", str(repo), "fetch", "--depth=1", _REPO, _REV)
            run("git", "-C", str(repo), "checkout", "--detach", _REV)
            package = repo / "source/agent2act"
            if uv := shutil.which("uv"):
                run(uv, "venv", "--allow-existing", "--python", sys.executable, str(dest / "venv"))
                run(uv, "pip", "install", "--python", str(python), str(package), "numpy")
            else:
                run(sys.executable, "-m", "venv", str(dest / "venv"))
                run(str(python), "-m", "pip", "install", str(package), "numpy")
            (dest / "ready").touch()
    return dest / "repo/source/agent2act", str(python)


def _check(state):
    from chamber.rollout.harness import HarnessError

    arms = (state.get("robot_spec") or {}).get("arms", {})
    if set(arms) != set(_SIDES) or not all(arms[s].get("gripper") for s in _SIDES):
        raise HarnessError("Agent2Act requires a dual-arm world with left and right grippers")
    spec = state.get("action_spec") or {}
    sizes = {f["name"]: f["size"] for f in spec.get("fields", [])}
    if spec.get("control_mode") != "joint_abs" or not all(
        sizes.get(f"{s}_arm") == arms[s].get("dof") and sizes.get(f"{s}_gripper") == 1
        for s in _SIDES
    ):
        raise HarnessError("Agent2Act requires absolute arm joints and one gripper target per side")
    measured = (state.get("robot_state") or {}).get("arms", {})
    if set(measured) != set(_SIDES) or any(
        len(measured[s].get("ee_pose", [])) != 7 for s in _SIDES
    ):
        raise HarnessError("Agent2Act requires two measured arm states")
    if not os.getenv("CHAMBER_AGENT2ACT_RECIPE") and (
        state["robot_spec"].get("model", "").lower() != "g2_omnipicker"
    ):
        raise HarnessError("Set CHAMBER_AGENT2ACT_RECIPE to the dual-arm world's URDF recipe")


def _groups(state):
    values = state["proprio"]
    groups = {}
    offset = 0
    for f in state["action_spec"]["fields"]:
        groups[f["name"]] = values[offset : offset + f["size"]]
        offset += f["size"]
    if len(values) != offset:
        raise ValueError("expected proprio in action-field order")
    return groups


def _request(session, robot_type):
    import numpy as np
    from PIL import Image

    state = session.snapshot()
    groups = _groups(state)
    robot = state["robot_state"]
    images = {}
    aliases = {
        "left_hand": "hand_left",
        "right_hand": "hand_right",
        "head_camera": "head",
        "left_camera": "hand_left",
        "right_camera": "hand_right",
    }
    for frame in session.render(inline=False):
        if frame["snapshot_id"] != state["snapshot_id"]:
            raise ValueError("camera and proprio snapshots do not match")
        name = frame["camera"]
        key = aliases.get(name, name)
        jpeg = io.BytesIO()
        with Image.open(io.BytesIO(base64.b64decode(frame["data_url"].split(",")[1]))) as image:
            image.convert("RGB").save(jpeg, format="JPEG", quality=90)
        images[key] = {"encoding": "JPEG", "image_data": jpeg.getvalue()}
        if name in state["depths"]:
            depth = np.asarray(state["depths"][name])
            mm = np.clip(np.nan_to_num(depth) * 1000, 0, 65535).astype("<u2")
            images[key + "_depth"] = {
                "encoding": "RAW_UINT16",
                "image_data": mm.tobytes(),
                "height": mm.shape[0],
                "width": mm.shape[1],
            }

    def transform(pose):
        x, y, z, w = np.roll(pose[3:], -1)
        q = np.array([x, y, z])
        m = np.eye(4)
        m[:3, :3] = (
            (2 * w * w - 1) * np.eye(3)
            + 2 * np.outer(q, q)
            + 2 * w * np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        )
        m[:3, 3] = pose[:3]
        return m

    base = robot.get("base_pose")
    poses = {}
    for side in _SIDES:
        pose = robot["arms"][side]["ee_pose"]
        xyz = pose[:3]
        quat = np.roll(pose[3:], -1)
        if base is not None:
            xyz = (np.linalg.inv(transform(base)) @ [*xyz, 1])[:3].tolist()
            x, y, z, w = np.roll(base[3:], -1)
            v = -np.array([x, y, z])
            quat = np.r_[
                w * quat[:3] + quat[3] * v + np.cross(v, quat[:3]), w * quat[3] - v @ quat[:3]
            ]
        poses[side + "_arm"] = {"position": xyz, "orientation": quat.tolist()}
    states = {
        "arm_joint_states": groups["left_arm"] + groups["right_arm"],
        "gripper_states": groups["left_gripper"] + groups["right_gripper"],
        "waist_joint_states": groups.get("waist", []),
        "head_joint_states": groups.get("head", []),
        "end_pose": {"base_link": poses},
    }
    return {
        "method": "infer",
        "params": {
            "robot_type": robot_type,
            "states": states,
            "images": images,
            "prompt": state["instruction"],
            "episode_done": False,
        },
    }


def _actions(result, state):
    groups = _groups(state)
    if any(result[s + "_arm"]["kind"] != "JOINT_ABS" for s in _SIDES):
        raise ValueError("CoRobot must return JOINT_ABS for the negotiated action space")
    columns = {}
    for side in _SIDES:
        columns[side + "_arm"] = result[side + "_arm"]["values"]
        columns[side + "_gripper"] = result[side + "_effector"]
    if "waist" in result:
        columns["waist"] = result["waist"]["values"]
    count = len(columns["left_arm"])
    if not count or any(len(rows) != count for rows in columns.values()):
        raise ValueError("inconsistent CoRobot chunk length")
    actions = []
    for i in range(count):
        row = []
        for key, current in groups.items():
            values = columns[key][i] if key in columns else current
            if len(values) != len(current):
                raise ValueError(f"wrong {key} width")
            row.extend(values)
        actions.append(row)
    return actions


def _client():
    """Only the isolated agent interpreter executes this function."""
    options = json.loads(sys.stdin.readline())
    root = Path(options["root"])
    sys.path.insert(0, str(root / "src"))
    import msgpack
    from agent2act.adapters.planners.chat_completions import ChatCompletionsPlanner
    from agent2act.bootstrap import build_session, default_registry
    from agent2act.service.server import create_server
    from websockets.sync.client import connect

    from chamber.rollout.chamber_session import connect as world

    session = world()
    state = session.state()
    cfg = json.loads(Path(options["recipe"]).read_text())
    for block in ("motion_backend", "simulator_codec"):
        for key in ("path", "subtree_path"):
            if key in cfg[block]:
                cfg[block][key] = str(root / cfg[block][key])
    robot = cfg["robot"]
    if any(len(robot[s + "_joints"]) != state["robot_spec"]["arms"][s]["dof"] for s in _SIDES):
        raise ValueError("Agent2Act URDF recipe does not match the world's joint counts")
    cfg["ranked_motion_candidates"] = False
    cfg["execution"].update(
        execute_steps=options["chunk"], max_replans=0, terminal_on_planning_exhaustion=False
    )
    cfg["planner"] = {
        "type": "episode",
        "model": options["model"],
        "max_retries": 0,
        "use_gripper_center": bool(cfg.get("embodiment")),
        "use_depth": True,
        "max_output_tokens": options["tokens"],
        "history_frames": 0,
        "image_max_side": 448,
        "json_mode": True,
    }
    registry = default_registry()
    turns = 0

    def post(body):
        nonlocal turns
        if turns >= options["turns"]:
            raise ValueError("model call budget exhausted")
        turns += 1
        print(json.dumps({"request": body}), flush=True)
        return json.loads(sys.stdin.readline())

    registry.planners.register("episode", lambda opts: ChatCompletionsPlanner(post=post, **opts))
    with create_server(
        lambda: build_session(cfg, registry=registry), host="127.0.0.1", port=0, max_connections=1
    ) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
        with connect(url, proxy=None, compression=None, max_size=32 << 20) as socket:
            while turns < options["turns"] and not state["done"]:
                before = turns
                socket.send(
                    msgpack.packb(_request(session, robot["robot_type"]), use_bin_type=True)
                )
                reply = msgpack.unpackb(socket.recv(), raw=False)
                if "error" in reply:
                    if before == turns:
                        raise ValueError(reply["error"])
                    print(json.dumps({"invalid": str(reply["error"])[:500]}), flush=True)
                    continue
                if before == turns:
                    raise ValueError("Agent2Act did not call the episode planner")
                rows = _actions(reply["result"], state)
                state = session.step(rows[0]) if len(rows) == 1 else session.step_chunk(rows)
                if reply["result"].get("episode_done"):
                    break
    session.save_trajectory()


async def _run(
    bridge, episode, cfg, budget, base_url, api_key, model, cache_salt, start_limiter=None
):
    from chamber.rollout.harness import HarnessError, HarnessStart
    from chamber.rollout.protocol import PolicyError
    from chamber.rollout.transport import post_json

    workspace = bridge.workspace
    root, python = await asyncio.to_thread(_provision, workspace)
    recipe = os.environ.get("CHAMBER_AGENT2ACT_RECIPE") or root / "examples/g2_llm_recipe.json"
    options = {
        "root": str(root),
        "recipe": str(Path(recipe).resolve()),
        "model": model,
        "turns": budget,
        "tokens": cfg.max_tokens,
        "chunk": cfg.chunk,
    }
    env = dict(
        bridge.env(),
        HOME=str(workspace),
        TMPDIR=str(workspace),
        PATH=os.defpath,
        PYTHONPATH=str(Path(__file__).resolve().parents[3]),
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="",
    )
    with (workspace / "agent.log").open("wb") as log:
        startup = HarnessStart(start_limiter)
        proc = await startup.spawn(
            episode,
            python,
            str(Path(__file__).resolve()),
            cwd=workspace,
            env=env,
            stderr=log,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=64 << 20,
        )
        try:
            proc.stdin.write(json.dumps(options).encode() + b"\n")
            while line := await proc.stdout.readline():
                event = json.loads(line)
                if "invalid" in event:
                    episode.format_errors += 1
                    episode.harness_log += event["invalid"] + "\n"
                    continue
                if episode.turns >= budget:
                    raise HarnessError("Agent2Act exceeded the turn budget")
                body = event["request"]
                startup.release(first_request=True)
                body.update(model=model, temperature=cfg.temperature, max_tokens=cfg.max_tokens)
                if cache_salt is not None:
                    body["cache_salt"] = cache_salt
                headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                started = time.monotonic()
                try:
                    status, data = await post_json(
                        base_url.rstrip("/") + "/chat/completions",
                        body,
                        headers,
                        cfg.request_timeout_s,
                    )
                    if status != 200:
                        raise PolicyError(f"Agent2Act model request failed (HTTP {status})")
                    message = data["choices"][0]["message"]
                except (TimeoutError, PolicyError):
                    raise
                except Exception:
                    raise PolicyError("Agent2Act callback failed") from None
                finally:
                    if episode.timings_ms is None:
                        episode.timings_ms = {}
                    elapsed = (time.monotonic() - started) * 1000
                    episode.timings_ms["policy_http_ms"] = (
                        episode.timings_ms.get("policy_http_ms", 0) + elapsed
                    )
                episode.turns += 1
                episode.messages.extend([*body["messages"], message])
                episode.texts.append(message.get("content") or "")
                episode.reasoning.append(message.get("reasoning_content") or "")
                proc.stdin.write(json.dumps(data).encode() + b"\n")
                await proc.stdin.drain()
            episode.harness_exit_code = await proc.wait()
            if proc.returncode:
                error = (workspace / "agent.log").read_text(errors="replace")[-600:]
                raise HarnessError(f"Agent2Act failed: {error}")
        finally:
            startup.release()
            if proc.returncode is None:
                proc.kill()
                await proc.wait()


async def run_agent2act_episode(
    worker, request, *, cfg, base_url, api_key, model, cache_salt=None, start_limiter=None
):
    from chamber.rollout.episode import EpisodeResult, _now
    from chamber.rollout.harness import HarnessError
    from chamber.rollout.harnesses.session import finish_session
    from chamber.rollout.session_bridge import WarmWorldBridge, agent_options

    episode = EpisodeResult(started_at=_now())
    start = time.monotonic()
    options = agent_options(request.physical_options)
    obs = await worker.reset(request.seed, options)
    episode.reset_done_at = _now()
    episode.reset_sec = time.monotonic() - start
    budget = request.max_turns or cfg.max_turns
    with tempfile.TemporaryDirectory(prefix="chamber-agent2act-") as tmp:
        bridge = WarmWorldBridge(
            worker, seed=request.seed, observation=obs, workspace=Path(tmp), options=options
        )
        start = time.monotonic()
        async with bridge:
            state = await asyncio.to_thread(bridge.handle, "GET", "/state", {})
            _check(state)
            try:
                async with asyncio.timeout(cfg.episode_timeout_s):
                    await _run(
                        bridge,
                        episode,
                        cfg,
                        budget,
                        base_url,
                        api_key,
                        model,
                        cache_salt,
                        start_limiter,
                    )
            except TimeoutError:
                episode.stop_reason = "agent_timeout"
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                raise HarnessError(f"Agent2Act setup or transport failed: {exc}") from exc
            finally:
                if bridge.crash is not None:
                    raise bridge.crash
        return await finish_session(episode, bridge, worker, cfg, start)


if __name__ == "__main__":
    _client()
