"""Public session contract over a real subprocess, wire frames and HTTP."""

import asyncio
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.cli.rollout import _episode_route, _harness_cfg
from chamber.cli.run_config import RolloutJobConfig
from chamber.rollout import chamber_session
from chamber.rollout.adapters.task import native_worker_launch
from chamber.rollout.harness import harness_env
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.session_bridge import WarmWorldBridge, agent_options
from chamber.rollout.skyrl_adapter import ChamberSkycapConfig, ChamberSkycapGenerator
from chamber.rollout.wire import SubprocessWorldWorker
from tests.unit.test_native_adapter import write_native_task

WORKER = """
import time
import numpy as np
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.wire import serve_worker

class World:
    def action_space_info(self):
        return dict(dim=1, frame="base", rotation_rep="axis_angle", scale=0.1,
                    observation_spec=dict(control_hz=20), robot_spec=dict(arms={"a":{"dof":7}}))

    def observe(self):
        return dict(images={"cam":np.zeros((11,13,3),np.uint8)},
                    depths={"cam":np.arange(143,dtype=np.float32).reshape(11,13)/7+self.t},
                    cameras_meta={"cam":dict(width=13,height=11,intrinsics=np.eye(3),layout=7,
                        extrinsics=np.eye(4),convention="cam_to_world")},
                    robot_state=dict(success=True,arms={"a":dict(joint_positions=np.arange(100),
                        ee_pose=[1,2,3,1,0,0,0],gripper_position=0.2)}),
                    proprio=[self.t],state={"reward":1,"layout":"hidden"},
                    public_info={"control_hz":20,"success":1,"layout":"hidden"})

    def reset(self, seed, options):
        self.t=0
        return self.observe(), dict(actual_seed=seed+2,layout="hidden",object_model="secret")

    def set_agent_session(self, blind):
        self.blind = blind

    def step(self, action):
        self.t+=1
        return self.observe(), 1, not self.blind or self.t==3, False, {"success":True,"reward":1}

    def grade(self):
        return {"success": self.t==3}

    def close(self): pass

serve_worker(AdapterHandler(World(),max_steps=4,stop_on_success=True),
             capabilities={"max_steps":4},boot_started=time.monotonic())
"""


def test_public_snapshot_round_trip(tmp_path):
    def agent(session):
        state = session.state()
        assert state["info"] == {"control_hz": 20}
        assert state["robot_spec"]["arms"]["a"]["dof"] == 7
        assert state["observation_spec"]["resolution"] == {"cam": [13, 11]}
        assert state["observation_spec"]["has_depth"]
        assert state["action_spec"]["frame"] == "base" and state["action_spec"]["scale"] == 0.1
        step = session.step([0])
        chunk = session.step_chunk([[0], [0]])
        assert not step["done"] and not chunk["done"] and chunk["steps"] == 2
        snap = session.snapshot("cam")
        assert snap["snapshot_id"] == chunk["snapshot_id"]
        assert session.render("cam", inline=False)[0]["snapshot_id"] == snap["snapshot_id"]
        z = snap.pop("depths")["cam"]
        assert z.dtype == np.float32
        np.testing.assert_array_equal(z, np.arange(143, dtype=np.float32).reshape(11, 13) / 7 + 3)
        assert snap["cameras_meta"]["cam"]["intrinsics"] == np.eye(3).tolist()
        assert snap["cameras_meta"]["cam"]["extrinsics"] == np.eye(4).tolist()
        assert snap["robot_state"]["arms"]["a"]["joint_positions"] == list(range(100))
        reset = session.reset()
        submit = session.submit([[0]] * 3)
        assert submit["submitted_steps"] == 3
        states = [state, step, chunk, reset, submit]
        ids = [s["snapshot_id"] for s in states]
        assert ids == sorted(set(ids))
        for reply in [*states, snap]:
            for private in ("success", "reward", "hidden", "layout", "secret", "seed", "depths"):
                assert private not in json.dumps(reply)

    async def run():
        w = SubprocessWorldWorker("snapshot", [sys.executable, "-c", WORKER])
        try:
            await w.start()
            obs = await w.reset(13, agent_options({"_chamber_stop_on_success": True}))
            assert w.capabilities.extra["robot_spec"] == obs["robot_spec"]
            async with WarmWorldBridge(w, seed=13, observation=obs, workspace=tmp_path) as b:
                await asyncio.to_thread(agent, chamber_session.connect(b.url, b.token))
                assert b.reset_info["actual_seed"] == 15 and b.reset_info["layout"] == "hidden"
            assert (await w.verify()).reward == 1
            await w.reset(13)
            assert (await w.step_chunk([[0], [0]])).applied_steps == 1  # direct policy
        finally:
            await w.close()

    asyncio.run(run())


def test_frozen_success_is_private_until_step_budget(tmp_path):
    # A finished simulator must never receive another action.
    frozen = (
        WORKER.replace("self.t+=1", "assert self.t == 0; self.t+=1")
        .replace("1, not self.blind or self.t==3, False,", "1, True, True,")
        .replace("self.t==3", "self.t==1")
    )

    def agent(session):
        first = session.step([0])
        later = session.step_chunk([[0], [0]])
        assert first["proprio"] == later["proprio"] == [1]
        assert not first["done"] and not later["done"] and later["step"] == 3
        assert later["steps"] == 2
        last = session.step([0])
        assert last["done"] and last["step"] == 4
        for reply in (first, later, last, session.submit()):
            assert "success" not in json.dumps(reply) and "reward" not in json.dumps(reply)

    async def run():
        worker = SubprocessWorldWorker("frozen", [sys.executable, "-c", frozen])
        try:
            await worker.start()
            obs = await worker.reset(3, agent_options())
            async with WarmWorldBridge(worker, seed=3, observation=obs, workspace=tmp_path) as b:
                await asyncio.to_thread(agent, chamber_session.connect(b.url, b.token))
            assert (await worker.verify()).success
        finally:
            await worker.close()

    asyncio.run(run())


def test_allowlisted_episode_env(tmp_path, monkeypatch):
    for name in (
        "SSH_AUTH_SOCK",
        "AWS_ACCESS_KEY_ID",
        "HF_TOKEN",
        "OPENAI_API_KEY",
        "PYTHONPATH",
        "UV_INDEX_URL",
        "UV_PUBLISH_TOKEN",
        "CHAMBER_GPU_INDEX",
        "LD_PRELOAD",
        "LC_TOKEN",
    ):
        monkeypatch.setenv(name, "host-secret")
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("LC_ALL", "C")
    env = harness_env(
        base_url="http://localhost",
        api_key="episode",
        workspace=tmp_path,
        bridge_env={"CHAMBER_SESSION_TOKEN": "local", "OTHER": "host-secret"},
    )
    assert "host-secret" not in json.dumps(env)
    assert env["UV_OFFLINE"] == "1" and env["LC_ALL"] == "C"
    assert env["CHAMBER_SESSION_TOKEN"] == "local" and env["OPENAI_API_KEY"] == "episode"
    assert env["HOME"] == str(tmp_path) and env["TMPDIR"] == str(tmp_path / ".tmp")


def test_host_model_key_stays_out_of_cli_agent(monkeypatch):
    from aiohttp import ClientSession, web

    monkeypatch.setenv("OPENAI_API_KEY", "host-secret")

    async def upstream(request):
        assert request.headers["Authorization"] == "Bearer host-secret"
        return web.json_response({"ok": True})

    async def run():
        server = web.Application()
        server.router.add_post("/v1/chat/completions", upstream)
        runner = web.AppRunner(server)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            host = f"http://127.0.0.1:{runner.addresses[0][1]}/v1"
            async with _episode_route(host) as (route, key), ClientSession() as client:
                assert key != os.environ["OPENAI_API_KEY"] and route != host
                url = route + "/chat/completions"
                assert (await client.post(url)).status == 401
                response = await client.post(url, headers={"Authorization": f"Bearer {key}"})
                assert await response.json() == {"ok": True}
        finally:
            await runner.cleanup()

    asyncio.run(run())


@pytest.mark.parametrize(("name", "module"), [("open-rua", "open_rua"), ("agent2act", "agent2act")])
def test_plugin_dispatch(name, module, monkeypatch, tmp_path):
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--mode",
            "rl",
            "-a",
            name,
            "--harness-runtime",
            "codex",
            "--sandbox",
            "oci",
            "--print-config",
        ],
    )
    assert result.exit_code == 0, result.output
    opts = RolloutJobConfig.from_dict(json.loads(result.output)["config"]).rollout_opts(tmp_path)
    cfg = _harness_cfg(opts)
    assert cfg.harness == name and cfg.harness_runtime == "codex" and not cfg.stop_on_success
    assert opts["sandbox"] == "oci"
    request = RolloutRequest(tmp_path, 0)

    async def fake(worker, req, **kwargs):
        assert req.metadata["_chamber_stop_on_success"] is False
        assert kwargs["cfg"] is cfg and "harness_install" not in kwargs
        return worker

    monkeypatch.setattr(f"chamber.rollout.harnesses.{module}.run_{module}_episode", fake)
    generator = SimpleNamespace(
        remote=None, config=cfg, harness_install=None, _served_model_name="m"
    )
    route = SimpleNamespace(base_url="", api_key=None)
    assert (
        asyncio.run(ChamberSkycapGenerator._run_episode(generator, 123, request, route, None))
        == 123
    )
    assert ChamberSkycapConfig().stop_on_success


def test_oci_dispatch(tmp_path, monkeypatch):
    task = write_native_task(
        tmp_path,
        "demo",
        'adapter = "gymnasium"\nenv_id = "Line-v0"\ndeps = {docker_image = "test:1"}',
    )
    monkeypatch.setattr("chamber.environments.oci_worker.native_oci_worker_launch", lambda **kw: kw)
    monkeypatch.setattr("chamber.rollout.adapters.task._docker_available", lambda: False)
    for mode in ("oci", "auto"):
        args = native_worker_launch(task, sandbox=mode, unshare_net=True, gpus=1)
        assert args["config"]["env_id"] == "Line-v0" and args["unshare_net"] and args["gpus"] == 1
    monkeypatch.setattr("chamber.rollout.adapters.task._docker_available", lambda: True)
    assert native_worker_launch(task).sandbox == "docker"
