"""Track 1 (`harness="mini-swe-agent"`): the Warm World RPC bridge, the ephemeral harness
install and the physical-coding episode, all local and deterministic.

The worlds are real (`benchmarks/libero-spatial/spatial-0` on reference physics, as in
`test_rollout_skyrl_skycap.py`, whose mock skycap / fake SkyRL pieces are reused). The
harness is a deterministic stub `mini` executable speaking mini-swe-agent's CLI (the real
upstream harness is only installed by the opt-in `CHAMBER_TEST_REAL_HARNESS=1` test).
"""

import asyncio
import base64
import contextlib
import importlib.util
import io
import json
import os
import re
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import yaml

from chamber.rollout.harness import (
    CACHE_ENV,
    MULTIMODAL_REGEX,
    PLAIN_ACTION_REGEX,
    THINK_ACTION_REGEX,
    EphemeralHarnessInstall,
    HarnessError,
    HarnessSpec,
    build_mini_swe_agent_config,
    run_mini_swe_agent_episode,
)
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.session_bridge import WarmWorldBridge, install_client
from chamber.rollout.skyrl_adapter import ChamberSkycapConfig, ChamberSkycapGenerator
from tests.unit.test_rollout_skyrl_skycap import (
    CAMERAS,
    TASK,
    MockSkycap,
    TrajectoryID,
    always,
    fake_hooks,
    generator_cfg,
    libero_pool,
    run,
)

REPO = Path(__file__).resolve().parents[2]
ACTION = [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


# --------------------------------------------------------------------------- stub harness

STUB = r'''#!{python}
"""A deterministic stand-in for upstream `mini` (same CLI, same environment contract)."""
import json, os, pathlib, shutil, sys, time, urllib.request

args = sys.argv[1:]
def opt(name):
    return args[args.index(name) + 1]

mode = os.environ.get("STUB_MODE", "full")
print("reward: 999  (self-reported: must never count)")
if mode == "crash":
    sys.exit(1)
if mode == "hang":
    time.sleep(600)

import chamber_session  # from PYTHONPATH: the episode's workspace

task, out = opt("--task"), pathlib.Path(opt("--output"))
config = json.loads(pathlib.Path(opt("--config")).read_text())
s = chamber_session.connect()
initial = s.state()
report = {
    "cwd": os.getcwd(),
    "files": sorted(os.listdir(".")),
    "leak_marker_present": pathlib.Path("leak_marker.txt").exists(),
    "env": {k: os.environ.get(k) for k in (
        "OPENAI_BASE_URL", "OPENAI_API_KEY", "MSWEA_API_KEY", "HOSTED_VLLM_API_BASE",
        "HOSTED_VLLM_API_KEY", "CHAMBER_SESSION_URL", "CHAMBER_SESSION_TOKEN", "PYTHONPATH",
        "HOME", "TMPDIR", "PIP_TARGET", "PYTHONNOUSERSITE", "VIRTUAL_ENV")},
    "initial_state": initial,
    "guarded": all(pathlib.Path(shutil.which(cmd)).samefile(shutil.which("false", path=os.defpath))
                   for cmd in ("pgrep", "killall", "pkill")),
    "task": task,
    "model": opt("--model"),
    "step_limit": config["agent"]["step_limit"],
}
pathlib.Path("leak_marker.txt").write_text("episode-private")

images = s.render(inline=False)
content = [{"type": "image_url", "image_url": {"url": im["data_url"]}} for im in images]
content.append({"type": "text", "text": task})
messages = [{"role": "system", "content": "physical coding"}, {"role": "user", "content": content}]
body = {"model": opt("--model").split("/", 1)[-1], "messages": messages}
req = urllib.request.Request(
    os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions",
    json.dumps(body).encode(),
    {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
)
reply = json.loads(urllib.request.urlopen(req).read())["choices"][0]["message"]["content"]
messages.append({"role": "assistant", "content": reply})

action = [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
report["after_step"] = s.step(action)
report["after_chunk"] = s.step([action, action])
report["submit"] = s.save_trajectory()
out.write_text(json.dumps({"info": {"exit_status": "Submitted"}, "messages": messages}))
reports = pathlib.Path(os.environ["STUB_REPORT_DIR"])
(reports / f"{len(list(reports.glob('*.json')))}.json").write_text(json.dumps(report))
print("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
sys.exit(int(os.environ.get("STUB_EXIT", "0")))
'''


def write_stub(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Bake test-only controls into the fixture. Production children inherit no STUB_*.
    script = STUB.replace("{python}", sys.executable)
    for key in ("STUB_REPORT_DIR", "STUB_MODE", "STUB_EXIT"):
        if key in os.environ:
            script = script.replace(
                "args = sys.argv", f"os.environ[{key!r}] = {os.environ[key]!r}\nargs = sys.argv"
            )
    path.write_text(script)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def stub_installer(calls: list[Path]) -> Any:
    """An `Installer` that 'installs' the stub where `uv_installer` puts the real `mini`."""

    def install(spec: HarnessSpec, root: Path) -> Path:
        calls.append(root)
        return write_stub(root / "venv" / "bin" / spec.executable)

    return install


@pytest.fixture
def reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    out = tmp_path / "reports"
    out.mkdir()
    monkeypatch.setenv("STUB_REPORT_DIR", str(out))
    monkeypatch.delenv("STUB_MODE", raising=False)
    monkeypatch.delenv("STUB_EXIT", raising=False)
    return out


def read_reports(out: Path) -> list[dict[str, Any]]:
    return [json.loads((out / f"{i}.json").read_text()) for i in range(len(list(out.iterdir())))]


def load_client(workspace: Path) -> Any:
    """The `chamber_session` copy of a workspace, imported from that file."""
    path = install_client(workspace)
    spec = importlib.util.spec_from_file_location("chamber_session_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- 1. the bridge


@pytest.mark.parametrize("disconnect", [BrokenPipeError, ConnectionResetError])
def test_bridge_disconnect_during_reply_does_not_send_a_second_response(disconnect) -> None:
    from chamber.rollout.session_bridge import _Handler

    handler = object.__new__(_Handler)
    handler.bridge = SimpleNamespace(token="test", handle=Mock(return_value={"steps": 1}))
    handler.headers = {"Authorization": "Bearer test"}
    handler.path = "/step"
    handler.request_version = "HTTP/1.1"
    handler.requestline = "POST /step HTTP/1.1"
    handler.close_connection = False
    handler.wfile = Mock()
    handler.wfile.write.side_effect = [None, disconnect()]
    handler.do_POST()
    handler.bridge.handle.assert_called_once_with("POST", "/step", {})
    assert handler.close_connection
    assert handler.wfile.write.call_count == 2  # Headers, body, no second response.


def test_bridge_state_render_step_reset_submit_on_a_warm_libero_world(tmp_path: Path) -> None:
    client = load_client(tmp_path)

    def agent(url: str, token: str) -> dict[str, Any]:
        """What an agent's script does (sync, on its own thread, as a subprocess would)."""
        s = client.connect(url, token)
        out: dict[str, Any] = {"initial": s.state()}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out["images"] = s.render(inline=True)
        out["printed"] = buf.getvalue()
        out["stepped"] = s.step(ACTION)
        out["chunked"] = s.step([ACTION] * 3)
        with pytest.raises(client.SessionError, match="HTTP 400.*7"):
            s.step([0.0, 0.0])  # wrong size: refused, world untouched
        out["after_bad"] = s.state()
        out["reset"] = s.reset()
        with pytest.raises(client.SessionError, match="HTTP 401"):
            client.connect(url, "wrong-token").state()
        out["submit"] = s.save_trajectory([ACTION] * 5)
        with pytest.raises(client.SessionError, match="HTTP 409"):
            s.step(ACTION)  # locked after the submission
        return out

    async def main() -> tuple[dict[str, Any], Any, Any, WarmWorldBridge]:
        pool = libero_pool()
        try:
            slot = await pool.acquire()
            try:
                obs = await slot.worker.reset(0)
                bridge = WarmWorldBridge(slot.worker, seed=0, observation=obs, workspace=tmp_path)
                async with bridge:
                    out = await asyncio.to_thread(agent, bridge.url, bridge.token)
                replayed = await bridge.ensure_submitted_state()
                assert not replayed  # the world already holds exactly the submission
                verdict = await slot.worker.verify()
            finally:
                await pool.release(slot)
            return out, verdict, pool, bridge
        finally:
            await pool.close()

    out, verdict, pool, bridge = run(main())
    initial = out["initial"]
    assert "black bowl" in initial["instruction"].lower()
    assert initial["action_dim"] == 7 and initial["step"] == 0 and not initial["done"]
    assert len(initial["cameras"]) == CAMERAS and len(initial["proprio"]) > 0
    assert "breakdown" not in initial and "reward" not in initial  # no verifier internals

    # render: PNG files in the workspace AND mini-swe-agent multimodal tags on stdout.
    assert len(out["images"]) == CAMERAS
    for image in out["images"]:
        assert (tmp_path / image["path"]).read_bytes()[:8] == PNG_MAGIC
        assert image["path"].startswith("renders/")
    tags = list(re.finditer(MULTIMODAL_REGEX, out["printed"]))
    assert len(tags) == CAMERAS
    for tag in tags:
        assert tag.group(1) == "image_url"  # the only type upstream expands to image_url
        url = tag.group(2)
        assert url.startswith("data:image/png;base64,")
        assert base64.b64decode(url.split(",", 1)[1])[:8] == PNG_MAGIC

    assert out["stepped"]["step"] == 1 and out["chunked"]["step"] == 4
    assert out["chunked"]["executed_steps"] == 4
    assert out["stepped"]["proprio"] != initial["proprio"]
    assert out["after_bad"]["step"] == 4  # the refused action changed nothing
    # reset: exactly the episode's t=0 state again.
    assert out["reset"]["step"] == 0 and out["reset"]["executed_steps"] == 0
    assert out["reset"]["proprio"] == initial["proprio"]
    # submit: replayed from the seed, then locked.
    assert out["submit"]["submitted_steps"] == 5 and out["submit"]["step"] == 5
    assert bridge.submitted == bridge.executed and len(bridge.executed) == 5
    assert bridge.stats.resets == 2 and bridge.stats.rejected_actions == 0
    assert bridge.crash is None
    assert verdict.reward == 0.0 and not verdict.success
    assert pool.counters.boots == 1 and pool.counters.restarts == 0


# --------------------------------------------------------------------------- 2. isolation


def test_consecutive_episodes_share_the_warm_world_and_nothing_else(
    tmp_path: Path, reports: Path
) -> None:
    calls: list[Path] = []
    install = EphemeralHarnessInstall(installer=stub_installer(calls), use_path=False)
    cfg = ChamberSkycapConfig(harness="mini-swe-agent", max_turns=7, episode_timeout_s=120)

    async def main(server: MockSkycap) -> tuple[list[Any], Any]:
        pool = libero_pool(size=1)
        episodes = []
        try:
            for i in (1, 2):
                slot = await pool.acquire()
                try:
                    episodes.append(
                        await run_mini_swe_agent_episode(
                            slot.worker,
                            RolloutRequest(task_dir=TASK, seed=0),
                            base_url=server.base_url(f"tr{i}"),
                            api_key=f"key-tr{i}",
                            model="policy",
                            cfg=cfg,
                            harness_install=install,
                        )
                    )
                finally:
                    await pool.release(slot)
        finally:
            await pool.close()
        return episodes, pool

    with install, MockSkycap(always("ok")) as server:
        episodes, pool = run(main(server))
        root = install.root
    assert len(calls) == 1  # installed once for the job, not per episode
    assert root is not None and not root.exists()  # close() removed the job-scoped dir

    first, second = read_reports(reports)
    assert not first["leak_marker_present"] and not second["leak_marker_present"]
    assert first["cwd"] != second["cwd"]
    for report, episode in ((first, episodes[0]), (second, episodes[1])):
        assert not Path(report["cwd"]).exists()  # the workspace died with its episode
        assert Path(report["cwd"]).name.startswith("chamber-episode-")
        assert report["files"] == sorted(
            [".mswea", ".tmp", "chamber_session.py", "mini_config.yaml", "renders", "task.md"]
        )  # renders/: the reset's camera views, also in the first user message
        assert report["model"] == "hosted_vllm/policy" and report["step_limit"] == 7
        # Home, temp dir and pip target are the episode's; the host's venv is not inherited.
        cwd, env = report["cwd"], report["env"]
        assert env["PYTHONPATH"] == f"{cwd}{os.pathsep}{cwd}/.pylib"
        assert env["HOME"] == cwd and env["TMPDIR"] == f"{cwd}/.tmp"
        assert env["PIP_TARGET"] == f"{cwd}/.pylib" and env["PYTHONNOUSERSITE"] == "1"
        assert env["VIRTUAL_ENV"] is None
        assert "black bowl" in report["task"].lower()
        assert episode.harness_exit_code == 0 and episode.submitted
        assert episode.turns == 1 and episode.texts == ["ok"]
        assert episode.sim_steps == 3 and episode.reward == 0.0  # verified, not 999
        assert episode.reset_sec > 0 and episode.sim_step_sec > 0 and episode.verify_sec > 0
    # Fresh routes, keys and bridge tokens per episode.
    for key in (
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "CHAMBER_SESSION_URL",
        "CHAMBER_SESSION_TOKEN",
    ):
        assert first["env"][key] != second["env"][key], key
    assert first["env"]["OPENAI_BASE_URL"].endswith("/t/tr1/v1")
    assert first["env"]["HOSTED_VLLM_API_BASE"] == first["env"]["OPENAI_BASE_URL"]
    assert first["env"]["MSWEA_API_KEY"] == first["env"]["HOSTED_VLLM_API_KEY"] == "key-tr1"
    # Episode 2 starts from the same t=0 state as episode 1, though 1 moved the robot.
    assert second["initial_state"] == first["initial_state"]
    assert first["after_chunk"]["step"] == 3 and second["initial_state"]["step"] == 0
    assert [c["trajectory"] for c in server.calls] == ["tr1", "tr2"]
    assert pool.counters.boots == 1 and pool.counters.reuses == 1
    assert pool.counters.restarts == 0


def test_a_hanging_harness_times_out_without_breaking_the_world(
    tmp_path: Path, reports: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STUB_MODE", "hang")
    install = EphemeralHarnessInstall(HarnessSpec(bin=str(write_stub(tmp_path / "bin" / "mini"))))
    cfg = ChamberSkycapConfig(harness="mini-swe-agent", episode_timeout_s=2.0)

    async def main() -> tuple[Any, Any]:
        pool = libero_pool(size=1)
        try:
            slot = await pool.acquire()
            try:
                episode = await run_mini_swe_agent_episode(
                    slot.worker,
                    RolloutRequest(task_dir=TASK, seed=0),
                    base_url="http://127.0.0.1:9/v1",
                    api_key="k",
                    model="policy",
                    cfg=cfg,
                    harness_install=install,
                )
            finally:
                await pool.release(slot)
            # The same warm worker still serves.
            async with pool.checkout() as slot:
                await slot.worker.reset(1)
            return episode, pool
        finally:
            await pool.close()

    episode, pool = run(main())
    assert episode.stop_reason == "agent_timeout" and episode.harness_exit_code is None
    assert "reward: 999" in episode.harness_log and episode.reward == 0.0
    assert episode.workspace is not None and not Path(episode.workspace).exists()
    assert pool.counters.boots == 1 and pool.counters.restarts == 0


# --------------------------------------------------------------------------- 3. the generator


def coding_batch(instances: int, reps: int) -> dict[str, Any]:
    ids = [TrajectoryID(f"inst{i}", r) for i in range(instances) for r in range(reps)]
    return {
        "prompts": [str(TASK)] * len(ids),
        "env_classes": ["chamber"] * len(ids),
        "env_extras": [{"extra_info": {"task_dir": str(TASK), "seed": 0}} for _ in ids],
        "sampling_params": None,
        "trajectory_ids": ids,
        "batch_metadata": SimpleNamespace(global_step=1, training_phase="train"),
    }


def test_generator_mini_swe_agent_track_trains_on_the_verified_reward(reports: Path) -> None:
    calls: list[Path] = []
    install = EphemeralHarnessInstall(installer=stub_installer(calls), use_path=False)

    async def main(server: MockSkycap) -> tuple[Any, ChamberSkycapGenerator, Any]:
        pool = libero_pool(size=1)
        gen = ChamberSkycapGenerator(
            generator_cfg(),
            {"harness": "mini-swe-agent", "max_turns": 5, "episode_timeout_s": 120},
            [server.url],
            pool,
            include_images=True,
            hooks=fake_hooks(server),
            harness_install=install,
        )
        try:
            out = await gen.generate(coding_batch(instances=1, reps=2), disable_tqdm=True)
        finally:
            await gen.close()
        return out, gen, pool

    with MockSkycap(always("```bash\npython policy.py\n```")) as server:
        out, gen, pool = run(main(server))

    assert out["rewards"] == [0.0, 0.0]  # worker.verify(), never the stub's "reward: 999"
    assert out["stop_reasons"] == ["complete", "complete"]
    assert out["loss_masks"] == [[1, 1, 1], [1, 1, 1]]  # one captured model call each
    assert all(len(p) == CAMERAS for p in out["pixel_values"])  # the rendered views
    assert all(len(g) == CAMERAS for g in out["image_grid_thw"])
    m = out["rollout_metrics"]
    assert m["chamber/worker_boots"] == 1 and m["chamber/worker_reuses"] >= 1
    assert m["chamber/worker_restarts"] == 0 and m["chamber/episodes"] == 2
    assert m["chamber/sim_steps_mean"] == 3 and m["chamber/submit_rate"] == 1.0
    assert m["chamber/harness_failures"] == 0 and m["chamber/reset_sec_mean"] > 0
    capture = gen.pool
    assert all(a["reward"] == 0.0 and "breakdown" in a for a in capture.finished.values())
    for call in server.calls:  # each trajectory's own route and key
        assert call["headers"]["Authorization"] == f"Bearer key-{call['trajectory']}"
    # close(): the capture pool, the warm worlds and the job-scoped harness dir.
    assert len(calls) == 1 and install.root is not None and not install.root.exists()
    assert capture.closed and pool._closed


@pytest.mark.parametrize("mode", ["exit1", "crash"])
def test_a_failing_harness_never_reboots_the_warm_world(
    mode: str, tmp_path: Path, reports: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if mode == "exit1":
        monkeypatch.setenv("STUB_EXIT", "1")  # did the work, then exited 1
    else:
        monkeypatch.setenv("STUB_MODE", "crash")  # died before any model call
    stub = write_stub(tmp_path / "bin" / "mini")

    async def main(server: MockSkycap) -> tuple[Any, Any]:
        pool = libero_pool(size=1)
        gen = ChamberSkycapGenerator(
            generator_cfg(),
            ChamberSkycapConfig(harness="mini-swe-agent", harness_bin=str(stub)),
            [server.url],
            pool,
            include_images=True,
            check_first_batch=False,
            hooks=fake_hooks(server),
        )
        try:
            return await gen.generate(coding_batch(1, 1), disable_tqdm=True), pool
        finally:
            await gen.close()

    with MockSkycap(always("ok")) as server:
        out, pool = run(main(server))
    m = out["rollout_metrics"]
    if mode == "exit1":
        assert out["stop_reasons"] == ["complete"] and out["rewards"] == [0.0]
        assert m["chamber/harness_failures"] == 1 and m["generate/harbor/num_attempts"] == 1
    else:  # nothing captured: retried, then masked
        assert out["stop_reasons"] == ["error"] and out["loss_masks"] == [[0]]
        assert m["generate/harbor/num_attempts"] == 2 and m["chamber/harness_failures"] == 2
    assert pool.counters.restarts == 0 and pool.counters.boots == 1
    assert stub.exists()  # an explicit harness_bin is never deleted by close()


# --------------------------------------------------------------------------- install + config


def test_ephemeral_install_is_job_scoped_and_installs_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(CACHE_ENV, raising=False)
    # A `mini` on PATH that is not the declared version is not trusted.
    write_stub(tmp_path / "path" / "mini")
    monkeypatch.setenv("PATH", f"{tmp_path / 'path'}{os.pathsep}{os.environ['PATH']}")
    calls: list[Path] = []
    install = EphemeralHarnessInstall(HarnessSpec(version="2.4.6"), installer=stub_installer(calls))
    first = install.resolve()
    assert install.resolve() == first and run(install.ensure()) == first
    assert len(calls) == 1 and install.source == "installed" and install.owned
    assert install.root is not None and install.root.name.startswith("chamber-harness-")
    assert first == install.root / "venv" / "bin" / "mini"
    install.close()
    assert not install.root.exists()
    install.close()  # idempotent

    # $CHAMBER_HARNESS_CACHE_DIR (explicit opt-in): kept, and reused by the next job.
    monkeypatch.setenv(CACHE_ENV, str(tmp_path / "cache"))
    with EphemeralHarnessInstall(installer=stub_installer(calls), use_path=False) as job1:
        job1.resolve()
    assert job1.root is not None and job1.root.exists() and len(calls) == 2
    with EphemeralHarnessInstall(installer=stub_installer(calls), use_path=False) as job2:
        assert job2.resolve() == job1.root / "venv" / "bin" / "mini"
    assert job2.source == "cached" and len(calls) == 2 and job1.root.exists()

    explicit = EphemeralHarnessInstall(HarnessSpec(bin=str(tmp_path / "path" / "mini")))
    assert explicit.resolve() == (tmp_path / "path" / "mini").resolve()
    assert explicit.source == "explicit" and explicit.root is None
    with pytest.raises(Exception, match="not found"):
        EphemeralHarnessInstall(HarnessSpec(bin=str(tmp_path / "nope"))).resolve()


def test_config_is_valid_yaml_aligned_with_skyrl_textbased(tmp_path: Path) -> None:
    cfg = ChamberSkycapConfig(harness="mini-swe-agent", max_turns=12, temperature=0.7)
    config = build_mini_swe_agent_config(
        cfg, model="policy", workspace=tmp_path, max_steps=220, cache_salt="v1"
    )
    path = tmp_path / "mini_config.yaml"
    path.write_text(json.dumps(config, indent=2))
    loaded = yaml.safe_load(path.read_text())  # what mini-swe-agent's loader does
    assert loaded == config
    model, agent = loaded["model"], loaded["agent"]
    assert model["model_class"] == "litellm_textbased"
    assert model["model_name"] == "hosted_vllm/policy"
    assert model["model_kwargs"]["extra_body"] == {"cache_salt": "v1"}
    assert model["model_kwargs"]["temperature"] == 0.7
    assert "api_key" not in json.dumps(model)  # the key comes from the environment only
    assert agent["step_limit"] == 12 and agent["cost_limit"] == 0 and agent["mode"] == "yolo"
    assert "chamber_session" in agent["instance_template"] and "220" in agent["instance_template"]
    assert loaded["environment"]["cwd"] == str(tmp_path)
    assert "{{initial_views}}" not in agent["instance_template"]
    assert re.search(MULTIMODAL_REGEX, agent["instance_template"]) is None

    # The reset's camera views open the first user message: every model call has images.
    views = [
        {"camera": cam, "path": f"renders/step0000_001_{cam}.png", "png_base64": "iVBORw0KGgo="}
        for cam in ("agentview", "robot0_eye_in_hand")
    ]
    seen = build_mini_swe_agent_config(
        cfg, model="policy", workspace=tmp_path, max_steps=220, initial_views=views
    )["agent"]["instance_template"]
    tags = list(re.finditer(MULTIMODAL_REGEX, seen))
    assert [m.group(2).strip() for m in tags] == ["data:image/png;base64,iVBORw0KGgo="] * 2
    assert "[agentview @ step 0]" in seen and seen.index("Robot task") < tags[0].start()

    good = "<think>plan the reach</think>\nTHOUGHT: go.\n```bash\npython policy.py\n```"
    assert re.findall(THINK_ACTION_REGEX, good, re.DOTALL) == ["python policy.py"]
    unclosed = "<think>still thinking\n```bash\npython policy.py\n```"
    assert re.findall(THINK_ACTION_REGEX, unclosed, re.DOTALL) == []
    two = good + "\n```bash\nls\n```"
    assert re.findall(THINK_ACTION_REGEX, two, re.DOTALL) == []
    # What mini-swe-agent parses after litellm moved a leading, closed <think> block into
    # reasoning_content: no think tags left. A thinking prefix (template-opened) counts too.
    stripped = "\nTHOUGHT: go.\n```bash\npython policy.py\n```"
    assert re.findall(THINK_ACTION_REGEX, stripped, re.DOTALL) == ["python policy.py"]
    opened = "plan the reach</think>\n```bash\npython policy.py\n```"
    assert re.findall(THINK_ACTION_REGEX, opened, re.DOTALL) == ["python policy.py"]
    assert re.findall(PLAIN_ACTION_REGEX, "```bash\nls\n```", re.DOTALL) == ["ls"]
    with pytest.raises(ValueError, match="harness"):
        ChamberSkycapConfig(harness="claude-code")  # type: ignore[arg-type]


def test_mixed_output_limits_text_without_cutting_camera_tags() -> None:
    from jinja2 import Template

    from chamber.rollout.chamber_session import MULTIMODAL_TAG
    from chamber.rollout.harness import OBSERVATION_TEMPLATE

    url = "data:image/png;base64," + "A" * 100000
    tag = MULTIMODAL_TAG.format(url=url)
    # An agent may print render()'s return value as well as the inline camera tags.
    output = "state\n" + tag + str({"data_url": url}) + tag + "x" * 30000
    rendered = Template(OBSERVATION_TEMPLATE).render(
        output={"returncode": 0, "exception_info": "", "output": output}
    )
    assert [m.group(2) for m in re.finditer(MULTIMODAL_REGEX, rendered)] == [url, url]
    text = re.sub(MULTIMODAL_REGEX, "", rendered)
    assert "state" in text and "truncated" in text and len(text) < 10200


def test_render_tag_is_what_upstream_expands_into_image_url_parts() -> None:
    """mini-swe-agent 2.4.6 (`openai_multimodal._expand_content_string`) turns a match of
    `multimodal_regex` into an image part only when its CONTENT_TYPE is `image_url`."""
    from chamber.rollout import chamber_session

    url = "data:image/png;base64,iVBORw0KGgo="
    tag = chamber_session.MULTIMODAL_TAG.format(url=url)
    (match,) = re.finditer(MULTIMODAL_REGEX, f"<output>\n{tag}\n</output>")
    assert match.group(1).strip() == "image_url" and match.group(2).strip() == url


def test_trajectory_counts_format_errors_as_model_calls(tmp_path: Path) -> None:
    """A malformed reply is no assistant message in mini-swe-agent 2.x's trajectory, only a
    FormatError user message: still a turn, so format_penalty stays a per-call rate."""
    from chamber.rollout.harness import read_trajectory
    from chamber.rollout.skyrl_adapter import SkycapEpisode, apply_verdict

    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {
            "role": "user",
            "content": "Format error: ...",
            "extra": {"interrupt_type": "FormatError", "model_response": "<think>x"},
        },
        {"role": "assistant", "content": "```bash\nls\n```", "extra": {"actions": []}},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "d"}}]},
        {"role": "exit", "content": "", "extra": {"exit_status": "Submitted"}},
    ]
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"messages": messages}))
    episode = SkycapEpisode()
    read_trajectory(path, episode)
    assert episode.turns == 2 and episode.format_errors == 1
    assert episode.texts == ["<think>x", "```bash\nls\n```"]
    assert episode.messages[4]["content"] == [{"type": "text", "text": "[image omitted]"}]
    verdict = SimpleNamespace(success=False, reward=1.0, breakdown={})
    apply_verdict(episode, verdict, ChamberSkycapConfig(format_penalty=0.5))
    assert episode.reward == 0.75


def test_a_failed_install_fails_the_job_once(tmp_path: Path) -> None:
    calls: list[Path] = []

    def broken(spec: HarnessSpec, root: Path) -> Path:
        calls.append(root)
        raise OSError("no network")

    install = EphemeralHarnessInstall(installer=broken, use_path=False, cache_dir=None)
    for _ in range(3):
        with pytest.raises(HarnessError, match="no network"):
            run(install.ensure())
    assert len(calls) == 1 and not calls[0].exists()  # tried once, temp dir removed


# --------------------------------------------------------------------------- 4. the CLI


def test_chamber_run_mode_rl_dash_a_mini_swe_agent_on_a_warm_world(
    tmp_path: Path, reports: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`chamber run -p <world task> --mode rl -a mini-swe-agent`: warm worker, verified reward."""
    import tempfile

    from harbor.models.trajectories import Trajectory
    from typer.testing import CliRunner

    from chamber.cli.main import app

    for key in list(os.environ):
        if key.startswith("CHAMBER_ENGINE_VENV_"):
            monkeypatch.delenv(key)  # The world runs on this interpreter.
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))  # Episode workspaces land here.
    stub = write_stub(tmp_path / "bin" / "mini")
    job = tmp_path / "job.json"
    job.write_text(
        json.dumps(
            {
                "harness_bin": str(stub),
                "workers": "1",
                "physics": "reference",
                "sandbox": "local",
                "max_turns": 7,
                "episode_timeout_s": 120,
            }
        )
    )
    with MockSkycap(always("ok")) as server:
        out = CliRunner().invoke(app, [
            "run", "-p", str(TASK), "--mode", "rl", "-a", "mini-swe-agent",
            "--policy-url", server.base_url("cli"), "-m", "policy", "-k", "2", "-c", str(job),
            "--jobs-dir", str(tmp_path / "jobs"), "--job-name", "mswea",
        ])  # fmt: skip
    assert out.exit_code == 0, out.output
    run_dir = tmp_path / "jobs" / "mswea"
    payload = json.loads((run_dir / "stats.json").read_text())
    world = payload["world"]
    assert world["agent"] == "mini-swe-agent" and world["tasks"] == [str(TASK)]
    assert world["episodes"] == 2 and world["failed"] == []
    pool = world["pool"]
    assert (pool["size"], pool["boots"], pool["reuses"], pool["restarts"]) == (1, 1, 1, 0)
    assert pool["lifecycle"] == "warm_reset" and pool["teardowns"] == 1  # closed at the end
    # Tamper-proof: the world's verifier scored the episodes, never the stub's "reward: 999".
    details = world["episodes_detail"]
    assert [d["reward"] for d in details] == [0.0, 0.0] and world["reward_mean"] == 0.0
    assert all(d["sim_steps"] == 3 and d["reset_sec"] > 0 for d in details)
    assert world["harness"]["source"] == "explicit" and world["harness"]["bin"] == str(stub)
    assert stub.exists()  # an explicit harness_bin is never deleted
    first, second = read_reports(reports)
    assert first["guarded"] and second["guarded"]
    assert first["model"] == "hosted_vllm/policy" and first["step_limit"] == 7
    # Consecutive seeds, same physical state after reset in the reference world.
    for report in (first, second):
        assert "requested_seed" not in report["initial_state"]["info"]
    assert second["initial_state"] == first["initial_state"]
    assert len(server.of("cli")) == 2
    # Harbor ATIF-v1.6, one file per episode.
    assert world["atif"]["files"] == 2 and len(world["atif_paths"]) == 2
    for path in world["atif_paths"]:
        doc = json.loads(Path(path).read_text())
        model = Trajectory.model_validate(doc)
        assert model.schema_version == "ATIF-v1.6"
        assert doc["final_metrics"]["extra"]["reward"] == 0.0
        assert doc["extra"]["kind"] == "world"
    # No episode workspace (nor a harness install) outlives the job.
    assert list(scratch.glob("chamber-episode-*")) == []
    assert list(scratch.glob("chamber-harness-*")) == []
    assert not any(Path(r["cwd"]).exists() for r in (first, second))


def test_dash_a_mini_swe_agent_on_world_tasks_needs_an_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from chamber.cli.main import app

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    out = CliRunner().invoke(app, [
        "run", "-p", str(TASK), "--mode", "rl", "-a", "mini-swe-agent",
        "--jobs-dir", str(tmp_path / "jobs"), "--job-name", "x",
    ])  # fmt: skip
    assert out.exit_code != 0 and "--policy-url" in out.output and "OPENAI_BASE_URL" in out.output
    assert not (tmp_path / "jobs" / "x" / "workers").exists()  # nothing was booted


def test_track1_modules_import_no_harbor_skyrl_numpy_or_torch() -> None:
    import subprocess

    code = (
        "import sys, chamber.rollout.harness, chamber.rollout.session_bridge\n"
        "import chamber.rollout.chamber_session\n"
        "from chamber.rollout import WarmWorldBridge, EphemeralHarnessInstall\n"
        "roots = ('harbor', 'skyrl', 'skycap', 'numpy', 'torch')\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in roots]\n"
        "assert not bad, bad\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert out.returncode == 0, out.stderr


@pytest.mark.skipif(
    os.environ.get("CHAMBER_TEST_REAL_HARNESS") != "1",
    reason="installs upstream mini-swe-agent from PyPI (set CHAMBER_TEST_REAL_HARNESS=1)",
)
def test_real_upstream_mini_swe_agent_drives_the_warm_world() -> None:
    """Upstream mini-swe-agent 2.4.6, installed job-scoped, runs a scripted episode."""
    from tests.unit.test_rollout_skyrl_skycap import chat

    def fence(command: str) -> str:
        return f"<think>next step</think>\nTHOUGHT: go.\n\n```bash\n{command}\n```"

    script = [
        fence("python -c 'import chamber_session as c; c.connect().render()'"),
        fence(
            "python -c 'import chamber_session as c; s = c.connect(); "
            f"s.step({ACTION}); print(s.save_trajectory())'"
        ),
        fence("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
    ]

    def reply(trajectory: str, call: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return chat(script[min(call, len(script) - 1)])

    async def main(server: MockSkycap, install: EphemeralHarnessInstall) -> tuple[Any, Any]:
        pool = libero_pool(size=1)
        try:
            async with pool.checkout() as slot:
                episode = await run_mini_swe_agent_episode(
                    slot.worker,
                    RolloutRequest(task_dir=TASK, seed=0),
                    base_url=server.base_url("tr1"),
                    api_key="key-tr1",
                    model="policy",
                    cfg=ChamberSkycapConfig(harness="mini-swe-agent", max_turns=6),
                    harness_install=install,
                )
            return episode, pool
        finally:
            await pool.close()

    with EphemeralHarnessInstall(use_path=False) as install, MockSkycap(reply) as server:
        episode, pool = run(main(server, install))
        root = install.root
    assert root is not None and not root.exists()
    calls = server.of("tr1")
    assert len(calls) == 3, episode.harness_log
    assert calls[0]["headers"]["Authorization"] == "Bearer key-tr1"
    rendered = calls[1]["body"]["messages"][-1]["content"]
    images = [p for p in rendered if p["type"] == "image_url"]
    assert len(images) == CAMERAS  # the render reached the VLM as image_url parts
    assert episode.submitted and episode.sim_steps == 1 and episode.harness_exit_code == 0
    assert episode.turns == 3 and episode.format_errors == 0
    assert pool.counters.restarts == 0


def test_litellm_model_routes_org_served_names_to_hosted_vllm():
    from chamber.rollout.harness import litellm_model

    # "Qwen" is no litellm provider: an org-qualified served name still needs the route.
    assert litellm_model("Qwen/Qwen3.5-2B") == "hosted_vllm/Qwen/Qwen3.5-2B"
    assert litellm_model("policy") == "hosted_vllm/policy"
    assert litellm_model("hosted_vllm/Qwen/Qwen3.5-2B") == "hosted_vllm/Qwen/Qwen3.5-2B"
    assert litellm_model("openai/gpt-x") == "openai/gpt-x"


def test_rollout_config_sampling_reaches_the_harness_config(tmp_path):
    from chamber.cli.rollout import _harness_cfg
    from chamber.cli.run_config import RolloutJobConfig, RunConfigError

    cfg = RolloutJobConfig.from_dict({"mode": "rl", "temperature": 0, "max_tokens": 2048})
    opts = cfg.validate().rollout_opts(tmp_path)
    harness = _harness_cfg(opts)
    assert harness.temperature == 0.0 and isinstance(harness.temperature, float)
    assert harness.max_tokens == 2048
    default = _harness_cfg(RolloutJobConfig(mode="rl").rollout_opts(tmp_path))
    assert default.temperature == 1.0 and default.max_tokens == 256
    with pytest.raises(RunConfigError):
        RolloutJobConfig.from_dict({"mode": "rl", "temperature": -1}).validate()
