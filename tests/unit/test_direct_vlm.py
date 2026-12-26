import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.rollout.episode import EpisodeConfig, run_episode
from chamber.rollout.harnesses import direct_vlm
from chamber.rollout.protocol import PolicyError, RolloutRequest, StepResult
from chamber.rollout.v1 import EpisodeOptions
from chamber.rollout.wire import WorkerCrashedError
from tests.unit.test_native_adapter import make_slider_suite
from tests.unit.test_rollout_policies import MockServer


class World:
    def __init__(self):
        self.actions = []
        self.verified = 0

    async def reset(self, seed, options):
        return {"instruction": "move", "camera": np.zeros((2, 2, 3), dtype=np.uint8)}

    async def step(self, action):
        self.actions.append(action)
        return StepResult({"state": {"index": len(self.actions)}}, info={"success": False})

    async def step_chunk(self, actions):
        self.actions.extend(actions)
        return StepResult({}, steps=len(actions), info={"success": True})

    async def verify(self):
        self.verified += 1
        return SimpleNamespace(success=False, reward=0.25, breakdown={})


def episode(world, replies, **options):
    calls = []

    async def post(url, payload, headers, timeout):
        assert url == "http://localhost/v1/chat/completions"
        assert headers["Authorization"] == "Bearer example"
        calls.append(payload)
        item = next(replies)
        if isinstance(item, int):
            return item, {}
        return 200, {
            "choices": [{"message": {"content": item}, "finish_reason": "length"}],
            "usage": {"completion_tokens": 11},
        }

    config = EpisodeConfig(harness="direct-vlm", **options)
    result = asyncio.run(
        run_episode(
            world,
            RolloutRequest("example", 7),
            base_url="http://localhost/v1",
            model="test",
            config=config,
            api_key="example",
            post=post,
        )
    )
    return result, calls


def test_cli_direct_vlm_uses_plugin_with_native_worker(tmp_path, monkeypatch):
    class SliderPolicy(direct_vlm.DirectVLM):
        def parse_action(self, text, reasoning):
            assert text.startswith("move:")
            return [1.0]

    def installed(*, group, name):
        assert (group, name) == ("chamber.direct_vlm", "slider")
        return [SimpleNamespace(load=lambda: SliderPolicy)]

    monkeypatch.setattr(direct_vlm, "entry_points", installed)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    task = make_slider_suite(tmp_path) / "slide-b"
    server = MockServer()
    try:
        result = CliRunner().invoke(
            app,
            ["run", "-p", str(task), "--mode", "eval", "--env", "local",
             "-a", "direct-vlm", "--harness-runtime", "slider", "--policy-url",
             server.url + "/v1", "-m", "example", "-o", str(tmp_path), "--job-name", "test"],
        )  # fmt: skip
    finally:
        server.close()
    assert result.exit_code == 0, result.output
    world = json.loads((tmp_path / "test/stats.json").read_text())["world"]
    assert not world["failed"] and world["success_rate"] == 1
    assert server.calls[0][2]["model"] == "example"


def test_image_encoding_off_event_loop(monkeypatch):
    loop_thread = threading.get_ident()
    encode = direct_vlm.png_data_url
    threads = []

    def tracked(frame):
        threads.append(threading.get_ident())
        return encode(frame)

    monkeypatch.setattr(direct_vlm, "png_data_url", tracked)
    _, calls = episode(World(), iter(["{}"]), max_turns=1)
    assert len(threads) == 1 and threads[0] != loop_thread
    url = calls[0]["messages"][0]["content"][0]["image_url"]["url"]
    assert url == encode(np.zeros((2, 2, 3), dtype=np.uint8))


def test_structured_history_and_verifier():
    world = World()
    result, calls = episode(
        world, iter(['<think>{"bad":true}</think>{"move":1}', '{"move":2}']), max_turns=2
    )
    assert world.actions == [{"move": 1}, {"move": 2}]
    assert result.turns == result.sim_steps == 2
    assert result.completion_tokens == 22
    assert world.verified == 1 and not result.success and result.reward == 0.25
    assert calls[0]["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/")
    assert '"index": 1' in calls[1]["messages"][-2]["content"][-1]["text"]
    assert result.reasoning == ['{"bad":true}']


@pytest.mark.parametrize("bad", ["NaN", "[]", '{"x":Infinity}', "invalid", "", "[" * 2000])
def test_malformed_never_steps(bad):
    world = World()
    result, _ = episode(world, iter([bad, "{}"]), max_turns=2)
    assert result.format_errors == 1 and world.actions == [{}]


def test_length_and_http_error():
    world = World()
    result, _ = episode(world, iter(["{}"]), stop_on_length=True)
    assert result.stop_reason == "max_tokens" and not world.actions
    with pytest.raises(PolicyError):
        episode(world, iter([503]))
    assert world.verified == 1


def test_entry_point_per_episode_and_controller(monkeypatch):
    class Custom(direct_vlm.DirectVLM):
        stop_on_malformed = True

        def format_turn(self, observation, turn, history):
            return [{"role": "user", "content": "go"}], {"seed": self.request.seed + turn}

        async def execute(self, worker, action):
            return await worker.step_chunk(action["commands"])

    def installed(*, group, name):
        assert group == "chamber.direct_vlm"
        return [SimpleNamespace(load=lambda: Custom)] if name == "custom" else []

    monkeypatch.setattr(direct_vlm, "entry_points", installed)
    options = EpisodeOptions(harness="direct-vlm", harness_runtime="custom")
    world = World()
    result, calls = episode(
        world, iter(['{"commands":[[1],[2]]}']), harness_runtime=options.harness_runtime
    )
    assert result.turns == 1 and result.sim_steps == 2 and not result.success
    assert calls[0]["seed"] == 7 and world.actions == [[1], [2]]
    result, _ = episode(world, iter(["bad"]), harness_runtime="custom")
    assert result.stop_reason == "invalid_action" and result.format_errors == 1
    with pytest.raises(PolicyError):
        episode(world, iter([]), harness_runtime="os:system")


@pytest.mark.parametrize(
    ("exit_path", "reason", "error"),
    [
        ("normal", "complete", None),
        ("success", "complete", None),
        ("malformed", "invalid_action", None),
        ("reset", "error", WorkerCrashedError),
        ("step", "error", WorkerCrashedError),
        ("verify", "error", WorkerCrashedError),
        ("timeout", "timeout", TimeoutError),
        ("policy", "error", PolicyError),
    ],
)
def test_finalize_once(monkeypatch, exit_path, reason, error):
    world = World()
    if error is WorkerCrashedError:
        setattr(world, exit_path, AsyncMock(side_effect=error("crash")))
    if exit_path == "success":
        world.step = AsyncMock(return_value=StepResult({}, info={"success": True}))
    calls = []
    closed = []

    async def post(url, payload, headers, timeout):
        calls.append((url, payload, headers, timeout))
        if url.endswith("/finish"):
            return 200, {"score": 7}
        if exit_path == "timeout":
            raise TimeoutError
        if exit_path == "policy":
            return 500, {}
        content = "bad" if exit_path == "malformed" else "{}"
        return 200, {"choices": [{"message": {"content": content}}]}

    async def close(self, episode, *, post):
        closed.append(episode)
        _, data = await post("/finish", {"session": self.request.session_id})
        episode.breakdown.update(data)

    monkeypatch.setattr(direct_vlm.DirectVLM, "close", close)
    monkeypatch.setattr(direct_vlm.DirectVLM, "stop_on_malformed", True)
    task = run_episode(
        world,
        RolloutRequest("task", 0, session_id="one"),
        base_url="http://policy/v1/",
        model="test",
        config=EpisodeConfig(harness="direct-vlm", max_turns=2),
        api_key="example",
        post=post,
    )
    if error:
        with pytest.raises(error):
            asyncio.run(task)
    else:
        result = asyncio.run(task)
        assert closed == [result] and result.breakdown["score"] == 7
        assert result.turns == (2 if exit_path == "normal" else 1)
    assert len(closed) == 1 and closed[0].stop_reason == reason
    assert calls[-1][:2] == ("http://policy/v1/finish", {"session": "one"})
    assert all(c[0] == "http://policy/v1/chat/completions" for c in calls[:-1])
    assert all(c[2] == {"Authorization": "Bearer example"} for c in calls)


@pytest.mark.parametrize("deadline", [False, True])
def test_cancel_during_turn_waits_for_cleanup(monkeypatch, deadline):
    async def main():
        started, closing, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
        closed = []

        async def post(*args):
            started.set()
            await asyncio.Future()

        async def close(self, episode, *, post):
            closing.set()
            await finish.wait()
            closed.append(episode.stop_reason)
            raise RuntimeError("cleanup failed")

        monkeypatch.setattr(direct_vlm.DirectVLM, "close", close)

        timer = asyncio.timeout(None)

        async def run():
            async with timer:
                await run_episode(
                    World(),
                    RolloutRequest("task", 0),
                    base_url="http://policy",
                    model="m",
                    config=EpisodeConfig(harness="direct-vlm"),
                    post=post,
                )

        task = asyncio.create_task(run())
        await started.wait()
        if deadline:
            timer.reschedule(0)
        else:
            task.cancel()
        await closing.wait()
        if not deadline:
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finish.set()
        with pytest.raises(TimeoutError if deadline else asyncio.CancelledError):
            await task
        assert closed == ["cancelled"]

    asyncio.run(asyncio.wait_for(main(), 3))


def test_finalize_deadline_preserves_result(monkeypatch, caplog):
    cancelled = []

    async def close(self, episode, *, post):
        try:
            await asyncio.Future()
        finally:
            cancelled.append(episode)

    monkeypatch.setattr(direct_vlm.DirectVLM, "close", close)
    monkeypatch.setattr("chamber.rollout.episode._CLOSE_TIMEOUT_S", 0.01)
    result, _ = episode(World(), iter(["{}"]), max_turns=1)
    assert cancelled == [result] and "cleanup timed out" in caplog.text
