"""Offline Responses transport, execution boundary and checkpoint tests."""

import asyncio
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import call, patch

import pytest
from aiohttp import web

from chamber.cli.checkpoint import Checkpoint
from chamber.rollout.episode import EpisodeConfig
from chamber.rollout.harnesses.responses_client import (
    ResponsesTools,
    _retry_delay,
    _verify,
    resolve_api_key,
)
from chamber.rollout.harnesses.vlm_tools import ProviderTimeoutError, run_vlm_tools_episode
from chamber.rollout.protocol import PolicyError, RolloutRequest
from chamber.scoring import read_records, score_runs
from tests.unit.test_scoring import dataset, invoke
from tests.unit.test_vlm_tools import Worker

MODEL = "offline"
TOOLS = [{"type": "function", "function": {"name": "wait_steps", "parameters": {}}}]
CALL = dict(type="function_call", call_id="one", name="wait_steps", arguments='{"steps":1}')
REASON = dict(type="reasoning", id="r", summary=[], encrypted_content="opaque")


@asynccontextmanager
async def server(handler):
    app = web.Application()
    app.router.add_post("/v1/responses", handler)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    try:
        yield f"http://127.0.0.1:{runner.addresses[0][1]}/v1"
    finally:
        await runner.cleanup()


async def sse(request, items, terminal="response.completed", **fields):
    res = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await res.prepare(request)
    await res.write(b": keepalive\r\n\r\n")
    events = [dict(type="response.output_item.done", item=i) for i in items]
    if terminal:
        response = {"model": MODEL + "-2026-12-01", "status": "completed", **fields}
        events.append(dict(type=terminal, response=response))
    for event in events:
        data = json.dumps(event).replace(", ", ",\r\ndata: ", 1)
        payload = f"event: {event['type']}\r\ndata: {data}\r\n\r\n".encode()
        await res.write(payload[:8])
        await res.write(payload[8:])
    return res


@pytest.mark.parametrize("seconds", [5, 1800, 2500])
def test_http_timeouts(seconds):
    client = ResponsesTools("http://localhost/v1", None, MODEL, timeout=seconds)
    try:
        timeout = client._client.timeout
        assert timeout.read == timeout.write == seconds
        assert timeout.connect == min(30, seconds)
    finally:
        asyncio.run(client.close())


@pytest.mark.parametrize(
    "requested,returned",
    [
        ("k3.2-flash", "kimi-k3.2-flash"),
        ("kimi-k3.2-flash", "k3.2-flash"),
        ("gpt-6.3-astra", "gpt-6.3-astra-2026-01-01"),
        ("deepseek-v4.1-flash-1214", "deepseek/deepseek-v4.1-flash-1214"),
    ],
)
def test_canonical_model_names(requested, returned):
    response = dict(model=returned, status="completed", output=[CALL])
    assert _verify(response, requested, {"wait_steps"}, set()).tool_calls


@pytest.mark.parametrize(
    "requested,returned",
    [
        ("k3.2-flash", "gpt-4o"),
        ("k3.2-flash", "kimi-k3.2-flash-lite"),
        ("gpt-6.3-astra-2026-01-01", "gpt-6.3-astra-2026-01-02"),
        ("one/model", "two/model"),
    ],
)
def test_mismatched_model_names(requested, returned):
    response = dict(model=returned, status="completed", output=[CALL])
    with pytest.raises(PolicyError, match="model mismatch"):
        _verify(response, requested, {"wait_steps"}, set())


def test_round_trip_and_window(tmp_path):
    requests = []
    output = [REASON, CALL, dict(REASON, id="r2"), dict(CALL, call_id="two")]

    async def handler(request):
        requests.append(await request.json())
        items = (
            output
            if len(requests) == 1
            else [dict(CALL, name="finish", call_id="end", arguments="{}")]
        )
        return await sse(request, items)

    async def run():
        cfg = EpisodeConfig(
            harness="vlm-tools",
            harness_runtime="responses",
            max_history_images=1,
            reasoning_effort="high",
        )
        req = RolloutRequest(dataset(tmp_path) / "slide-a", 0, session_id="a /?" * 50)
        async with server(handler) as url:
            ep = await run_vlm_tools_episode(Worker(), req, cfg=cfg, base_url=url, model=MODEL)
        assert ep.success and ep.sim_steps == 2
        journal = Checkpoint(
            dict(
                out=tmp_path,
                policy=cfg.harness,
                harness_runtime="responses",
                reasoning_effort="high",
            ),
            [req],
        )
        journal.record(req, ep, None, 1)
        assert score_runs([tmp_path])["success_rate"] == 1

    asyncio.run(run())
    a, b = requests
    assert a["prompt_cache_key"] == b["prompt_cache_key"]
    assert re.fullmatch("[A-Za-z0-9_-]{1,128}", a["prompt_cache_key"])
    for body in requests:
        assert body["stream"] and body["store"] is False
        assert body["instructions"] and body["reasoning"] == {"effort": "high"}
        assert "max_output_tokens" not in body
        assert all(t["type"] == "function" and t["parameters"] and t["name"] for t in body["tools"])
        assert json.dumps(body).count("data:image/png;base64,") == 1
    assert "omitted" in str(b["input"][1])
    assert b["input"][2:6] == output
    assert b["input"][6:8] == [
        dict(type="function_call_output", call_id=k, output='{"applied_steps": 1}')
        for k in ("one", "two")
    ]


@pytest.mark.parametrize(
    ("terminal", "extra", "fields"),
    [
        (None, [], {}),
        ("error", [], {}),
        ("response.failed", [], {}),
        ("response.incomplete", [], {"incomplete_details": {"reason": "max_output_tokens"}}),
        ("response.completed", [], {"status": "failed"}),
        ("response.completed", [], {"model": MODEL + "-other"}),
        ("response.completed", [dict(CALL, name="unknown", call_id="other")], {}),
        ("response.completed", [CALL], {}),
        ("response.completed", [dict(CALL, call_id=" ")], {}),
        ("response.completed", [dict(CALL, call_id="b", arguments="{")], {}),
    ],
)
def test_reject_entire_turn(terminal, extra, fields):
    requests = 0

    async def handler(request):
        nonlocal requests
        requests += 1
        return await sse(request, [CALL, *extra], terminal, **fields)

    async def run():
        worker = Worker()
        async with server(handler) as url:
            client = ResponsesTools(url, None, MODEL)
            with pytest.raises(PolicyError) as exc:
                await run_vlm_tools_episode(
                    worker,
                    RolloutRequest("none", 0),
                    client=client,
                    cfg=EpisodeConfig(harness="vlm-tools"),
                )
            assert getattr(exc.value, "truncated", False) == (terminal == "response.incomplete")
            assert not worker.handler.adapter.calls and client._client.is_closed

    asyncio.run(run())
    assert requests == 1


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_transient_http_errors_retry_before_streaming(status):
    requests = []

    async def handler(request):
        requests.append(await request.json())
        if len(requests) <= 3:
            return web.Response(status=status)
        return await sse(request, [CALL])

    async def run():
        async with server(handler) as url:
            client = ResponsesTools(url, None, MODEL)
            try:
                with patch("asyncio.sleep") as sleep:
                    turn = await client.turn(messages=[], tools=TOOLS)
                assert sleep.await_args_list == [call(1), call(2), call(4)]
                assert len(turn.tool_calls) == 1
            finally:
                await client.close()

    asyncio.run(run())
    assert requests == [requests[0]] * 4


@pytest.mark.parametrize("status,attempts", [(400, 1), (401, 1), (503, 4), (504, 4)])
def test_http_retry_limit(status, attempts):
    requests = 0

    async def handler(request):
        nonlocal requests
        requests += 1
        return web.Response(status=status, headers={"Retry-After": "0"})

    async def run():
        async with server(handler) as url:
            client = ResponsesTools(url, None, MODEL)
            try:
                with pytest.raises(ProviderTimeoutError if status == 504 else PolicyError):
                    await client.turn(messages=[], tools=TOOLS)
            finally:
                await client.close()

    asyncio.run(run())
    assert requests == attempts


def test_sync_limits_and_rate_limit():
    count = active = peak = 0
    assert _retry_delay(None, 2) == 4 and _retry_delay("1000", 1) == 30

    async def handler(request):
        nonlocal count, active, peak
        body = await request.json()
        assert body["stream"] is False and body["max_output_tokens"] == 24
        count += 1
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        if count == 1:
            return web.Response(status=429, headers={"Retry-After": "0"})
        return web.json_response(dict(model=MODEL, status="completed", output=[CALL]))

    async def run():
        sem = asyncio.Semaphore(1)
        async with server(handler) as url:

            async def one():
                client = ResponsesTools(url, None, MODEL, stream=False, semaphore=sem)
                try:
                    await client.turn(messages=[], tools=TOOLS, max_tokens=24)
                finally:
                    await client.close()

            await asyncio.gather(one(), one(), one())

    asyncio.run(run())
    assert count == 4 and peak == 1


@pytest.mark.parametrize("case", ["empty", "idle", "overall", "echo"])
def test_sanitized_failures(case):
    sentinel = "synthetic-test-value"

    async def handler(request):
        if case in ("idle", "overall"):
            await asyncio.sleep(0.15)
        output = [dict(type="message", content=[dict(type="output_text", text=sentinel)])]
        return await sse(request, output if case == "echo" else [REASON])

    async def run():
        async with server(handler) as url:
            client = ResponsesTools(
                url,
                sentinel,
                MODEL,
                idle_timeout=0.04 if case == "idle" else 1,
                timeout=0.04 if case == "overall" else 1,
            )
            try:
                with pytest.raises(PolicyError) as exc:
                    await client.turn(messages=[], tools=TOOLS)
                assert sentinel not in str(exc.value) + repr(client)
                if case in ("idle", "overall"):
                    assert "timed out" in str(exc.value)
            finally:
                await client.close()

    asyncio.run(run())


def test_key_precedence(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fallback")
    monkeypatch.delenv("CHAMBER_POLICY_API_KEY", raising=False)
    assert resolve_api_key() == "fallback"
    monkeypatch.setenv("CHAMBER_POLICY_API_KEY", "preferred")
    assert resolve_api_key() == "preferred"
    with patch.object(Path, "read_text", return_value=" file-value\n"):
        assert resolve_api_key("virtual") == "file-value"


def test_cli_retry_resume_and_secrecy(tmp_path, monkeypatch, caplog):
    sentinel = "synthetic-test-value"
    monkeypatch.setenv("CHAMBER_POLICY_API_KEY", sentinel)
    suite = dataset(tmp_path)
    with (suite / "adapter.py").open("a") as stream:
        stream.write("""
class ToolSlider(Slider):
    def action_space_info(self):
        return dict(super().action_space_info(), robot_spec={"arms":{"arm":{}}})

    def tool_capabilities(self):
        return ["move_eef","wait_steps"]

def make_world(**kwargs):
    return ToolSlider(**kwargs)
""")
    out = tmp_path / "out"
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        assert request.headers["Authorization"] == "Bearer " + sentinel
        body = await request.json()
        assert not body["stream"] and body["reasoning"]["effort"] == "high"
        if calls <= 4:
            return web.Response(status=429, text=sentinel, headers={"Retry-After": "0"})
        return web.json_response(
            dict(
                model=MODEL, status="completed", output=[dict(CALL, name="finish", arguments="{}")]
            )
        )

    async def run():
        async with server(handler) as url:
            args = (
                "run",
                "-p",
                suite / "slide-a",
                "--env",
                "local",
                "-a",
                "vlm-tools",
                "--out",
                out,
                "--policy-url",
                url,
                "--model",
                MODEL,
                "--harness-runtime",
                "responses-sync",
                "--reasoning-effort",
                "high",
            )
            await asyncio.to_thread(invoke, *args)
            (first,) = read_records(out / "episodes.jsonl")
            assert calls == 4 and first["status"] == "error" and "429" in first["error"]
            assert first["error_type"] == "PolicyError"
            await asyncio.to_thread(
                invoke, *args, "--resume", "-f", "PolicyError", "--request-timeout", "1800"
            )

    asyncio.run(run())
    assert calls == 5 and list(read_records(out / "episodes.jsonl"))[-1]["status"] == "ok"
    manifest = json.loads((out / "manifest.json").read_text())
    assert (
        manifest["reasoning_effort"] == "high" and manifest["harness_runtime"] == "responses-sync"
    )
    opts = dict(
        out=out,
        policy="vlm-tools",
        policy_model=MODEL,
        resume=True,
        harness_runtime="responses-sync",
        reasoning_effort="high",
    )
    for change in (dict(reasoning_effort="low"), dict(harness_runtime="responses")):
        with pytest.raises(ValueError, match="manifest"):
            Checkpoint(opts | change, [RolloutRequest(suite / "slide-a", 0)])
    assert (out / "summary.json").exists() and list(out.glob("trajectories/*.atif.json"))
    for path in out.rglob("*.json*"):
        assert sentinel not in path.read_text() and "Bearer " not in path.read_text()
    assert sentinel not in caplog.text
