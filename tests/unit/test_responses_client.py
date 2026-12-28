"""Offline Responses transport, execution boundary and checkpoint tests."""

import asyncio
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import call, patch

import httpx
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
from chamber.rollout.harnesses.vlm_tools import (
    ChatTools,
    ProviderTimeoutError,
    run_vlm_tools_episode,
)
from chamber.rollout.protocol import PolicyError, RolloutRequest
from chamber.rollout.transport import JsonHttp
from chamber.scoring import read_records, score_runs
from tests.unit.test_scoring import dataset, invoke
from tests.unit.test_vlm_tools import Worker, _tool_suite

MODEL = "offline"
TOOLS = [{"type": "function", "function": {"name": "wait_steps", "parameters": {}}}]
CALL = dict(type="function_call", call_id="one", name="wait_steps", arguments='{"steps":1}')
REASON = dict(type="reasoning", id="r", summary=[], encrypted_content="opaque")


@asynccontextmanager
async def server(handler):
    app = web.Application()
    app.router.add_post("/v1/responses", handler)
    app.router.add_post("/v1/chat/completions", handler)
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
        assert body["max_output_tokens"] == 16384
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
        ("response.incomplete", [], {"incomplete_details": {"reason": "content_filter"}}),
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
            if terminal == "response.incomplete":
                assert exc.value.turns == 1 and not exc.value.truncated
            assert not worker.handler.adapter.calls and client._client.is_closed

    asyncio.run(run())
    assert requests == 1


@pytest.mark.parametrize("runtime", ["chat", "responses-sync", "responses"])
def test_truncated_turn_is_metered_but_never_executed(tmp_path, runtime):
    requests = []

    async def handler(request):
        requests.append(await request.json())
        partial = len(requests) == 2
        inputs, outputs = (100, 128) if partial else (50, 10)
        item = dict(CALL, call_id="partial", arguments="{") if partial else CALL
        if runtime == "chat":
            msg = {"tool_calls": [{"id": item["call_id"], "function": item}]}
            choice = dict(message=msg, finish_reason="length" if partial else "tool_calls")
            usage = dict(prompt_tokens=inputs, completion_tokens=outputs)
            return web.json_response(dict(choices=[choice], usage=usage))
        fields = dict(model=MODEL, usage=dict(input_tokens=inputs, output_tokens=outputs))
        fields["status"] = "incomplete" if partial else "completed"
        if partial:
            fields["incomplete_details"] = {"reason": "max_output_tokens"}
        if runtime == "responses":
            return await sse(request, [item], "response." + fields["status"], **fields)
        return web.json_response(dict(output=[item], **fields))

    worker = Worker()
    req = RolloutRequest(dataset(tmp_path) / "slide-a", 0)

    async def run():
        async with server(handler) as url:
            return await run_vlm_tools_episode(
                worker,
                req,
                cfg=EpisodeConfig(harness="vlm-tools", harness_runtime=runtime),
                base_url=url,
                model=MODEL,
            )

    result = asyncio.run(run())
    assert len(requests) == result.turns == 2 and result.stop_reason == "max_tokens"
    assert (
        result.sim_steps == worker.handler.adapter.grades == len(worker.handler.adapter.calls) == 1
    )
    journal = Checkpoint({"out": tmp_path}, [req])
    journal.record(req, result, None, 1)
    (row,) = read_records(journal.path)
    assert row["turns"] == 2 and row["sim_steps"] == 1
    assert row["token_usage"] == {"input_tokens": 150, "output_tokens": 138}


@pytest.mark.parametrize("failure", ["http", "mismatch"])
def test_rejected_second_response_preserves_confirmed_usage(tmp_path, failure):
    requests = []
    usage = {"input_tokens": 20, "output_tokens": 8}

    async def handler(request):
        requests.append(await request.json())
        if len(requests) == 1:
            return await sse(request, [CALL], usage=usage)
        if failure == "http":
            return web.Response(status=500)
        return await sse(
            request,
            [],
            "response.incomplete",
            model="other",
            usage=usage,
            incomplete_details={"reason": "max_output_tokens"},
        )

    req = RolloutRequest(dataset(tmp_path) / "slide-a", 0)
    worker = Worker()

    async def run():
        async with server(handler) as url:
            return await run_vlm_tools_episode(
                worker,
                req,
                cfg=EpisodeConfig(harness="vlm-tools", harness_runtime="responses"),
                base_url=url,
                model=MODEL,
            )

    message = "HTTP 500" if failure == "http" else "model mismatch"
    with pytest.raises(PolicyError, match=message) as caught:
        asyncio.run(run())
    error = caught.value
    assert type(error) is PolicyError and not worker.handler.adapter.grades
    assert len(requests) == 2 and error.sim_steps == 1
    if failure == "mismatch":
        assert error.usage == usage
    journal = Checkpoint({"out": tmp_path}, [req])
    journal.record(req, None, error, 1)
    (row,) = read_records(journal.path)
    confirmed = 1 if failure == "http" else 2
    assert row["status"] == "error" and row["turns"] == confirmed
    assert row["request_dispatched"] is True
    assert row["sim_steps"] == 1
    assert row["token_usage"] == {k: v * confirmed for k, v in usage.items()}


@pytest.mark.parametrize("runtime", ["chat", "responses", "responses-sync"])
@pytest.mark.parametrize("status", [408, 504, 400])
def test_http_error_journals_only_confirmed_usage(tmp_path, runtime, status):
    req = RolloutRequest(dataset(tmp_path) / "slide-a", 0)
    usage = dict(total_tokens=123, input_tokens=False, output_tokens=-1, debug="private body")

    async def handler(request):
        body = {"error": {"message": "test-secret", "usage": usage}}
        if status == 408:
            body["usage"] = body["error"].pop("usage")
        return web.json_response(body, status=status)

    async def run():
        async with server(handler) as url:
            await run_vlm_tools_episode(
                Worker(),
                req,
                cfg=EpisodeConfig(harness="vlm-tools", harness_runtime=runtime),
                base_url=url,
                model=MODEL,
                api_key="test-secret",
            )

    with pytest.raises(PolicyError) as caught:
        asyncio.run(run())
    assert type(caught.value) is (ProviderTimeoutError if status in (408, 504) else PolicyError)
    checkpoint = Checkpoint({"out": tmp_path}, [req])
    checkpoint.record(req, None, caught.value, 1)
    (row,) = read_records(checkpoint.path)
    assert row["request_dispatched"] is True and row["turns"] == 1
    assert row["sim_steps"] == 0
    assert row["token_usage"] == caught.value.usage == {"total_tokens": 123}
    assert "test-secret" not in checkpoint.path.read_text()
    assert "private body" not in checkpoint.path.read_text()


@pytest.mark.parametrize(
    "early,expected,reason",
    [
        ({"total_tokens": 18000}, {"total_tokens": 18000}, "token_budget"),
        ({"input_tokens": 18000}, {"input_tokens": 18000}, "token_budget"),
        (
            {"output_tokens": 5, "completion_tokens": 15},
            {"output_tokens": 15},
            "token_usage_inconsistent",
        ),
    ],
)
def test_stream_usage_cannot_regress_before_tool_dispatch(early, expected, reason):
    requests = []

    async def handler(request):
        requests.append(await request.json())
        events = [
            dict(type="response.in_progress", response={"usage": early}),
            dict(
                type="response.completed",
                response=dict(
                    model=MODEL,
                    status="completed",
                    output=[CALL],
                    usage=dict(input_tokens=100, output_tokens=10),
                ),
            ),
        ]
        return web.Response(
            text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
            content_type="text/event-stream",
        )

    worker = Worker()

    async def run():
        async with server(handler) as url:
            cfg = EpisodeConfig(
                harness="vlm-tools", harness_runtime="responses", max_episode_tokens=16000
            )
            return await run_vlm_tools_episode(
                worker, RolloutRequest("none", 0), cfg=cfg, base_url=url, model=MODEL
            )

    result = asyncio.run(run())
    assert result.stop_reason == reason and result.sim_steps == 0
    assert len(requests) == result.turns == 1 and not worker.handler.adapter.calls
    assert result.token_usage == {"input_tokens": 100, "output_tokens": 10, **expected}


@pytest.mark.parametrize("failure", ["malformed", "response.failed", "error"])
def test_invalid_or_failed_response_preserves_only_verified_receipt(tmp_path, failure):
    usage = dict(total_tokens=123, input_tokens=False, output_tokens=-1, debug="private body")

    async def handler(request):
        if failure == "malformed":
            return await sse(request, [dict(CALL, arguments="{")], usage=usage)
        return await sse(request, [], failure, usage=usage)

    req = RolloutRequest(dataset(tmp_path) / "slide-a", 0)

    async def run():
        async with server(handler) as url:
            await run_vlm_tools_episode(
                Worker(),
                req,
                client=ResponsesTools(url, "test-secret", MODEL),
                cfg=EpisodeConfig(harness="vlm-tools"),
            )

    with pytest.raises(PolicyError) as caught:
        asyncio.run(run())
    assert caught.value.usage == {"total_tokens": 123}
    checkpoint = Checkpoint({"out": tmp_path}, [req])
    checkpoint.record(req, None, caught.value, 1)
    (row,) = read_records(checkpoint.path)
    assert row["request_dispatched"] is True and row["turns"] == 1
    assert row["token_usage"] == {"total_tokens": 123} and row["sim_steps"] == 0
    assert "test-secret" not in checkpoint.path.read_text()
    assert "private body" not in checkpoint.path.read_text()


def test_cancelled_second_request_preserves_dispatch_and_first_turn(tmp_path):
    req = RolloutRequest(dataset(tmp_path) / "slide-a", 0)

    async def run():
        dispatched = asyncio.Event()

        async def send(request, **kwargs):
            items = json.loads(request.content)["input"]
            if not any(i.get("type") == "function_call" for i in items):
                body = dict(
                    model=MODEL, status="completed", output=[CALL], usage={"total_tokens": 42}
                )
                return httpx.Response(200, json=body)
            dispatched.set()
            await asyncio.Future()

        client = ResponsesTools("http://localhost/v1", None, MODEL, stream=False)
        with patch.object(client._client, "send", side_effect=send):
            task = asyncio.create_task(
                run_vlm_tools_episode(
                    Worker(), req, client=client, cfg=EpisodeConfig(harness="vlm-tools")
                )
            )
            await asyncio.wait_for(dispatched.wait(), 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError) as caught:
                await task
            return caught.value

    error = asyncio.run(run())
    checkpoint = Checkpoint({"out": tmp_path}, [req])
    checkpoint.record(req, None, error, 1)
    (row,) = read_records(checkpoint.path)
    assert row["error_type"] == "CancelledError" and row["request_dispatched"] is True
    assert row["timeout_phase"] == "request" and row["actual_seed"] == 11
    assert row["turns"] == row["sim_steps"] == 1 and row["token_usage"] == {"total_tokens": 42}


def test_semaphore_wait_is_outside_request_timeout():
    async def run():
        sem = asyncio.Semaphore(0)
        client = ResponsesTools(
            "http://localhost/v1", None, MODEL, timeout=0.02, stream=False, semaphore=sem
        )

        async def reply(request):
            return httpx.Response(200, json=dict(model=MODEL, status="completed", output=[CALL]))

        await client._client.aclose()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
        try:
            asyncio.get_running_loop().call_later(0.06, sem.release)
            turn = await client.turn(messages=[], tools=TOOLS)
            assert len(turn.tool_calls) == 1
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("runtime", ["chat", "responses-sync", "responses"])
def test_deadline_in_provider_queue_after_motion(runtime):
    calls = 0
    sem = asyncio.Semaphore(1)
    worker = Worker()

    async def handler(request):
        nonlocal calls
        calls += 1
        usage = dict(input_tokens=10, output_tokens=8)
        if runtime == "chat":
            msg = {"tool_calls": [{"id": "one", "function": CALL}]}
            return web.json_response(dict(choices=[dict(message=msg)], usage=usage))
        if runtime == "responses":
            return await sse(request, [CALL], usage=usage)
        return web.json_response(dict(model=MODEL, status="completed", usage=usage, output=[CALL]))

    async def step(action):
        await sem.acquire()
        return await Worker.step(worker, action)

    async def run():
        worker.step = step
        cfg = EpisodeConfig(harness="vlm-tools", harness_runtime=runtime, episode_timeout_s=0.5)
        async with server(handler) as url:
            with pytest.raises(ProviderTimeoutError) as caught:
                await run_vlm_tools_episode(
                    worker,
                    RolloutRequest("none", 0),
                    cfg=cfg,
                    model=MODEL,
                    semaphore=sem,
                    base_url=url,
                )
        assert calls == caught.value.turns == caught.value.sim_steps == 1
        assert caught.value.timeout_phase == "queue" and caught.value.request_dispatched is False
        assert caught.value.token_usage == {"input_tokens": 10, "output_tokens": 8}
        assert worker.handler.adapter.grades == 0

    asyncio.run(run())


@pytest.mark.parametrize("phase", ["queue", "backoff", "request"])
def test_timeout_phase_and_dispatch_are_journaled(tmp_path, phase):
    req = RolloutRequest(dataset(tmp_path) / "slide-a", 0)
    sent = []

    async def reply(request):
        sent.append(request)
        if phase == "backoff":
            return httpx.Response(429, headers={"Retry-After": "5"})
        await asyncio.Event().wait()

    async def run():
        client = ResponsesTools(
            "http://localhost/v1", None, MODEL, semaphore=asyncio.Semaphore(int(phase != "queue"))
        )
        await client._client.aclose()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
        cfg = EpisodeConfig(harness="vlm-tools", episode_timeout_s=0.5)
        with pytest.raises(ProviderTimeoutError) as caught:
            await run_vlm_tools_episode(Worker(), req, client=client, cfg=cfg)
        return caught.value

    error = asyncio.run(run())
    journal = Checkpoint({"out": tmp_path}, [req])
    journal.record(req, None, error, 1)
    (row,) = read_records(journal.path)
    assert row["timeout_phase"] == phase
    assert row["request_dispatched"] is bool(sent) is (phase != "queue")
    assert row["turns"] == row["sim_steps"] == 0


def test_json_http_enforces_total_deadline_across_phases():
    async def send_request(self, request, **kwargs):
        for _ in range(3):
            await asyncio.sleep(0.025)
        return httpx.Response(200, json={})

    async def run():
        async with JsonHttp(timeout_s=0.05) as client:
            with patch.object(httpx.AsyncClient, "send", send_request), pytest.raises(TimeoutError):
                await client.exchange("http://localhost/v1", {})

    asyncio.run(run())


@pytest.mark.parametrize("status", [408, 429, 502, 503, 504])
def test_unbilled_transient_http_errors_retry_before_streaming(status):
    requests = []

    async def handler(request):
        requests.append(await request.json())
        if len(requests) <= 3:
            return web.json_response({"usage": {"total_tokens": 0}}, status=status)
        return await sse(request, [CALL], usage={"total_tokens": 40})

    async def run():
        async with server(handler) as url:
            client = ResponsesTools(url, None, MODEL)
            try:
                with patch("asyncio.sleep") as sleep:
                    turn = await client.turn(messages=[], tools=TOOLS)
                assert sleep.await_args_list == [call(1), call(2), call(4)]
                assert len(turn.tool_calls) == 1
                assert turn.usage == {"total_tokens": 40}
            finally:
                await client.close()

    asyncio.run(run())
    assert requests == [requests[0]] * 4


@pytest.mark.parametrize("status", [408, 429, 502, 503, 504])
def test_zero_usage_retry_never_leaks_into_usageless_success(status):
    requests = []

    async def handler(request):
        requests.append(await request.json())
        if len(requests) == 1:
            return web.json_response({"usage": {"total_tokens": 0}}, status=status)
        return await sse(request, [CALL], usage=None)

    async def run():
        async with server(handler) as url:
            client = ResponsesTools(url, None, MODEL)
            try:
                with patch("asyncio.sleep"):
                    turn = await client.turn(messages=[], tools=TOOLS)
                assert turn.usage == {}
            finally:
                await client.close()

    asyncio.run(run())
    assert len(requests) == 2


@pytest.mark.parametrize("status", [408, 429, 502, 503, 504])
def test_billed_transient_http_errors_never_retry(status):
    requests = []

    async def handler(request):
        requests.append(await request.json())
        usage = dict(input_tokens=None, prompt_tokens=18000, output_tokens=False)
        return web.json_response({"error": {"usage": usage}}, status=status)

    async def run():
        async with server(handler) as url:
            client = ResponsesTools(url, None, MODEL)
            try:
                with patch("asyncio.sleep") as sleep, pytest.raises(PolicyError) as caught:
                    await client.turn(messages=[], tools=TOOLS)
                sleep.assert_not_awaited()
                if status in (408, 504):
                    assert type(caught.value) is ProviderTimeoutError
                    assert caught.value.timeout_phase == "request"
                assert caught.value.request_dispatched is True
                assert caught.value.usage == {"input_tokens": 18000}
            finally:
                await client.close()

    asyncio.run(run())
    assert len(requests) == 1


@pytest.mark.parametrize("status", [408, 429, 502, 503, 504])
@pytest.mark.parametrize("style", ["single", "multiline", "bom", "unicode_ls"])
def test_billed_sse_transient_http_errors_never_retry(status, style):
    requests = []

    async def handler(request):
        requests.append(await request.json())
        event = {
            "type": "response.failed",
            "response": {"usage": {"input_tokens": 18000, "output_tokens": 10}},
        }
        if style == "single":
            payload = f"event: response.failed\ndata: {json.dumps(event)}\n\n"
        elif style == "multiline":
            body = json.dumps(event, indent=2)
            lines = "\n".join(f"data: {line}" for line in body.splitlines())
            payload = f"event: response.failed\n{lines}\n\n"
        elif style == "bom":
            payload = f"\ufeffevent: response.failed\ndata: {json.dumps(event)}\n\n"
        else:
            event["response"]["error"] = {"message": "line\u2028sep\u2029here"}
            raw = json.dumps(event, ensure_ascii=False)
            payload = f"event: response.failed\r\ndata: {raw}\r\n\r\n"
        return web.Response(
            body=payload.encode("utf-8"), status=status, content_type="text/event-stream"
        )

    async def run():
        async with server(handler) as url:
            client = ResponsesTools(url, None, MODEL)
            try:
                with patch("asyncio.sleep") as sleep, pytest.raises(PolicyError) as caught:
                    await client.turn(messages=[], tools=TOOLS)
                sleep.assert_not_awaited()
                assert caught.value.request_dispatched is True
                assert caught.value.usage == {"input_tokens": 18000, "output_tokens": 10}
            finally:
                await client.close()

    asyncio.run(run())
    assert len(requests) == 1


@pytest.mark.parametrize(
    "body",
    [
        '{"response":{"usage":{"total_tokens":"12"}}}',
        '{"usage":{"extra":{"billed_tokens":7}}}',
        '{"usage":{"total_tokens":12',
        'data: {"error":{"usage":{"input_tokens":12}\n\n',
        "x" * 2200 + '\ndata: {"usage":{"total_tokens":"12"}}\n\n',
    ],
    ids=["string", "extra", "partial-json", "partial-sse", "long-sse"],
)
@pytest.mark.parametrize("runtime", ["chat", "responses"])
def test_ambiguous_gateway_charges_veto_retry_without_inventing_usage(body, runtime):
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        return web.Response(text=body, status=504, headers={"Retry-After": "0"})

    async def run():
        async with server(handler) as url:
            with pytest.raises(ProviderTimeoutError) as caught:
                await run_vlm_tools_episode(
                    Worker(),
                    RolloutRequest("task", 0),
                    cfg=EpisodeConfig(harness="vlm-tools", harness_runtime=runtime),
                    base_url=url,
                    model=MODEL,
                )
        assert caught.value.token_usage == {} and caught.value.turns == 0

    asyncio.run(run())
    assert calls == 1


@pytest.mark.parametrize(
    "status,attempts", [(400, 1), (401, 1), (408, 4), (500, 1), (503, 4), (504, 4)]
)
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
                with pytest.raises(PolicyError) as caught:
                    await client.turn(messages=[], tools=TOOLS)
                assert type(caught.value) is (
                    ProviderTimeoutError if status in (408, 504) else PolicyError
                )
                if status in (408, 504):
                    assert caught.value.timeout_phase == "request"
                    assert caught.value.request_dispatched is True
            finally:
                await client.close()

    asyncio.run(run())
    assert requests == attempts


@pytest.mark.parametrize("budget", ["request", "episode"])
def test_gateway_backoff_must_fit_remaining_budget(budget):
    async def run():
        sem = asyncio.Semaphore(1)
        timeout = 1 if budget == "request" else 60
        client = ResponsesTools("http://localhost/v1", None, MODEL, timeout=timeout, semaphore=sem)
        cfg = EpisodeConfig(harness="vlm-tools", episode_timeout_s=1 if budget == "episode" else 60)
        reply = httpx.Response(
            504, headers={"Retry-After": "20"}, json={"usage": {"total_tokens": 0}}
        )
        with (
            patch.object(client._client, "send", return_value=reply) as send,
            patch("asyncio.sleep") as sleep,
            pytest.raises(ProviderTimeoutError) as caught,
        ):
            await run_vlm_tools_episode(Worker(), RolloutRequest("t", 0), client=client, cfg=cfg)
        sleep.assert_not_awaited()
        send.assert_awaited_once()
        assert not sem.locked()
        assert caught.value.request_dispatched and caught.value.timeout_phase == "backoff"
        assert caught.value.turns == 0 and caught.value.token_usage == {}

    asyncio.run(run())


@pytest.mark.parametrize("phase", ["backoff", "queue", "request"])
def test_cancelled_gateway_retry_reports_actual_phase(phase):
    async def run():
        sem = asyncio.Semaphore(1)
        client = ResponsesTools("http://localhost/v1", None, MODEL, semaphore=sem)
        waiting = asyncio.Event()

        async def send(request, **kwargs):
            if client.progress.dispatched and waiting.is_set():
                await asyncio.Future()
            return httpx.Response(408, headers={"Retry-After": "0"})

        async def backoff(delay):
            assert not sem.locked()
            if phase == "queue":
                await sem.acquire()
            waiting.set()
            if phase == "backoff":
                await asyncio.Future()

        try:
            with patch.object(client._client, "send", send), patch("asyncio.sleep", backoff):
                pending = asyncio.create_task(client.turn(messages=[], tools=TOOLS))
                await asyncio.wait_for(waiting.wait(), 2)
                pending.cancel()
                with pytest.raises(ProviderTimeoutError) as caught:
                    await pending
            assert caught.value.request_dispatched and caught.value.timeout_phase == phase
        finally:
            await client.close()

    asyncio.run(run())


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
                    assert exc.value.timeout_phase == "request" and exc.value.request_dispatched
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


@pytest.mark.parametrize("runtime", ["chat", "responses", "responses-sync"])
def test_cli_unauthenticated_loopback_accepts_dummy(tmp_path, monkeypatch, runtime):
    monkeypatch.delenv("CHAMBER_POLICY_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert resolve_api_key() is None
    suite = _tool_suite(tmp_path)
    out = tmp_path / "out"
    headers = []

    async def handler(request):
        headers.append(request.headers.get("Authorization"))
        finish = dict(CALL, name="finish", arguments="{}")
        if runtime == "chat":
            msg = dict(content="a dummy object", tool_calls=[dict(id="one", function=finish)])
            return web.json_response(dict(choices=[dict(message=msg)]))
        text = dict(type="message", content=[dict(type="output_text", text="a dummy object")])
        if runtime == "responses":
            return await sse(request, [text, finish])
        return web.json_response(dict(model=MODEL, status="completed", output=[text, finish]))

    async def run():
        async with server(handler) as url:
            monkeypatch.setenv("OPENAI_BASE_URL", url)
            await asyncio.to_thread(
                invoke, "run", "-p", suite / "slide-a", "--env", "local", "-a", "vlm-tools",
                "--out", out, "--model", MODEL, "--harness-runtime", runtime,
            )  # fmt: skip

    asyncio.run(run())
    (row,) = read_records(out / "episodes.jsonl")
    assert row["status"] == "ok" and row["turns"] == 1
    assert headers == [None]


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
@pytest.mark.parametrize("api_key", [None, "", "dummy", "test-credential"])
@pytest.mark.parametrize("chat", [False, True])
def test_loopback_key_and_output_guard(host, api_key, chat):
    auth = []
    text = "dummy object" if not api_key else f"echo {api_key}"

    async def send(self, request, **kwargs):
        auth.append(request.headers.get("Authorization"))
        if chat:
            return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})
        item = dict(type="message", content=[dict(type="output_text", text=text)])
        return httpx.Response(200, json=dict(model=MODEL, status="completed", output=[item]))

    async def run():
        url = f"http://{host}:28884/pool/v1"
        client = (
            ChatTools(url, api_key, MODEL, 0, 5)
            if chat
            else ResponsesTools(url, api_key, MODEL, stream=False)
        )
        with patch.object(httpx.AsyncClient, "send", send):
            try:
                turn = client.turn(messages=[], tools=TOOLS, max_tokens=64)
                if api_key:
                    with pytest.raises(PolicyError, match="Credentials detected") as caught:
                        await turn
                    assert api_key not in str(caught.value) + repr(client)
                else:
                    assert (await turn).text == text
            finally:
                if not chat:
                    await client.close()

    asyncio.run(run())
    # A pooled Responses client also posts a session release on close.
    assert auth == [f"Bearer {api_key}" if api_key else None] * (1 if chat else 2)


@pytest.mark.parametrize("status,error_type", [(429, "PolicyError"), (504, "ProviderTimeoutError")])
def test_cli_retry_resume_and_secrecy(tmp_path, monkeypatch, caplog, status, error_type):
    sentinel = "synthetic-test-value"
    monkeypatch.setenv("CHAMBER_POLICY_API_KEY", sentinel)
    suite = _tool_suite(tmp_path)
    out = tmp_path / "out"
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        assert request.headers["Authorization"] == "Bearer " + sentinel
        body = await request.json()
        assert not body["stream"] and body["reasoning"]["effort"] == "high"
        if calls <= 4:
            return web.Response(status=status, text=sentinel, headers={"Retry-After": "0"})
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
            assert calls == 4 and first["status"] == "error"
            assert first["error_type"] == error_type
            assert first["request_dispatched"] and first["turns"] == 0
            if status == 504:
                assert first["stop_reason"] == "timeout" and first["timeout_phase"] == "request"
            else:
                assert "429" in first["error"]
            await asyncio.to_thread(
                invoke, *args, "--resume", "-f", error_type, "--request-timeout", "1800"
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
