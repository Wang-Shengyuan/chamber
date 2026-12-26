"""`chamber.rollout.policies`: baselines, an OpenAI-compatible VLM server, a batched VLA server.

The servers are in-process mocks (`http.server`) that speak vLLM's chat-completions
(`return_token_ids`, `logprobs.content`), SGLang's native `/generate`
(`meta_info.output_token_logprobs`), their weight-update / sleep / wake control endpoints,
and a batched VLA `/infer_batch`. Every request's headers and body are recorded.
"""

import asyncio
import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chamber.rollout.policies import (
    CallablePolicy,
    OpenAICompatVlmPolicy,
    RandomActionPolicy,
    VlaPolicyClient,
    parse_action_text,
)
from chamber.rollout.protocol import PolicyRequest, PolicyResponse, RolloutRequest, SleepablePolicy
from chamber.rollout.scheduler import AsyncRolloutPool
from tests.unit.test_rollout_pool import make_pool

REPO = Path(__file__).resolve().parents[2]
FRAME = np.full((8, 8, 3), 127, np.uint8)


def req(session: str = "s0", turn: int = 0, key: str | None = None, **obs: Any) -> PolicyRequest:
    observation = {"agentview": FRAME, "wrist": FRAME, "proprio": np.zeros(3, np.float32), **obs}
    return PolicyRequest(session, turn, observation, routing_key=key)


class MockServer:
    """vLLM / SGLang / VLA endpoints; `calls` holds `(path, headers, body)`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        self.chat_ids = True
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802 - http.server API
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                outer.calls.append((self.path, dict(self.headers), body))
                reply = outer.route(self.path, body)
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def route(self, path: str, body: dict[str, Any]) -> Any:
        if path == "/v1/chat/completions":
            choice: dict[str, Any] = {
                "message": {"role": "assistant", "content": "move: [0.1, -0.2, 0.3, 1.0]"},
                "logprobs": {
                    "content": [{"token": "x", "logprob": -0.1 * (i + 1)} for i in range(3)]
                },
            }
            if self.chat_ids:
                choice["token_ids"] = [501, 502, 503]
            return {"choices": [choice], "prompt_token_ids": [1, 2, 3, 4]}
        if path == "/generate":
            return {
                "text": "[[0.5, 0.5], [0.25, 0.25]]",
                "output_ids": [9, 8],
                "meta_info": {"output_token_logprobs": [[-0.5, 9, None], [-0.25, 8, None]]},
            }
        if path == "/infer_batch":
            n = len(body["observations"])
            return {"actions": [[[float(i), 0.0]] * 5 for i in range(n)]}
        return {"success": True}

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server() -> Iterator[MockServer]:
    srv = MockServer()
    yield srv
    srv.close()


# --------------------------------------------------------------------------- baselines


def test_random_policy_reads_the_action_spec_from_the_reset_observation() -> None:
    async def main() -> None:
        policy = RandomActionPolicy(seed=1, chunk=1)
        first = await policy.infer_batch([req(action_dim=4, action_low=-0.5, action_high=0.5)])
        later = await policy.infer_batch([req(turn=1)])  # Remembered per session.
        assert first[0].action.shape == later[0].action.shape == (4,)
        assert np.all(np.abs(np.concatenate([first[0].action, later[0].action])) <= 0.5)
        chunked = RandomActionPolicy(7, chunk=3)
        assert (await chunked.infer_batch([req()]))[0].action.shape == (3, 7)
        with pytest.raises(ValueError, match="action_dim"):
            await RandomActionPolicy().infer_batch([req("fresh")])
        await chunked.reload_weights("v9", None)
        assert chunked.version == "v9" and isinstance(chunked, SleepablePolicy)

    asyncio.run(main())


def test_callable_policy_accepts_sync_async_and_full_responses() -> None:
    reloads: list[str] = []

    async def act_async(request: PolicyRequest) -> PolicyResponse:
        return PolicyResponse(action=[1.0], response_ids=[5], logprobs=[-1.0])

    async def main() -> None:
        sync = CallablePolicy(lambda r: [r.turn * 1.0], version="a")
        [r] = await sync.infer_batch([req(turn=2)])
        assert r.action == [2.0] and r.policy_version == "a"
        full = CallablePolicy(act_async, on_reload=lambda v, ref: reloads.append(v))
        [r] = await full.infer_batch([req()])
        assert r.response_ids == [5] and r.policy_version == "callable"
        await full.reload_weights("v1", {"w": 1})
        assert reloads == ["v1"] and full.version == "v1"

    asyncio.run(main())


def test_parse_action_text() -> None:
    assert parse_action_text("action: [0.1, -2e-1, 3]") == [0.1, -0.2, 3]
    assert parse_action_text("[[1, 2], [3, 4]] done") == [[1, 2], [3, 4]]
    with pytest.raises(ValueError, match="no action"):
        parse_action_text("I would rather not")


def test_policies_import_no_optional_dependency() -> None:
    code = (
        "import sys, chamber.rollout.policies\n"
        "names = ('torch', 'transformers', 'httpx', 'lerobot', 'peft')\n"
        "bad = [m for m in names if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert out.returncode == 0, out.stderr


# --------------------------------------------------------------------------- VLM server


def test_openai_chat_policy_routes_sessions_and_keeps_exact_tokens(server: MockServer) -> None:
    async def main() -> None:
        policy = OpenAICompatVlmPolicy(server.url, "qwen-vl", session_body_field="session_id")
        out = await policy.infer_batch(
            [req("a", key="grp-1", instruction="push it", action_dim=4), req("b", key="grp-2")]
        )
        await policy.close()
        return out

    out = asyncio.run(main())
    assert [r.action for r in out] == [[0.1, -0.2, 0.3, 1.0]] * 2
    assert out[0].prompt_ids == [1, 2, 3, 4] and out[0].response_ids == [501, 502, 503]
    assert out[0].logprobs == pytest.approx([-0.1, -0.2, -0.3]) and out[0].policy_version == "v0"
    calls = [c for c in server.calls if c[0] == "/v1/chat/completions"]
    assert sorted(c[1]["X-Session-Id"] for c in calls) == ["grp-1", "grp-2"]
    body = calls[0][2]
    assert body["model"] == "qwen-vl" and body["logprobs"] and body["return_token_ids"]
    assert body["session_id"] in {"grp-1", "grp-2"}
    content = body["messages"][0]["content"]
    images = [c for c in content if c["type"] == "image_url"]
    assert len(images) == 2 and images[0]["image_url"]["url"].startswith("data:image/png;base64,")
    texts = [c["text"] for c in content if c["type"] == "text"]
    assert any("push it" in t for t in texts) or any("Task:" in t for t in texts)


def test_openai_policy_without_token_ids_trains_on_nothing(server: MockServer) -> None:
    server.chat_ids = False

    async def main() -> PolicyResponse:
        [r] = await OpenAICompatVlmPolicy(server.url).infer_batch([req()])
        return r

    r = asyncio.run(main())
    assert r.response_ids == [] and r.logprobs == [] and r.action == [0.1, -0.2, 0.3, 1.0]


def test_sglang_generate_token_in_token_out(server: MockServer) -> None:
    def builder(request: PolicyRequest, info: Any) -> dict[str, Any]:
        return {"input_ids": [11, 12, 13], "image_data": []}

    async def main() -> PolicyResponse:
        policy = OpenAICompatVlmPolicy(server.url, api="generate", prompt_builder=builder,
                                       sampling={"temperature": 0.7, "max_tokens": 8})  # fmt: skip
        [r] = await policy.infer_batch([req(key="g")])
        return r

    r = asyncio.run(main())
    assert r.prompt_ids == [11, 12, 13] and r.response_ids == [9, 8]
    assert r.logprobs == [-0.5, -0.25] and r.action == [[0.5, 0.5], [0.25, 0.25]]
    path, headers, body = server.calls[-1]
    assert path == "/generate" and headers["X-Session-Id"] == "g"
    assert body["sampling_params"] == {"temperature": 0.7, "max_new_tokens": 8}
    assert body["return_logprob"] is True and body["input_ids"] == [11, 12, 13]


def test_vlm_policy_control_plane_reload_sleep_wake(server: MockServer) -> None:
    async def main() -> OpenAICompatVlmPolicy:
        policy = OpenAICompatVlmPolicy(server.url)
        assert isinstance(policy, SleepablePolicy)
        await policy.reload_weights("step-3", "/ckpt/step-3")
        await policy.sleep(level=2)
        await policy.wake_up()
        return policy

    policy = asyncio.run(main())
    assert policy.version == "step-3"
    paths = [c[0] for c in server.calls]
    assert paths == ["/update_weights_from_disk", "/sleep?level=2", "/wake_up"]
    assert server.calls[0][2] == {"model_path": "/ckpt/step-3", "weight_version": "step-3"}


def test_vlm_policy_drives_a_rollout_with_aligned_token_streams(server: MockServer) -> None:
    async def main() -> Any:
        rollout = AsyncRolloutPool(
            make_pool(size=2), OpenAICompatVlmPolicy(server.url), max_turns=2
        )
        async with rollout:
            return await rollout.run([RolloutRequest("t", seed=0, group_id="g0")])

    [traj] = asyncio.run(main())
    traj.validate()
    assert traj.error is None and traj.num_turns == 2
    assert traj.input_ids == [1, 2, 3, 4, 501, 502, 503] * 2
    assert traj.assistant_loss_mask == [0, 0, 0, 0, 1, 1, 1] * 2
    assert {c[1]["X-Session-Id"] for c in server.calls} == {"g0"}


# --------------------------------------------------------------------------- VLA


def test_vla_http_client_batches_chunks_and_trims_the_horizon(server: MockServer) -> None:
    async def main() -> list[PolicyResponse]:
        vla = VlaPolicyClient(server_url=server.url, n_action_steps=2)
        requests = [req(f"s{i}", instruction=f"task {i}") for i in range(3)]
        return await vla.infer_batch(requests, routing_key="grp")

    out = asyncio.run(main())
    calls = [c for c in server.calls if c[0] == "/infer_batch"]
    assert len(calls) == 1  # One batched request for three episodes.
    obs = calls[0][2]["observations"]
    assert [o["prompt"] for o in obs] == ["task 0", "task 1", "task 2"]
    assert set(obs[0]["images"]) == {"agentview", "wrist"} and obs[0]["state"] == [0.0] * 3
    assert calls[0][1]["X-Session-Id"] == "grp"
    assert [r.action.shape for r in out] == [(2, 2)] * 3 and out[2].action[0, 0] == 2.0


def test_vla_client_needs_exactly_one_backend() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        VlaPolicyClient()
    with pytest.raises(ValueError, match="exactly one"):
        VlaPolicyClient(server_url="http://x", model=object())


def test_vla_in_process_model_is_batched_over_cameras_state_and_task() -> None:
    torch = pytest.importorskip("torch")

    class FakeVla(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))
            self.batches: list[dict] = []

        def predict_action_chunk(self, batch: dict) -> Any:
            self.batches.append(batch)
            return torch.zeros(len(batch["task"]), 4, 2) + self.w

    async def main() -> Any:
        model = FakeVla()
        vla = VlaPolicyClient(model=model, device="cpu")
        out = await vla.infer_batch([req("a", instruction="go"), req("b", instruction="stop")])
        await vla.reload_weights("v1", {"w": torch.full((1,), 3.0)})
        again = await vla.infer_batch([req("a", turn=1)])
        return model, out, again, vla

    model, out, again, vla = asyncio.run(main())
    batch = model.batches[0]
    assert batch["observation.images.agentview"].shape == (2, 3, 8, 8)
    assert batch["observation.state"].shape == (2, 3) and batch["task"] == ["go", "stop"]
    assert out[0].action.shape == (4, 2) and again[0].action[0, 0] == 3.0 and vla.version == "v1"


def test_reasoning_content_and_think_tags_are_preserved_end_to_end(server: MockServer) -> None:
    """Both `message.reasoning_content` (vLLM chat) and `<think>...</think>` survive into
    `TurnRecord.info` and veRL `AgentLoopOutput.extra_fields` without breaking action parsing."""
    from chamber.rollout.policies import split_reasoning
    from chamber.rollout.verl_adapter import to_agent_loop_output

    # 1) `<think>` scratchpad numbers never shadow the final action list.
    raw = "<think>Target is at [9, 9, 9], move gently.</think>\n[0.1, 0.2, 0.3]"
    reasoning, answer = split_reasoning(raw)
    assert "Target is at [9, 9, 9]" in reasoning and answer == "[0.1, 0.2, 0.3]"
    assert parse_action_text(raw) == [0.1, 0.2, 0.3]

    # 2) vLLM `reasoning_content` flows through PolicyResponse -> TurnRecord -> AgentLoopOutput.
    orig_route = server.route

    def route_with_reasoning(path: str, body: dict[str, Any]) -> Any:
        reply = orig_route(path, body)
        if path == "/v1/chat/completions":
            reply["choices"][0]["message"]["reasoning_content"] = "First align above the bowl."
        return reply

    server.route = route_with_reasoning  # type: ignore[method-assign]

    async def main() -> Any:
        policy = OpenAICompatVlmPolicy(server.url, model="qwen3-vl", api="chat")
        async with AsyncRolloutPool(make_pool(size=1), policy, max_turns=2) as pool:
            return await pool.run([RolloutRequest("t", seed=0)])

    [traj] = asyncio.run(main())
    assert traj.turns and traj.turns[0].info["reasoning"] == "First align above the bowl."
    assert traj.turns[0].info["policy_text"] == "move: [0.1, -0.2, 0.3, 1.0]"
    alo = to_agent_loop_output(traj)
    assert alo.extra_fields["turn_reasoning"][0] == "First align above the bowl."
    assert alo.extra_fields["turn_texts"][0] == "move: [0.1, -0.2, 0.3, 1.0]"
