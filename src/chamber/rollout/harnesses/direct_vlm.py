"""Structured actions over the direct episode loop.

Install an entry point in group `chamber.direct_vlm` and select its name with
`harness_runtime`. Its factory receives (request, config) once per episode. No
module path or executable is accepted from a remote client. Simulator-dependent
code belongs in the task's world adapter, behind worker.step().
"""

import json
from importlib.metadata import entry_points

from chamber.rollout.policies import images_of, png_data_url, split_reasoning
from chamber.rollout.protocol import PolicyError


class DirectVLM:
    """Default JSON object protocol. Override any hook independently."""

    stop_on_malformed = False

    def __init__(self, request, config):
        self.request = request
        self.config = config

    def format_turn(self, observation, turn, history):
        """Return (messages, sampling options) in a worker thread, serially per episode."""
        messages = list(history)
        if not messages and self.config.system_prompt:
            messages.append({"role": "system", "content": self.config.system_prompt})
        parts = [
            {"type": "image_url", "image_url": {"url": png_data_url(image)}}
            for image in images_of(observation).values()
        ]
        prompt = observation.get("instruction", "") if not turn else ""
        state = observation.get("state") or {}
        proprio = observation.get("proprio")
        if proprio is not None:
            state = {**state, "proprio": list(map(float, proprio))}
        parts.append(
            {
                "type": "text",
                "text": f"{prompt}\n{json.dumps(state)}\nReturn the next action as a JSON object.",
            }
        )
        messages.append({"role": "user", "content": parts})
        return messages, {}

    def parse_action(self, text, reasoning):
        """Return a structured action or raise ValueError to count a malformed turn."""
        _, answer = split_reasoning(text)
        try:
            action = json.loads(answer)
            json.dumps(action, allow_nan=False)
        except RecursionError as exc:
            raise ValueError("action nested too deeply") from exc
        if not isinstance(action, dict):
            raise ValueError("expected a JSON object")
        return action

    async def execute(self, worker, action):
        """Translate to one world action or a step_chunk call and return its StepResult."""
        return await worker.step(action)

    async def close(self, episode, *, post):
        """Finalize this session once, even if reset failed or the episode was cancelled.

        Await post(path, payload) for (status, body) on the same authenticated policy
        route. The result may be partial. Keep cleanup cancellable and idempotent.
        """


def load_adapter(name, request, config):
    if not name:
        return DirectVLM(request, config)
    matches = tuple(entry_points(group="chamber.direct_vlm", name=name))
    if len(matches) != 1:
        raise PolicyError("expected one installed direct-vlm adapter with the requested name")
    return matches[0].load()(request, config)
