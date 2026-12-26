"""PEAR motion with the handoff's seven-delta chat protocol or PEAR's nested JSON.

Both Hub worlds return raw OpenGL frames with rows already reversed. To reproduce
raw[::-1, ::-1] we reverse columns only. Neither instruction nor pixel transforms
change the robot-base action frame. See PEAR-LICENSE.txt for prompt attribution.
"""

import json
import math
import re
from pathlib import Path

from chamber.rollout.harnesses.direct_vlm import DirectVLM
from chamber.rollout.harnesses.pear_dialog import HEADER, TEMPLATE, FairHistory
from chamber.rollout.policies import png_data_url
from chamber.rollout.protocol import PolicyError, StepResult

AXES = ("x", "y", "z", "roll", "pitch", "yaw")
FIELDS = tuple("d" + axis for axis in AXES) + ("dwidth",)
SIDES = {"left": "right", "right": "left"}
PROMPTS = {
    "uniagent": HEADER,
    "delta": (
        "You control a robot arm. Each observation gives arm and gripper state in centimeters "
        "and radians, then agentview and wrist images. Return one action as a JSON object with "
        "numeric changes dx, dy, dz, droll, dpitch, dyaw, dwidth.\nTask: {instruction}"
    ),
    "fair": (
        "You control a robot arm. Each observation contains agentview and wrist images, then "
        "arm and gripper state in centimeters and radians. Return one JSON object with numeric "
        "changes dx, dy, dz, droll, dpitch, dyaw, dwidth.\nTask: {instruction}"
    ),
    "pear": Path(__file__).with_name("pear_prompt.md").read_text(encoding="utf-8"),
}
REMINDER = (
    "The current camera frames follow. End your response with one json block containing "
    "the next action."
)


def mirror_instruction(text):
    return re.sub(r"\b(left|right)\b", lambda m: SIDES[m[1]], text)


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _delta(obj, protocol):
    if not isinstance(obj, dict):
        raise ValueError("expected a delta object")
    if protocol in ("delta", "pear") and set(obj) == {"arm", "gripper"}:
        arm, grip = obj["arm"], obj["gripper"]
        if not isinstance(arm, dict) or set(arm) != set(AXES) or not isinstance(grip, dict):
            raise ValueError("invalid arm or gripper")
        if set(grip) != {"width"}:
            raise ValueError("expected gripper width")
        row = [arm[k] for k in AXES] + [grip["width"]]
    else:
        if (
            protocol == "pear"
            or set(obj) - {"schema", "type"} != set(FIELDS)
            or obj.get("type", "ee_delta") != "ee_delta"
            or obj.get("schema", "pear-deltas-cm-rad-v2") != "pear-deltas-cm-rad-v2"
        ):
            raise ValueError("expected seven relative changes")
        row = [obj[k] for k in FIELDS]
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in row):
        raise ValueError("changes must be finite numbers")
    return list(map(float, row))


class Pear(DirectVLM):
    stop_on_malformed = True

    def __init__(self, request, config):
        super().__init__(request, config)
        opts = dict(config.harness_options or {})
        opts.update(request.metadata.get("harness_options", {}))
        self.protocol = opts.pop("protocol", "delta")
        self.fair = self.protocol in ("fair", "uniagent")
        self.dialog = FairHistory() if self.fair else None
        self.max_chunk = opts.pop("max_chunk", config.chunk if config.chunk > 1 else 4)
        self.rot180 = opts.pop("rot180", True)
        self.mirror = opts.pop("mirror_instruction", self.rot180 and not self.fair)
        self.instruction = opts.pop("instruction", None)
        if (
            opts
            or not isinstance(self.protocol, str)
            or self.protocol not in PROMPTS
            or type(self.max_chunk) is not int
            or self.max_chunk < 1
            or type(self.rot180) is not bool
            or type(self.mirror) is not bool
            or (self.instruction is not None and not isinstance(self.instruction, str))
        ):
            raise PolicyError("invalid PEAR harness options")

    def format_turn(self, observation, turn, history):
        messages = list(history)
        options = {}
        if self.protocol == "uniagent":
            options = {"chat_template": TEMPLATE, "stop": ["<|im_end|>"]}
            if messages:
                messages[-1] = {"role": "assistant", "content": self.dialog.last}
                if self.dialog.thinking:
                    return messages, options
        if not messages:
            task = self.instruction or observation.get("instruction", "")
            if self.mirror:
                task = mirror_instruction(task)
            self.task = task
            template = self.config.system_prompt or PROMPTS[self.protocol]
            messages.append({"role": "system", "content": template.replace("{instruction}", task)})
        state = observation.get("state") or {}
        if not all(k in state for k in ("arm", "gripper")):
            raise PolicyError("PEAR requires robot-base arm and gripper state")
        text = json.dumps({k: state[k] for k in ("arm", "gripper")}, allow_nan=False)
        if self.dialog and self.dialog.observe(self.task, text):
            messages = messages[:1]
        parts = [] if self.fair else [{"type": "text", "text": text + "\n\n" + REMINDER}]
        for name in ("agentview", "wrist"):
            if name not in observation:
                raise PolicyError(f"missing PEAR camera: {name}")
            image = observation[name]
            if self.rot180:
                image = image[:, ::-1].copy()
            if not self.fair:
                parts.append({"type": "text", "text": f"[{name}]"})
            parts.append({"type": "image_url", "image_url": {"url": png_data_url(image)}})
        if self.fair:
            parts.append({"type": "text", "text": text})
        messages.append({"role": "user", "content": parts})
        return messages, options

    def parse_action(self, text, reasoning):
        if self.protocol == "uniagent":
            body = self.dialog.accept(text)
            if body is None:
                return None
        else:
            body = text.rpartition("</think>")[2].strip().removesuffix("<|im_end|>").strip()
            if self.protocol == "delta":
                body = body.removeprefix("[acting]:").strip()
            if self.protocol == "fair":
                if reasoning:
                    self.dialog.cost += 32 + math.ceil(len(f"<think>\n{reasoning}\n</think>") / 2.8)
                self.dialog.cost += 32 + math.ceil(len(body) / 2)
        if "```" in body or self.protocol == "pear":
            match = re.search(r"```json\s*(\{.*\})\s*```$", body, re.S)
            if not match or body.count("```") != 2 or self.fair:
                raise ValueError("expected one final json block")
            body = match[1]
        try:
            obj = json.loads(body, object_pairs_hook=_unique)
            if isinstance(obj, dict) and "action_chunk" in obj and self.protocol == "delta":
                rows = obj["action_chunk"]
                if (
                    set(obj) - {"action_chunk", "k"}
                    or not isinstance(rows, list)
                    or not rows
                    or type(obj.get("k", len(rows))) is not int
                    or obj.get("k", len(rows)) != len(rows)
                ):
                    raise ValueError("invalid action chunk")
                return [_delta(row, self.protocol) for row in rows[: self.max_chunk]]
            return [_delta(obj, self.protocol)]
        except (RecursionError, OverflowError) as exc:
            raise ValueError("invalid delta") from exc

    async def execute(self, worker, action):
        if action is None:
            return StepResult({}, steps=0)
        return await worker.step_chunk(action)
