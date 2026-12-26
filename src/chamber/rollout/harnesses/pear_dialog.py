"""UniAgent handoff's fair evaluation dialogue over multimodal chat completions."""

import math
import re

HEADER = (
    "System: UniAgent [RUA]. Emit either a thinking turn or an acting turn "
    "with exactly one action.\n"
    "Task: {instruction}\n"
)

# Fixed server-side chat template. An observation can be followed by several
# assistant turns, with no new image or control step between thinking and acting.
# vLLM's OpenAI content format wraps even system and assistant text in parts.
TEMPLATE = r"""{%- for m in messages -%}
{%- if m.role == 'user' -%}
{{ 'Observation: ' }}
{%- for part in m.content -%}
{%- if part.type == 'text' -%}{{ part.text }}
{%- else -%}{{ '<|vision_start|><|image_pad|><|vision_end|>' }}
{%- endif -%}
{%- endfor -%}
{{ '\n' }}
{%- else -%}
{%- set text = m.content if m.content is string else m.content | map(attribute='text') | join -%}
{{ text if m.role == 'system' else 'Assistant ' + text + '<|im_end|>\n' }}
{%- endif -%}
{%- endfor -%}
{{ 'Assistant' }}"""


class FairHistory:
    """Roll over at observation boundaries only, using the reference cost estimate."""

    def __init__(self):
        self.cost = 0
        self.thinking = False

    def observe(self, task, state):
        price = 2 * 268 + math.ceil(len(state) / 2.2) + 28
        rollover = self.cost > 0 and self.cost + price > 6100
        if not self.cost or rollover:
            self.cost = math.ceil(len(HEADER.replace("{instruction}", task)) / 2.5) + 16
        self.cost += price
        return rollover

    def accept(self, text):
        text = text.removesuffix("<|im_end|>").strip()
        if "<|" in text:
            raise ValueError("unexpected special token")
        match = re.fullmatch(r"\[(thinking|acting)\]:\s*(.+)", text, re.S)
        if not match:
            raise ValueError("missing turn mode")
        mode, body = match.groups()
        body = body.strip()
        self.thinking = mode == "thinking"
        if self.thinking and (
            not body.startswith("<think>")
            or not body.endswith("</think>")
            or body.count("<think>") != 1
            or body.count("</think>") != 1
            or not body[7:-8].strip()
        ):
            raise ValueError("invalid thinking turn")
        self.cost += 32 + math.ceil(len(body) / (2.8 if self.thinking else 2.0))
        self.last = f"[{mode}]:\n{body}"
        return None if self.thinking else body
