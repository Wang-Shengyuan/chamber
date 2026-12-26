"""Sliding-window image budget for multimodal chat histories.

Messages use the OpenAI chat format. Images are `image_url` content blocks
with `data:image/png;base64,...` URLs. A block may carry a private
`"chamber_step"` key (the world step it shows); `ContextBudget.render()`
strips private keys so the output is a clean API payload.

Policy: keep at most `max_images` images. With `keep_first_image=True` (and a
budget of at least 2), the first image (the initial observation) always
survives and the rest of the budget goes to the most recent images. Evicted
images become a text placeholder; all text and tool-call history is kept.
"""

import copy
from dataclasses import asdict, dataclass
from typing import Any

PNG_DATA_URL_PREFIX = "data:image/png;base64,"
STEP_KEY = "chamber_step"
_PRIVATE_KEYS = (STEP_KEY,)


def image_block(png_b64: str, step: int | None = None, detail: str | None = None) -> dict:
    url: dict[str, Any] = {"url": PNG_DATA_URL_PREFIX + png_b64}
    if detail:
        url["detail"] = detail
    block: dict[str, Any] = {"type": "image_url", "image_url": url}
    if step is not None:
        block[STEP_KEY] = step
    return block


def text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def is_image_block(block: Any) -> bool:
    return isinstance(block, dict) and block.get("type") == "image_url"


def placeholder_text(step: int | None, ordinal: int) -> str:
    label = f"step {step}" if step is not None else f"image {ordinal}"
    return f"[image omitted due to context budget: {label}]"


@dataclass
class BudgetStats:
    images_total: int = 0
    images_kept: int = 0
    images_evicted: int = 0
    text_chars: int = 0
    image_bytes_b64: int = 0
    approx_text_tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def _image_positions(messages: list[dict[str, Any]]) -> list[tuple[int, int]]:
    positions = []
    for mi, msg in enumerate(messages):
        content = msg.get("content")
        if isinstance(content, list):
            positions.extend((mi, bi) for bi, block in enumerate(content) if is_image_block(block))
    return positions


def select_kept_images(n_images: int, max_images: int, keep_first_image: bool) -> set[int]:
    """Indices (in image order) of the images that survive the budget."""
    budget = max(int(max_images), 0)
    if n_images <= budget:
        return set(range(n_images))
    if budget == 0:
        return set()
    if keep_first_image and budget >= 2:
        return {0, *range(n_images - (budget - 1), n_images)}
    return set(range(n_images - budget, n_images))


class ContextBudget:
    def __init__(self, max_images: int = 4, keep_first_image: bool = True) -> None:
        if max_images < 0:
            raise ValueError("max_images must be >= 0")
        self.max_images = max_images
        self.keep_first_image = keep_first_image

    def render(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], BudgetStats]:
        """Return a trimmed deep copy of `messages`; the input is never mutated."""
        out = copy.deepcopy(messages)
        positions = _image_positions(out)
        kept = select_kept_images(len(positions), self.max_images, self.keep_first_image)
        stats = BudgetStats(images_total=len(positions))
        for ordinal, (mi, bi) in enumerate(positions):
            block = out[mi]["content"][bi]
            if ordinal in kept:
                stats.images_kept += 1
                url = (block.get("image_url") or {}).get("url", "")
                stats.image_bytes_b64 += max(len(url) - len(PNG_DATA_URL_PREFIX), 0)
            else:
                stats.images_evicted += 1
                out[mi]["content"][bi] = text_block(placeholder_text(block.get(STEP_KEY), ordinal))
        for msg in out:
            content = msg.get("content")
            if isinstance(content, str):
                stats.text_chars += len(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        for key in _PRIVATE_KEYS:
                            block.pop(key, None)
                        if block.get("type") == "text":
                            stats.text_chars += len(block.get("text", ""))
            for call in msg.get("tool_calls") or []:
                stats.text_chars += len(str((call.get("function") or {}).get("arguments", "")))
        stats.approx_text_tokens = (stats.text_chars + 3) // 4
        return out, stats


def count_images(messages: list[dict[str, Any]]) -> int:
    return len(_image_positions(messages))


__all__ = [
    "PNG_DATA_URL_PREFIX",
    "STEP_KEY",
    "BudgetStats",
    "ContextBudget",
    "count_images",
    "image_block",
    "is_image_block",
    "placeholder_text",
    "select_kept_images",
    "text_block",
]
