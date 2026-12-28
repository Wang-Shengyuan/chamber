"""Harbor ATIF trajectories and a messages-format training JSONL (VLM / coding agents).

`export_atif` writes, per collected episode:

* `trajectories/<trial_id>.atif.json`: a Harbor ATIF document validated with Harbor's
  own `harbor.models.trajectories.Trajectory` model. Step 1 is the `user` instruction
  (with the initial camera frame); each later `agent` step is one tool call with its
  `observation` (text + `ImageSource` frame references, relative to the ATIF file).
  `final_metrics.extra` holds the verified reward and outcome; `extra.chamber` the
  task / physical metadata and failure diagnostics (errors, 403-blocked tools,
  exceptions, why the episode ended).
* `dataset.jsonl`: one OpenAI-messages record per episode (`messages`, `images`,
  `reward`, `outcome`, `task_id`, `metadata`) for SFT / DPO / GRPO. Image paths are
  relative to the pack root; tool results that carry frames are followed by a `user`
  message with those images (tool messages cannot hold images).

Frames are copied into `media/<trial_id>/`. Sources, in order of preference: the
agent's `vlm_trajectory.json` (real model messages, frames joined from the recording
by world step), the full-step recording `trajectory/steps.jsonl`, or the signed
`episode_record.json` steps with its keyframes. Observation text holds only what the
agent saw; the record's trusted per-step info goes to `step.extra.trusted_info`.
"""

import json
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harbor.models.trajectories import (
    Agent,
    ContentPart,
    FinalMetrics,
    ImageSource,
    Observation,
    ObservationResult,
    Step,
    ToolCall,
    Trajectory,
)

from chamber import __version__

ATIF_SCHEMA_VERSION = "ATIF-v1.6"  # Multimodal ContentPart / ImageSource (v1.6+).
TRAJECTORIES_DIR = "trajectories"
MEDIA_DIR = "media"
JSONL_NAME = "dataset.jsonl"
RECORDER_AGENT = "chamber-world-recorder"

_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")
_STEP_PNG = re.compile(r"step_(\d+)")


@dataclass
class AtifResult:
    n_trajectories: int = 0
    n_records: int = 0
    files: list[str] = field(default_factory=list)


def safe_id(text: str) -> str:
    return _SAFE.sub("_", text).strip("_") or "trial"


class _Media:
    """Copies frames into `media/<trial>/` and hands out pack-root-relative paths."""

    def __init__(self, out_dir: Path, trial_id: str) -> None:
        self.out_dir = out_dir
        self.rel_dir = f"{MEDIA_DIR}/{safe_id(trial_id)}"
        self.copied: dict[Path, str] = {}

    def add(self, src: Path) -> str | None:
        if not src.is_file():
            return None
        if src not in self.copied:
            rel = f"{self.rel_dir}/{src.name}"
            dst = self.out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            self.copied[src] = rel
        return self.copied[src]


def _image_part(rel: str) -> ContentPart:
    # ATIF files live in trajectories/: reference media relative to them.
    return ContentPart(type="image", source=ImageSource(media_type="image/png", path=f"../{rel}"))


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)


def _obs_text(step: dict[str, Any]) -> str:
    if not step.get("allowed", True):
        return f"ERROR (403): {(step.get('error') or {}).get('message', 'tool not allowed')}"
    if step.get("error"):
        err = step["error"]
        return f"ERROR ({err.get('type')}): {err.get('message')}"
    body = {
        "step": step.get("world_step"),
        "sim_time_s": step.get("sim_time_s"),
        "done": step.get("done"),
        "proprio": step.get("proprio"),
        "info": step.get("info"),
    }
    return json.dumps({k: v for k, v in body.items() if v not in (None, {})}, sort_keys=True)


# --------------------------------------------------------------------------- builders


def _instruction_step(ep: Any, media: _Media, initial_frames: Sequence[Path]) -> Step:
    text = ep.instruction or f"Task {ep.task_id}"
    parts = [ContentPart(type="text", text=text)]
    parts += [_image_part(rel) for p in initial_frames if (rel := media.add(p))]
    return Step(step_id=1, source="user", message=parts if len(parts) > 1 else text)


def _recorded_frames(ep: Any) -> tuple[list[Path], dict[int, list[Path]]]:
    """Initial frames and frames per executed `world_step` from the recording."""
    base = ep.trajectory_dir
    if base is None:
        return [], {}
    initial = [base / r for r in (ep.meta.get("initial_observation") or {}).get("frame_paths", [])]
    by_step: dict[int, list[Path]] = {}
    for s in ep.steps:
        if s.get("executed") and isinstance(s.get("world_step"), int):
            by_step[s["world_step"]] = [base / r for r in s.get("frame_paths") or []]
    return initial, by_step


def _steps_from_recording(ep: Any, media: _Media) -> tuple[list[Step], str]:
    initial, _ = _recorded_frames(ep)
    steps = [_instruction_step(ep, media, initial)]
    for s in ep.steps:
        call_id = f"call_{int(s.get('step_index', len(steps))):04d}"
        args = dict(s.get("args") or {})
        if s.get("hold_seconds") is not None:
            args.setdefault("seconds", s["hold_seconds"])
        parts = [ContentPart(type="text", text=_obs_text(s))]
        base = ep.trajectory_dir
        for rel in s.get("frame_paths") or []:
            copied = media.add(base / rel) if base is not None else None
            if copied:
                parts.append(_image_part(copied))
        extra = {
            k: s.get(k)
            for k in (
                "world_step",
                "sim_time_s",
                "allowed",
                "executed",
                "action",
                "reward_delta",
                "done",
                "error",
            )
            if s.get(k) is not None
        }
        steps.append(
            Step(
                step_id=len(steps) + 1,
                source="agent",
                message="",
                tool_calls=[
                    ToolCall(tool_call_id=call_id, function_name=str(s["tool"]), arguments=args)
                ],
                observation=Observation(
                    results=[ObservationResult(source_call_id=call_id, content=parts)]
                ),
                extra=extra or None,
            )
        )
    return steps, "trajectory/steps.jsonl"


def _keyframes_by_step(ep: Any) -> dict[int, list[Path]]:
    out: dict[int, list[Path]] = {}
    for p in ep.keyframes:
        m = _STEP_PNG.search(p.stem)
        if m:
            out.setdefault(int(m.group(1)), []).append(p)
    return out


def _steps_from_record(ep: Any, media: _Media) -> tuple[list[Step], str]:
    frames = _keyframes_by_step(ep)
    steps = [_instruction_step(ep, media, frames.get(0, []))]
    for rec in (ep.record or {}).get("steps") or []:
        action = rec.get("action") or {}
        call_id = f"call_{int(rec.get('step', len(steps))):04d}"
        args = dict(action.get("args") or {})
        if action.get("hold_seconds") is not None:
            args.setdefault("seconds", action["hold_seconds"])
        parts = [ContentPart(type="text", text=json.dumps({"step": rec.get("step")}))]
        parts += [
            _image_part(r) for p in frames.get(int(rec.get("step", -1)), []) if (r := media.add(p))
        ]
        steps.append(
            Step(
                step_id=len(steps) + 1,
                source="agent",
                message="",
                tool_calls=[
                    ToolCall(
                        tool_call_id=call_id,
                        function_name=str(action.get("tool", "unknown")),
                        arguments=args,
                    )
                ],
                observation=Observation(
                    results=[ObservationResult(source_call_id=call_id, content=parts)]
                ),
                extra={
                    "world_step": rec.get("step"),
                    "sim_time_s": rec.get("sim_time_s"),
                    "trusted_info": rec.get("info"),
                },
            )
        )
    return steps, "episode_record.json"


def _steps_from_vlm(ep: Any, media: _Media) -> tuple[list[Step], str]:
    initial, by_step = _recorded_frames(ep)
    if not initial and not by_step:
        kf = _keyframes_by_step(ep)
        initial, by_step = kf.get(0, []), kf
    steps = [_instruction_step(ep, media, initial)]
    for turn in ep.vlm_trajectory.get("turns") or []:
        response = turn.get("response") or {}
        calls = response.get("tool_calls") or []
        tool_calls = [
            ToolCall(
                tool_call_id=str(c.get("id") or f"turn{turn.get('turn')}_{i}"),
                function_name=str(c.get("name")),
                arguments=c.get("arguments") if isinstance(c.get("arguments"), dict) else {},
            )
            for i, c in enumerate(calls)
        ]
        ids = {tc.tool_call_id for tc in tool_calls}
        results = []
        for r in turn.get("tool_results") or []:
            text = ("ERROR: " if r.get("is_error") else "") + _text(r.get("text") or "")
            parts = [ContentPart(type="text", text=text)]
            if r.get("n_images") and isinstance(r.get("step"), int):
                parts += [_image_part(x) for p in by_step.get(r["step"], []) if (x := media.add(p))]
            source = str(r.get("id")) if str(r.get("id")) in ids else None
            results.append(ObservationResult(source_call_id=source, content=parts))
        extra = {k: turn.get(k) for k in ("turn", "context", "error") if turn.get(k) is not None}
        if response.get("finish_reason"):
            extra["finish_reason"] = response["finish_reason"]
        steps.append(
            Step(
                step_id=len(steps) + 1,
                source="agent",
                message=response.get("text") or "",
                model_name=ep.agent.get("model"),
                tool_calls=tool_calls or None,
                observation=Observation(results=results) if results else None,
                extra=extra or None,
            )
        )
    return steps, "agent/vlm_trajectory.json"


def _diagnostics(ep: Any) -> dict[str, Any]:
    errors = [
        {"step_index": s.get("step_index"), "tool": s.get("tool"), **(s.get("error") or {})}
        for s in ep.steps
        if s.get("error")
    ]
    blocked = sorted({str(s.get("tool")) for s in ep.steps if s.get("allowed") is False})
    out = {
        "exception": ep.exception,
        "recording_error": ep.meta.get("error"),
        "end_reason": ep.meta.get("end_reason"),
        "finished": ep.meta.get("finished", (ep.record or {}).get("finished")),
        "n_blocked": ep.meta.get(
            "n_blocked", len([s for s in ep.steps if not s.get("allowed", True)])
        ),
        "blocked_tools": blocked,
        "errors": errors,
        "record_reason": ep.record_reason,
        "vlm_error": (ep.vlm_trajectory or {}).get("error"),
        "vlm_stop_reason": (ep.vlm_trajectory or {}).get("stop_reason"),
    }
    return {k: v for k, v in out.items() if v not in (None, [], "")}


def build_trajectory(ep: Any, out_dir: Path) -> Trajectory:
    """One Harbor `Trajectory` for an episode (frames copied under `out_dir/media`)."""
    media = _Media(Path(out_dir), ep.trial_id)
    vlm_turns = (ep.vlm_trajectory or {}).get("turns")
    if vlm_turns:
        steps, source = _steps_from_vlm(ep, media)
    elif ep.steps:
        steps, source = _steps_from_recording(ep, media)
    else:
        steps, source = _steps_from_record(ep, media)
    totals = (ep.vlm_trajectory or {}).get("totals") or {}
    tool_names = ep.meta.get("tools") or []
    agent = Agent(
        name=ep.agent.get("name") or RECORDER_AGENT,
        version=str(ep.agent.get("version") or __version__),
        model_name=ep.agent.get("model"),
        tool_definitions=[{"name": t} for t in tool_names] or None,
        extra={"track": ep.track} if ep.track else None,
    )
    return Trajectory(
        schema_version=ATIF_SCHEMA_VERSION,
        session_id=ep.trial_id,
        trajectory_id=f"chamber:{ep.trial_id}",
        agent=agent,
        steps=steps,
        notes=f"Chamber episode exported by chamber pack ({source})",
        final_metrics=FinalMetrics(
            total_prompt_tokens=totals.get("prompt_tokens"),
            total_completion_tokens=totals.get("completion_tokens"),
            total_steps=len(steps),
            extra={
                "reward": ep.reward,
                "rewards": ep.rewards,
                "reward_source": ep.reward_source,
                "reward_valid": ep.reward_valid,
                "trainable": ep.trainable,
                "error_kind": ep.error_kind,
                "outcome": ep.outcome,
                "success": ep.success,
                "record_verified": ep.record_verified,
                "trajectory_verified": ep.trajectory_verified,
                "world_steps": ep.n_steps,
            },
        ),
        extra={
            "chamber": {
                "trial_id": ep.trial_id,
                "task_id": ep.task_id,
                "instruction": ep.instruction,
                "engine": ep.engine,
                "seed": ep.seed,
                "track": ep.track,
                "embodiment": ep.embodiment,
                "action_space": ep.action_space,
                "proprio_layout": ep.proprio_layout,
                "world_config": ep.meta.get("world_config"),
                "cameras": ep.meta.get("cameras"),
                "task": ep.task_meta,
                "outcome": ep.outcome,
                "source": source,
                "media_root": "..",
                "diagnostics": _diagnostics(ep),
            }
        },
    )


# --------------------------------------------------------------------------- jsonl


def trajectory_to_record(traj: Trajectory, ep: Any) -> dict[str, Any]:
    """An OpenAI-messages training record (image paths relative to the pack root)."""
    images: list[str] = []
    messages: list[dict[str, Any]] = []

    def content(parts: str | list[ContentPart]) -> tuple[Any, list[dict[str, Any]]]:
        if isinstance(parts, str):
            return parts, []
        texts, imgs = [], []
        for p in parts:
            if p.type == "text":
                texts.append({"type": "text", "text": p.text})
            elif p.type == "image" and p.source is not None:
                rel = p.source.path.removeprefix("../")
                images.append(rel)
                imgs.append({"type": "image", "image": rel})
        return texts, imgs

    for step in traj.steps:
        if step.source in ("user", "system"):
            texts, imgs = content(step.message)
            body = texts + imgs if isinstance(texts, list) else texts
            messages.append({"role": step.source, "content": body})
            continue
        assistant: dict[str, Any] = {
            "role": "assistant",
            "content": step.message if isinstance(step.message, str) else "",
        }
        if step.tool_calls:
            assistant["tool_calls"] = [
                {
                    "id": tc.tool_call_id,
                    "type": "function",
                    "function": {"name": tc.function_name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in step.tool_calls
            ]
        messages.append(assistant)
        frames: list[dict[str, Any]] = []
        for result in step.observation.results if step.observation else []:
            texts, imgs = content(result.content or "")
            text = texts if isinstance(texts, str) else "\n".join(t["text"] for t in texts)
            if result.source_call_id is not None:
                messages.append(
                    {"role": "tool", "tool_call_id": result.source_call_id, "content": text}
                )
            elif text:
                messages.append({"role": "user", "content": text})
            frames += imgs
        if frames:
            messages.append({"role": "user", "content": frames})
    chamber = (traj.extra or {}).get("chamber", {})
    return {
        "id": ep.trial_id,
        "task_id": ep.task_id,
        "messages": messages,
        "images": images,
        "reward": ep.reward,
        "outcome": ep.outcome,
        "success": ep.success,
        "metadata": {
            "rewards": ep.rewards,
            "reward_source": ep.reward_source,
            "reward_valid": ep.reward_valid,
            "trainable": ep.trainable,
            "error_kind": ep.error_kind,
            "engine": ep.engine,
            "seed": ep.seed,
            "track": ep.track,
            "embodiment": ep.embodiment,
            "action_space": ep.action_space,
            "agent": ep.agent,
            "record_verified": ep.record_verified,
            "trajectory_verified": ep.trajectory_verified,
            "source": chamber.get("source"),
            "diagnostics": chamber.get("diagnostics"),
            "atif": f"{TRAJECTORIES_DIR}/{safe_id(ep.trial_id)}.atif.json",
        },
    }


def export_atif(
    episodes: Sequence[Any],
    out_dir: Path,
    *,
    write_atif: bool = True,
    write_jsonl: bool = True,
) -> AtifResult:
    """Write ATIF JSON per episode and / or `dataset.jsonl`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = AtifResult()
    lines: list[str] = []
    for ep in episodes:
        traj = build_trajectory(ep, out_dir)
        # Round-trip through Harbor's model: what we write is what Harbor accepts.
        doc = Trajectory.model_validate(traj.to_json_dict()).to_json_dict()
        if write_atif:
            rel = f"{TRAJECTORIES_DIR}/{safe_id(ep.trial_id)}.atif.json"
            path = out_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
            result.files.append(rel)
            result.n_trajectories += 1
        if write_jsonl:
            lines.append(
                json.dumps(trajectory_to_record(traj, ep), ensure_ascii=False, default=str)
            )
            result.n_records += 1
    if write_jsonl:
        (out_dir / JSONL_NAME).write_text("".join(line + "\n" for line in lines))
        result.files.append(JSONL_NAME)
    return result


__all__ = [
    "ATIF_SCHEMA_VERSION",
    "JSONL_NAME",
    "MEDIA_DIR",
    "TRAJECTORIES_DIR",
    "AtifResult",
    "build_trajectory",
    "export_atif",
    "safe_id",
    "trajectory_to_record",
]
