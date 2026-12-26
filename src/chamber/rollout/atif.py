"""Harbor ATIF v1.6 trajectories of rollout episodes (`RolloutTrajectory` -> `.atif.json`).

The canonical trajectory format of `chamber run --mode rl`. Each episode becomes one
Harbor ATIF-v1.6 document (`harbor.models.trajectories.Trajectory` validates it), written
without importing Harbor (stdlib + `chamber.sdk.frames` only), so simulator workers and
trainers can use it anywhere:

* one `user` step per turn: what the environment showed the policy (text + `ImageSource`
  PNG references when the turn kept its camera frames and a `media_dir` is given);
* one `agent` step per turn: the policy's text `message`, its `reasoning_content`
  (`turn.info["reasoning"]`), the action as an `act` tool call, the environment's answer
  as the tool call's `observation`, and token-level `metrics` (`prompt_token_ids`,
  `completion_token_ids`, `logprobs`) for RL training without retokenization drift;
* `final_metrics`: `total_steps`, token totals and `extra` with the verified `reward`,
  `success`, `reward_breakdown`, `policy_versions`, `group_id` and `staleness`.

`harness_episode_atif_dict` does the same for a coding-harness episode (a build task's
mini-swe-agent run, `chamber.rollout.harness.run_build_episode`): one step per message of
the harness's own trajectory (`system` / `user` / `agent`), images replaced by a text
stand-in, and the verifier's `reward` / `success` / `reward_breakdown` in `final_metrics`.
"""

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from chamber.rollout.protocol import RolloutTrajectory, TurnRecord

ATIF_SCHEMA_VERSION = "ATIF-v1.6"
AGENT_NAME = "chamber-rollout"
ACT_TOOL = "act"
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_id(text: str) -> str:
    """A file-name-safe id (`grp-abc/0` -> `grp-abc_0`)."""
    return _SAFE.sub("_", text).strip("_") or "episode"


def _version() -> str:
    import chamber  # The package root only: no edge to another subpackage.

    return str(getattr(chamber, "__version__", "unknown"))


def _jsonable(value: Any) -> Any:
    """Plain JSON values of numpy arrays / scalars, tuples, paths and nested containers."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return str(value)


def _frames(turn: TurnRecord) -> dict[str, Any]:
    """The camera frames a turn kept (`H x W x C` arrays; shapes alone are not frames)."""
    return {k: v for k, v in turn.multi_modal.items() if getattr(v, "ndim", 0) == 3}


def _image_parts(
    traj: RolloutTrajectory, turn: TurnRecord, media_dir: Path | None, media_rel: str
) -> list[dict[str, Any]]:
    frames = _frames(turn)
    if media_dir is None or not frames:
        return []
    from chamber.sdk.frames import frame_png

    media_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for cam, frame in sorted(frames.items()):
        name = f"{safe_id(traj.request.session_id)}_t{turn.turn:04d}_{safe_id(cam)}.png"
        (media_dir / name).write_bytes(frame_png(frame))
        rel = f"{media_rel.rstrip('/')}/{name}" if media_rel else name
        parts.append({"type": "image", "source": {"media_type": "image/png", "path": rel}})
    return parts


def _observation_step(
    step_id: int,
    traj: RolloutTrajectory,
    turn: TurnRecord,
    media_dir: Path | None,
    media_rel: str,
) -> dict[str, Any]:
    req = traj.request
    text = (
        f"Observation of turn {turn.turn} (task {Path(str(req.task_dir)).name}, seed {req.seed})."
    )
    shapes = {k: list(getattr(v, "shape", v)) for k, v in turn.multi_modal.items() if v is not None}
    images = _image_parts(traj, turn, media_dir, media_rel)
    step: dict[str, Any] = {
        "step_id": step_id,
        "source": "user",
        "message": [{"type": "text", "text": text}, *images] if images else text,
    }
    extra = {"turn": turn.turn, "cameras": _jsonable(shapes)} if shapes else {"turn": turn.turn}
    step["extra"] = extra
    return step


def _agent_step(step_id: int, traj: RolloutTrajectory, turn: TurnRecord) -> dict[str, Any]:
    action = _jsonable(turn.action)
    info = turn.info or {}
    call_id = f"call-{safe_id(traj.request.session_id)}-{turn.turn}"
    message = info.get("policy_text")
    if not isinstance(message, str) or not message:
        message = json.dumps(action)
    feedback = {
        "reward": float(turn.reward),
        "sim_steps": int(turn.sim_steps),
        **{
            k: _jsonable(v)
            for k, v in info.items()
            if k not in ("policy_text", "reasoning") and _jsonable(v) is not None
        },
    }
    step: dict[str, Any] = {
        "step_id": step_id,
        "source": "agent",
        "message": message,
        "tool_calls": [
            {"tool_call_id": call_id, "function_name": ACT_TOOL, "arguments": {"action": action}}
        ],
        "observation": {"results": [{"source_call_id": call_id, "content": json.dumps(feedback)}]},
        "metrics": {
            "prompt_tokens": len(turn.prompt_ids),
            "completion_tokens": len(turn.response_ids),
            "prompt_token_ids": [int(t) for t in turn.prompt_ids],
            "completion_token_ids": [int(t) for t in turn.response_ids],
            "logprobs": [float(x) for x in turn.logprobs],
        },
        "extra": {
            "turn": turn.turn,
            "reward": float(turn.reward),
            "sim_steps": int(turn.sim_steps),
            **{
                k: info[k]
                for k in ("terminated", "truncated", "end_reason", "applied_steps")
                if k in info
            },
            "policy_version": turn.policy_version,
            "policy_version_id": int(turn.policy_version_id),
        },
    }
    reasoning = info.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        step["reasoning_content"] = reasoning
    if turn.policy_version:
        step["model_name"] = turn.policy_version
    return step


def to_atif_dict(
    traj: RolloutTrajectory,
    *,
    media_dir: Path | None = None,
    media_rel: str = "media",
    agent_name: str = AGENT_NAME,
    model_name: str | None = None,
) -> dict[str, Any]:
    """One rollout episode as a Harbor ATIF-v1.6 document (a JSON-ready dict).

    Camera frames kept on the turns (`AsyncRolloutPool(keep_images=True)`) are written
    as PNGs into `media_dir` and referenced as `<media_rel>/<file>`, i.e. relative to the
    ATIF file when `media_dir` sits next to it under `media_rel`.
    """
    req = traj.request
    steps: list[dict[str, Any]] = []
    for turn in traj.turns:
        steps.append(_observation_step(len(steps) + 1, traj, turn, media_dir, media_rel))
        steps.append(_agent_step(len(steps) + 1, traj, turn))
    if not steps:  # ATIF needs one step; a failed reset still records its task.
        text = f"Task {Path(str(req.task_dir)).name}, seed {req.seed}: no turn was played."
        steps.append({"step_id": 1, "source": "user", "message": text})
    prompt_tokens = sum(len(t.prompt_ids) for t in traj.turns)
    completion_tokens = sum(len(t.response_ids) for t in traj.turns)
    extra: dict[str, Any] = {
        "reward": float(traj.episode_reward),
        "success": bool(traj.success),
        "reward_breakdown": {k: float(v) for k, v in traj.reward_breakdown.items()},
        "policy_versions": list(traj.policy_versions),
        "group_id": req.group_id,
        "staleness": int(traj.staleness),
        "stale": bool(traj.stale),
        "turn_rewards": [float(r) for r in traj.turn_rewards],
        **traj.episode_metrics(),
        "num_turns": traj.num_turns,
        "error": traj.error,
        "error_kind": traj.error_kind,
        "done": traj.done,
        "terminated": traj.terminated,
        "truncated": traj.truncated,
        "end_reason": traj.end_reason,
        "applied_steps": traj.applied_steps,
    }
    return {
        "schema_version": ATIF_SCHEMA_VERSION,
        "session_id": req.session_id,
        "agent": {
            "name": agent_name,
            "version": _version(),
            "model_name": model_name
            or (traj.policy_versions[-1] if traj.policy_versions else None),
        },
        "steps": steps,
        "final_metrics": {
            "total_prompt_tokens": prompt_tokens,
            "total_completion_tokens": completion_tokens,
            "total_steps": len(steps),
            "extra": extra,
        },
        "extra": {
            "task_dir": str(req.task_dir),
            "seed": req.seed,
            "reset_info": _jsonable(traj.reset_info),
            "prompt_id": req.prompt_id,
            "group_id": req.group_id,
            "metadata": _jsonable(dict(req.metadata)),
            "worker_id": traj.worker_id,
            "worker_reused": traj.worker_reused,
            "timing": traj.timing.to_dict(),
        },
    }


_ROLE_SOURCES = {"system": "system", "assistant": "agent"}


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, Mapping) and part.get("type") == "text":
                parts.append(str(part.get("text") or ""))
            elif isinstance(part, Mapping):
                parts.append("[image]")
        return "\n".join(parts)
    return "" if content is None else str(content)


def harness_episode_atif_dict(
    episode: Any,
    *,
    session_id: str,
    task_dir: str | Path,
    seed: int,
    agent_name: str = "mini-swe-agent",
    model_name: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One coding-harness episode (`SkycapEpisode`-like) as a Harbor ATIF-v1.6 document."""
    steps: list[dict[str, Any]] = []
    for message in getattr(episode, "messages", []) or []:
        role = str(message.get("role") or "user")
        steps.append(
            {
                "step_id": len(steps) + 1,
                "source": _ROLE_SOURCES.get(role, "user"),
                "message": _message_text(message.get("content")),
            }
        )
    if not steps:
        text = f"Task {Path(str(task_dir)).name}, seed {seed}: the harness recorded no message."
        steps.append({"step_id": 1, "source": "user", "message": text})
    final = {
        "reward": float(episode.reward),
        "success": bool(episode.success),
        "reward_breakdown": {k: float(v) for k, v in episode.breakdown.items()},
        **episode.metrics(),
        "turns": int(episode.turns),
        "harness_exit_code": episode.harness_exit_code,
        "submitted": bool(episode.submitted),
    }
    timing = {
        "setup_sec": float(episode.reset_sec),
        "agent_sec": float(episode.policy_sec),
        "verify_sec": float(episode.verify_sec),
    }
    return {
        "schema_version": ATIF_SCHEMA_VERSION,
        "session_id": session_id,
        "agent": {"name": agent_name, "version": _version(), "model_name": model_name},
        "steps": steps,
        "final_metrics": {"total_steps": len(steps), "extra": final},
        "extra": {
            "task_dir": str(task_dir),
            "seed": seed,
            "reset_info": _jsonable(getattr(episode, "reset_info", {})),
            "timing": timing,
            **_jsonable(dict(extra or {})),
        },
    }


def export_rollout_atif(
    trajectories: Sequence[RolloutTrajectory], out_dir: Path, **kwargs: Any
) -> list[Path]:
    """Write `out_dir/trajectories/<session>.atif.json` per episode (frames under `media/`)."""
    root = Path(out_dir) / "trajectories"
    root.mkdir(parents=True, exist_ok=True)
    media = root / "media"
    paths = []
    for traj in trajectories:
        doc = to_atif_dict(traj, media_dir=media, media_rel="media", **kwargs)
        path = root / f"{safe_id(traj.request.session_id)}.atif.json"
        path.write_text(json.dumps(doc, indent=2) + "\n")
        paths.append(path)
    return paths


__all__ = [
    "ATIF_SCHEMA_VERSION",
    "export_rollout_atif",
    "harness_episode_atif_dict",
    "safe_id",
    "to_atif_dict",
]
