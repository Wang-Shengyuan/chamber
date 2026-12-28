"""Collect Chamber / Harbor trials from job directories into `Episode`s.

A trial is any directory holding a Harbor trial `result.json` (it has `trial_name`), or,
for raw local runs, any artifacts dir with `episode_record.json` or
`trajectory/episode_meta.json`. Per trial the collector reads:

* `verifier/reward.json` and `result.json` (`verifier_result.rewards`, exception,
  agent info, task path), `config.json`;
* the signed `episode_record.json` (verified with the trial's `.chamber_record_secret`
  when present: `record_verified` is True / False / None = not checkable) and its
  keyframes;
* the full-step recording `trajectory/steps.jsonl` + `episode_meta.json`
  (`trajectory_verified` likewise, via `trajectory.sig`);
* `agent/vlm_trajectory.json` (model messages), the task's `task.toml` /
  `instruction.md` (from `result.json` or `--task-dir`).

Outcome: Harbor trials require a valid verifier reward. Raw local recordings may
use the record or recording instead. Invalid trials remain visible as errors and
cannot be exported as passing examples or as genuine policy failures.
"""

import json
import math
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from chamber import __version__
from chamber.runtime.recording import (
    META_NAME,
    STEPS_NAME,
    SUCCESS_THRESHOLD,
    verify_trajectory,
)
from chamber.sdk.record import RECORD_NAME, load_verified_record, read_trial_secret
from chamber.sdk.world import TRAJECTORY_DIR_NAME
from chamber.spec.dataset import read_task
from chamber.spec.digest import file_sha256

MANIFEST_NAME = "chamber_pack_manifest.json"
PACK_VERSION = "chamber.pack/1"
VLM_TRAJECTORY = "vlm_trajectory.json"

Outcome = Literal["success", "failure", "error"]
OutcomeFilter = Literal["all", "success", "failure", "error"]
FILTERS: tuple[str, ...] = ("all", "success", "failure", "error")


@dataclass
class Episode:
    """One trial, normalized for export."""

    trial_id: str
    trial_dir: Path
    job_dir: Path | None
    task_id: str
    outcome: Outcome
    success: bool
    reward: float
    rewards: dict[str, Any]
    reward_source: str | None
    instruction: str | None = None
    task_dir: Path | None = None
    engine: str | None = None
    seed: int | None = None
    track: str | None = None
    embodiment: str | None = None
    action_space: str | None = None
    proprio_layout: str | None = None
    agent: dict[str, Any] = field(default_factory=dict)
    exception: str | None = None
    record: dict[str, Any] | None = None
    record_verified: bool | None = None
    record_reason: str | None = None
    artifacts_dir: Path | None = None
    keyframes: list[Path] = field(default_factory=list)
    trajectory_dir: Path | None = None
    trajectory_verified: bool | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    vlm_trajectory: dict[str, Any] | None = None
    task_meta: dict[str, Any] = field(default_factory=dict)
    reward_valid: bool = True
    trainable: bool = True
    error_kind: str | None = None

    @property
    def has_full_steps(self) -> bool:
        return bool(self.steps)

    @property
    def n_steps(self) -> int:
        if self.steps:
            return sum(1 for s in self.steps if s.get("executed"))
        return int((self.record or {}).get("total_steps") or 0)

    def summary(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "task_id": self.task_id,
            "outcome": self.outcome,
            "reward": self.reward,
            "rewards": self.rewards,
            "reward_source": self.reward_source,
            "reward_valid": self.reward_valid,
            "trainable": self.trainable,
            "error_kind": self.error_kind,
            "seed": self.seed,
            "track": self.track,
            "engine": self.engine,
            "n_steps": self.n_steps,
            "full_steps": self.has_full_steps,
            "record_verified": self.record_verified,
            "trajectory_verified": self.trajectory_verified,
            "exception": self.exception,
            "agent": self.agent.get("name"),
            "model": self.agent.get("model"),
            "trial_dir": str(self.trial_dir),
        }


# --------------------------------------------------------------------------- io


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue  # A torn last line of a killed world.
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _is_trial_result(data: Any) -> bool:
    return isinstance(data, dict) and "trial_name" in data


# --------------------------------------------------------------------------- discovery


def find_trials(job_dir: Path) -> list[Path]:
    """Trial dirs under `job_dir` (itself included)."""
    job_dir = Path(job_dir)
    trials: set[Path] = set()
    for path in sorted(job_dir.rglob("result.json")):
        if _is_trial_result(_json(path)):
            trials.add(path.parent)
    raw: set[Path] = set()
    for name in (RECORD_NAME, f"{TRAJECTORY_DIR_NAME}/{META_NAME}"):
        for path in job_dir.rglob(name):
            artifacts = path.parent if name == RECORD_NAME else path.parent.parent
            if not any(t == artifacts or t in artifacts.parents for t in trials):
                raw.add(artifacts)
    return sorted(trials | raw)


def _artifacts_dir(trial_dir: Path) -> Path | None:
    """The shallowest dir under the trial holding the episode record or recording."""
    hits = [p.parent for p in trial_dir.rglob(RECORD_NAME)]
    hits += [p.parent.parent for p in trial_dir.rglob(f"{TRAJECTORY_DIR_NAME}/{STEPS_NAME}")]
    if not hits:
        return None
    return min(hits, key=lambda p: (len(p.parts), str(p)))


def _task_index(task_dirs: Sequence[Path]) -> dict[str, Path]:
    """`[task].name` (and dir name) -> task dir, for every task.toml under `task_dirs`."""
    index: dict[str, Path] = {}
    for root in task_dirs:
        root = Path(root)
        tomls = [root / "task.toml"] if (root / "task.toml").is_file() else []
        tomls += sorted(root.glob("*/task.toml"))
        for toml in tomls:
            try:
                name = tomllib.loads(toml.read_text()).get("task", {}).get("name")
            except (OSError, tomllib.TOMLDecodeError):
                continue
            index.setdefault(toml.parent.name, toml.parent)
            if name:
                index.setdefault(name, toml.parent)
                index.setdefault(name.rsplit("/", 1)[-1], toml.parent)
    return index


def _task_meta(task_dir: Path | None) -> tuple[dict[str, Any], str | None]:
    """A summary of the task's `[metadata.chamber]` and its instruction."""
    if task_dir is None or not (task_dir / "task.toml").is_file():
        return {}, None
    try:
        raw = read_task(task_dir)
    except (OSError, tomllib.TOMLDecodeError):
        return {}, None
    chamber = raw.get("metadata", {}).get("chamber", {}) or {}
    world = chamber.get("world") or {}
    controls = world.get("controls") or {}
    action_space = world.get("action_space") or next(
        (c.get("convention") for c in controls.values() if c.get("convention")), None
    )
    meta = {
        "name": raw.get("task", {}).get("name"),
        "format": chamber.get("format"),
        "kind": chamber.get("kind"),
        "engine": chamber.get("engine"),
        "engine_lock": chamber.get("engine_lock"),
        "embodiment": chamber.get("embodiment"),
        "source": chamber.get("source"),
        "action_space": action_space,
        "proprio_layout": world.get("proprio_layout"),
        "observe": world.get("observe"),
        "max_steps": world.get("max_steps"),
        "controls": controls,
        "reward_keys": (chamber.get("verify") or {}).get("reward_keys"),
    }
    instruction = raw.get("task", {}).get("description") or None
    path = task_dir / "instruction.md"
    if path.is_file():
        instruction = path.read_text().strip() or None
    return {k: v for k, v in meta.items() if v is not None}, instruction


def _exception(info: Any) -> str | None:
    if not info:
        return None
    if isinstance(info, dict):
        return f"{info.get('exception_type')}: {str(info.get('exception_message'))[:500]}"
    return str(info)[:500]


def _as_float(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _harbor_reward_valid(result: dict[str, Any]) -> bool:
    if "verifier_result" in result:
        verifier = result["verifier_result"]
        if not isinstance(verifier, dict) or not verifier.get("rewards"):
            return False  # A leftover file cannot repair an explicitly missing result.
    if "reward_valid" in result:
        return result["reward_valid"] is True
    # Older exports may only carry the exception policy. An agent timeout can
    # still be graded, whereas a verifier timeout invalidates even a written score.
    for part in (result, *(result.get("step_results") or [])):
        if not isinstance(part, dict):
            return False
        if not (exc := part.get("exception_info")):
            continue
        if not isinstance(exc, dict):
            return False
        from harbor.models.trial.error_policy import policy_for

        policy = exc.get("policy") or exc.get("policy_override") or {}
        if not isinstance(policy, dict):
            return False
        default = policy_for(exc.get("exception_type", "")).has_valid_reward
        override = policy.get("has_valid_reward")
        if (default if override is None else override) is not True:
            return False
    return True


def _keyframes(artifacts: Path | None, record: dict[str, Any] | None) -> list[Path]:
    if artifacts is None:
        return []
    names = (record or {}).get("frames_saved") or []
    found = [artifacts / n for n in names if (artifacts / n).is_file()]
    if not found and (artifacts / "keyframes").is_dir():
        found = sorted((artifacts / "keyframes").glob("*.png"))
    return found


# --------------------------------------------------------------------------- collect


def load_trial(
    trial_dir: Path,
    *,
    job_dir: Path | None = None,
    task_index: dict[str, Path] | None = None,
    threshold: float = SUCCESS_THRESHOLD,
    success_key: str = "success",
) -> Episode:
    """Read one trial directory into an `Episode`."""
    trial_dir = Path(trial_dir)
    result = _json(trial_dir / "result.json")
    result = result if _is_trial_result(result) else {}
    artifacts = _artifacts_dir(trial_dir)
    traj_dir = artifacts / TRAJECTORY_DIR_NAME if artifacts is not None else None
    if traj_dir is not None and not (traj_dir / META_NAME).is_file():
        traj_dir = None
    steps = _jsonl(traj_dir / STEPS_NAME) if traj_dir else []
    meta = (_json(traj_dir / META_NAME) or {}) if traj_dir else {}

    secret = read_trial_secret(trial_dir)
    record: dict[str, Any] | None = None
    verified: bool | None = None
    reason: str | None = None
    if artifacts is not None and (artifacts / RECORD_NAME).is_file():
        if secret:
            record, reason = load_verified_record(artifacts, secret=secret, tracks={})
            verified = record is not None
        else:
            reason = "trial secret not available"
        if record is None:
            loaded = _json(artifacts / RECORD_NAME)
            record = loaded if isinstance(loaded, dict) else None
    traj_verified = verify_trajectory(traj_dir, secret) if traj_dir else None

    # Never let a stale reward file or a recording override a failed Harbor verifier.
    rewards: dict[str, Any] | None = None
    source = None
    verifier = result.get("verifier_result") or {}
    reward_path = trial_dir / "verifier" / "reward.json"
    details_path = reward_path.with_name("details.json")
    details = _json(details_path) if details_path.is_file() else {}
    if not isinstance(verifier, dict) or not isinstance(details, dict):
        verifier, details = {}, {"reward_valid": False}
    if reward_path.is_file():
        rewards, source = _json(reward_path), "verifier/reward.json"
    elif result:
        rewards, source = verifier.get("rewards"), "result.json"
    elif record is not None and verified and record.get("metrics"):
        rewards, source = record["metrics"], "episode_record (verified)"
    elif record is not None and record.get("metrics") and verified is None:
        rewards, source = record["metrics"], "episode_record (unverified)"
    elif verified is not False and meta.get("finalized") and meta.get("rewards"):
        rewards, source = meta["rewards"], "trajectory/episode_meta.json (unverified)"

    exception = _exception(result.get("exception_info")) or (meta.get("error") or None)
    flags = (result, verifier, details, meta)
    value = _as_float(rewards.get(success_key)) if isinstance(rewards, dict) else None
    valid = (
        value is not None
        and _harbor_reward_valid(result)
        and all(s.get("reward_valid", True) is True for s in (verifier, details, meta))
        and details.get("status", "ok") == "ok"
        and meta.get("outcome") != "error"
        and (not result or all(_as_float(v) is not None for v in rewards.values()))
    )
    trainable = valid and all(s.get("trainable", True) is True for s in flags)
    error_kind = None
    if not valid:
        error_kind = next((s["error_kind"] for s in flags if s.get("error_kind")), "infra_error")
        outcome, value, rewards = "error", 0.0, {}
    else:
        outcome = "success" if value >= threshold else "failure"

    # Task resolution: result.json task path, then --task-dir by name.
    task_dir: Path | None = None
    task_path = ((result.get("config") or {}).get("task") or {}).get("path")
    if task_path and (Path(task_path) / "task.toml").is_file():
        task_dir = Path(task_path)
    names = [result.get("task_name"), meta.get("task_id"), (record or {}).get("world_id")]
    if task_dir is None and task_index:
        for name in [n for n in names if n]:
            hit = task_index.get(name) or task_index.get(str(name).rsplit("/", 1)[-1])
            if hit is not None:
                task_dir = hit
                break
    if task_dir is None and task_index and len(set(task_index.values())) == 1:
        task_dir = next(iter(task_index.values()))  # One --task-dir task: it is this one.
    task_meta, task_instruction = _task_meta(task_dir)

    vlm = None
    for candidate in (trial_dir / "agent" / VLM_TRAJECTORY, trial_dir / VLM_TRAJECTORY):
        loaded = _json(candidate)
        if isinstance(loaded, dict):
            vlm = loaded
            break
    agent_info = result.get("agent_info") or {}
    agent = {
        "name": agent_info.get("name") or (vlm or {}).get("agent", {}).get("name"),
        "version": agent_info.get("version"),
        "model": ((agent_info.get("model_info") or {}).get("name")) or (vlm or {}).get("model"),
    }

    embodiment = task_meta.get("embodiment") or {}
    instruction = (
        task_instruction or (vlm or {}).get("instruction") or meta.get("instruction") or None
    )
    seed = meta.get("seed", (record or {}).get("seed"))
    task_id = (
        task_meta.get("name")
        or result.get("task_name")
        or meta.get("task_id")
        or (record or {}).get("world_id")
        or trial_dir.name
    )
    return Episode(
        trial_id=result.get("trial_name") or trial_dir.name,
        trial_dir=trial_dir,
        job_dir=job_dir,
        task_id=str(task_id),
        outcome=outcome,
        success=outcome == "success",
        reward=value,
        rewards=rewards,
        reward_source=source,
        reward_valid=valid,
        trainable=trainable,
        error_kind=error_kind,
        instruction=instruction,
        task_dir=task_dir,
        engine=task_meta.get("engine") or meta.get("engine"),
        seed=seed if isinstance(seed, int) else None,
        track=meta.get("track") or (record or {}).get("track"),
        embodiment=embodiment.get("robot") if isinstance(embodiment, dict) else None,
        action_space=task_meta.get("action_space") or meta.get("action_space"),
        proprio_layout=task_meta.get("proprio_layout") or meta.get("proprio_layout"),
        agent={k: v for k, v in agent.items() if v},
        exception=exception,
        record=record,
        record_verified=verified,
        record_reason=reason,
        artifacts_dir=artifacts,
        keyframes=_keyframes(artifacts, record),
        trajectory_dir=traj_dir,
        trajectory_verified=traj_verified,
        steps=steps,
        meta=meta,
        vlm_trajectory=vlm,
        task_meta=task_meta,
    )


def collect(
    job_dirs: Iterable[Path],
    *,
    task_dirs: Sequence[Path] = (),
    threshold: float = SUCCESS_THRESHOLD,
    success_key: str = "success",
) -> list[Episode]:
    """Every trial of every job dir, in a stable order."""
    index = _task_index(task_dirs)
    episodes: list[Episode] = []
    for job in job_dirs:
        job = Path(job)
        for trial in find_trials(job):
            episodes.append(
                load_trial(
                    trial,
                    job_dir=job,
                    task_index=index,
                    threshold=threshold,
                    success_key=success_key,
                )
            )
    seen: dict[str, int] = {}
    for e in episodes:  # Trial ids name output files: keep them unique across jobs.
        n = seen.get(e.trial_id, 0)
        seen[e.trial_id] = n + 1
        if n:
            e.trial_id = f"{e.trial_id}__{n}"
    return episodes


def filter_episodes(episodes: Sequence[Episode], outcome: str = "all") -> list[Episode]:
    if outcome not in FILTERS:
        raise ValueError(f"filter must be one of {FILTERS}, got {outcome!r}")
    return [
        e
        for e in episodes
        if outcome == "all"
        or (e.outcome == outcome and (outcome == "error" or (e.reward_valid and e.trainable)))
    ]


def counts(episodes: Sequence[Episode]) -> dict[str, int]:
    out = {"total": len(episodes), "success": 0, "failure": 0, "error": 0}
    for e in episodes:
        out[e.outcome] += 1
    return out


# --------------------------------------------------------------------------- manifest


def write_manifest(
    out_dir: Path,
    *,
    job_dirs: Sequence[Path],
    collected: Sequence[Episode],
    exported: Sequence[Episode],
    outcome_filter: str,
    threshold: float,
    formats: dict[str, Any],
) -> Path:
    """`chamber_pack_manifest.json`: sources, counts, task metadata and every file's SHA256."""
    out_dir = Path(out_dir)
    files = {
        p.relative_to(out_dir).as_posix(): file_sha256(p)
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and p.name != MANIFEST_NAME
    }
    tasks: dict[str, Any] = {}
    for e in exported:
        tasks.setdefault(
            e.task_id,
            {
                "instruction": e.instruction,
                "engine": e.engine,
                "embodiment": e.embodiment,
                "action_space": e.action_space,
                "proprio_layout": e.proprio_layout,
                "task_dir": str(e.task_dir) if e.task_dir else None,
                "chamber": e.task_meta,
                "world_config": e.meta.get("world_config"),
            },
        )
    manifest = {
        "pack_version": PACK_VERSION,
        "created_by": f"chamber-framework {__version__}",
        "source_jobs": [str(Path(j)) for j in job_dirs],
        "filter": outcome_filter,
        "success_threshold": threshold,
        "counts": {"collected": counts(collected), "exported": counts(exported)},
        "formats": formats,
        "tasks": tasks,
        "episodes": [{"episode_index": i, **e.summary()} for i, e in enumerate(exported)],
        "files": files,
    }
    path = out_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    return path


def check_integrity(pack_dir: Path) -> tuple[bool, list[str]]:
    """Re-hash every file listed in the manifest; `(ok, problems)`."""
    pack_dir = Path(pack_dir)
    manifest = _json(pack_dir / MANIFEST_NAME)
    if not isinstance(manifest, dict):
        return False, [f"{MANIFEST_NAME} missing or unreadable"]
    problems = []
    for rel, digest in sorted((manifest.get("files") or {}).items()):
        path = pack_dir / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
        elif file_sha256(path) != digest:
            problems.append(f"sha256 mismatch: {rel}")
    return not problems, problems


# --------------------------------------------------------------------------- export


def export_pack(
    job_dirs: Sequence[Path],
    out_dir: Path,
    *,
    formats: Sequence[str] = ("lerobot-v3", "atif", "jsonl"),
    outcome_filter: str = "all",
    fps: int = 10,
    task_dirs: Sequence[Path] = (),
    threshold: float = SUCCESS_THRESHOLD,
    success_key: str = "success",
    video: str = "auto",
) -> dict[str, Any]:
    """Collect, filter and write the requested formats plus the manifest."""
    from chamber.trajectories.atif import export_atif
    from chamber.trajectories.lerobot_v3 import export_lerobot_v3

    unknown = sorted(set(formats) - {"lerobot-v3", "atif", "jsonl"})
    if unknown:
        raise ValueError(f"unknown format(s) {unknown}")
    collected = collect(job_dirs, task_dirs=task_dirs, threshold=threshold, success_key=success_key)
    exported = filter_episodes(collected, outcome_filter)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    if "lerobot-v3" in formats:
        lr = export_lerobot_v3(exported, out_dir / "lerobot", fps=fps, video=video)  # type: ignore[arg-type]
        report["lerobot-v3"] = {
            "dir": "lerobot",
            "episodes": lr.total_episodes,
            "frames": lr.total_frames,
            "cameras": lr.cameras,
            "video_mode": lr.video_mode,
            "skipped": lr.skipped,
        }
    if "atif" in formats or "jsonl" in formats:
        at = export_atif(
            exported, out_dir, write_atif="atif" in formats, write_jsonl="jsonl" in formats
        )
        if "atif" in formats:
            report["atif"] = {"dir": "trajectories", "trajectories": at.n_trajectories}
        if "jsonl" in formats:
            report["jsonl"] = {"file": "dataset.jsonl", "records": at.n_records}
    manifest = write_manifest(
        out_dir,
        job_dirs=job_dirs,
        collected=collected,
        exported=exported,
        outcome_filter=outcome_filter,
        threshold=threshold,
        formats=report,
    )
    return {
        "manifest": str(manifest),
        "counts": {"collected": counts(collected), "exported": counts(exported)},
        "formats": report,
    }


__all__ = [
    "FILTERS",
    "MANIFEST_NAME",
    "PACK_VERSION",
    "Episode",
    "check_integrity",
    "collect",
    "counts",
    "export_pack",
    "filter_episodes",
    "find_trials",
    "load_trial",
    "write_manifest",
]
