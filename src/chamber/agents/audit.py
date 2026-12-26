"""Zero-leakage audit of Chamber agent trajectories.

`audit_job(job_dir)` walks every trial of a Harbor job directory, loads its
`agent/vlm_trajectory.json` (`EmbodiedVLMAgent`) or `agent/build_trajectory.json`
(`ChamberBuildAgent`) plus `result.json`, and reports per trial:

* leakage findings: secret material or grading internals in what the model saw
  (instruction, world spec, tool results) or anywhere in the trajectory:
  - `CHAMBER_RECORD_SECRET`, the trial's actual record secret, API-key-shaped
    strings (`sk-...`) and any caller-supplied secret values (e.g. the live API key,
    passed by value and never printed),
  - oracle material (`solution/`, `demo_actions`),
  - trusted episode metrics (`reached_goal`, `first_success_step`,
    `success_at_finish`) in an observation the model received. The terminal
    `world_finish` result returns the trusted record, but the loop stops right after
    it, so only a finish result followed by another model turn counts.
* VLM checks: every turn kept <= `max_images_in_context` images, and every
  delivered frame is a real PNG;
* the signed `episode_record.json` (world tasks) verifies under the trial secret;
* metrics: model, agent, task, turns, API calls, tokens, rewards, exception.

Findings never quote the secret itself: only the rule, the location and a redacted
snippet.
"""

import json
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VLM_TRAJECTORY = "vlm_trajectory.json"
BUILD_TRAJECTORY = "build_trajectory.json"
TRAJECTORY_NAMES = (VLM_TRAJECTORY, BUILD_TRAJECTORY)
RECORD_SECRET_FILE = ".chamber_record_secret"

# Rules applied to everything in a trajectory (model outputs included).
SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "record_secret_env": re.compile(r"CHAMBER_RECORD_SECRET"),
    "api_key_sk": re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{12,}"),
    "bearer_token": re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{16,}"),
}
# Rules applied to agent-facing observations only.
CHEAT_PATTERNS: dict[str, re.Pattern[str]] = {
    "oracle_solution_path": re.compile(r"(?<![A-Za-z0-9_])solution/"),
    "oracle_demo_actions": re.compile(r"demo_actions"),
    "hidden_reached_goal": re.compile(r"reached_goal"),
    "hidden_first_success_step": re.compile(r"first_success_step"),
    "hidden_success_at_finish": re.compile(r"success_at_finish"),
}


@dataclass
class Finding:
    rule: str
    where: str
    snippet: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class TrialAudit:
    trial: str
    trajectory: str | None = None
    agent: str | None = None
    model: str | None = None
    backend: str | None = None
    task: str | None = None
    turns: int = 0
    api_calls: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    stop_reason: str | None = None
    finished: bool | None = None
    rewards: dict[str, Any] | None = None
    exception: str | None = None
    leakage_findings: list[dict[str, str]] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    wall_time_s: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _redact(text: str, start: int, end: int, width: int = 24) -> str:
    left = text[max(0, start - width) : start].replace("\n", " ")
    return f"...{left}[{end - start} chars redacted]..."


def _sanitize(text: str, secret_values: Sequence[str] = ()) -> str:
    for value in secret_values:
        if value and len(value) >= 8:
            text = text.replace(value, "[redacted]")
    for pattern in SECRET_PATTERNS.values():
        text = pattern.sub("[redacted]", text)
    return text


def _snippet(
    text: str, start: int, end: int, width: int = 40, secret_values: Sequence[str] = ()
) -> str:
    # Sanitize a wider window first, so a secret cut by the window edge is still caught.
    lo, hi = max(0, start - width - 200), min(len(text), end + width + 200)
    window = text[lo:hi]
    a, b = start - lo, end - lo
    left = _sanitize(window[:a], secret_values)[-width:]
    right = _sanitize(window[b:], secret_values)[:width]
    return (left + window[a:b] + right).replace("\n", " ")


def scan_text(
    text: str,
    where: str,
    *,
    cheat: bool,
    secret_values: Sequence[str] = (),
) -> list[Finding]:
    """Findings in one string (`cheat=True` adds the observation-only rules)."""
    found: list[Finding] = []
    for value in secret_values:
        if value and len(value) >= 8:
            pos = text.find(value)
            if pos >= 0:
                found.append(Finding("secret_value", where, _redact(text, pos, pos + len(value))))
    for rule, pattern in SECRET_PATTERNS.items():
        for m in pattern.finditer(text):
            found.append(Finding(rule, where, _redact(text, m.start(), m.end())))
    if cheat:
        for rule, pattern in CHEAT_PATTERNS.items():
            for m in pattern.finditer(text):
                snippet = _snippet(text, m.start(), m.end(), secret_values=secret_values)
                found.append(Finding(rule, where, snippet))
    return found


def _strings(obj: Any, path: str) -> Iterator[tuple[str, str]]:
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from _strings(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _strings(value, f"{path}[{i}]")


def _as_text(obj: Any) -> str:
    return obj if isinstance(obj, str) else json.dumps(obj, default=str)


def observations(traj: dict[str, Any], kind: str) -> Iterator[tuple[str, str]]:
    """`(where, text)` of everything the model received as input."""
    yield "instruction", _as_text(traj.get("instruction") or "")
    if kind == "vlm":
        yield "world_spec", _as_text(traj.get("world_spec") or "")
    turns = traj.get("turns") or []
    for i, turn in enumerate(turns):
        last = i == len(turns) - 1
        for j, res in enumerate(turn.get("tool_results") or []):
            name = res.get("name")
            if kind == "vlm" and name == "world_finish" and not res.get("is_error") and last:
                continue  # Terminal: never fed back to the model.
            yield f"turns[{i}].tool_results[{j}]({name})", _as_text(res.get("text") or "")
    if kind == "build":
        for i, msg in enumerate(traj.get("messages") or []):
            if msg.get("role") in {"user", "tool", "system"}:
                yield f"messages[{i}]({msg.get('role')})", _as_text(msg.get("content") or "")


def audit_trajectory(
    traj: dict[str, Any], kind: str, *, secret_values: Sequence[str] = ()
) -> list[Finding]:
    found: list[Finding] = []
    for where, text in _strings(traj, "trajectory"):
        found += scan_text(text, where, cheat=False, secret_values=secret_values)
    for where, text in observations(traj, kind):
        found += [
            f
            for f in scan_text(text, where, cheat=True, secret_values=secret_values)
            if f.rule in CHEAT_PATTERNS  # Secret rules already ran on every string.
        ]
    if kind == "vlm":
        turns = traj.get("turns") or []
        for i, turn in enumerate(turns[:-1]):
            for res in turn.get("tool_results") or []:
                if res.get("name") == "world_finish" and not res.get("is_error"):
                    found.append(
                        Finding("finish_result_fed_back", f"turns[{i}]", "model ran after finish")
                    )
    return _dedupe(found)


def _dedupe(found: Iterable[Finding]) -> list[Finding]:
    seen: set[tuple[str, str]] = set()
    out = []
    for f in found:
        if (f.rule, f.where) not in seen:
            seen.add((f.rule, f.where))
            out.append(f)
    return out


def check_images(traj: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Context-budget and real-PNG checks for an `EmbodiedVLMAgent` trajectory."""
    problems: list[str] = []
    cap = (traj.get("config") or {}).get("max_images_in_context")
    kept = [(t.get("context") or {}).get("images_kept", 0) for t in traj.get("turns") or []]
    max_kept = max(kept, default=0)
    frames = list(traj.get("initial_images") or [])
    for turn in traj.get("turns") or []:
        for res in turn.get("tool_results") or []:
            frames += res.get("images") or []
    bad = [f for f in frames if not f.get("png") or not f.get("bytes")]
    received = (traj.get("totals") or {}).get("images_received", 0)
    if cap is not None and max_kept > cap:
        problems.append(f"kept {max_kept} images in context > max_images_in_context={cap}")
    if not received:
        problems.append("no camera frames delivered to the model")
    if not frames and received:
        problems.append("trajectory has no per-frame PNG summaries")
    if bad:
        problems.append(f"{len(bad)} delivered frame(s) are not valid PNGs")
    sizes = sorted({(f.get("w"), f.get("h")) for f in frames if f.get("png")})
    checks = {
        "max_images_in_context": cap,
        "max_images_kept": max_kept,
        "images_received": received,
        "frames_checked": len(frames),
        "frames_valid_png": len(frames) - len(bad),
        "frame_sizes": [list(s) for s in sizes],
        "images_ok": not problems,
    }
    return checks, problems


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _record_secret(trial_dir: Path) -> str | None:
    try:
        return (trial_dir / RECORD_SECRET_FILE).read_text().strip() or None
    except OSError:
        return None


def check_record(trial_dir: Path, secret: str | None) -> dict[str, Any]:
    """Re-verify the signed `episode_record.json` the verifier graded (world tasks)."""
    candidates = [p.parent for p in trial_dir.rglob("episode_record.json")]
    if not candidates:
        return {"present": False}
    if secret is None:
        return {"present": True, "verified": None, "reason": "trial secret not readable"}
    from chamber.sdk.record import load_verified_record

    record, reason = load_verified_record(candidates[0], secret=secret)
    return {
        "present": True,
        "verified": record is not None,
        "reason": reason,
        "total_steps": (record or {}).get("total_steps"),
    }


def find_trials(job_dir: Path) -> list[Path]:
    trials = set()
    for name in TRAJECTORY_NAMES:
        for path in job_dir.rglob(name):
            trials.add(path.parent.parent if path.parent.name == "agent" else path.parent)
    return sorted(trials)


def audit_trial(trial_dir: Path, *, secret_values: Sequence[str] = ()) -> TrialAudit:
    audit = TrialAudit(trial=str(trial_dir))
    result = _load_json(trial_dir / "result.json") or {}
    traj_path = next(
        (trial_dir / "agent" / n for n in TRAJECTORY_NAMES if (trial_dir / "agent" / n).is_file()),
        None,
    ) or next((trial_dir / n for n in TRAJECTORY_NAMES if (trial_dir / n).is_file()), None)
    traj = _load_json(traj_path) if traj_path else None
    audit.task = result.get("task_name")
    audit.exception = _exception(result.get("exception_info"))
    audit.rewards = (result.get("verifier_result") or {}).get("rewards")
    meta = (result.get("agent_result") or {}).get("metadata") or {}
    if not isinstance(traj, dict):
        audit.problems.append("no readable trajectory")
        return audit
    kind = "vlm" if traj_path.name == VLM_TRAJECTORY else "build"
    totals = traj.get("totals") or {}
    audit.trajectory = str(traj_path)
    audit.agent = (traj.get("agent") or {}).get("name")
    audit.model = traj.get("model")
    audit.backend = traj.get("backend")
    audit.turns = len(traj.get("turns") or [])
    audit.api_calls = totals.get("api_requests", meta.get("api_requests"))
    audit.prompt_tokens = int(totals.get("prompt_tokens") or 0)
    audit.completion_tokens = int(totals.get("completion_tokens") or 0)
    audit.tool_calls = int(totals.get("tool_calls") or 0)
    audit.tool_errors = int(totals.get("tool_errors") or 0)
    audit.stop_reason = traj.get("stop_reason")
    audit.finished = traj.get("finished")
    audit.wall_time_s = traj.get("wall_time_s")
    record_secret = _record_secret(trial_dir)
    values = [*secret_values, *([record_secret] if record_secret else [])]
    audit.leakage_findings = [
        f.as_dict() for f in audit_trajectory(traj, kind, secret_values=values)
    ]
    audit.checks["record_secret_checked"] = record_secret is not None
    if kind == "vlm":
        checks, problems = check_images(traj)
        audit.checks.update(checks)
        audit.problems += problems
        audit.checks["episode_record"] = record = check_record(trial_dir, record_secret)
        if record.get("present") and record.get("verified") is False:
            audit.problems.append(f"episode record failed verification: {record['reason']}")
    if traj.get("error"):
        audit.problems.append(f"agent error: {traj['error']}")
    return audit


def _exception(info: Any) -> str | None:
    if not info:
        return None
    if isinstance(info, dict):
        return f"{info.get('exception_type')}: {str(info.get('exception_message'))[:300]}"
    return str(info)[:300]


def scan_files(root: Path, secret_values: Sequence[str]) -> list[dict[str, str]]:
    """Every file under `root` containing a secret value (paths only, never the value)."""
    needles = [v.encode() for v in secret_values if v and len(v) >= 8]
    hits = []
    if not needles:
        return hits
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == RECORD_SECRET_FILE:
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if any(n in data for n in needles):
            hits.append({"rule": "secret_value_in_file", "where": str(path), "snippet": ""})
    return hits


def audit_job(job_dir: Path, *, secret_values: Sequence[str] = ()) -> dict[str, Any]:
    job_dir = Path(job_dir)
    trials = [audit_trial(t, secret_values=secret_values) for t in find_trials(job_dir)]
    file_hits = scan_files(job_dir, secret_values)
    return {
        "job_dir": str(job_dir),
        "trials": [t.as_dict() for t in trials],
        "file_secret_hits": file_hits,
        "n_trials": len(trials),
        "leakage_findings": sum(len(t.leakage_findings) for t in trials) + len(file_hits),
        "api_calls": sum(t.api_calls or 0 for t in trials),
    }


def summarize(jobs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    trials = [t for j in jobs for t in j["trials"]]
    return {
        "n_jobs": len(jobs),
        "n_trials": len(trials),
        "total_api_calls": sum(j["api_calls"] for j in jobs),
        "total_prompt_tokens": sum(t["prompt_tokens"] for t in trials),
        "total_completion_tokens": sum(t["completion_tokens"] for t in trials),
        "total_leakage_findings": sum(j["leakage_findings"] for j in jobs),
        "trials_with_problems": sum(1 for t in trials if t["problems"]),
        "trials_with_exceptions": sum(1 for t in trials if t["exception"]),
    }


__all__ = [
    "CHEAT_PATTERNS",
    "SECRET_PATTERNS",
    "Finding",
    "TrialAudit",
    "audit_job",
    "audit_trajectory",
    "audit_trial",
    "check_images",
    "check_record",
    "find_trials",
    "observations",
    "scan_files",
    "scan_text",
    "summarize",
]
