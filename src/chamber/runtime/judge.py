"""Out-of-sandbox judge for `[metadata.chamber.verify.judge]` (chamber/0.3).

Some scores need a model that the sealed verifier cannot run offline, e.g. a VLM asked
"does the agent's render show the same motion as the reference?". Chamber never gives
the agent sandbox or the separate verifier network access for that. Instead:

1. The `no-network` verifier grades as usual and also renders *evidence* (contact sheets,
   frame strips, overlays) into `/logs/verifier/`, listed in a manifest
   (`$CHAMBER_EVIDENCE_MANIFEST`, default `/logs/verifier/evidence.json`)::

       {"version": 1, "items": [
         {"id": "comparison", "path": "evidence/comparison.png", "kind": "image",
          "description": "top: reference, bottom: agent render"}]}

2. After the verifier exits, the host (or a proxy with model access) runs the judge on the
   trial's verifier dir: each item of the task's rubric (TOML, `verify.judge.rubric`)::

       [[items]]
       key = "judge_motion_match"           # one of verify.judge.reward_keys
       question = "Does the bottom row show the same motion as the top row?"
       evidence = ["comparison"]            # manifest ids

   becomes one `JudgeRequest` for a `JudgeClient`, which returns a score in [0, 1].
3. The scores are merged into the verifier's `reward.json` under the judge's own keys
   (disjoint from `verify.reward_keys`), and the details go to `judge.json`.

The judge only reads files the manifest lists, inside the verifier dir (no symlinks, no
`..`, image/video/json suffixes, size-capped). `JudgeClient` is a protocol;
`MockJudgeClient` is deterministic for tests and dry runs, and
`OpenAICompatibleJudgeClient` talks to an OpenAI-style chat endpoint from the host.

This module is the Harbor-free judge core: `run_judge` (a verifier dir + rubric), the
evidence manifest, the rubric and the clients. The host-side wiring that reads a task's
`RuntimeSpec` lives in `chamber.plugins.judge`: `judge_trial` (a Harbor trial dir + task
dir), the Harbor job plugin `JudgePlugin` (runs on `TrialEvent.END`; attached by
`chamber run` when a task declares `verify.judge`), and
`python -m chamber.plugins.judge --task DIR --trial DIR [--mock SCORE]`.
"""

import base64
import json
import math
import os
import tomllib
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

EVIDENCE_VERSION = 1
DEFAULT_EVIDENCE = "evidence.json"
REWARD_FILE = "reward.json"
JUDGE_FILE = "judge.json"
EVIDENCE_SUFFIXES = {
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".mp4": "video",
    ".json": "json",
}
MAX_EVIDENCE_BYTES = 32 * 1024 * 1024
_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


class JudgeError(ValueError):
    """A rubric or evidence manifest is malformed or unsafe."""


# --------------------------------------------------------------------------- evidence


@dataclass(frozen=True)
class EvidenceItem:
    id: str
    path: Path  # Resolved host path inside the verifier dir.
    kind: str  # image | video | json
    description: str = ""


def write_evidence_manifest(path: Path, items: Sequence[Mapping[str, str]]) -> Path:
    """Verifier side: list evidence files (paths relative to the manifest's dir)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": EVIDENCE_VERSION, "items": [dict(i) for i in items]}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def load_evidence(verifier_dir: Path, manifest: str = DEFAULT_EVIDENCE) -> dict[str, EvidenceItem]:
    """The verifier's evidence, validated: every file stays inside `verifier_dir`."""
    root = Path(verifier_dir).resolve()
    where = root / manifest
    if not where.is_file() or where.is_symlink():
        return {}
    try:
        data = json.loads(where.read_text())
    except (OSError, ValueError) as exc:
        raise JudgeError(f"{where}: unreadable evidence manifest ({exc})") from None
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise JudgeError(f"{where}: expected {{'version': 1, 'items': [...]}}")
    items: dict[str, EvidenceItem] = {}
    for raw in data["items"]:
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
            raise JudgeError(f"{where}: every item needs a string `id`")
        rel = raw.get("path")
        if not isinstance(rel, str) or rel.startswith("/") or ".." in PurePosixPath(rel).parts:
            raise JudgeError(f"{where}: item {raw['id']!r} path must be relative, inside")
        suffix = PurePosixPath(rel).suffix.lower()
        if suffix not in EVIDENCE_SUFFIXES:
            raise JudgeError(f"{where}: item {raw['id']!r}: unsupported evidence type {suffix!r}")
        path = root / rel
        if any(p.is_symlink() for p in [path, *path.parents] if p.is_relative_to(root)):
            raise JudgeError(f"{where}: item {raw['id']!r} is a symlink")
        if not path.resolve().is_relative_to(root):
            raise JudgeError(f"{where}: item {raw['id']!r} escapes the verifier dir")
        if not path.is_file() or path.stat().st_size > MAX_EVIDENCE_BYTES:
            continue  # Missing / oversize evidence scores 0 for the items that need it.
        items[raw["id"]] = EvidenceItem(
            id=raw["id"],
            path=path.resolve(),
            kind=EVIDENCE_SUFFIXES[suffix],
            description=str(raw.get("description", "")),
        )
    return items


# --------------------------------------------------------------------------- rubric


@dataclass(frozen=True)
class RubricItem:
    key: str
    question: str
    evidence: tuple[str, ...]


def load_rubric(path: Path) -> list[RubricItem]:
    """Parse a judge rubric TOML (`[[items]] key / question / evidence`)."""
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise JudgeError(f"{path}: {exc}") from None
    raw_items = data.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise JudgeError(f"{path}: needs at least one [[items]] table")
    items = []
    for raw in raw_items:
        if not isinstance(raw, dict) or set(raw) - {"key", "question", "evidence"}:
            raise JudgeError(f"{path}: items take only key, question, evidence")
        key, question, evidence = raw.get("key"), raw.get("question"), raw.get("evidence")
        if not isinstance(key, str) or not key or not isinstance(question, str) or not question:
            raise JudgeError(f"{path}: every item needs a non-empty `key` and `question`")
        if (
            not isinstance(evidence, list)
            or not evidence
            or not all(isinstance(e, str) for e in evidence)
        ):
            raise JudgeError(f"{path}: item {key!r} needs `evidence` = [manifest ids]")
        items.append(RubricItem(key, question.strip(), tuple(evidence)))
    keys = [i.key for i in items]
    if len(set(keys)) != len(keys):
        raise JudgeError(f"{path}: duplicate item keys {keys}")
    return items


# --------------------------------------------------------------------------- clients


@dataclass(frozen=True)
class JudgeRequest:
    key: str
    question: str
    evidence: tuple[EvidenceItem, ...]
    model: str | None = None


class JudgeClient(Protocol):
    def score(self, request: JudgeRequest) -> float:
        """A score in [0, 1] for one rubric question over its evidence."""
        ...


@dataclass
class MockJudgeClient:
    """Deterministic client: a fixed score per key (else `default`); records requests."""

    scores: Mapping[str, float] = field(default_factory=dict)
    default: float = 1.0
    requests: list[JudgeRequest] = field(default_factory=list)

    def score(self, request: JudgeRequest) -> float:
        self.requests.append(request)
        return float(self.scores.get(request.key, self.default))


@dataclass
class OpenAICompatibleJudgeClient:
    """A VLM behind an OpenAI-style `/chat/completions` endpoint, called from the host.

    Configured by `CHAMBER_JUDGE_URL` (base URL), `CHAMBER_JUDGE_MODEL` and
    `CHAMBER_JUDGE_API_KEY` (never written to any task or trial file). The model is asked
    to answer with a single number in [0, 1].
    """

    base_url: str
    model: str
    api_key: str | None = None
    timeout_sec: float = 300.0

    @classmethod
    def from_env(cls, model: str | None = None, timeout_sec: float = 300.0):
        url = os.environ.get("CHAMBER_JUDGE_URL")
        name = model or os.environ.get("CHAMBER_JUDGE_MODEL")
        if not url or not name:
            raise JudgeError(
                "set CHAMBER_JUDGE_URL and CHAMBER_JUDGE_MODEL (or verify.judge.model)"
            )
        return cls(url.rstrip("/"), name, os.environ.get("CHAMBER_JUDGE_API_KEY"), timeout_sec)

    def score(self, request: JudgeRequest) -> float:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": f"{request.question}\nAnswer with one number between 0 and 1.",
            }
        ]
        for item in request.evidence:
            mime = _MIME.get(item.path.suffix.lower())
            if mime is None:
                continue  # Videos / JSON: the verifier renders frames for the judge.
            data = base64.b64encode(item.path.read_bytes()).decode()
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}
            )
        body = json.dumps(
            {
                "model": request.model or self.model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0,
            }
        ).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions", body, headers)
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:  # noqa: S310
            reply = json.loads(resp.read())
        return parse_score(reply["choices"][0]["message"]["content"])


def parse_score(text: str) -> float:
    """The first number (or yes/no) in a model reply, clamped to [0, 1]."""
    lowered = text.strip().lower()
    for token in lowered.replace(",", " ").split():
        try:
            return clamp(float(token.strip(".:;")))
        except ValueError:
            if token.startswith("yes"):
                return 1.0
            if token.startswith("no"):
                return 0.0
    return 0.0


def clamp(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, value))


# --------------------------------------------------------------------------- running


@dataclass(frozen=True)
class JudgeResult:
    scores: dict[str, float]
    details: list[dict[str, Any]]
    reward: dict[str, Any]  # The merged reward.json.


def run_judge(
    verifier_dir: Path,
    rubric: Sequence[RubricItem] | Path,
    reward_keys: Sequence[str],
    client: JudgeClient,
    *,
    evidence_manifest: str = DEFAULT_EVIDENCE,
    model: str | None = None,
) -> JudgeResult:
    """Score every rubric item and merge the judge keys into `verifier_dir/reward.json`.

    Every key in `reward_keys` gets a score: items whose evidence is missing, and client
    failures, score 0 (with the reason in `judge.json`). Existing verifier keys are kept
    as they are.
    """
    verifier_dir = Path(verifier_dir)
    items = load_rubric(rubric) if isinstance(rubric, Path) else list(rubric)
    if sorted(i.key for i in items) != sorted(reward_keys):
        raise JudgeError(
            f"rubric keys {sorted(i.key for i in items)} != judge.reward_keys {sorted(reward_keys)}"
        )
    evidence = load_evidence(verifier_dir, evidence_manifest)
    scores: dict[str, float] = {}
    details: list[dict[str, Any]] = []
    for item in items:
        missing = [e for e in item.evidence if e not in evidence]
        detail: dict[str, Any] = {"key": item.key, "evidence": list(item.evidence)}
        if missing:
            scores[item.key] = 0.0
            detail["error"] = f"missing evidence {missing}"
        else:
            request = JudgeRequest(
                item.key, item.question, tuple(evidence[e] for e in item.evidence), model
            )
            try:
                scores[item.key] = clamp(client.score(request))
            except Exception as exc:  # noqa: BLE001 - a judge failure scores 0, never crashes
                scores[item.key] = 0.0
                detail["error"] = f"{type(exc).__name__}: {exc}"
        detail["score"] = scores[item.key]
        details.append(detail)
    reward_path = verifier_dir / REWARD_FILE
    reward: dict[str, Any] = {}
    if reward_path.is_file() and not reward_path.is_symlink():
        try:
            loaded = json.loads(reward_path.read_text())
            reward = loaded if isinstance(loaded, dict) else {}
        except ValueError:
            reward = {}
    reward |= scores
    reward_path.write_text(json.dumps(reward, sort_keys=True) + "\n")
    (verifier_dir / JUDGE_FILE).write_text(
        json.dumps({"model": model, "items": details}, indent=2, sort_keys=True) + "\n"
    )
    return JudgeResult(scores, details, reward)


__all__ = [
    "DEFAULT_EVIDENCE",
    "EvidenceItem",
    "JudgeClient",
    "JudgeError",
    "JudgeRequest",
    "JudgeResult",
    "MockJudgeClient",
    "OpenAICompatibleJudgeClient",
    "RubricItem",
    "load_evidence",
    "load_rubric",
    "parse_score",
    "run_judge",
    "write_evidence_manifest",
]
