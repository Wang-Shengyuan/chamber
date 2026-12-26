"""Lint rules for the chamber/0.3 multimodal build / verify primitives.

* `chamber/inputs-valid`: every `build.inputs` entry that ships in the task exists under
  `input/`, is a regular file or dir (no symlinks), matches its `sha256` and its
  `media_type`; `input/` holds nothing undeclared (it would never be mounted).
* `chamber/verify-assets-valid`: `verify.assets` are pinned by `sha256` (task-local ones
  must match it) and never live where the agent can see them (`environment/`, `world/`,
  `input/`) or in the text-mirrored `verify/` tree.
* `chamber/verifier-offline`: a task with `verify.assets` or `verify.judge` keeps the
  separate verifier on `no-network`: weights are mounted, judges run on the host.
* `chamber/judge-valid`: the judge rubric exists outside agent-visible dirs, parses, and
  its item keys are exactly `verify.judge.reward_keys`.

They ride with `chamber.format.build.BUILD_RULES` (the extra rules `chamber lint` runs);
each is silent for tasks that do not use the primitive it checks.
"""

import mimetypes
from pathlib import Path, PurePosixPath

from harbor.lint.rules import RULE_ATTR, Finding, RuleSpec, rule

from chamber.format.lint import _at, _config, chamber_meta
from chamber.format.runtime_spec import (
    EngineProfile,
    LoweringError,
    UnknownEngineError,
    lower,
    resolve_engine_profile,
)
from chamber.spec.digest import path_digest
from chamber.spec.schema import INPUT_TASK_DIR, ChamberMeta

INPUTS_VALID = "chamber/inputs-valid"
VERIFY_ASSETS_VALID = "chamber/verify-assets-valid"
VERIFIER_OFFLINE = "chamber/verifier-offline"
JUDGE_VALID = "chamber/judge-valid"

# Task dirs the agent can read (Docker build context, mounted world/ and input/).
AGENT_VISIBLE_DIRS = ("environment", "world", INPUT_TASK_DIR)
_IGNORED_NAMES = {".DS_Store", "__pycache__", ".gitkeep"}


def _inside(task: Path, rel: str) -> Path | None:
    path = task / rel
    if ".." in PurePosixPath(rel).parts or not path.resolve().is_relative_to(task.resolve()):
        return None
    return path


def _symlinked(task: Path, path: Path) -> bool:
    chain = [path, *path.parents]
    return any(p.is_symlink() for p in chain if p != task and p.is_relative_to(task))


def _top(rel: str) -> str:
    return PurePosixPath(rel).parts[0]


@rule(
    name=INPUTS_VALID,
    description="build.inputs ship under input/ as regular files/dirs matching their sha256 "
    "and media_type; input/ holds nothing undeclared.",
)
def inputs_valid(task: Path) -> list[Finding]:
    meta = chamber_meta(task)
    if meta is None or meta.build is None or not meta.build.inputs:
        return []
    findings = []
    declared: set[str] = set()
    for i, ref in enumerate(meta.build.inputs):
        field = f"metadata.chamber.build.inputs[{i}] ({ref.name})"
        if ref.path is None:
            continue  # Store-backed: hashed when the backend stages / binds it.
        declared.add(PurePosixPath(ref.path).as_posix())
        path = _inside(task, ref.path)
        if path is None:
            findings.append(_at(f"{field}: path {ref.path!r} escapes the task dir."))
            continue
        if _symlinked(task, path):
            findings.append(_at(f"{field}: {ref.path} is a symlink; ship the bytes.", ref.path))
            continue
        if not path.exists():
            findings.append(_at(f"{field}: {ref.path} does not exist.", ref.path))
            continue
        digest = path_digest(path)
        if digest != ref.sha256:
            findings.append(
                _at(f"{field}: content sha256 is {digest}, declared {ref.sha256}.", ref.path)
            )
        guessed = mimetypes.guess_type(path.name)[0] if path.is_file() else None
        if ref.media_type is not None and guessed is not None and guessed != ref.media_type:
            findings.append(
                _at(f"{field}: media_type {ref.media_type!r}, but {path.name} is {guessed!r}.")
            )
    root = task / INPUT_TASK_DIR
    if root.is_dir():
        for path in sorted(root.rglob("*")):
            rel = path.relative_to(task).as_posix()
            if path.name in _IGNORED_NAMES or any(part in _IGNORED_NAMES for part in path.parts):
                continue
            if any(rel == d or rel.startswith(d + "/") for d in declared):
                continue
            if path.is_dir() and any(d.startswith(rel + "/") for d in declared):
                continue
            findings.append(
                _at(f"{rel} is not a declared build.inputs entry; it is never mounted.", rel)
            )
    return findings


@rule(
    name=VERIFY_ASSETS_VALID,
    description="verify.assets are pinned by sha256 (task-local ones match it) and are never "
    "in agent-visible dirs or the mirrored verify/ tree.",
)
def verify_assets_valid(task: Path) -> list[Finding]:
    meta = chamber_meta(task)
    if meta is None or not meta.verify.assets:
        return []
    findings = []
    verify_top = _top(meta.verify.entry)
    for i, asset in enumerate(meta.verify.assets):
        field = f"metadata.chamber.verify.assets[{i}] ({asset.name})"
        if asset.sha256 is None:
            findings.append(_at(f"{field}: pin the weights' content with `sha256`."))
        if asset.path is None:
            continue
        if asset.path.startswith("/"):
            findings.append(_at(f"{field}: drop the absolute path; the host resolves it."))
            continue
        top = _top(asset.path)
        if top in AGENT_VISIBLE_DIRS:
            findings.append(
                _at(f"{field}: {asset.path} is under {top}/, which the agent can read.")
            )
        if top == verify_top:
            findings.append(
                _at(
                    f"{field}: {asset.path} is inside the text-mirrored {top}/ tree; ship "
                    "weights in their own dir (e.g. verify_assets/)."
                )
            )
        path = _inside(task, asset.path)
        if path is None or not path.exists():
            findings.append(_at(f"{field}: {asset.path} does not exist in the task.", asset.path))
            continue
        if _symlinked(task, path):
            findings.append(_at(f"{field}: {asset.path} is a symlink.", asset.path))
            continue
        if asset.sha256 is not None and (digest := path_digest(path)) != asset.sha256:
            findings.append(_at(f"{field}: content sha256 is {digest}, declared {asset.sha256}."))
    return findings


def _registry() -> dict[str, EngineProfile] | None:
    from chamber.format.lint import _REGISTRY

    return _REGISTRY.get()


def _needs_offline(meta: ChamberMeta) -> list[str]:
    used = ["verify.assets"] if meta.verify.assets else []
    return used + (["verify.judge"] if meta.verify.judge is not None else [])


@rule(
    name=VERIFIER_OFFLINE,
    description="Tasks with verify.assets or verify.judge keep the separate verifier on "
    "no-network (weights are mounted, judges run on the host).",
)
def verifier_offline(task: Path) -> list[Finding]:
    config, meta = _config(task), chamber_meta(task)
    if config is None or meta is None or not (used := _needs_offline(meta)):
        return []
    try:
        spec = lower(config, meta, resolve_engine_profile(meta.engine, _registry()))
    except (UnknownEngineError, LoweringError):
        return []  # Reported by chamber/engine-lock-fresh.
    if spec.verifier_network_mode == "no-network":
        return []
    return [
        _at(
            f"[verifier].network_mode resolves to {spec.verifier_network_mode!r}, but "
            f"{' and '.join(used)} must run offline: mount weights with verify.assets and "
            "let verify.judge score the verifier's evidence on the host."
        )
    ]


@rule(
    name=JUDGE_VALID,
    description="verify.judge.rubric exists outside agent-visible dirs, parses, and its item "
    "keys are exactly verify.judge.reward_keys.",
)
def judge_valid(task: Path) -> list[Finding]:
    meta = chamber_meta(task)
    if meta is None or meta.verify.judge is None:
        return []
    from chamber.runtime.judge import JudgeError, load_rubric

    judge = meta.verify.judge
    field = "metadata.chamber.verify.judge.rubric"
    if _top(judge.rubric) in AGENT_VISIBLE_DIRS:
        return [_at(f"{field} = {judge.rubric!r} is in a dir the agent can read.")]
    path = _inside(task, judge.rubric)
    if path is None or not path.is_file():
        return [_at(f"{field} = {judge.rubric!r} does not exist in the task.", judge.rubric)]
    try:
        items = load_rubric(path)
    except JudgeError as exc:
        return [_at(f"{field}: {exc}", judge.rubric)]
    keys = sorted(i.key for i in items)
    if keys != sorted(judge.reward_keys):
        return [
            _at(
                f"{field}: rubric item keys {keys} != verify.judge.reward_keys "
                f"{sorted(judge.reward_keys)}.",
                judge.rubric,
            )
        ]
    return []


_RULES = (inputs_valid, verify_assets_valid, verifier_offline, judge_valid)
MULTIMODAL_RULES: list[RuleSpec] = [getattr(f, RULE_ATTR) for f in _RULES]


__all__ = [
    "AGENT_VISIBLE_DIRS",
    "INPUTS_VALID",
    "JUDGE_VALID",
    "MULTIMODAL_RULES",
    "VERIFIER_OFFLINE",
    "VERIFY_ASSETS_VALID",
]
