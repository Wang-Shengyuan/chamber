"""Chamber lint rules, plugged into `harbor.lint.runner.lint_task`.

Harbor validates finding rule names against `LintRule | DatasetRuleName`, and
dataset rule names must be namespaced (`^[^/\\s]+(/[^/\\s]+)+$`). Chamber's
rules are therefore named `chamber/<rule>`.

Rules read the task through Harbor's cached `parsed_config`, so a single
`lint_chamber_task` call parses `task.toml` once for Harbor's and Chamber's
rules alike.

chamber/0.4 task sources are not Harbor bundles (no `environment/`, `tests/`, `.chamber/`):
`lint_chamber_task` checks the source with the Chamber source rules (`chamber/meta-valid`,
`chamber/v04-source`, ...) and then compiles it into a temporary staging dir
(`chamber.format.stage.compile_task`) and lints that with every Harbor and Chamber rule,
reporting findings against the source path. Without a Docker CLI, the staged copy's
generated `docker-compose.yaml` files (rendered by Chamber itself) are left out of Harbor's
Compose lint, which needs `docker compose config`.
"""

import ast
import json
import re
import shutil
import sys
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from contextvars import ContextVar
from pathlib import Path, PurePosixPath
from typing import Any

from harbor.constants import MAIN_SERVICE_NAME
from harbor.lint.builtin import DEFAULT_RULES as HARBOR_DEFAULT_RULES
from harbor.lint.models import LintFinding
from harbor.lint.rules import Finding, Location, RuleSpec, once, rule, rules_in
from harbor.lint.runner import lint_task
from harbor.lint.task import parsed_config
from harbor.models.task.config import ArtifactConfig, TaskConfig, VerifierEnvironmentMode
from harbor.models.task.verifier_mode import resolve_step_verifier_mode
from pydantic import ValidationError

from chamber.format.runtime_spec import (
    ASSET_MOUNT_ROOT,
    TASK_WORLD_DIR,
    EngineProfile,
    LoweringError,
    UnknownEngineError,
    asset_mount_path,
    compute_engine_lock,
    fill_task_digests,
    lower,
    resolve_engine_profile,
)
from chamber.spec.conventions import ACTION_SPACES, PROPRIO_LAYOUTS, ConventionError
from chamber.spec.digest import path_digest
from chamber.spec.entry import EntryError, parse_entry
from chamber.spec.packs import Pack, PackError, discover_packs
from chamber.spec.resolve import AdapterWorld, ChamberTask, resolution_scope, resolve_task
from chamber.spec.scene import SceneDeclError, parse_scene_decl
from chamber.spec.schema import (
    V04_VERIFY_ENTRY,
    ChamberMeta,
    ChamberMetaMissingError,
)

CONFIG_FILE = "task.toml"

META_VALID = "chamber/meta-valid"
VERIFIER_SEPARATE = "chamber/verifier-separate"
NO_NON_MAIN_SERVICE_ARTIFACTS = "chamber/no-non-main-service-artifacts"
ENGINE_LOCK_FRESH = "chamber/engine-lock-fresh"
SCENE_PATHS_EXIST = "chamber/scene-paths-exist"
ACTION_SPACE_VALID = "chamber/action-space-valid"
ENTRY_VALID = "chamber/entry-valid"
PACKS_VALID = "chamber/packs-valid"
ASSETS_VALID = "chamber/assets-valid"
NO_HOST_PATHS = "chamber/no-host-paths"
V04_SOURCE = "chamber/v04-source"
# Rules that read a chamber/0.4 task *source* (the rest run on its staged bundle).
V04_SOURCE_RULES = frozenset({"chamber/meta-valid", "chamber/v04-source"})
# Record-signing / reward-writing boilerplate a chamber/0.4 verifier must not carry: the
# verifier runner authenticates the record and writes the reward.
VERIFY_BOILERPLATE = re.compile(
    r"\bimport hmac\b|\bhmac\.|load_verified_record|REWARD_PATH|CHAMBER_REWARD_PATH"
    r"|reward\.json|episode_record\.sig"
)
GENERATED_DIRS = ("environment", "tests", ".chamber")

# Absolute paths a scene file may name: the standard in-sandbox locations only.
SANDBOX_PATH_ROOTS: tuple[str, ...] = (TASK_WORLD_DIR, "/app", "/tmp", "/logs")

# Engine registry used by `chamber/engine-lock-fresh`; overridable per lint call.
_REGISTRY: ContextVar[dict[str, EngineProfile] | None] = ContextVar(
    "chamber_engine_registry", default=None
)


def _at(message: str, file: str = CONFIG_FILE) -> Finding:
    return Finding(message=message, location=Location(file=file))


def _config(task: Path) -> TaskConfig | None:
    return parsed_config(task).config


def _parse_meta(task: Path) -> ChamberMeta:
    resolved = resolve_task(task)
    if not isinstance(resolved, ChamberTask):
        raise ChamberMetaMissingError("task.toml has no [metadata.chamber] table")
    meta = resolved.meta
    # chamber/0.4: digests of task-local inputs / verify assets come from their files.
    return fill_task_digests(meta, task, strict=False) if meta.is_v04 else meta


def chamber_meta(task: Path) -> ChamberMeta | None:
    """The task's valid `ChamberMeta`, or None; cached per lint run."""
    try:
        return once(("chamber.lint", "meta", task), lambda: _parse_meta(task))
    except (OSError, ValueError):
        return None


@rule(
    name=META_VALID,
    description="[metadata.chamber] is present and validates strictly against ChamberMeta.",
)
def meta_valid(task: Path) -> list[Finding]:
    try:
        _parse_meta(task)
    except ChamberMetaMissingError as exc:
        return [_at(f"{exc}; add a [metadata.chamber] table.")]
    except ValidationError as exc:
        return [
            _at(f"metadata.chamber.{'.'.join(map(str, err['loc'])) or '<root>'}: {err['msg']}")
            for err in exc.errors(include_input=False, include_url=False)
        ]
    except (OSError, ValueError) as exc:
        if parsed_config(task).raw is not None:
            return [_at(str(exc))]
    return []


@rule(
    name=VERIFIER_SEPARATE,
    description='[verifier].environment_mode must be "separate", including step overrides.',
)
def verifier_separate(task: Path) -> list[Finding]:
    config = _config(task)
    if config is None:
        return []
    findings = []
    if config.verifier.environment_mode != VerifierEnvironmentMode.SEPARATE:
        findings.append(
            _at('verifier.environment_mode must be set to "separate" for Chamber tasks.')
        )
    for index, step in enumerate(config.steps or []):
        if resolve_step_verifier_mode(config, step) != VerifierEnvironmentMode.SEPARATE:
            findings.append(
                _at(f'steps[{index}].verifier.environment_mode must resolve to "separate".')
            )
    return findings


def _artifact_entries(config: TaskConfig) -> Iterable[tuple[str, str | ArtifactConfig]]:
    for i, entry in enumerate(config.artifacts):
        yield f"artifacts[{i}]", entry
    for s, step in enumerate(config.steps or []):
        for i, entry in enumerate(step.artifacts):
            yield f"steps[{s}].artifacts[{i}]", entry


def _collect_entries(config: TaskConfig) -> Iterable[tuple[str, str]]:
    for i, hook in enumerate(config.verifier.collect):
        yield f"verifier.collect[{i}]", hook.service
    for s, step in enumerate(config.steps or []):
        for i, hook in enumerate(step.verifier.collect):
            yield f"steps[{s}].verifier.collect[{i}]", hook.service


@rule(
    name=NO_NON_MAIN_SERVICE_ARTIFACTS,
    description="artifacts and verifier.collect may only target the main service.",
)
def no_non_main_service_artifacts(task: Path) -> list[Finding]:
    config = _config(task)
    if config is None:
        return []
    findings = []
    for field, entry in _artifact_entries(config):
        service = entry.service if isinstance(entry, ArtifactConfig) else None
        if service not in (None, MAIN_SERVICE_NAME):
            findings.append(
                _at(
                    f"{field}.service = {service!r}: Chamber collects artifacts only from "
                    f"{MAIN_SERVICE_NAME!r}; write world outputs under /logs/artifacts instead."
                )
            )
    for field, service in _collect_entries(config):
        if service != MAIN_SERVICE_NAME:
            findings.append(
                _at(
                    f"{field}.service = {service!r}: Chamber collect hooks may only run in "
                    f"{MAIN_SERVICE_NAME!r}."
                )
            )
    return findings


@rule(
    name=ENGINE_LOCK_FRESH,
    description="[metadata.chamber].engine_lock matches the freshly lowered RuntimeSpec.",
)
def engine_lock_fresh(task: Path) -> list[Finding]:
    config, meta = _config(task), chamber_meta(task)
    if config is None or meta is None:
        return []  # Reported by invalid-task-config / chamber/meta-valid.
    try:
        profile = resolve_engine_profile(meta.engine, _REGISTRY.get())
        lock = compute_engine_lock(lower(config, meta, profile))
    except (UnknownEngineError, LoweringError) as exc:
        return [_at(f"metadata.chamber.engine: {exc}")]
    if meta.engine_lock is None:
        return [_at("metadata.chamber.engine_lock is missing; run `chamber build`.")]
    if meta.engine_lock != lock:
        return [
            _at(
                f"metadata.chamber.engine_lock is stale ({meta.engine_lock} != {lock}); "
                "run `chamber build`."
            )
        ]
    return []


def _check_relative(task: Path, field: str, value: str | None) -> Finding | None:
    if value is None or value.startswith("/"):
        return None  # Absolute paths are container paths (e.g. baked engine assets).
    if ".." in PurePosixPath(value).parts:
        return _at(f"{field} = {value!r} must stay inside the task directory.")
    path = task / value
    if not path.resolve().is_relative_to(task.resolve()):
        return _at(f"{field} = {value!r} resolves outside the task directory.")
    if not path.exists():
        return _at(f"{field} = {value!r} does not exist in the task directory.", file=value)
    return None


@rule(
    name=SCENE_PATHS_EXIST,
    description="Relative scene.entry, scene.config, scene asset paths, and verify.entry exist.",
)
def scene_paths_exist(task: Path) -> list[Finding]:
    meta = chamber_meta(task)
    if meta is None:
        return []
    table = "world" if meta.world is not None else "build"
    entry: str | None = meta.verify.entry
    if meta.is_v04 and entry == V04_VERIFY_ENTRY and not (task / entry).exists():
        entry = None  # Implicit default: graded declaratively (chamber/v04-source checks it).
    checks: list[tuple[str, str | None]] = [("metadata.chamber.verify.entry", entry)]
    if meta.scene is not None:
        prefix = f"metadata.chamber.{table}.scene"
        checks += [(f"{prefix}.entry", meta.scene.entry), (f"{prefix}.config", meta.scene.config)]
        checks += [
            (f"{prefix}.assets[{i}].path", asset.path) for i, asset in enumerate(meta.scene.assets)
        ]
    return [f for field, value in checks if (f := _check_relative(task, field, value))]


def _convention_findings(registry: Any, kind: str, field: str, value: str) -> list[Finding]:
    try:
        known = value in registry
    except (ConventionError, PackError) as exc:
        return [_at(f"{field}: the installed conventions are broken: {exc}")]
    if known:
        return []
    return [
        _at(
            f"{field} = {value!r} is not a registered convention ({kind}s of core and the "
            f"installed packs: {sorted(registry)})."
        )
    ]


@rule(
    name=ACTION_SPACE_VALID,
    description="world.action_space / proprio_layout / controls.*.convention are registered "
    "conventions (core or pack), control interfaces match, and the policy track can act.",
)
def action_space_valid(task: Path) -> list[Finding]:
    meta = chamber_meta(task)
    if meta is None or meta.world is None:
        return []
    w = meta.world
    findings = []
    prefix = "metadata.chamber.world"
    if w.action_space is not None:
        findings += _convention_findings(
            ACTION_SPACES, "action space", f"{prefix}.action_space", w.action_space
        )
    if w.proprio_layout is not None:
        findings += _convention_findings(
            PROPRIO_LAYOUTS, "proprio layout", f"{prefix}.proprio_layout", w.proprio_layout
        )
    for name, control in sorted(w.controls.items()):
        if control.convention is None:
            continue
        field = f"{prefix}.controls.{name}.convention"
        found = _convention_findings(ACTION_SPACES, "action space", field, control.convention)
        findings += found
        if not found:
            declared = ACTION_SPACES[control.convention].interface
            if declared is not None and declared != control.interface:
                findings.append(
                    _at(
                        f"{prefix}.controls.{name}.interface = {control.interface!r}, but "
                        f"{control.convention} is a {declared!r} convention."
                    )
                )
    if findings:
        return findings
    policy = w.tracks.get("policy")
    if policy is not None:
        action_space = w.effective_action_space() if meta.is_v03 else w.action_space
        tools = w.control_tools("policy") if meta.is_v03 else policy.tools
        if action_space is None:
            needs = "a continuous world.controls entry" if meta.is_v03 else f"{prefix}.action_space"
            findings.append(_at(f"{prefix}.tracks.policy needs {needs} for PolicyIO."))
        elif tools is not None and ACTION_SPACES[action_space].tool not in tools:
            tool = ACTION_SPACES[action_space].tool
            findings.append(
                _at(
                    f"{prefix}.tracks.policy allows {tools}, which lacks {tool!r}, the tool "
                    f"{action_space} chunks lower to; a policy agent could not act."
                )
            )
    return findings


def _installed_packs() -> dict[str, Pack] | Exception:
    try:
        return once(("chamber.lint", "packs"), discover_packs)
    except PackError as exc:
        return exc


def _defines(module: Path, name: str) -> bool:
    """`name` is a top-level class (or assignment) in `module` (static: nothing is imported)."""
    try:
        tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return False
    for node in tree.body:
        if isinstance(node, ast.ClassDef | ast.FunctionDef) and node.name == name:
            return True
        targets = node.targets if isinstance(node, ast.Assign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return True
        if isinstance(node, ast.ImportFrom) and any(
            (a.asname or a.name) == name for a in node.names
        ):
            return True
    return False


@rule(
    name=ENTRY_VALID,
    description="v0.3 world.entry resolves: the pack has the adapter, the engine kit has the "
    "class, or world/<path>.py exists in the task and defines the class.",
)
def entry_valid(task: Path) -> list[Finding]:
    meta = chamber_meta(task)
    if meta is None or meta.world is None or meta.world.entry is None:
        return []
    field = "metadata.chamber.world.entry"
    try:
        entry = parse_entry(meta.world.entry)
    except EntryError as exc:
        return [_at(f"{field}: {exc}")]
    if entry.kind == "task":
        module = task / entry.target
        if not module.resolve().is_relative_to((task / "world").resolve()):
            return [_at(f"{field} = {entry.raw!r} resolves outside the task's world/ dir.")]
        if not module.is_file():
            return [_at(f"{field} = {entry.raw!r}: {entry.target} does not exist.", entry.target)]
        if not _defines(module, entry.cls):
            return [_at(f"{field} = {entry.raw!r}: {entry.target} defines no {entry.cls!r}.")]
        return []
    if entry.kind == "kit":
        try:
            profile = resolve_engine_profile(meta.engine, _REGISTRY.get())
        except UnknownEngineError:
            return []  # Reported by chamber/engine-lock-fresh.
        if entry.cls not in profile.kit:
            known = sorted(profile.kit) or "none"
            return [_at(f"{field} = {entry.raw!r}: engine {meta.engine} kit has {known}.")]
        return []
    if entry.kind == "pack":
        packs = _installed_packs()
        if isinstance(packs, Exception) or entry.target not in packs:
            return []  # Reported by chamber/packs-valid.
        if entry.cls not in packs[entry.target].adapters:
            known = sorted(packs[entry.target].adapters)
            return [_at(f"{field} = {entry.raw!r}: pack {entry.target!r} adapters are {known}.")]
    return []


@rule(
    name=PACKS_VALID,
    description="v0.3 world.packs are installed with the declared version (and content "
    "sha256 when pinned).",
)
def packs_valid(task: Path) -> list[Finding]:
    meta = chamber_meta(task)
    if meta is None or meta.world is None or not meta.world.packs:
        return []
    packs = _installed_packs()
    if isinstance(packs, Exception):
        return [_at(f"metadata.chamber.world.packs: installed packs are broken: {packs}")]
    findings = []
    for i, ref in enumerate(meta.world.packs):
        field = f"metadata.chamber.world.packs[{i}]"
        pack = packs.get(ref.name)
        if pack is None:
            findings.append(
                _at(f"{field}: pack {ref.name!r} is not installed (installed: {sorted(packs)}).")
            )
            continue
        if pack.version != ref.version:
            findings.append(
                _at(f"{field}: pack {ref.name!r} is {pack.version}, the task pins {ref.version}.")
            )
        if ref.sha256 is not None and pack.sha256 != ref.sha256:
            findings.append(
                _at(
                    f"{field}: pack {ref.name!r} content sha256 is {pack.sha256}, the task pins "
                    f"{ref.sha256} (re-run the converter / update the pin)."
                )
            )
    return findings


@rule(
    name=ASSETS_VALID,
    description="Task-local scene assets match their declared sha256.",
)
def assets_valid(task: Path) -> list[Finding]:
    meta = chamber_meta(task)
    if meta is None or meta.scene is None:
        return []
    table = "world" if meta.world is not None else "build"
    findings = []
    for i, asset in enumerate(meta.scene.assets):
        if asset.sha256 is None or asset.path is None or asset.path.startswith("/"):
            continue
        path = task / asset.path
        if not path.exists() or not path.resolve().is_relative_to(task.resolve()):
            continue  # Reported by chamber/scene-paths-exist.
        digest = path_digest(path)
        if digest != asset.sha256:
            findings.append(
                _at(
                    f"metadata.chamber.{table}.scene.assets[{i}] ({asset.name}): content "
                    f"sha256 is {digest}, declared {asset.sha256}."
                )
            )
    return findings


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _load_scene(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_load(text)
    if path.suffix == ".json":
        return json.loads(text)
    return None


@rule(
    name=NO_HOST_PATHS,
    description="Scene config files name no host paths: absolute paths must be declared asset "
    f"mounts ({ASSET_MOUNT_ROOT}/<name>/<version>) or standard sandbox dirs.",
)
def no_host_paths(task: Path) -> list[Finding]:
    meta = chamber_meta(task)
    if meta is None or meta.scene is None or meta.scene.config is None:
        return []
    rel = meta.scene.config
    path = task / rel
    if rel.startswith("/") or not path.is_file():
        return []
    try:
        data = _load_scene(path)
    except Exception as exc:  # noqa: BLE001 - any parse error is a finding
        return [_at(f"{rel}: cannot parse ({exc}).", rel)]
    mounts = [asset_mount_path(a.name, a.version) for a in meta.scene.assets]
    allowed = (*mounts, *SANDBOX_PATH_ROOTS)
    findings = []
    for value in sorted(set(_strings(data))):
        if not value.startswith("/"):
            continue
        norm = PurePosixPath(value)
        if any(norm == PurePosixPath(r) or norm.is_relative_to(r) for r in allowed):
            continue
        hint = (
            f"an undeclared asset under {ASSET_MOUNT_ROOT}"
            if norm.is_relative_to(ASSET_MOUNT_ROOT)
            else "a host path"
        )
        findings.append(
            _at(
                f"{rel}: {value!r} is {hint}; declare it as a read-only scene asset and use its "
                f"mount ({ASSET_MOUNT_ROOT}/<name>/<version>) so the task runs on any host.",
                rel,
            )
        )
    return findings


def _scene_file(task: Path, meta: ChamberMeta) -> Path | None:
    rel = meta.scene.config if meta.scene is not None else None
    if rel is None or rel.startswith("/"):
        return None
    path = task / rel
    return path if path.is_file() else None


@rule(
    name=V04_SOURCE,
    description="chamber/0.4 task sources: no generated dirs, a boilerplate-free "
    "verify(ctx) grader (or a declarative scene success:), a valid scene declaration.",
)
def v04_source(task: Path) -> list[Finding]:
    meta = chamber_meta(task)
    if meta is None or not meta.is_v04:
        return []
    findings = [
        _at(f"{name}/ is generated; delete it (Chamber stages Harbor files on demand).", name)
        for name in GENERATED_DIRS
        if (task / name).exists()
    ]
    if meta.engine_lock is not None:
        findings.append(
            _at("metadata.chamber.engine_lock is computed when the task is staged; drop it.")
        )
    scene = _scene_file(task, meta)
    decl = None
    if scene is not None:
        rel = scene.relative_to(task).as_posix()
        try:
            data = _load_scene(scene)
            decl = parse_scene_decl(data if isinstance(data, dict) else None)
        except (SceneDeclError, ValidationError, ValueError) as exc:
            findings.append(_at(f"{rel}: invalid triggers / stages / success: {exc}", rel))
    entry = task / meta.verify.entry
    if entry.is_file():
        rel = meta.verify.entry
        text = entry.read_text(encoding="utf-8", errors="replace")
        if entry.suffix == ".py" and not _defines(entry, "verify"):
            findings.append(_at(f"{rel} must define `def verify(ctx) -> dict[str, float]`.", rel))
        for i, line in enumerate(text.splitlines(), start=1):
            if VERIFY_BOILERPLATE.search(line):
                findings.append(
                    Finding(
                        message=f"{rel}: record-signing / reward-writing boilerplate; "
                        "chamber.runtime.verify_runner authenticates the record and writes "
                        "reward.json, so `verify(ctx)` only returns scores.",
                        location=Location(file=rel, line=i),
                    )
                )
    elif meta.kind == "build":
        findings.append(
            _at(f"{meta.verify.entry} is missing: a build task needs a verify(ctx) grader.")
        )
    if decl is not None and not entry.is_file():
        declared = {s.name for s in decl.stages}
        unknown = sorted(set(meta.verify.stages) - declared)
        if unknown:
            findings.append(
                _at(f"verify.stages {unknown} are not scene stages (declared: {sorted(declared)}).")
            )
    return findings


CHAMBER_RULES: list[RuleSpec] = rules_in(sys.modules[__name__])
CHAMBER_RULE_NAMES: frozenset[str] = frozenset(spec.name for spec in CHAMBER_RULES)
DEFAULT_RULES: frozenset[str] = frozenset(
    {str(name) for name in HARBOR_DEFAULT_RULES}
    | {spec.name for spec in CHAMBER_RULES if spec.enabled}
)


@resolution_scope()
def lint_chamber_task(
    task_dir: Path,
    *,
    selected_rules: set[str] | None = None,
    extra_rules: Sequence[RuleSpec] = (),
    registry: dict[str, EngineProfile] | None = None,
) -> list[LintFinding]:
    """Run Harbor's default built-in rules plus Chamber's rules on a task.

    `selected_rules=None` selects Harbor's enabled-by-default rules and every
    enabled Chamber rule (plus `extra_rules`); pass an explicit set to narrow it.
    """
    selection = (
        set(DEFAULT_RULES) | {spec.name for spec in extra_rules if spec.enabled}
        if selected_rules is None
        else set(selected_rules)
    )
    try:
        task = resolve_task(task_dir)
    except (OSError, ValueError):
        task = None  # Let Harbor and meta_valid report malformed sources.
    if isinstance(task, AdapterWorld):
        from chamber.rollout.adapters.task import check_native_task

        return [
            LintFinding(rule="chamber/native-adapter", path=str(task_dir), message=message)
            for message in check_native_task(task)
        ]

    token = _REGISTRY.set(registry)
    try:
        if isinstance(task, ChamberTask) and task.is_v04_source:
            return _lint_v04(Path(task_dir), selection, extra_rules, registry)
        return lint_task(
            Path(task_dir),
            selected_rules=selection - {V04_SOURCE},
            rules=[*CHAMBER_RULES, *extra_rules],
        )
    finally:
        _REGISTRY.reset(token)


def has_compose_cli() -> bool:
    """A `docker` CLI is on PATH (Harbor's Compose lint runs `docker compose config`)."""
    return shutil.which("docker") is not None


def _lint_v04(
    task_dir: Path,
    selection: set[str],
    extra_rules: Sequence[RuleSpec],
    registry: dict[str, EngineProfile] | None,
) -> list[LintFinding]:
    """Lint a chamber/0.4 source, then its staged Harbor bundle (paths mapped back)."""
    from chamber.format.stage import StageError, compile_task

    source = task_dir.resolve()
    rules = [*CHAMBER_RULES, *extra_rules]
    findings = lint_task(source, selected_rules=selection & V04_SOURCE_RULES, rules=rules)
    if any(f.rule == META_VALID for f in findings) or chamber_meta(source) is None:
        return findings
    with tempfile.TemporaryDirectory(prefix="chamber-lint-") as tmp:
        staged = Path(tmp).resolve() / source.name
        try:
            compile_task(source, staged, registry=registry)
        except (StageError, LoweringError, UnknownEngineError, OSError) as exc:
            finding = LintFinding(rule=V04_SOURCE, path=str(source), message=f"cannot stage: {exc}")
            return [*findings, finding]
        if not has_compose_cli():
            for compose in staged.rglob("docker-compose.yaml"):
                compose.unlink()
        staged_findings = lint_task(
            staged, selected_rules=selection - V04_SOURCE_RULES, rules=rules
        )
    root = str(staged.resolve())
    for f in staged_findings:
        path = str(source) + f.path[len(root) :] if f.path.startswith(root) else f.path
        findings.append(f.model_copy(update={"path": path}))
    return findings


__all__ = [
    "ACTION_SPACE_VALID",
    "ASSETS_VALID",
    "CHAMBER_RULES",
    "CHAMBER_RULE_NAMES",
    "DEFAULT_RULES",
    "ENGINE_LOCK_FRESH",
    "ENTRY_VALID",
    "META_VALID",
    "NO_HOST_PATHS",
    "NO_NON_MAIN_SERVICE_ARTIFACTS",
    "PACKS_VALID",
    "SCENE_PATHS_EXIST",
    "V04_SOURCE",
    "VERIFIER_SEPARATE",
    "chamber_meta",
    "has_compose_cli",
    "lint_chamber_task",
]
