"""Offline scoring of checkpoint journals. Only trusted datasets supply executable code."""

import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import ValidationError

from chamber.sdk.subprocess_env import subprocess_env
from chamber.spec.dataset import DatasetConfig, DatasetError, load_dataset, read_task
from chamber.spec.resolve import resolution_scope
from chamber.spec.schema import EpisodeSpace
from chamber.task_digest import TaskDigests

Row = dict[str, Any]
PLAN_FIELDS = ("config_name", "mode", "split")
STATE_FIELDS = ("init_state_idx", "layout_index", "trial_index")
RESET_FIELDS = (*STATE_FIELDS, "layout", "requested_seed", "actual_seed", "scene_seed")
PROTOCOL_SOURCES = (
    "reset_info", "protocol_fields", "plan", "metadata", "chamber", "world", "adapter_kwargs",
)  # fmt: skip


def task_plan_metadata(task: Row) -> Row:
    """Use the same inherited task declarations at launch and during offline scoring."""
    metadata = task.get("metadata", {})
    meta = metadata.get("chamber", {})
    world = meta.get("world", {})
    kwargs = world.get("adapter_kwargs", {}) if isinstance(world, dict) else {}
    fields = {k: d[k] for d in (metadata, meta, kwargs) for k in PLAN_FIELDS if k in d}
    space = meta.get("episode_space", {})
    # Keep dataset-defined keys separate from reserved journal fields.
    extra = {
        key: kwargs.get(key, meta.get(key, metadata.get(key)))
        for key in space.get("official_fields", {})
        if key not in PLAN_FIELDS
    }
    if extra:
        fields["protocol_fields"] = extra
    groups = space.get("groups")
    if not isinstance(groups, dict):
        groups = {}
    for key in ("official_split", "default_split"):
        for source in (kwargs, meta, metadata, groups):
            if isinstance(split := source.get(key), str):
                fields.setdefault("split", split)
    if isinstance(groups.get("split"), str):
        fields.setdefault("split", groups["split"])
    return fields


def _protocol_sources(row: Row) -> Iterable[Row]:
    yield row
    for name in PROTOCOL_SOURCES:
        if isinstance(nested := row.get(name), dict):
            yield from _protocol_sources(nested)


def episode_metadata(
    plan: Row, info: Row, fields: Iterable[str] = PLAN_FIELDS, *, nested: bool = True
) -> Row:
    """Resolve protocol evidence before flattening. Identity fields stay at their own level."""
    metadata = {}
    nulls = set()
    fields = tuple(fields)
    sources = chain(_protocol_sources(plan), _protocol_sources(info)) if nested else (plan, info)
    for source in sources:
        for key in fields:
            if (actual := source.get(key)) is None:
                # A protocol null is evidence. Flat reset identities use null for missing data.
                if nested and key in source:
                    nulls.add(key)
                continue
            planned = metadata.setdefault(key, actual)
            if type(planned) is not type(actual) or planned != actual:
                raise ValueError(
                    f"{plan.get('task_id')}: runtime {key} {actual!r} conflicts with "
                    f"planned {key} {planned!r}"
                )
    for key in nulls:
        if key in metadata:
            raise ValueError(
                f"{plan.get('task_id')}: runtime {key} None conflicts with "
                f"planned {key} {metadata[key]!r}"
            )
        metadata[key] = None
    return metadata


def episode_key(row: Row) -> tuple[str, int, int | None, str | None, str | None]:
    # Intentional GRPO siblings share a scene, but are distinct samples.
    if not isinstance(row, dict) or not isinstance(row.get("task_id"), str) or not row["task_id"]:
        raise ValueError("invalid task_id")
    for key in ("seed", "group_index"):
        if (key == "seed" or key in row) and type(row.get(key)) is not int:
            raise ValueError(f"invalid {key}: expected an integer")
    if "task_variant" in row and not isinstance(row["task_variant"], str):
        raise ValueError("invalid task_variant")
    ref = row.get("dataset")
    if ref is not None and (not isinstance(ref, str) or not ref):
        raise ValueError("invalid dataset reference")
    return row["task_id"], row["seed"], row.get("group_index"), row.get("task_variant"), ref


def _number(value: Any, name: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid {name}: expected a finite number")


def _native_scores(value: Any, name: str) -> None:
    """Native grading evidence is a JSON tree, including names and optional metrics."""
    if isinstance(value, dict):
        for key, score in value.items():
            if not isinstance(key, str):
                raise ValueError(f"invalid {name}: expected string keys")
            _native_scores(score, f"{name}.{key}")
    elif isinstance(value, list):
        for index, score in enumerate(value):
            _native_scores(score, f"{name}[{index}]")
    elif type(value) is float:
        _number(value, name)
    elif value is not None and type(value) not in (str, bool, int):
        raise ValueError(f"invalid {name}: expected a JSON value")


def _validate_trial(row: Row) -> None:
    """Trial-based samplers must agree on the seed even outside the official range."""
    field = "trial_index" if row.get("trial_index") is not None else "seed"
    index = row[field]
    if type(index) is not int:
        raise ValueError(f"{row['task_id']}: invalid {field}: expected an integer")
    for source in (row, row.get("reset_info") or {}):
        for key in ("seed", "requested_seed", "actual_seed", "trial_index"):
            value = source.get(key)
            if value is not None and (type(value) is not int or value != index):
                raise ValueError(
                    f"{row['task_id']}: conflicting {field}={index} and {key}={value!r}"
                )


def validate_record(row: Row, *, plan: dict | None = None, require_status: bool = True) -> tuple:
    """One journal contract for scoring and the read-only phase of resume."""
    key = episode_key(row)
    if (info := row.get("reset_info")) is not None:
        if not isinstance(info, dict):
            raise ValueError("invalid reset_info: expected an object")
        row.update(episode_metadata(row, info, RESET_FIELDS, nested=False))
    if plan is not None:
        if key not in plan and key[-1] is None:
            # Legacy journals may omit the dataset only when the plan is unambiguous.
            matches = [item for item in plan if item[:-1] == key[:-1]]
            if len(matches) == 1:
                key = matches[0]
        if key not in plan and (legacy := plan.get((*key[:-1], None))) is not None:
            # Conversely, some old plans only identified the dataset in the journal.
            if "dataset" not in legacy:
                legacy["dataset"] = row["dataset"]
            if legacy["dataset"] == row["dataset"]:
                key = (*key[:-1], None)
        if key not in plan:
            raise ValueError(f"{key!r} outside this shard's manifest plan")
        row.update(episode_metadata(plan[key], row, ("dataset",), nested=False))
        row.update(episode_metadata(plan[key], row))
        if extra := plan[key].get("protocol_fields"):
            row["protocol_fields"] = episode_metadata(plan[key], row, extra)
    else:
        row.update(episode_metadata(row, {}))
    seed = row.get("requested_seed", row["seed"])
    if type(seed) is not int or seed != row["seed"]:
        raise ValueError("requested_seed does not match seed")
    if row.get("trial_index") is not None:
        _validate_trial(row)
    if (
        row.get("init_state_idx") is not None
        and row.get("layout") is not None
        and (type(row["layout"]) is not int or row["layout"] != row["init_state_idx"])
    ):
        raise ValueError(
            f"{row['task_id']}: conflicting init_state_idx={row['init_state_idx']!r} "
            f"and layout={row['layout']!r}"
        )
    versioned = {"schema_version", "protocol_version", "attempt_index", "error_type", "error_kind"}
    if not require_status and not versioned.intersection(row):
        row.setdefault("status", "ok")  # Unversioned, pre-checkpoint journals.
    if row.get("status") not in ("ok", "error"):
        raise ValueError("invalid or missing episode status")
    if (row["status"] == "ok" or "success" in row) and type(row.get("success")) is not bool:
        raise ValueError("invalid success: expected a boolean")
    if "reward" in row:
        _number(row["reward"], "reward")
    if row.get("raw_score") is not None:
        _number(row["raw_score"], "raw_score")
    if "native_scores" in row:
        if not isinstance(row["native_scores"], dict):
            raise ValueError("invalid native_scores: expected an object")
        _native_scores(row["native_scores"], "native_scores")
    if "attempt_index" in row and (
        type(row["attempt_index"]) is not int or row["attempt_index"] < 0
    ):
        raise ValueError("invalid attempt_index")
    if row.get("error_type") is not None and not isinstance(row["error_type"], str):
        raise ValueError("invalid error_type")
    if row["status"] == "error" and not row.get("error_type"):
        row["error_type"] = "legacy_unknown"
    return key


def read_records(
    path: Path, *, plan: dict | None = None, require_status: bool = False
) -> Iterable[Row]:
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line.decode("utf-8"))
                validate_record(row, plan=plan, require_status=require_status)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{path}:{number}: invalid episode: {exc}") from exc
            yield row


def rates(total: int, completed: int, wins: int, reward: float) -> Row:
    """Shared rollout and journal counts. Errors contribute zero to the total reward."""
    failed = total - completed
    mean_reward = reward / total if total else 0.0
    return {
        "total_episodes": total,
        "completed": completed,
        "failed_count": failed,
        "failed_episodes": failed,
        "successful_episodes": wins,
        "success_rate": wins / total if total else 0.0,
        "reward_mean": mean_reward,
        "mean_reward": mean_reward,
        "completed_success_rate": wins / completed if completed else 0.0,
    }


def _summary(rows: list[Row]) -> Row:
    return rates(
        len(rows),
        sum(r["status"] == "ok" for r in rows),
        sum(r["success"] for r in rows),
        sum(r["reward"] for r in rows),
    )


def _summary_by_tag(rows: list[Row]) -> Row:
    tags = defaultdict(list)
    for row in rows:
        for tag in set(row.get("tags", [])):
            tags[tag].append(row)
    by_tag = {tag: {"episodes": len(group), **_summary(group)} for tag, group in tags.items()}
    return {**_summary(rows), "by_tag": by_tag}


def _metric(config: DatasetConfig, rows: list[Row], timeout_s: float) -> Row:
    script = (config.dir / config.metric_script).resolve()
    if not script.is_relative_to(config.dir.resolve()) or not script.is_file():
        raise ValueError(f"metric_script missing or outside dataset: {script}")
    with TemporaryDirectory() as tmp:
        source, output = Path(tmp) / "normalized_episodes.jsonl", Path(tmp) / "metric.json"
        with source.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        try:
            proc = subprocess.run(
                [sys.executable, str(script), "-i", str(source), "-o", str(output)],
                cwd=config.dir,
                env=subprocess_env(),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"{script} timed out after {timeout_s:g}s") from exc
        if proc.returncode:
            raise ValueError(
                f"{script} failed with exit code {proc.returncode}: {proc.stderr[-2000:]}"
            )
        if not output.is_file():
            raise ValueError(f"{script}: missing metric output (expected {output.name})")
        try:
            result = json.loads(output.read_text())
            json.dumps(result, allow_nan=False)
        except ValueError as exc:
            raise ValueError(f"{script}: invalid JSON metric output: {exc}") from exc
        if not isinstance(result, dict):
            raise ValueError(f"{script}: metric output must be a JSON object")
        return result


def _local_dataset(ref: str) -> DatasetConfig:
    """Resolve installed datasets and local Hub checkouts without a network request."""
    from chamber.datasets import DatasetRegistry
    from chamber.registry import HubClient, HubError

    try:
        hub = HubClient.from_env(offline=True)
        root = hub.local_path(hub.entry(ref)) if hub else None
    except HubError:
        root = None
    if root and (root / "dataset.toml").is_file():
        return load_dataset(root / "dataset.toml")
    return DatasetRegistry(registry="").resolve(ref)


def _dataset(value: str | Path) -> DatasetConfig:
    path = Path(value).expanduser()
    if path.is_dir():
        return load_dataset(path / "dataset.toml")
    if path.is_file():
        return load_dataset(path)
    return _local_dataset(str(value))


def _index_episodes(plans: list[Row], journals: dict[Path, list[Row]]) -> tuple[dict, dict]:
    """Only entries within the same append-only journal have a retry order."""
    variants = defaultdict(set)
    for row in chain(plans, *journals.values()):
        if variant := row.get("task_variant"):
            variants[row.get("dataset"), row["task_id"]].add(variant)

    def normalized(rows):
        for row in rows:
            task_id = row["task_id"]
            ref = row.get("dataset")
            if row.get("task_variant") is None and (matches := variants.get((ref, task_id))):
                if len(matches) > 1:
                    raise ValueError(
                        f"ambiguous legacy episode for {task_id!r}: multiple task variants. "
                        "Score the legacy run separately."
                    )
                row = {**row, "task_variant": next(iter(matches))}
            yield episode_key(row), row

    def identical(left, right):
        # Python equality alone equates a boolean validity flag and a numeric score.
        return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)

    records, owners = {}, {}
    for path, rows in journals.items():
        # Resolve ordered retries within one journal before checking cross-shard ownership.
        local = dict(normalized(rows))
        for key, row in local.items():
            owner, previous = owners.setdefault(key, (path, row))
            if owner != path and not identical(previous, row):
                raise ValueError(
                    f"conflicting records for {key!r} across shards {owner} and {path}"
                )
            records[key] = row

    # Plans have no retry order, including for missing episodes.
    planned = {}
    for key, row in normalized(plans):
        if key in planned and not identical(planned[key], row):
            raise ValueError(f"conflicting plans for {key!r} across shards")
        planned[key] = row
    return planned, records


def _shard_plan(path: Path, identity: dict[tuple, str]) -> tuple[Row, dict]:
    try:
        doc = json.loads(path.read_text())
    except ValueError as exc:
        raise ValueError(f"{path}: invalid manifest: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("episodes", doc.get("items")), list):
        raise ValueError(f"{path}: expected an episode plan")
    for name in ("task_sources", "task_locks"):
        table = doc.get(name, {})
        if not isinstance(table, dict) or not all(isinstance(v, dict) for v in table.values()):
            raise ValueError(f"{path}: invalid {name}")
    plan = {}
    for index, item in enumerate(doc.get("episodes", doc.get("items")), 1):
        try:
            if isinstance(item, dict):
                source = doc.get("task_sources", {}).get(item.get("task_path"), {})
                if ref := source.get("dataset") or doc.get("dataset"):
                    item.update(
                        episode_metadata({"dataset": ref}, item, ("dataset",), nested=False)
                    )
            key = episode_key(item)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid planned episode {index}: {exc}") from exc
        if key in plan:
            raise ValueError(f"{path}: duplicate planned episode {key!r}")
        plan[key] = item

    def check(field, value, *scope):
        encoded = json.dumps(value, sort_keys=True)
        if identity.setdefault((field, *scope), encoded) != encoded:
            raise ValueError(f"{path}: cannot merge runs with different {field}")

    for field in ("model", "harness", "protocol_version", "harness_runtime", "reasoning_effort"):
        if field in doc:  # Older runs only establish the fields they recorded.
            check(field, doc[field])
    if "settings" in doc:
        settings = doc["settings"]
        if not isinstance(settings, dict):
            raise ValueError(f"{path}: invalid settings")
        # Different datasets can use different worker lifecycles and sampling plans.
        local = {"mode", "eval_lifecycle", "groups", "group_size"}
        check("settings", {k: v for k, v in settings.items() if k not in local})
        sampling = {k: v for k, v in settings.items() if k in local}
        for ref in {key[-1] for key in plan}:
            check("settings", sampling, ref)
    return doc, plan


@resolution_scope()
def _episode_spaces(dataset: DatasetConfig) -> tuple[dict, dict]:
    spaces = {}
    scoped = bool(dataset.official_tasks or dataset.official_tags)
    selected = (
        set(dataset.task_dirs(dataset.official_tasks, tags=dataset.official_tags))
        if scoped
        else None
    )
    official = {}
    for path in dataset.all_task_dirs():
        task = read_task(path)
        meta = task.get("metadata", {}).get("chamber", {})
        if "episode_space" not in meta or not meta.get("evaluatable", True):
            continue
        space = EpisodeSpace.model_validate(meta["episode_space"])
        if space.count is not None or space.official_fields:
            task_id = task.get("task", {}).get("name") or path.name
            if task_id in spaces:
                raise ValueError(f"ambiguous finite task ID {task_id!r}")
            spaces[task_id] = space, task_plan_metadata(task)
            if space.count is not None and selected is not None and path in selected:
                official[task_id] = space.count
    if scoped and not official and any(space.count for space, _ in spaces.values()):
        raise ValueError("official selection matches no finite evaluatable tasks")
    return spaces, official


def _matches_protocol(row: Row, space: EpisodeSpace, defaults: Row) -> bool:
    """A recorded plan takes precedence over defaults in the local checkout."""
    values = episode_metadata(row, {}, space.official_fields)
    if "split" in defaults and "split" not in values:
        plan = {"task_id": row["task_id"], "split": defaults["split"]}
        row.update(episode_metadata(plan, row, ("split",)))
    declared = {**defaults, **defaults.get("protocol_fields", {})}
    for key, expected in space.official_fields.items():
        value = values.get(key, declared.get(key))
        if type(value) is not type(expected) or value != expected:
            return False
    return True


def _state_index(row: Row, space: EpisodeSpace) -> int | None:
    """Validate state evidence even for episodes outside the official protocol."""
    field = space.state_field
    if (
        field == "trial_index"
        or space.allow_diagnostic_out_of_range
        or row.get("trial_index") is not None
    ):
        _validate_trial(row)
    if field is None:
        field = next((k for k in (*STATE_FIELDS, "layout") if row.get(k) is not None), "seed")
    elif field == "trial_index" and row.get(field) is None:
        field = "actual_seed" if row.get("actual_seed") is not None else "seed"
    elif row.get(field) is None:
        return None
    index = row[field]
    if type(index) is not int:
        raise ValueError(f"{row['task_id']}: invalid {field}: expected an integer")
    if space.count is not None and not 0 <= index < space.count:
        if field == "seed" and space.wrap_seed:
            return index % space.count
        if space.allow_diagnostic_out_of_range:
            return None
        raise ValueError(
            f"{row['task_id']}: out-of-range {field}={index}, expected [0, {space.count})"
        )
    return index


def _episode_space_coverage(
    dataset: DatasetConfig, rows: list[Row], warnings: list[str]
) -> tuple[Row | None, list[Row]]:
    """Count physical states once, keeping all in-range attempts for the grader."""
    try:
        spaces, official = _episode_spaces(dataset)
    except ValidationError:
        # An invalid protocol must never turn off state validation or filtering.
        raise
    except (OSError, ValueError, DatasetError) as exc:
        warnings.append(f"Could not determine episode coverage: {exc}")
        return None, rows
    if not spaces:
        return None, rows

    counts = {key: space.count for key, (space, _) in spaces.items() if space.count is not None}
    states = defaultdict(set)
    duplicates, diagnostics = Counter(), Counter()
    eligible = []
    for row in rows:
        task_id = row["task_id"]
        if task_id not in spaces:
            eligible.append(row)
            continue
        space, defaults = spaces[task_id]
        index = _state_index(row, space)
        if not _matches_protocol(row, space, defaults) or index is None:
            diagnostics[task_id] += 1
            continue
        if space.count is not None:
            if index in states[task_id]:
                duplicates[task_id] += 1
            states[task_id].add(index)
        eligible.append(row)
    if diagnostics:
        warnings.append(
            f"{diagnostics.total()} diagnostic episodes with non-official protocol fields "
            "or out-of-range initial states excluded from official scoring"
        )
    if not counts:
        return None, eligible
    if duplicates:
        warnings.append(f"{duplicates.total()} duplicate initial states counted once for coverage")
    catalog = _space_summary(counts, states, duplicates, diagnostics)
    if not official:
        return catalog, eligible
    space = _space_summary(official, states, duplicates, diagnostics)
    return {**space, "full_catalog": catalog}, eligible


def _space_summary(
    counts: dict[str, int],
    states: dict[str, set[int]],
    duplicates: Counter[str],
    diagnostics: Counter[str],
) -> Row:
    partial = {
        task_id: {"planned": len(states[task_id]), "declared": count}
        for task_id, count in counts.items()
        if len(states[task_id]) < count
    }
    summary = {
        "status": "partial" if partial else "full",
        "planned": sum(len(states[task_id]) for task_id in counts),
        "declared": sum(counts.values()),
        "incomplete_tasks": partial,
    }
    for key, counter in (
        ("duplicate_initial_states", duplicates),
        ("diagnostic_episodes", diagnostics),
    ):
        if total := sum(counter[task] for task in counts):
            summary[key] = total
    return summary


def _grouped(rows: list[Row]) -> bool:
    first = {}
    for row in rows:
        task, seed, group, variant, ref = episode_key(row)
        key = ref, task, seed, variant
        if group is not None and first.setdefault(key, group) != group:
            return True
    return False


def _score_dataset(
    rows: list[Row],
    dataset: DatasetConfig | None,
    metric_digest: str | None,
    warnings: list[str],
    metric_timeout_s: float,
    grouped: bool,
) -> tuple[Row, Row | None]:
    if dataset and metric_digest:
        current = TaskDigests().metric_digest(dataset.dir, dataset.metric_script)
        if current != metric_digest:
            warnings.append(
                f"Local {dataset.metric_script or 'metric.py'} or a helper differs from the "
                "recorded grader_digest. Official score uses the local metric."
            )
    space, eligible = _episode_space_coverage(dataset, rows, warnings) if dataset else (None, rows)
    if space and space["incomplete_tasks"]:
        warnings.append(
            f"Partial episode coverage: planned {space['planned']}/{space['declared']} "
            "distinct initial states. See coverage.episode_space.incomplete_tasks "
            "for tasks below episode_space.count."
        )
    if grouped:
        return {
            "status": "diagnostic_only",
            "reason": "grouped rollout (multiple group_index samples per seed)",
        }, space
    if rows and not eligible:
        return {"status": "diagnostic_only", "reason": "No official episodes"}, space
    if dataset and dataset.metric_script:
        return _metric(dataset, eligible, metric_timeout_s), space
    return _summary_by_tag(eligible), space


def score_runs(
    run_dirs: Iterable[Path],
    dataset: DatasetConfig | str | Path | None = None,
    *,
    metric_timeout_s: float = 120.0,
    trusted_datasets: dict[str, DatasetConfig] | None = None,
) -> Row:
    """Merge shard journals. Count unrecorded planned trials as zeros."""
    _number(metric_timeout_s, "metric_timeout_s")
    if metric_timeout_s <= 0:
        raise ValueError("metric_timeout_s must be positive")
    planned = []
    journals = defaultdict(list)
    warnings = []
    identity = {}
    has_manifest = False
    locks = {}
    metrics = {}
    commits = defaultdict(set)

    def check_commit(row):
        if commit := row.get("dataset_commit") or row.get("commit"):
            revisions = commits[row.get("dataset")]
            revisions.add(commit)
            if len(revisions) > 1:
                raise ValueError(
                    f"cannot merge runs with different dataset commits: {sorted(revisions)}. "
                    "Score each dataset commit separately."
                )

    for root in map(Path, run_dirs):
        manifest, journal = root / "manifest.json", root / "episodes.jsonl"
        shard = None
        require_status = False
        if manifest.exists():
            has_manifest = True
            doc, shard = _shard_plan(manifest, identity)
            require_status = bool({"schema_version", "protocol_version", "task_locks"} & doc.keys())
            check_commit(doc)
            for source in doc.get("task_sources", {}).values():
                check_commit(source)
            for item in shard.values():
                check_commit(item)
                if "task_locks" in doc:
                    lock = doc["task_locks"].get(item.get("task_path"))
                    if not lock or not {"task_digest", "grader_digest"} <= lock.keys():
                        raise ValueError(f"{manifest}: incomplete task lock for {item['task_id']}")
                    ref = item.get("dataset")
                    task = ref, item["task_id"], item.get("task_variant")
                    if locks.setdefault(task, lock) != lock:
                        raise ValueError(f"{manifest}: different task or grader digests for {task}")
                    metric = lock.get("metric_digest")
                    if metric and metrics.setdefault(ref, metric) != metric:
                        raise ValueError(f"{manifest}: different metric digests for {ref}")
                planned.append(item)
            if not journal.exists():
                continue
        recorded = journals[journal.resolve()]
        for row in read_records(journal, plan=shard, require_status=require_status):
            check_commit(row)
            recorded.append(row)
    if dataset is not None and not isinstance(dataset, DatasetConfig):
        dataset = _dataset(dataset)
    refs = {row.get("dataset") for row in chain(planned, *journals.values())}
    if dataset and len(refs) > 1:
        matching = refs.intersection((dataset.ref, dataset.name))
        if not matching:
            raise ValueError(f"--dataset {dataset.ref} does not match any dataset in this run")
        planned = [r for r in planned if r.get("dataset") in matching]
        journals = {
            path: [r for r in entries if r.get("dataset") in matching]
            for path, entries in journals.items()
        }
    plans, records = _index_episodes(planned, journals)
    duplicates = sum(map(len, journals.values())) - len(records)

    missing = len(plans.keys() - records.keys())
    if plans and (unplanned := len(records.keys() - plans.keys())):
        warnings.append(f"{unplanned} recorded episodes outside the available plans")
    failed = sum(r.get("status") == "error" for r in records.values())
    for count, label in (
        (duplicates, "duplicate"),
        (missing, "missing"),
        (failed, "failed"),
    ):
        if count:
            warnings.append(f"{count} {label} episodes")
    rows = []
    for key in dict.fromkeys([*plans, *records]):
        item, record = plans.get(key, {}), records.get(key, {})
        row = {**item, **record, **episode_metadata(item, record)}
        if key not in records or row.get("status") == "error":
            row.update(status="error", success=False, reward=0.0, raw_score=None, native_scores={})
            if key not in records:
                row["error"] = "missing episode"
        else:
            row.setdefault("reward", 0.0)
        rows.append(row)
    counts = Counter(row["task_id"] for row in rows)
    summary = _summary_by_tag(rows)
    coverage = {
        "planned": len(plans) if plans else len(rows),
        "completed": summary["completed"],
        "failed": failed,
        "missing": missing,
        "duplicates": duplicates,
        "unique_tasks": len(
            {(r.get("dataset"), r["task_id"], r.get("task_variant")) for r in rows}
        ),
        "episodes_per_task": dict(counts),
    }
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("dataset")].append(row)
    if not rows and not has_manifest:
        groups[None] = []
    results = {}
    spaces = {}
    for ref, entries in groups.items():
        grouped = _grouped(entries)
        config = dataset or (trusted_datasets or {}).get(ref)
        if config is None and ref:
            # Never execute a script from a path supplied by an untrusted journal.
            try:
                config = _local_dataset(ref)
            except DatasetError as exc:
                if len(groups) > 1 and not grouped:
                    raise DatasetError(f"{ref} unavailable locally, pass --dataset") from exc
                warnings.append(f"{ref} unavailable locally; using default metrics, pass --dataset")
        notes = []
        result, space = _score_dataset(
            entries, config, metrics.get(ref), notes, metric_timeout_s, grouped
        )
        name = ref or "standalone"
        results[name] = result
        if space:
            spaces[name] = space
        if (
            result.get("official_score_available") is False
            or result.get("status") == "diagnostic_only"
        ):
            summary["official_score_available"] = False
            reason = result.get("reason") or "diagnostic only"
            notes.append(f"Official score unavailable: {reason}")
        warnings.extend(f"{name}: {note}" if len(groups) > 1 else note for note in notes)
    if len(groups) > 1:
        coverage["by_dataset"] = {name: {"episode_space": s} for name, s in spaces.items()}
        available = summary.setdefault("official_score_available", True)
        official = {"by_dataset": results, "official_score_available": available}
    elif results:
        official = next(iter(results.values()))
        if spaces:
            coverage["episode_space"] = next(iter(spaces.values()))
    else:
        warnings.append("No planned episodes: no data to score")
        official = {"status": "no_data"}
    return {**summary, "coverage": coverage, "warnings": warnings, "official_score": official}
