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

from chamber.sdk.subprocess_env import subprocess_env
from chamber.spec.dataset import DatasetConfig, DatasetError, load_dataset, read_task
from chamber.spec.resolve import resolution_scope
from chamber.spec.schema import EpisodeSpace
from chamber.task_digest import TaskDigests

Row = dict[str, Any]
PLAN_FIELDS = ("config_name", "mode", "split")
STATE_FIELDS = ("init_state_idx", "layout_index", "trial_index")


def task_plan_metadata(task: Row) -> Row:
    """Use the same inherited task declarations at launch and during offline scoring."""
    metadata = task.get("metadata", {})
    meta = metadata.get("chamber", {})
    world = meta.get("world", {})
    kwargs = world.get("adapter_kwargs", {}) if isinstance(world, dict) else {}
    fields = {k: d[k] for d in (metadata, meta, kwargs) for k in PLAN_FIELDS if k in d}
    groups = meta.get("episode_space", {}).get("groups")
    if not isinstance(groups, dict):
        groups = {}
    for key in ("official_split", "default_split"):
        for source in (kwargs, meta, metadata, groups):
            if isinstance(split := source.get(key), str):
                fields.setdefault("split", split)
    if isinstance(groups.get("split"), str):
        fields.setdefault("split", groups["split"])
    return fields


def episode_metadata(plan: Row, info: Row) -> Row:
    """Fill undeclared fields from reset, keeping planned groups even on failed resets."""
    metadata = {}
    for key in PLAN_FIELDS:
        planned, actual = plan.get(key), info.get(key)
        if planned is not None and actual is not None and planned != actual:
            raise ValueError(
                f"{plan.get('task_id')}: runtime {key} {actual!r} conflicts with "
                f"planned {key} {planned!r}"
            )
        if planned is not None or actual is not None:
            metadata[key] = planned if planned is not None else actual
    return metadata


def episode_key(row: Row) -> tuple[str, int, int | None, str | None]:
    # Intentional GRPO siblings share a scene, but are distinct samples.
    if not isinstance(row, dict) or not isinstance(row.get("task_id"), str) or not row["task_id"]:
        raise ValueError("invalid task_id")
    for key in ("seed", "group_index"):
        if (key == "seed" or key in row) and type(row.get(key)) is not int:
            raise ValueError(f"invalid {key}: expected an integer")
    if "task_variant" in row and not isinstance(row["task_variant"], str):
        raise ValueError("invalid task_variant")
    return row["task_id"], row["seed"], row.get("group_index"), row.get("task_variant")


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


def validate_record(row: Row, *, plan: dict | None = None, require_status: bool = True) -> tuple:
    """One journal contract for scoring and the read-only phase of resume."""
    key = episode_key(row)
    if plan is not None:
        if key not in plan:
            raise ValueError(f"{key!r} outside this shard's manifest plan")
        row.update(episode_metadata(plan[key], row))
    if isinstance(row.get("reset_info"), dict):
        info = row["reset_info"]
        row.update(episode_metadata(row, info))
        for field in STATE_FIELDS:
            if info.get(field) is not None:
                row[field] = info[field]
    seed = row.get("requested_seed", row["seed"])
    if type(seed) is not int or seed != row["seed"]:
        raise ValueError("requested_seed does not match seed")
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
            variants[row["task_id"]].add(variant)

    def normalized(rows):
        for row in rows:
            task_id = row["task_id"]
            if row.get("task_variant") is None and (matches := variants.get(task_id)):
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


def _shard_plan(path: Path, identity: Row) -> tuple[Row, dict]:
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
    for field in (
        "dataset", "model", "harness", "protocol_version", "harness_runtime",
        "reasoning_effort", "settings",
    ):  # fmt: skip
        if field not in doc:  # Older runs only establish the fields they recorded.
            continue
        previous = identity.setdefault(field, doc[field])
        if json.dumps(previous, sort_keys=True) != json.dumps(doc[field], sort_keys=True):
            raise ValueError(f"{path}: cannot merge runs with different {field}")
    plan = {}
    for index, item in enumerate(doc.get("episodes", doc.get("items")), 1):
        try:
            key = episode_key(item)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid planned episode {index}: {exc}") from exc
        if key in plan:
            raise ValueError(f"{path}: duplicate planned episode {key!r}")
        plan[key] = item
    return doc, plan


@resolution_scope()
def _finite_spaces(dataset: DatasetConfig) -> tuple[dict, dict, dict]:
    counts = {}
    splits = {}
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
        if space.count is not None:
            task_id = task.get("task", {}).get("name") or path.name
            if task_id in counts:
                raise ValueError(f"ambiguous finite task ID {task_id!r}")
            counts[task_id] = space.count
            if (split := task_plan_metadata(task).get("split")) is not None:
                splits[task_id] = split
            if selected is not None and path in selected:
                official[task_id] = space.count
    if counts and scoped and not official:
        raise ValueError("official selection matches no finite evaluatable tasks")
    return counts, official, splits


def _episode_space_coverage(
    dataset: DatasetConfig, rows: list[Row], warnings: list[str]
) -> tuple[Row | None, list[Row]]:
    """Count physical states once, keeping all in-range attempts for the grader."""
    try:
        counts, official, splits = _finite_spaces(dataset)
    except (OSError, ValueError, DatasetError) as exc:
        warnings.append(f"Could not determine episode coverage: {exc}")
        return None, rows
    if not counts:
        return None, rows

    states = defaultdict(set)
    duplicates, diagnostics = Counter(), Counter()
    eligible = []
    for row in rows:
        task_id = row["task_id"]
        if task_id in counts:
            if task_id in splits:
                plan = {"task_id": task_id, "split": splits[task_id]}
                row.update(episode_metadata(plan, row))
            index = next((row[k] for k in STATE_FIELDS if row.get(k) is not None), row["seed"])
            if type(index) is not int or not 0 <= index < counts[task_id]:
                diagnostics[task_id] += 1
                continue
            if index in states[task_id]:
                duplicates[task_id] += 1
            states[task_id].add(index)
        eligible.append(row)
    if diagnostics:
        warnings.append(
            f"{diagnostics.total()} diagnostic episodes with invalid or out-of-range initial "
            "states excluded from official scoring"
        )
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


def score_runs(
    run_dirs: Iterable[Path],
    dataset: DatasetConfig | str | Path | None = None,
    *,
    metric_timeout_s: float = 120.0,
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
    refs = set()
    commits = set()

    def check_commit(row):
        if commit := row.get("dataset_commit") or row.get("commit"):
            commits.add(commit)
            if len(commits) > 1:
                raise ValueError(
                    f"cannot merge runs with different dataset commits: {sorted(commits)}. "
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
                    task = item["task_id"], item.get("task_variant")
                    if locks.setdefault(task, lock) != lock:
                        raise ValueError(f"{manifest}: different task or grader digests for {task}")
                    ref = item.get("dataset", doc.get("dataset"))
                    metric = lock.get("metric_digest")
                    if metric and metrics.setdefault(ref, metric) != metric:
                        raise ValueError(f"{manifest}: different metric digests for {ref}")
                planned.append(item)
            if not journal.exists():
                continue
        recorded = journals[journal.resolve()]
        for row in read_records(journal, plan=shard, require_status=require_status):
            if row.get("dataset"):
                refs.add(row["dataset"])
            check_commit(row)
            recorded.append(row)
    plans, records = _index_episodes(planned, journals)
    duplicates = sum(map(len, journals.values())) - len(records)
    if dataset is not None and not isinstance(dataset, DatasetConfig):
        dataset = _dataset(dataset)
    ref = identity.get("dataset") or (next(iter(refs)) if len(refs) == 1 else None)
    if dataset is None and ref:
        # Never execute a script from a path supplied by an untrusted journal.
        try:
            dataset = _local_dataset(ref)
        except DatasetError:
            warnings.append(f"{ref} unavailable locally; using default metrics, pass --dataset")
    if dataset and metrics:
        current = TaskDigests().metric_digest(dataset.dir, dataset.metric_script)
        if current not in metrics.values():
            warnings.append(
                f"Local {dataset.metric_script or 'metric.py'} or a helper differs from the "
                "recorded grader_digest. Official score uses the local metric."
            )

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
    space, eligible = _episode_space_coverage(dataset, rows, warnings) if dataset else (None, rows)
    if not rows and has_manifest:
        warnings.append("No planned episodes: no data to score")
        official = {"status": "no_data"}
    elif rows and not eligible:
        official = {"status": "diagnostic_only", "reason": "No in-range initial states"}
    elif dataset and dataset.metric_script:
        official = _metric(dataset, eligible, metric_timeout_s)
    else:
        official = dict(summary) if len(eligible) == len(rows) else _summary_by_tag(eligible)
    if (
        official.get("official_score_available") is False
        or official.get("status") == "diagnostic_only"
    ):
        summary["official_score_available"] = False
        reason = official.get("reason") or "diagnostic only"
        warnings.append(f"Official score unavailable: {reason}")
    coverage = {
        "planned": len(plans) if plans else len(rows),
        "completed": summary["completed"],
        "failed": failed,
        "missing": missing,
        "duplicates": duplicates,
        "unique_tasks": len({(r["task_id"], r.get("task_variant")) for r in rows}),
        "episodes_per_task": dict(counts),
    }
    if space:
        coverage["episode_space"] = space
        if space["incomplete_tasks"]:
            warnings.append(
                f"Partial episode coverage: planned {space['planned']}/{space['declared']} "
                "distinct initial states. See coverage.episode_space.incomplete_tasks "
                "for tasks below episode_space.count."
            )
    return {**summary, "coverage": coverage, "warnings": warnings, "official_score": official}
