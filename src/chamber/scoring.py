"""Offline scoring of checkpoint journals. Only trusted datasets supply executable code."""

import json
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from chamber.spec.dataset import DatasetConfig, DatasetError, load_dataset

Row = dict[str, Any]


def episode_key(row: Row) -> tuple[str, int, int | None, str | None]:
    # Intentional GRPO siblings share a scene, but are distinct samples.
    return row["task_id"], row["seed"], row.get("group_index"), row.get("task_variant")


def read_records(path: Path) -> Iterable[Row]:
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                episode_key(row)
                if row.get("status", "ok") not in ("ok", "error"):
                    raise ValueError("invalid episode status")
            except (ValueError, KeyError, TypeError) as exc:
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


def _metric(config: DatasetConfig, rows: list[Row]) -> Row:
    script = (config.dir / config.metric_script).resolve()
    if not script.is_relative_to(config.dir.resolve()) or not script.is_file():
        raise ValueError(f"metric_script missing or outside dataset: {script}")
    with TemporaryDirectory() as tmp:
        source, output = Path(tmp) / "normalized_episodes.jsonl", Path(tmp) / "metric.json"
        with source.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        proc = subprocess.run(
            [sys.executable, str(script), "-i", str(source), "-o", str(output)],
            cwd=config.dir,
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            raise ValueError(f"{script} failed ({proc.returncode}): {proc.stderr[-2000:]}")
        result = json.loads(output.read_text())
        if not isinstance(result, dict):
            raise ValueError("metric_script must write a JSON object")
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


def _index_episodes(plans: list[Row], records: list[Row]) -> tuple[dict, dict]:
    """Resolve legacy keys before applying last-record-wins, in either merge order."""
    variants = defaultdict(set)
    for row in chain(plans, records):
        if variant := row.get("task_variant"):
            variants[row["task_id"]].add(variant)

    def index(rows):
        result = {}
        for row in rows:
            task_id = row["task_id"]
            if row.get("task_variant") is None and (matches := variants.get(task_id)):
                if len(matches) > 1:
                    raise ValueError(
                        f"ambiguous legacy episode for {task_id!r}: multiple task variants. "
                        "Score the legacy run separately."
                    )
                row = {**row, "task_variant": next(iter(matches))}
            result[episode_key(row)] = row
        return result

    return index(plans), index(records)


def score_runs(run_dirs: Iterable[Path], dataset: DatasetConfig | str | Path | None = None) -> Row:
    """Merge in argument and file order. Count unrecorded planned trials as zeros."""
    planned, recorded = [], []
    warnings = []
    identities = defaultdict(set)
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
        if manifest.exists():
            doc = json.loads(manifest.read_text())
            check_commit(doc)
            for source in doc.get("task_sources", {}).values():
                check_commit(source)
            for field in ("dataset", "model", "harness", "protocol_version"):
                if doc.get(field):
                    identities[field].add(doc[field])
            for item in doc.get("episodes", doc.get("items", [])):
                check_commit(item)
                planned.append(item)
        if not journal.exists() and manifest.exists():
            continue
        for row in read_records(journal):
            if row.get("dataset"):
                refs.add(row["dataset"])
            check_commit(row)
            recorded.append(row)
    for field, values in identities.items():
        if len(values) > 1:
            raise ValueError(f"cannot merge runs with different {field}: {sorted(values)}")

    plans, records = _index_episodes(planned, recorded)
    duplicates = len(recorded) - len(records)
    if dataset is not None and not isinstance(dataset, DatasetConfig):
        dataset = _dataset(dataset)
    if not identities["dataset"] and len(refs) == 1:
        identities["dataset"] = refs
    if dataset is None and identities["dataset"]:
        # Never execute a script from a path supplied by an untrusted journal.
        ref = next(iter(identities["dataset"]))
        try:
            dataset = _local_dataset(ref)
        except DatasetError:
            warnings.append(f"{ref} unavailable locally; using default metrics, pass --dataset")

    missing = len(plans.keys() - records.keys())
    if plans and (unplanned := len(records.keys() - plans.keys())):
        warnings.append(f"{unplanned} recorded episodes outside the available plans")
    failed = sum(r.get("status") == "error" for r in records.values())
    for count, label in (
        (duplicates, "duplicate (latest wins)"),
        (missing, "missing"),
        (failed, "failed"),
    ):
        if count:
            warnings.append(f"{count} {label} episodes")
    rows = []
    tags = defaultdict(list)
    for key in dict.fromkeys([*plans, *records]):
        row = {**plans.get(key, {}), **records.get(key, {})}
        if key not in records or row.get("status") == "error":
            row.update(status="error", success=False, reward=0.0, raw_score=None, native_scores={})
            if key not in records:
                row["error"] = "missing episode"
        else:
            row.update(
                status="ok", success=bool(row.get("success")), reward=float(row.get("reward", 0))
            )
        rows.append(row)
        for tag in set(row.get("tags", [])):
            tags[tag].append(row)
    counts = Counter(row["task_id"] for row in rows)
    summary = _summary(rows)
    summary["by_tag"] = {
        tag: {"episodes": len(group), **_summary(group)} for tag, group in tags.items()
    }
    official = _metric(dataset, rows) if dataset and dataset.metric_script else dict(summary)
    coverage = {
        "planned": len(plans) if plans else len(rows),
        "completed": summary["completed"],
        "failed": failed,
        "missing": missing,
        "duplicates": duplicates,
        "unique_tasks": len({(r["task_id"], r.get("task_variant")) for r in rows}),
        "episodes_per_task": dict(counts),
    }
    return {**summary, "coverage": coverage, "warnings": warnings, "official_score": official}
