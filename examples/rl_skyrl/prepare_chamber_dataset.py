"""Prepare SkyRL train / val datasets of Chamber tasks.

The Chamber counterpart of SkyRL's ``examples/train_integrations/harbor/
prepare_harbor_dataset.py``. Harbor's script materializes task directories and SkyRL's
``HarborTaskDataset`` turns each into a row ``{"prompt": <task dir>, "env_class",
"env_extras", "uid"}``. Resolve tasks from directories or a registered dataset, then
write those rows directly, one per ``(task, seed)``, in SkyRL's parquet
dataset layout:

    prompt       the task dir (absolute path), what the generator receives
    data_source  the suite name (``libero-spatial``), SkyRL's per-dataset metric key
    env_class    ``"chamber"``
    extra_info   ``{"task_dir": <task dir>, "seed": <int>}``

``ChamberTaskDataset`` (``chamber.rollout.skyrl_adapter``) reads them back. Without
``pyarrow`` the rows go to ``.jsonl`` instead (``--format jsonl``), which it reads too.

    uv run python examples/rl_skyrl/prepare_chamber_dataset.py \\
        --tasks benchmarks/libero-spatial --train-seeds 64 --val-seeds 8 \\
        --output_dir ~/data/chamber/libero-spatial
"""

import argparse
import json
import os
import tomllib
from collections.abc import Sequence
from pathlib import Path

from chamber.spec.schema import EpisodeSpace

REPO = Path(__file__).resolve().parents[2]
DEFAULT_TASKS = ("benchmarks/libero-spatial/spatial-0",)


def find_tasks(sources: Sequence[str]) -> list[Path]:
    """Task dirs: each source is a task dir (has `task.toml`) or a dir of them."""
    tasks: list[Path] = []
    for source in sources:
        path = Path(source).expanduser()
        if not path.is_absolute() and not path.exists():
            path = REPO / path
        path = path.resolve()
        if (path / "task.toml").is_file():
            tasks.append(path)
        elif path.is_dir():
            tasks += sorted(p for p in path.iterdir() if (p / "task.toml").is_file())
        else:
            raise FileNotFoundError(f"no Chamber task at {source}")
    if not tasks:
        raise FileNotFoundError(f"no Chamber task under {list(sources)}")
    return tasks


def suite_name(task: Path) -> str:
    """The suite a task belongs to: its parent dir (`benchmarks/<suite>/<task>`)."""
    return task.parent.name


def rows(tasks: Sequence[Path], seeds: Sequence[int], source: str | None = None) -> list[dict]:
    return [
        {
            "prompt": str(task),
            "data_source": source or suite_name(task),
            "env_class": "chamber",
            "extra_info": {"task_dir": str(task), "seed": int(seed)},
        }
        for seed in seeds
        for task in tasks
    ]


def write(records: list[dict], path: Path, fmt: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        out = path.with_suffix(".parquet")
        pq.write_table(pa.Table.from_pylist(records), out)
        return out
    out = path.with_suffix(".jsonl")
    out.write_text("".join(json.dumps(r) + "\n" for r in records))
    return out


def prepare(
    tasks: Sequence[str] | None = None,
    output_dir: str | None = None,
    *,
    dataset: str | None = None,
    registry: str | None = None,
    max_tasks: int | None = None,
    train_seeds: int = 64,
    val_seeds: int = 8,
    seed_offset: int = 0,
    include_aliases: bool = False,
    include_unevaluatable: bool = False,
    fmt: str = "auto",
) -> dict[str, str]:
    """Write `train` and `val` datasets; returns their paths.

    Train rows use seeds `seed_offset .. seed_offset + train_seeds - 1`; val rows use the
    next `val_seeds` seeds. For finite spaces this consecutive interval must contain
    at most count seeds, so every residue modulo count occurs at most once."""
    if train_seeds < 1 or val_seeds < 0:
        raise ValueError("--train-seeds must be positive and --val-seeds nonnegative")
    if max_tasks is not None and max_tasks < 1:
        raise ValueError("--max-tasks must be positive")
    if dataset:
        from chamber.datasets import DatasetRegistry

        if tasks is not None:
            raise ValueError("choose either --dataset or --tasks")
        # An explicit registry must not be shadowed by a same-named local benchmark.
        catalog = DatasetRegistry(roots=[] if registry else None, registry=registry)
        found = catalog.task_dirs(dataset)
        source = dataset.partition("@")[0]
    else:
        if registry:
            raise ValueError("--registry requires --dataset")
        found = find_tasks(DEFAULT_TASKS if tasks is None else tasks)
        source = None
    eligible = []
    aliases = unevaluatable = 0
    for path in dict.fromkeys(found):
        with (path / "task.toml").open("rb") as f:
            meta = tomllib.load(f).get("metadata", {}).get("chamber", {})
        if meta.get("alias_of") and not include_aliases:
            aliases += 1
        elif not meta.get("evaluatable", True) and not include_unevaluatable:
            unevaluatable += 1
        else:
            eligible.append((path, meta.get("episode_space")))
    print(f"Excluded {aliases} alias(es) and {unevaluatable} non-evaluatable task(s)")
    if not eligible:
        raise ValueError("no eligible tasks after filtering")
    found = []
    for path, raw in eligible[:max_tasks]:
        if raw is not None:
            space = EpisodeSpace.model_validate(raw)
            if space.count is not None and train_seeds + val_seeds > space.count:
                raise ValueError(
                    f"{path.name}: {train_seeds} train + {val_seeds} val seeds exceed "
                    f"{space.count} distinct layouts. Reduce --train-seeds or --val-seeds."
                )
        found.append(path)
    if fmt == "auto":
        try:
            import pyarrow  # noqa: F401

            fmt = "parquet"
        except ImportError:
            fmt = "jsonl"
    if output_dir is None:
        output_dir = os.path.join("~/data/chamber", source or suite_name(found[0]))
    out = Path(output_dir).expanduser().resolve()
    train = range(seed_offset, seed_offset + train_seeds)
    val = range(seed_offset + train_seeds, seed_offset + train_seeds + val_seeds)
    paths = {"train": str(write(rows(found, train, source), out / "train", fmt))}
    if val_seeds > 0:
        paths["val"] = str(write(rows(found, val, source), out / "validation", fmt))
    print(
        f"{len(found)} task(s) x {train_seeds} train / {val_seeds} val seeds -> "
        + ", ".join(f"{k}: {v}" for k, v in paths.items())
    )
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare SkyRL datasets of Chamber tasks")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--tasks",
        nargs="+",
        help="Task dirs or suite dirs (default: benchmarks/libero-spatial/spatial-0)",
    )
    inputs.add_argument("--dataset", help="Registered dataset name[@version]")
    parser.add_argument("--registry", help="Hub registry path or URL for --dataset")
    parser.add_argument("--max-tasks", type=int, help="Use only the first N distinct tasks")
    parser.add_argument("--output_dir", default=None, help="Default: ~/data/chamber/<suite>")
    parser.add_argument("--train-seeds", type=int, default=64)
    parser.add_argument("--val-seeds", type=int, default=8)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--include-aliases", action="store_true", help="Keep alias tasks")
    parser.add_argument(
        "--include-unevaluatable", action="store_true", help="Keep evaluatable=false tasks"
    )
    parser.add_argument("--format", choices=("auto", "parquet", "jsonl"), default="auto")
    args = parser.parse_args()
    prepare(
        args.tasks,
        args.output_dir,
        dataset=args.dataset,
        registry=args.registry,
        max_tasks=args.max_tasks,
        train_seeds=args.train_seeds,
        val_seeds=args.val_seeds,
        seed_offset=args.seed_offset,
        include_aliases=args.include_aliases,
        include_unevaluatable=args.include_unevaluatable,
        fmt=args.format,
    )
