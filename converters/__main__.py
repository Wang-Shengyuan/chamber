"""CLI: `python -m converters <name|all> --out DIR [--task TASK] [--assets-root DIR]`.

chamber/0.3 tasks land in `DIR/<task>`; chamber/0.4 suites in `DIR/<suite>/<task>` with
their `DIR/<suite>/dataset.toml` (so `--out examples` for the former, `--out benchmarks`
for the latter keeps the repo layout).
"""

import argparse
import sys
from pathlib import Path

from converters import REGISTRY, converters, get


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m converters",
        description="Render Chamber task dirs from the benchmark converters, then build them.",
    )
    parser.add_argument("name", choices=[*sorted(REGISTRY), "all"], help="converter, or all")
    parser.add_argument("--out", required=True, type=Path, help="parent dir of the task dirs")
    parser.add_argument("--task", help="only this task (default: all tasks of the converter)")
    parser.add_argument(
        "--assets-root",
        type=Path,
        help="dir with <task>/<relpath> hand-authored assets (e.g. examples/); default: skip",
    )
    args = parser.parse_args(argv)

    selected = converters() if args.name == "all" else {args.name: get(args.name)}
    jobs = [(c, t) for c in selected.values() for t in c.tasks() if args.task in (None, t)]
    if args.task is not None and not jobs:
        parser.error(f"no task {args.task!r} in converter {args.name!r}")
    args.out.mkdir(parents=True, exist_ok=True)
    for conv in selected.values():
        for suite in conv.suites():
            # Every suite (some hold only hand-ported tasks); with --task, only its suite.
            if args.task is None or any(c is conv and t.startswith(f"{suite}/") for c, t in jobs):
                conv.write_suite(suite, args.out)
    for conv, task in jobs:
        assets = args.assets_root / task if args.assets_root else None
        result = conv.write(task, args.out, assets_dir=assets)
        skipped = f" (skipped assets: {', '.join(result.skipped_assets)})"
        print(
            f"{conv.name}: {result.task_dir} {result.engine_lock}"
            + (skipped if result.skipped_assets else "")
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
