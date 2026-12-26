#!/usr/bin/env python3
"""Count authored vs. generated lines for every task under benchmarks/ and examples/.

Run from anywhere with Chamber importable (the repo's venv; `src/` is added to `sys.path`):

    python3 scripts/measure_amortization.py            # Markdown tables (docs/benchmarks.md)
    python3 scripts/measure_amortization.py --json     # the same numbers as JSON

Tasks are the chamber/0.4 benchmark suites (`benchmarks/<suite>/<task>`) and the chamber/0.3
examples (`examples/<task>`). Per task, every file is put in exactly one bucket:

* authored text: `task.toml`, `instruction.md`, `world/**`, `verify/**`, `solution/**`,
  `input/**`, `judge/**` (what the author writes, or a converter writes for them),
* authored data: `*.json` under `world/` or `solution/` (recorded demos and init states:
  machine-written, counted in bytes, not lines),
* generated plumbing: `environment/**`, `tests/Dockerfile`, `tests/test.sh`,
  `tests/docker-compose.yaml`, `.chamber/**` (rendered by Chamber, never edited by hand),
* generated mirror: the rest of `tests/**` (byte copies of the authored `verify/` and
  `world/` that the separate verifier image needs).

"Generated in source" counts the generated buckets committed in the task dir (chamber/0.3
examples are built in place; chamber/0.4 benchmarks must have none). "Staged" counts what
`chamber.format.stage.stage_task` renders on demand for a chamber/0.4 task (`chamber run`
does this into a cache; nothing is committed).

Lines are physical lines (`wc -l` semantics; a final line without a newline counts).
`__pycache__` and `.DS_Store` are skipped. Engine code is counted per file under
`src/chamber/` (shared runtime, SDK, native-world core, one row per engine). With `--git`, it
also reports the lines that the Meta-World and Mind2Act onboarding commits changed in Chamber
core (`src/chamber/` outside `engines/`).
"""

import argparse
import json
import subprocess
import sys
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

SKIP = {"__pycache__", ".DS_Store", ".pytest_cache", ".ruff_cache"}
GENERATED_TOPS = ("environment", ".chamber", "tests")
PLUMBING = {"tests/Dockerfile", "tests/test.sh", "tests/docker-compose.yaml"}
ENGINES_DIR = "src/chamber/engines"
# Engine-neutral code every world or build engine shares, repo-relative.
SHARED_FILES = {
    "shared world runtime": [
        "src/chamber/runtime/world_main.py",
        "src/chamber/spec/entry.py",
        "src/chamber/runtime/gl.py",
    ],
    "control-vector world SDK": [
        "src/chamber/sdk/vector_world.py",
        "src/chamber/sdk/batched_world.py",
        "src/chamber/sdk/config.py",
    ],
    "native-world core (scene.yaml worlds)": [
        f"{ENGINES_DIR}/native_world.py",
        f"{ENGINES_DIR}/reference.py",
        f"{ENGINES_DIR}/rigid.py",
        f"{ENGINES_DIR}/controllers.py",
        f"{ENGINES_DIR}/robots.py",
    ],
}
# Benchmark onboarding commits whose Chamber-core footprint is reported (`--git`).
ONBOARDING_COMMITS = {
    "Meta-World on mujoco@3.2": "M6.2: MetaWorldAdapter",
    "Mind2Act on isaacsim@5.1": "M8.5: Mind2Act",
}
# Chamber core = everything under src/chamber/ except the per-engine code.
CORE_PREFIX = "src/chamber/"
ENGINE_PREFIX = "src/chamber/engines/"
TOTAL_KEYS = (
    "authored_text_lines",
    "authored_data_bytes",
    "generated_in_source_lines",
    "staged_lines",
)


def count_lines(path: Path) -> int:
    data = path.read_bytes()
    if not data:
        return 0
    return data.count(b"\n") + (0 if data.endswith(b"\n") else 1)


def files_of(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*") if p.is_file() and not (SKIP & set(p.relative_to(root).parts))
    )


def bucket(rel: str) -> str:
    top = rel.split("/", 1)[0]
    if top in ("environment", ".chamber") or rel in PLUMBING:
        return "generated_plumbing"
    if top == "tests":
        return "generated_mirror"
    if top in ("world", "solution") and rel.endswith(".json"):
        return "authored_data"
    return "authored_text"


def read_meta(task: Path) -> dict[str, str]:
    meta = tomllib.loads((task / "task.toml").read_text())["metadata"]["chamber"]
    return {"format": meta["format"], "kind": meta["kind"], "engine": meta["engine"]}


def staged_lines(task: Path) -> dict[str, int]:
    """Lines per generated bucket that staging a chamber/0.4 task renders (not committed)."""
    from chamber.format.stage import stage_task

    out: dict[str, int] = defaultdict(int)
    with tempfile.TemporaryDirectory(prefix="chamber-amortization-") as tmp:
        staged = stage_task(task, Path(tmp))
        for path in files_of(staged):
            rel = path.relative_to(staged).as_posix()
            if rel.split("/", 1)[0] in GENERATED_TOPS:
                out[bucket(rel)] += count_lines(path)
    return out


def measure_task(task: Path, name: str) -> dict:
    row: dict = {"task": name, **read_meta(task)}
    lines: dict[str, int] = defaultdict(int)
    nbytes: dict[str, int] = defaultdict(int)
    authored_parts: dict[str, int] = defaultdict(int)
    for path in files_of(task):
        rel = path.relative_to(task).as_posix()
        kind = bucket(rel)
        lines[kind] += count_lines(path)
        nbytes[kind] += path.stat().st_size
        if kind == "authored_text":
            authored_parts[rel.split("/", 1)[0]] += count_lines(path)
    row["authored_text_lines"] = lines["authored_text"]
    row["authored_data_bytes"] = nbytes["authored_data"]
    row["authored_parts"] = dict(sorted(authored_parts.items()))
    row["generated_in_source_lines"] = lines["generated_plumbing"] + lines["generated_mirror"]
    staged = staged_lines(task) if row["format"] == "chamber/0.4" else {}
    row["staged_plumbing_lines"] = staged.get("generated_plumbing", 0)
    row["staged_mirror_lines"] = staged.get("generated_mirror", 0)
    row["staged_lines"] = row["staged_plumbing_lines"] + row["staged_mirror_lines"]
    return row


def _engine_component(name: str, rels: list[str]) -> dict:
    files = {
        rel.removeprefix(CORE_PREFIX): count_lines(REPO / rel)
        for rel in rels
        if (REPO / rel).is_file()
    }
    return {"component": name, "lines": sum(files.values()), "files": files}


def measure_engines() -> list[dict]:
    out = [_engine_component(name, rels) for name, rels in SHARED_FILES.items()]
    manifests = sorted((REPO / ENGINES_DIR / "manifests").glob("*.toml"))
    out.append(
        _engine_component(
            f"engine manifests ({len(manifests)} engines)",
            [p.relative_to(REPO).as_posix() for p in manifests],
        )
    )
    for engine_dir in sorted((REPO / ENGINES_DIR).iterdir()):
        if not engine_dir.is_dir() or engine_dir.name in SKIP | {"manifests"}:
            continue
        rels = [p.relative_to(REPO).as_posix() for p in files_of(engine_dir) if p.suffix == ".py"]
        out.append(_engine_component(f"`{engine_dir.name}` engine", rels))
    return out


def onboarding_core_change(subject: str) -> dict | None:
    """Lines an onboarding commit changed in Chamber core (`src/chamber/` minus `engines/`)."""
    try:
        log = subprocess.run(
            ["git", "log", "--format=%H %s", "--fixed-strings", "--grep", subject],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout.split("\n")  # fmt: skip
        commit = next(line.split(" ", 1)[0] for line in log if line.strip())
        numstat = subprocess.run(
            ["git", "show", "--numstat", "--format=", commit],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
    except (OSError, subprocess.CalledProcessError, StopIteration):
        return None
    core = engine = 0
    core_files = []
    for line in numstat.splitlines():
        added, deleted, path = line.split("\t", 2)
        changed = int(added) + int(deleted) if added != "-" else 0
        if path.startswith(ENGINE_PREFIX):
            engine += changed
        elif path.startswith(CORE_PREFIX):
            core += changed
            core_files.append(f"{path.removeprefix(CORE_PREFIX)} ({changed})")
    return {
        "commit": commit[:7],
        "engine_lines_changed": engine,
        "core_lines_changed": core,
        "core_files": core_files,
    }


def task_dirs() -> list[tuple[str, Path]]:
    """`(name, dir)` of every benchmark task, then every example."""
    benchmarks = sorted((REPO / "benchmarks").glob("*/*/task.toml"))
    examples = sorted((REPO / "examples").glob("*/task.toml"))
    return [
        (p.parent.relative_to(REPO / "benchmarks").as_posix(), p.parent) for p in benchmarks
    ] + [(p.parent.name, p.parent) for p in examples]


def _totals(rows: list[dict]) -> dict:
    totals = {key: sum(r[key] for r in rows) for key in TOTAL_KEYS}
    totals["task_toml_lines"] = sum(r["authored_parts"].get("task.toml", 0) for r in rows)
    n = max(len(rows), 1)
    return {
        "n_tasks": len(rows),
        "totals": totals,
        "mean_per_task": {k: round(v / n, 1) for k, v in totals.items()},
    }


def measure(use_git: bool) -> dict:
    rows = [measure_task(path, name) for name, path in task_dirs()]
    by_format = {
        fmt: _totals([r for r in rows if r["format"] == fmt])
        for fmt in sorted({r["format"] for r in rows}, reverse=True)
    }
    result = {
        "tasks": rows,
        "by_format": by_format,
        "author_plumbing_lines": 0,  # No Dockerfile/compose/test.sh is hand-written.
        "benchmark_generated_in_source_lines": by_format.get("chamber/0.4", {})
        .get("totals", {})
        .get("generated_in_source_lines", 0),
        "pack_lines": sum(count_lines(p) for p in files_of(REPO / "packs"))
        if (REPO / "packs").is_dir()
        else 0,
        "engines": measure_engines(),
        "n_tasks": len(rows),
    }
    if use_git:
        result["onboarding"] = {
            name: onboarding_core_change(subject) for name, subject in ONBOARDING_COMMITS.items()
        }
    return result


def markdown(m: dict) -> str:
    out = ["### Per task (lines)", ""]
    out.append(
        "| task | format | kind | engine | authored text | of which task.toml "
        "| authored data (bytes) | generated in source | staged on demand |"
    )
    out.append("|---|---|---|---|---:|---:|---:|---:|---:|")
    for r in m["tasks"]:
        out.append(
            f"| `{r['task']}` | {r['format'].removeprefix('chamber/')} | {r['kind']} "
            f"| `{r['engine']}` | {r['authored_text_lines']} "
            f"| {r['authored_parts'].get('task.toml', 0)} | {r['authored_data_bytes']:,} "
            f"| {r['generated_in_source_lines']} | {r['staged_lines']} |"
        )
    for fmt, agg in m["by_format"].items():
        t, a = agg["totals"], agg["mean_per_task"]
        label = "benchmarks" if fmt == "chamber/0.4" else "examples"
        out.append(
            f"| **total, {label} ({agg['n_tasks']} tasks)** | {fmt.removeprefix('chamber/')} | | "
            f"| **{t['authored_text_lines']}** | {t['task_toml_lines']} "
            f"| {t['authored_data_bytes']:,} | **{t['generated_in_source_lines']}** "
            f"| {t['staged_lines']} |"
        )
        out.append(
            f"| **mean / task, {label}** | | | | {a['authored_text_lines']} "
            f"| {a['task_toml_lines']} | | {a['generated_in_source_lines']} "
            f"| {a['staged_lines']} |"
        )
    out += [
        "",
        f"Hand-written container plumbing per task: **{m['author_plumbing_lines']}** lines. "
        f"Generated lines committed under `benchmarks/`: "
        f"**{m['benchmark_generated_in_source_lines']}**. Runtime-pack lines in the repo "
        f"(`packs/`): **{m['pack_lines']}**.",
        "",
    ]
    out += ["### Engine code (paid once per engine)", ""]
    out.append("| component | lines | files |")
    out.append("|---|---:|---|")
    for e in m["engines"]:
        files = ", ".join(f"`{k}` {v}" for k, v in e["files"].items())
        out.append(f"| {e['component']} | {e['lines']} | {files} |")
    for name, mw in (m.get("onboarding") or {}).items():
        if not mw:
            continue
        out += [
            "",
            f"{name} (commit `{mw['commit']}`): {mw['engine_lines_changed']} lines "
            f"under `src/chamber/engines/`, **{mw['core_lines_changed']}** lines in Chamber core "
            "(`src/chamber/` outside `engines/`)"
            + (f": {', '.join(mw['core_files'])}." if mw["core_files"] else "."),
        ]
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    parser.add_argument("--no-git", action="store_true", help="skip the git-history measurement")
    args = parser.parse_args()
    m = measure(use_git=not args.no_git)
    print(json.dumps(m, indent=2) if args.json else markdown(m), end="" if not args.json else "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
