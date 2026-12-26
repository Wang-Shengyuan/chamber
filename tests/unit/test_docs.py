"""The measured tables in docs/benchmarks.md match `scripts/measure_amortization.py`."""

import importlib.util
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _script():
    spec = importlib.util.spec_from_file_location(
        "measure_amortization", REPO / "scripts" / "measure_amortization.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmarks_doc_matches_measured_amortization() -> None:
    script = _script()
    measured = script.markdown(script.measure(use_git=False)).rstrip("\n")
    doc = (REPO / "docs" / "benchmarks.md").read_text()
    block = re.search(
        r"<!-- measure_amortization:begin -->\n(.*?)\n<!-- measure_amortization:end -->", doc, re.S
    )
    assert block is not None
    assert block.group(1) == measured.replace("### ", "#### ")


def test_amortization_counts_every_task_and_zero_committed_plumbing() -> None:
    m = _script().measure(use_git=False)
    benchmarks = sorted(
        p.parent.relative_to(REPO / "benchmarks").as_posix()
        for p in (REPO / "benchmarks").glob("*/*/task.toml")
    )
    examples = sorted(p.name for p in (REPO / "examples").iterdir() if (p / "task.toml").exists())
    assert [r["task"] for r in m["tasks"]] == benchmarks + examples
    assert len(benchmarks) == 23 and m["by_format"]["chamber/0.4"]["n_tasks"] == 23
    assert m["author_plumbing_lines"] == 0 and m["pack_lines"] == 0
    assert m["benchmark_generated_in_source_lines"] == 0
    for row in m["tasks"]:
        assert row["authored_text_lines"] > 0
        if row["format"] == "chamber/0.4":  # Nothing generated is committed; staged on demand.
            assert row["generated_in_source_lines"] == 0 and row["staged_lines"] > 0
        else:  # chamber/0.3 examples are built in place.
            assert row["generated_in_source_lines"] > 0 and row["staged_lines"] == 0


def test_docs_link_targets_exist() -> None:
    for name in (
        "README.md",
        "docs/format-spec.md",
        "docs/authoring-guide.md",
        "docs/benchmarks.md",
    ):
        text = (REPO / name).read_text()
        for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text):
            if target.startswith(("http://", "https://")):
                continue
            assert (REPO / name).parent.joinpath(target).exists(), (name, target)
