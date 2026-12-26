"""Golden parity: the offline converters reproduce every committed benchmark task
(chamber/0.4, `benchmarks/<suite>/<task>` plus each suite's `dataset.toml`) and the one
converted example (chamber/0.3 `examples/dummy-reach`) byte for byte."""

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # `converters/` is a top-level package next to `src/`.
    sys.path.insert(0, str(ROOT))

import converters  # noqa: E402
from converters.base import (  # noqa: E402
    HAND_AUTHORED,
    Converter,
    TaskSpec,
    TemplateError,
    render_template,
)

EXAMPLES = ROOT / "examples"
BENCHMARKS = ROOT / "benchmarks"
GENERATED = {".chamber", "environment", "tests"}
# Hand-written examples that no converter produces (a task-local `world/world.py` world).
HAND_WRITTEN_EXAMPLES = {"custom-box-push"}
ALL_EXAMPLES = sorted(p.name for p in EXAMPLES.iterdir() if (p / "task.toml").is_file())
EXAMPLE_TASKS = [name for name in ALL_EXAMPLES if name not in HAND_WRITTEN_EXAMPLES]
# chamber/0.4 suites: `<suite>/<task>` under benchmarks/.
BENCHMARK_TASKS = sorted(
    p.parent.relative_to(BENCHMARKS).as_posix() for p in BENCHMARKS.glob("*/*/task.toml")
)
# Hand-authored upstream instances (verbatim upstream bytes from the host asset store): no
# converter produces them, so they are outside the golden-parity set.
UPSTREAM_TASKS = {
    "3dcodebench/upstream-armchair",
    "4dcodebench/upstream-bowling",
    "blendergym/upstream-lighting11",
}
CONVERTED_TASKS = [t for t in BENCHMARK_TASKS if t not in UPSTREAM_TASKS]
SUITES = sorted(p.parent.name for p in BENCHMARKS.glob("*/dataset.toml"))
BUILD_SUITES = {
    "3dcodebench",
    "4dcodebench",
    "blendergym",
    "bob",
    "cadquery",
    "chamber-blender",
    "sculta",
}


def _files(root: Path) -> dict[str, Path]:
    return {
        p.relative_to(root).as_posix(): p
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.relative_to(root).parts
    }


def _author_files(root: Path) -> dict[str, Path]:
    return {rel: p for rel, p in _files(root).items() if rel.split("/")[0] not in GENERATED}


def _lock(task_dir: Path) -> str:
    return tomllib.loads((task_dir / "task.toml").read_text())["metadata"]["chamber"]["engine_lock"]


def _executable(path: Path) -> bool:
    return bool(path.stat().st_mode & 0o111)


def _committed(task: str) -> Path:
    return BENCHMARKS / task if "/" in task else EXAMPLES / task


def test_converters_cover_exactly_the_examples_and_benchmarks():
    assert ALL_EXAMPLES == ["custom-box-push", "dummy-reach"] and EXAMPLE_TASKS == ["dummy-reach"]
    assert len(BENCHMARK_TASKS) == 23 and len(SUITES) == 18
    assert set(BENCHMARK_TASKS) >= UPSTREAM_TASKS and len(CONVERTED_TASKS) == 20
    assert not (ROOT / "packs").exists()
    assert sorted(EXAMPLE_TASKS + CONVERTED_TASKS) == converters.ALL
    assert set(ALL_EXAMPLES) >= HAND_WRITTEN_EXAMPLES
    suites = {s: c for c in converters.converters().values() for s in c.suites()}
    assert sorted(suites) == SUITES


@pytest.mark.parametrize("task", BENCHMARK_TASKS)
def test_benchmarks_are_chamber_04_without_packs_or_generated_files(task):
    task_dir = BENCHMARKS / task
    data = tomllib.loads((task_dir / "task.toml").read_text())
    meta = data["metadata"]["chamber"]
    kind = "build" if task.split("/")[0] in BUILD_SUITES else "world"
    assert meta["format"] == "chamber/0.4" and meta["kind"] == kind
    assert "packs" not in meta and "engine_lock" not in meta
    assert "packs" not in meta.get("world", {}) and "entry" not in meta.get("world", {})
    assert data["task"]["name"] == task
    assert not any((task_dir / name).exists() for name in GENERATED)
    if task in UPSTREAM_TASKS:  # Hand-authored: upstream provenance, no converter.
        assert "converter" not in meta["source"] and meta["source"]["upstream_ref"]
        assert task not in converters.task_index()
        return
    assert meta["source"]["converter"] == converters.task_index()[task]
    assert len((task_dir / "task.toml").read_text().splitlines()) <= 31


@pytest.mark.parametrize("suite", SUITES)
def test_suite_dataset_toml_parity(suite, tmp_path):
    conv = next(c for c in converters.converters().values() if suite in c.suites())
    written = conv.write_suite(suite, tmp_path)
    assert written.read_bytes() == (BENCHMARKS / suite / "dataset.toml").read_bytes()


@pytest.mark.parametrize("task", EXAMPLE_TASKS)
def test_converted_examples_are_chamber_03_with_provenance(task):
    meta = tomllib.loads((EXAMPLES / task / "task.toml").read_text())["metadata"]["chamber"]
    assert meta["format"] == "chamber/0.3"
    # dummy-reach is also exactly `chamber init` (no converter named in its provenance).
    assert meta["source"].get("converter", "dummy") == converters.task_index()[task]
    if meta["kind"] == "world":
        world = meta["world"]
        assert "adapter" not in world and "action_space" not in world
        assert world["entry"].startswith(("pack:", "kit:"))
        assert set(world["controls"]) >= set(world["tracks"]["policy"]["controls"])
        if world["entry"].startswith("pack:"):
            # Packs are pinned by version and content hash, so a pack edit shows up here.
            assert [p["name"] for p in world["packs"]] == [world["entry"][5:].split("/")[0]]
            assert all(len(p["sha256"]) == 64 for p in world["packs"])


@pytest.mark.parametrize("task", EXAMPLE_TASKS + CONVERTED_TASKS)
def test_golden_parity(task, tmp_path):
    example = _committed(task)
    conv = converters.get(converters.task_index()[task])
    if task.startswith("4dcodebench/") and not shutil.which("ffmpeg"):
        pytest.skip("the 4DCodeBench reference video needs ffmpeg")
    result = conv.write(task, tmp_path, assets_dir=example)
    out = result.task_dir

    want, got = _files(example), _files(out)
    assert sorted(got) == sorted(want)
    mismatched = [rel for rel in want if got[rel].read_bytes() != want[rel].read_bytes()]
    assert mismatched == []
    modes = [rel for rel in want if _executable(got[rel]) != _executable(want[rel])]
    assert modes == []
    if "solution/solve.sh" in want:
        assert (out / "solution/solve.sh").stat().st_mode & 0o777 == (
            example / "solution/solve.sh"
        ).stat().st_mode & 0o777
    if "/" in task:  # chamber/0.4: no lock in task.toml; it is computed when staging.
        from chamber.format.runtime_spec import lower_task_dir

        assert result.engine_lock == lower_task_dir(example, write_lock=False).engine_lock
    else:
        assert result.engine_lock == _lock(out) == _lock(example)
    assert result.skipped_assets == ()


@pytest.mark.parametrize("task", EXAMPLE_TASKS + CONVERTED_TASKS)
def test_render_is_deterministic_and_lf_only(task):
    conv = converters.get(converters.task_index()[task])
    first, second = conv.render(task), conv.render(task)
    assert first == second
    assert list(first) == sorted(first)
    assert all("\r" not in text for text, _ in first.values())
    assert "engine_lock" not in first["task.toml"][0]  # Added by `chamber build`.


def test_hand_authored_is_exactly_what_is_skipped(tmp_path):
    skipped_any: set[str] = set()
    for task in EXAMPLE_TASKS + CONVERTED_TASKS:
        conv = converters.get(converters.task_index()[task])
        result = conv.write(task, tmp_path / task, assets_dir=None, build=False)
        author = _author_files(_committed(task))
        expected_skipped = sorted(rel for rel in author if rel in HAND_AUTHORED)
        assert list(result.skipped_assets) == expected_skipped, task
        assert sorted(_files(result.task_dir)) == sorted(
            rel for rel in author if rel not in HAND_AUTHORED
        ), task
        assert not any((result.task_dir / rel).exists() for rel in expected_skipped)
        skipped_any |= set(expected_skipped)
    # The list is minimal: every entry is actually needed by some example.
    assert skipped_any == set(HAND_AUTHORED)
    assert all(reason.strip() for reason in HAND_AUTHORED.values())


def test_missing_asset_in_assets_dir_raises(tmp_path, monkeypatch):
    # No committed task ships a hand-authored asset any more; exercise the copy path with a
    # synthetic one.
    monkeypatch.setitem(HAND_AUTHORED, "solution/demo_actions.json", "synthetic test asset")
    spec = converters.get("dummy").task("dummy-reach")

    class WithAsset(Converter):
        name = "with-asset"

        def tasks(self):
            return {"x": TaskSpec("x", spec.files, spec.params, ("solution/demo_actions.json",))}

    with pytest.raises(FileNotFoundError):
        WithAsset().write("x", tmp_path / "out", assets_dir=tmp_path, build=False)
    (tmp_path / "solution").mkdir()
    (tmp_path / "solution/demo_actions.json").write_text("{}")
    result = WithAsset().write("x", tmp_path / "out2", assets_dir=tmp_path, build=False)
    assert "solution/demo_actions.json" in result.written
    assert WithAsset().write("x", tmp_path / "out3", build=False).skipped_assets == (
        "solution/demo_actions.json",
    )


def test_write_refuses_non_empty_target(tmp_path):
    conv = converters.get("dummy")
    conv.write("dummy-reach", tmp_path, build=False)
    with pytest.raises(FileExistsError):
        conv.write("dummy-reach", tmp_path, build=False)


def test_render_template_substitutes_and_keeps_dollar_text():
    text = 'x = "{{a}}" $CHAMBER_WORLD_PORT ${HOME} {"k": {"v": 1}}\n'
    assert (
        render_template(text, {"a": 3}) == 'x = "3" $CHAMBER_WORLD_PORT ${HOME} {"k": {"v": 1}}\n'
    )


def test_render_template_rejects_unknown_and_unused_keys():
    with pytest.raises(TemplateError, match="unknown"):
        render_template("{{a}} {{b}}", {"a": "x"})
    with pytest.raises(TemplateError, match="unused"):
        render_template("{{a}}", {"a": "x", "extra": "y"})
    with pytest.raises(TemplateError, match="str/int/float"):
        render_template("{{a}}", {"a": ["x"]})


def test_converter_rejects_params_unused_by_all_templates():
    class Bad(Converter):
        name = "bad"

        def tasks(self):
            spec = converters.get("dummy").task("dummy-reach")
            return {"x": TaskSpec("x", spec.files, {**spec.params, "unused_key": 1})}

    with pytest.raises(TemplateError, match="unused_key"):
        Bad().render("x")


def test_cli_all(tmp_path):
    out = tmp_path / "out"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "-m", "converters", "all", "--out", str(out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert sorted(p.name for p in out.iterdir()) == sorted(EXAMPLE_TASKS + SUITES)
    for suite in SUITES:
        assert (out / suite / "dataset.toml").read_bytes() == (
            BENCHMARKS / suite / "dataset.toml"
        ).read_bytes()
        assert not any((out / suite).glob("*/tests"))
    for task in EXAMPLE_TASKS:
        assert _lock(out / task) == _lock(EXAMPLES / task)
        assert (out / task / ".chamber/runtime_spec.json").read_bytes() == (
            EXAMPLES / task / ".chamber/runtime_spec.json"
        ).read_bytes()
