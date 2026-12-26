"""Chamber Hub (`chamber.registry`): Harbor-compatible `registry.json`, local and git
datasets, the cache, and the `--registry` CLI. Only local files and local git repos
(no network)."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chamber import registry as hub
from chamber.cli.main import app
from chamber.datasets import DatasetError, DatasetRegistry, resolve_dataset
from chamber.registry import HubClient, HubError, HubRegistry
from tests.unit.test_native_adapter import make_slider_suite

runner = CliRunner()
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs the git CLI")


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHAMBER_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CHAMBER_DATASETS_DIR", str(tmp_path / "no-local"))
    monkeypatch.delenv("CHAMBER_REGISTRY", raising=False)
    monkeypatch.chdir(tmp_path)  # No ./benchmarks here.


def write_registry(root: Path, entries: list[dict], *, harbor_list: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "registry.json"
    path.write_text(json.dumps(entries if harbor_list else {"datasets": entries}, indent=2))
    return path


def git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@x", "GIT_CONFIG_GLOBAL": os.devnull,
    }  # fmt: skip
    out = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def hub_git_repo(tmp_path: Path) -> tuple[Path, str, str]:
    """A bare `chamber-hub` repo: `benchmarks/slider-suite` (v1 commit, then a v2 edit)."""
    work = tmp_path / "hub-src"
    make_slider_suite(work / "benchmarks")
    (work / "other").mkdir()
    (work / "other" / "big.bin").write_bytes(b"x" * 1024)
    git(work, "init", "-q", "-b", "main")
    git(work, "add", "-A")
    git(work, "commit", "-q", "-m", "v1")
    first = git(work, "rev-parse", "HEAD")
    (work / "benchmarks" / "slider-suite" / "NOTES.md").write_text("v2\n")
    git(work, "add", "-A")
    git(work, "commit", "-q", "-m", "v2")
    second = git(work, "rev-parse", "HEAD")
    bare = tmp_path / "chamber-hub.git"
    git(tmp_path, "clone", "-q", "--bare", str(work), str(bare))
    return bare, first, second


# --------------------------------------------------------------------------- registry.json


@pytest.mark.parametrize("harbor_list", [True, False])
def test_local_registry_both_formats_resolve_in_place(tmp_path: Path, harbor_list: bool) -> None:
    root = tmp_path / "chamber-hub"
    suite = make_slider_suite(root)
    entries = [
        {"name": "slider-suite", "version": "1.0", "path": "slider-suite",
         "tasks": [{"name": "slide-a", "path": "slider-suite/slide-a"}]},
        {"name": "slider-suite", "version": "0.9", "path": "slider-suite"},
    ]  # fmt: skip
    path = write_registry(root, entries, harbor_list=harbor_list)
    for source in (path, root):  # The file, or the dir holding it.
        client = HubClient(source)
        assert client.registry.names() == ["slider-suite"]
        assert client.entry("slider-suite").version == "1.0"  # Highest version.
        assert client.entry("slider-suite").tasks[0]["name"] == "slide-a"
        assert client.resolve("slider-suite@0.9") == suite.resolve()  # Zero copy.
    with pytest.raises(HubError, match="no version 2.0"):
        HubClient(path).resolve("slider-suite@2.0")
    with pytest.raises(HubError, match="unknown dataset"):
        HubClient(path).resolve("nope")
    with pytest.raises(HubError, match="expected a list"):
        HubRegistry.parse({"oops": 1}, source="x")


def test_dataset_registry_falls_back_to_the_hub(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "chamber-hub"
    make_slider_suite(root)
    path = write_registry(root, [{"name": "slider-suite", "path": "slider-suite"}])
    with pytest.raises(DatasetError, match="unknown dataset"):
        resolve_dataset("slider-suite")
    config = resolve_dataset("slider-suite@1.0", registry=str(path))
    assert [d.name for d in config.all_task_dirs()] == ["slide-a", "slide-b"]
    monkeypatch.setenv("CHAMBER_REGISTRY", str(root))
    assert DatasetRegistry().task_dirs("slider-suite", ["slide-b"])[0].name == "slide-b"
    # Local datasets win over the hub.
    local = tmp_path / "local"
    make_slider_suite(local)
    monkeypatch.setenv("CHAMBER_DATASETS_DIR", str(local))
    assert DatasetRegistry().resolve("slider-suite").dir == (local / "slider-suite").resolve()


def test_url_registry_is_cached_for_offline_use(tmp_path: Path, monkeypatch) -> None:
    body = json.dumps([{"name": "far", "version": "1.0", "git_url": "file:///nowhere"}]).encode()

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return body

    monkeypatch.setattr(hub.urllib.request, "urlopen", lambda url, timeout: Reply())
    assert HubRegistry.load("https://hub.example/registry.json").names() == ["far"]

    def offline(url, timeout):
        raise OSError("no network")

    monkeypatch.setattr(hub.urllib.request, "urlopen", offline)
    assert HubRegistry.load("https://hub.example/registry.json").names() == ["far"]
    with pytest.raises(HubError, match="cannot fetch"):
        HubRegistry.load("https://hub.example/other.json")


# --------------------------------------------------------------------------- git


@needs_git
def test_git_entry_pinned_sparse_checkout_and_cache_reuse(tmp_path: Path, monkeypatch) -> None:
    bare, first, second = hub_git_repo(tmp_path)
    reg = write_registry(
        tmp_path / "reg",
        [
            {"name": "slider-suite", "version": "1.0", "git_url": bare.as_uri(),
             "git_commit_id": first, "path": "benchmarks/slider-suite"},
            {"name": "slider-suite", "version": "2.0", "git_url": bare.as_uri(),
             "path": "benchmarks/slider-suite"},
        ],
    )  # fmt: skip
    client = HubClient(reg)
    v1 = client.resolve("slider-suite@1.0")
    checkout = v1.parents[1]
    assert checkout.parent == tmp_path / "cache" / "datasets"
    assert checkout.name.startswith("slider-suite@1.0-")
    assert (v1 / "dataset.toml").is_file() and (v1 / "adapter.py").is_file()
    assert not (v1 / "NOTES.md").exists()  # Pinned to the first commit.
    assert not (checkout / "other").exists()  # Sparse: only the dataset's path.
    marker = json.loads((checkout / hub.MARKER_FILE).read_text())
    assert marker["commit"] == first
    v2 = client.resolve("slider-suite@2.0")  # Unpinned: the default branch head.
    assert (v2 / "NOTES.md").read_text() == "v2\n" and v2 != v1
    assert json.loads((v2.parents[1] / hub.MARKER_FILE).read_text())["commit"] == second

    def no_git(*args, **kwargs):
        raise AssertionError("a cache hit must not call git")

    monkeypatch.setattr(hub, "_git", no_git)
    assert HubClient(reg).resolve("slider-suite@1.0") == v1  # Cache hit, zero git calls.
    config = resolve_dataset("slider-suite@1.0", registry=str(reg))
    assert [d.name for d in config.all_task_dirs()] == ["slide-a", "slide-b"]


# --------------------------------------------------------------------------- CLI


@needs_git
def test_cli_datasets_list_pull_info_and_run_print_config(tmp_path: Path) -> None:
    bare, first, _ = hub_git_repo(tmp_path)
    local_root = tmp_path / "chamber-hub"
    make_slider_suite(local_root, "local-suite")
    reg = write_registry(
        local_root,
        [
            {"name": "local-suite", "path": "local-suite"},
            {"name": "slider-suite", "version": "1.0", "git_url": bare.as_uri(),
             "git_commit_id": first, "path": "benchmarks/slider-suite"},
        ],
    )  # fmt: skip
    listed = runner.invoke(app, ["datasets", "list", "--registry", str(reg)])
    assert listed.exit_code == 0, listed.output
    lines = [line for line in listed.output.splitlines() if "\tsource=hub\t" in line]
    assert lines[0].startswith("local-suite@1.0\tsource=hub\t")
    assert lines[1].startswith("slider-suite@1.0\tsource=hub\tnot pulled")
    raw = runner.invoke(app, ["datasets", "list", "--json", "--registry", str(reg)]).output
    rows = [r for r in json.loads(raw) if r["source"] == "hub"]
    assert {r["name"]: r["available"] for r in rows} == {"local-suite": True, "slider-suite": False}

    pulled = runner.invoke(app, ["datasets", "pull", "slider-suite@1.0", "--registry", str(reg)])
    assert pulled.exit_code == 0, pulled.output
    ref, path, count = pulled.output.strip().split("\t")
    assert ref == "slider-suite@1.0" and count == "tasks=2"
    assert Path(path).is_relative_to(tmp_path / "cache" / "datasets")
    info = runner.invoke(app, ["datasets", "info", "slider-suite", "--registry", str(reg)])
    assert info.exit_code == 0, info.output
    assert [Path(p).name for p in json.loads(info.output)["task_dirs"]] == ["slide-a", "slide-b"]

    plan = runner.invoke(
        app,
        ["run", "-d", "slider-suite@1.0", "--mode", "rl", "--print-config", "--registry",
         str(reg)],
    )  # fmt: skip
    assert plan.exit_code == 0, plan.output
    payload = json.loads(plan.output)
    assert payload["config"]["registry"] == str(reg)
    tasks = payload["plan"]["tasks"]
    assert [Path(t["task"]).name for t in tasks] == ["slide-a", "slide-b"]
    assert all(t["external"] == "native" and t["warm_reset"] for t in tasks)
    assert tasks[0]["command"][1:3] == ["-m", "chamber.rollout.adapters.worker"]
    missing = runner.invoke(app, ["datasets", "pull", "nope", "--registry", str(reg)])
    assert missing.exit_code == 1
