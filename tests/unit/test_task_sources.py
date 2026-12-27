"""Offline regression tests for sparse suite selection and checkpoint identities."""

import hashlib
import io
import json

import pytest
from typer.testing import CliRunner

from chamber import registry as hub
from chamber.cli.checkpoint import Checkpoint
from chamber.cli.main import app, resolve_tasks
from chamber.cli.run_config import shard_tasks
from chamber.cli.task_sources import _Checkout, task_sources
from chamber.rollout.episode import EpisodeResult
from chamber.rollout.protocol import RolloutRequest
from chamber.scoring import score_runs
from tests.unit.test_hub_registry import write_registry
from tests.unit.test_native_adapter import SUITE_ADAPTER, make_slider_suite, write_native_task

FULL = "libero@1.0"
COMMIT = "a" * 40
GROUPS = {"spatial": 10, "goal": 10, "object": 10, "10": 10, "90": 90}
runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAMBER_CACHE_DIR", str(tmp_path / "cache"))
    # An editable installation also includes a local libero-spatial suite.
    monkeypatch.setattr("chamber.datasets.default_roots", lambda: [])


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    """Materialize a full checkout and sparse views with real POSIX suite symlinks."""

    def checkout(entry, dest):
        suite = dest / "libero"
        suite.mkdir(parents=True)
        (suite / "dataset.toml").write_text('[dataset]\nname="libero"\ntasks=["tasks/*/*"]\n')
        (suite / "adapter.py").write_text(SUITE_ADAPTER)
        groups = GROUPS
        if entry.name != "libero":
            group = entry.name.removeprefix("libero-")
            view = dest / entry.path
            view.mkdir(parents=True)
            (view / "dataset.toml").write_text(
                f'[dataset]\nname="{entry.name}"\ntasks=["tasks/*"]\n'
            )
            (view / "tasks").symlink_to(f"../../tasks/{group}", target_is_directory=True)
            groups = {group: GROUPS[group]}
        for group, count in groups.items():
            for i in range(count):
                write_native_task(
                    suite / "tasks" / group,
                    f"libero-{group}-{i:02}",
                    'adapter="../../../adapter.py:make_world"\nadapter_kwargs={target=0.5}',
                )
        return COMMIT

    monkeypatch.setattr(hub, "git_checkout", checkout)
    origin = dict(git_url="https://example.org/libero.git", git_commit_id="main")
    entries = [dict(origin, name="libero", path="libero")]
    entries += [
        dict(origin, name=f"libero-{group}", path=f"libero/suites/{group}") for group in GROUPS
    ]
    return write_registry(tmp_path / "registry", entries)


def _checkpoint(out, tasks):
    out.mkdir()
    requests = [RolloutRequest(task, 0) for task in tasks]
    checkpoint = Checkpoint({"out": out, "selection": tasks}, requests)
    for request in requests:
        checkpoint.record(request, EpisodeResult(success=True), None, 1)
    return json.loads((out / "manifest.json").read_text())


def test_full_and_subset_have_identical_three_shards_in_either_order(catalog, tmp_path):
    def membership(tasks):
        return [
            [s["path"] for s in task_sources(shard_tasks(tasks, f"{i}/3")).values()]
            for i in range(3)
        ]

    baseline = membership(resolve_tasks(datasets=[FULL], registry=catalog))
    assert list(map(len, baseline)) == [44, 43, 43]
    assert len(set().union(*baseline)) == 130
    for group in ("spatial", "10", "goal", "90"):
        subset = f"libero-{group}@1.0"
        for refs in ([FULL, subset], [subset, FULL]):
            tasks = resolve_tasks(datasets=refs, registry=catalog)
            assert len(tasks) == 130
            assert membership(tasks) == baseline
            sources = task_sources(tasks)
            shared = [s for s in sources.values() if s["path"].startswith(f"libero/tasks/{group}/")]
            assert len(shared) == GROUPS[group]
            assert all(s["selected_by"] == refs and s["checkout"] == refs[0] for s in shared)
            assert all(s["dataset"] == FULL and s["commit"] == COMMIT for s in sources.values())

    # Every shard can contain tasks from two physical roots, still one logical dataset.
    tasks = resolve_tasks(datasets=["libero-10@1.0", FULL], registry=catalog)
    unsharded = _checkpoint(tmp_path / "all", tasks)
    assert unsharded["dataset"] == FULL and unsharded["dataset_commit"] == COMMIT
    assert unsharded["task_sources"] == task_sources(tasks)
    assert {row["task_path"] for row in unsharded["episodes"]} == set(unsharded["task_sources"])
    dirs = []
    for i in range(3):
        shard = shard_tasks(tasks, f"{i}/3")
        dirs.append(tmp_path / str(i))
        plan = _checkpoint(dirs[-1], shard)
        assert plan["dataset"] == FULL and plan["dataset_commit"] == COMMIT
        assert plan["task_sources"] == task_sources(shard)
    summary = score_runs(dirs)
    assert summary["total_episodes"] == summary["coverage"]["unique_tasks"] == 130
    assert summary["coverage"]["duplicates"] == summary["coverage"]["missing"] == 0
    overlap = score_runs([*dirs, tmp_path / "all"])
    assert overlap["total_episodes"] == overlap["coverage"]["duplicates"] == 130
    # Relocate the subset independently so absolute path sorting would split it off.
    other = hub.HubClient(catalog, cache_dir=tmp_path / "z-other-cache")
    moved = resolve_tasks([other.resolve("libero-90"), hub.HubClient(catalog).resolve(FULL)])
    assert membership(moved) == baseline
    assert {s["task_variant"] for s in task_sources(moved).values()} == {
        s["task_variant"] for s in task_sources(tasks).values()
    }


@pytest.mark.parametrize("version", ["0.1.0", "0.1.3"])
def test_legacy_subset_resume_and_merge_with_new_full_suite(catalog, tmp_path, version):
    subset = "libero-10@1.0"
    name = "libero-10-00"
    tasks = resolve_tasks(datasets=[subset], registry=catalog, task_names=[name])
    request = RolloutRequest(tasks[0], 0)
    old = tmp_path / "legacy"
    old.mkdir()
    # v0.1.3 resolved through the suite link, lost the commit and wrote no variant.
    item = dict(
        task_id=f"hub/{name}", task_path=str(tasks[0].resolve()), tags=[], dataset=FULL, seed=0
    )
    manifest = dict(
        schema_version=1,
        protocol_version="1.0",
        dataset=FULL,
        model="default",
        harness="random",
        chamber_version=version,
        dataset_commit=None,
        harness_runtime=None,
        reasoning_effort=None,
        episodes=[item],
    )
    path = old / "manifest.json"
    path.write_text(json.dumps(manifest))
    journal = old / "episodes.jsonl"
    journal.write_text(json.dumps(dict(item, status="ok", success=False, reward=0)) + "\n")
    opts = {"out": old, "resume": True, "selection": tasks}
    resumed = Checkpoint(opts, [request])
    assert not resumed.pending(request) and resumed.dataset_commit == COMMIT
    assert json.loads(path.read_text()) == manifest
    with pytest.raises(ValueError, match="original manifest"):
        Checkpoint(dict(opts, policy_model="changed"), [request])
    with pytest.raises(ValueError, match="original manifest"):
        Checkpoint(opts, [RolloutRequest(tasks[0], 1)])

    new = tmp_path / "new"
    _checkpoint(new, resolve_tasks(datasets=[FULL], registry=catalog, task_names=[name]))
    for dirs, wins in (([old, new], 1), ([new, old], 0)):
        score = score_runs(dirs)
        assert score["total_episodes"] == score["coverage"]["planned"] == 1
        assert score["coverage"]["duplicates"] == 1
        assert score["coverage"]["missing"] == 0 and score["successful_episodes"] == wins

    path.write_text(json.dumps(dict(manifest, dataset_commit="b" * 40)))
    with pytest.raises(ValueError, match="original manifest"):
        Checkpoint(opts, [request])


def test_same_commit_legacy_and_modern_journals_preserve_seeds_and_groups(tmp_path):
    base = dict(task_id="sample", dataset_commit=COMMIT, seed=0, status="ok", success=True)
    modern = dict(base, task_variant="one")
    rows = [
        base,
        dict(modern, success=False),
        dict(base, seed=1),
        dict(base, group_index=0),
        dict(modern, group_index=0),
        dict(modern, group_index=1),
    ]
    journal = tmp_path / "episodes.jsonl"
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = score_runs([tmp_path])
    assert result["total_episodes"] == 4 and result["successful_episodes"] == 3
    assert result["coverage"]["duplicates"] == 2 and result["coverage"]["unique_tasks"] == 1
    with journal.open("a") as stream:
        stream.write(json.dumps(dict(base, task_variant="another")) + "\n")
    with pytest.raises(ValueError, match="ambiguous legacy episode"):
        score_runs([tmp_path])


@pytest.mark.parametrize("change", ["defaults", "runtime", "kwargs"])
def test_same_origin_different_effective_settings_fail_before_sharding(catalog, change):
    view = hub.HubClient(catalog).resolve("libero-10")
    suite = view.parents[1]
    if change == "kwargs":
        path = view / "tasks/libero-10-00/task.toml"
        path.write_text(path.read_text().replace("target=0.5", "target=0.2"))
    else:
        extra = (
            '[defaults.chamber]\ntags=["different"]'
            if change == "defaults"
            else '[runtime]\ngraphics="egl"'
        )
        path = suite / "dataset.toml"
        path.write_text(path.read_text() + extra)
    args = [
        "run",
        "-d",
        FULL,
        "-d",
        "libero-10",
        "--registry",
        str(catalog),
        "--shard",
        "2/3",
        "--print-config",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "conflicting effective task configuration" in result.output
    assert "libero/tasks/10/libero-10-00" in result.output


def test_identical_local_task_ids_stay_distinct_on_single_task_shards(tmp_path):
    a = make_slider_suite(tmp_path / "copies" / "z") / "slide-a"
    b = make_slider_suite(tmp_path / "copies" / "a") / "slide-a"
    tasks = resolve_tasks([a, b])
    dirs = [tmp_path / "first", tmp_path / "second"]
    variants = set()
    for i, directory in enumerate(dirs):
        shard = shard_tasks(tasks, f"{i}/2")
        assert shard == shard_tasks(resolve_tasks([b, a]), f"{i}/2")
        (item,) = _checkpoint(directory, shard)["episodes"]
        assert item["task_id"] == "hub/slide-a"
        variants.add(item["task_variant"])
    assert len(variants) == 2
    summary = score_runs(dirs)
    assert summary["total_episodes"] == summary["coverage"]["unique_tasks"] == 2
    assert summary["coverage"]["duplicates"] == 0


def test_custom_cache_requires_matching_marker_in_a_known_root(catalog, tmp_path):
    client = hub.HubClient(catalog, cache_dir=tmp_path / "custom")
    entry = client.entry("libero-10")
    view = client.resolve(entry.ref)
    task = view / "tasks/libero-10-00"
    (source,) = task_sources([task]).values()
    assert source["kind"] == "hub" and source["commit"] == COMMIT
    assert source["dataset"] == FULL and source["checkout"] == entry.ref
    assert source["path"] == "libero/tasks/10/libero-10-00"
    marker = client.cache_path(entry) / hub.MARKER_FILE
    untrusted = tmp_path / "elsewhere/datasets" / entry.cache_key()
    local = make_slider_suite(untrusted) / "slide-a"
    (untrusted / hub.MARKER_FILE).write_bytes(marker.read_bytes())
    (record,) = task_sources([local]).values()
    assert record["kind"] == "local" and record["commit"] is None
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), path="elsewhere")))
    assert task_sources([task])[str(task)] == {"kind": "unknown", "commit": None}


def test_registry_only_checkout_has_one_logical_dataset(tmp_path, monkeypatch):
    def checkout(entry, dest):
        for name in ("first", "second"):
            write_native_task(dest, name, 'adapter="gymnasium"\nenv_id="Test-v0"')
        return COMMIT

    monkeypatch.setattr(hub, "git_checkout", checkout)
    registry = write_registry(tmp_path, [dict(name="plain", git_url="file:///test-repo")])
    tasks = resolve_tasks(datasets=["plain"], registry=registry)
    plan = _checkpoint(tmp_path / "out", tasks)
    assert plan["dataset"] == "plain@1.0" and plan["dataset_commit"] == COMMIT
    assert len(plan["episodes"]) == 2


def test_redacted_urls_keep_raw_cache_key_and_offline_lookup(tmp_path, monkeypatch):
    def private(path):
        return f"https://alice:private@example.org:8443/{path}?token=signed-value#hidden"

    registry = private("registry.json")
    repo = private("repo.git")
    policy = private("v1")
    data = [dict(name="slider-suite", git_url=repo, path="slider-suite", git_commit_id="main")]
    calls = []

    def download(url, timeout):
        assert url == registry
        return io.BytesIO(json.dumps(data).encode())

    def checkout(entry, dest):
        calls.append(entry.git_url)
        make_slider_suite(dest)
        return COMMIT

    def assert_public(text):
        assert all(word not in text for word in ("alice", "private@", "signed-value", "hidden"))

    monkeypatch.setattr(hub.urllib.request, "urlopen", download)
    monkeypatch.setattr(hub, "git_checkout", checkout)
    client = hub.HubClient(registry)
    entry = client.entry("slider-suite")
    raw = json.dumps([repo, "main", "slider-suite"]).encode()
    assert entry.cache_key() == f"slider-suite@1.0-{hashlib.sha256(raw).hexdigest()[:12]}"
    expected_repo = "https://example.org:8443/repo.git"
    assert client.rows()[0]["git_url"] == expected_repo
    assert_public(json.dumps(client.rows()))
    assert_public(client.registry.source)
    assert_public(hub._registry_cache_path(registry, hub.default_cache_dir()).read_text())
    out = tmp_path / "run"
    args = [
        "run",
        "-d",
        "slider-suite",
        "--registry",
        registry,
        "--mode",
        "rl",
        "--policy-url",
        policy,
        "--out",
        str(out),
        "--sandbox",
        "local",
        "--workers",
        "1",
    ]
    printed = runner.invoke(app, [*args, "--print-config"])
    assert printed.exit_code == 0, printed.output
    assert_public(printed.output)
    payload = json.loads(printed.output)
    assert payload["config"]["registry"] == "https://example.org:8443/registry.json"
    assert payload["config"]["policy_url"] == "https://example.org:8443/v1"
    sources = payload["plan"]["task_sources"]
    assert {s["repository"] for s in sources.values()} == {expected_repo}
    marker = client.cache_path(entry) / hub.MARKER_FILE
    assert_public(marker.read_text())
    assert calls == [repo]

    def offline(url, timeout):
        raise OSError(f"could not open {url}")

    async def run(tasks, opts):
        assert opts["policy_url"] == policy
        for task in tasks:
            opts["checkpoint"].record(RolloutRequest(task, 0), EpisodeResult(success=True), None, 0)
        return {"stats": {"endpoint": policy, "diagnostic": f"connected to {repo}"}}

    monkeypatch.setattr(hub.urllib.request, "urlopen", offline)
    monkeypatch.setattr("chamber.cli.rollout.run_world_rollout", run)
    cached = hub.HubClient.from_env(registry, offline=True)
    assert cached.cache_path(cached.entry(entry.ref)) == client.cache_path(entry)
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert_public(result.output)
    assert calls == [repo]
    for file in ("manifest.json", "stats.json"):
        text = (out / file).read_text()
        assert_public(text)
        assert json.loads(text)["task_sources"] == sources
    assert_public((out / "episodes.jsonl").read_text())
    with pytest.raises(hub.HubError) as exc:
        hub.HubRegistry.load(private("absent"))
    assert_public(str(exc.value))


def test_one_snapshot_per_run_including_no_pending_resume(catalog, tmp_path, monkeypatch):
    reads = []
    read = _Checkout.read

    def counted(root):
        reads.append(root)
        return read(root)

    monkeypatch.setattr(_Checkout, "read", staticmethod(counted))
    out = tmp_path / "out"
    args = [
        "run",
        "--mode",
        "eval",
        "--env",
        "local",
        "--skip-lint",
        "-d",
        "libero-10@1.0",
        "-d",
        FULL,
        "--registry",
        str(catalog),
        "-t",
        "libero-10-0?",
        "--out",
        str(out),
        "--shard",
        "0/3",
        "--gpu-vram-gb",
        "8",
    ]
    printed = runner.invoke(app, [*args, "--print-config"])
    assert printed.exit_code == 0, printed.output
    sources = json.loads(printed.output)["plan"]["task_sources"]
    assert len(sources) == 4
    assert all(source["selected_by"] == ["libero-10@1.0", FULL] for source in sources.values())
    assert len(reads) == len(set(reads)) == 2

    async def run(tasks, opts):
        for task in tasks:
            opts["checkpoint"].record(RolloutRequest(task, 0), EpisodeResult(success=True), None, 0)
        return {"stats": {"completed": len(tasks)}}

    monkeypatch.setattr("chamber.cli.rollout.run_world_rollout", run)
    for flags in ([], ["--resume"]):
        reads.clear()
        result = runner.invoke(app, [*args, *flags])
        assert result.exit_code == 0, result.output
        assert len(reads) == len(set(reads)) == 2
        for file in ("manifest.json", "stats.json"):
            payload = json.loads((out / file).read_text())
            assert payload["task_sources"] == sources
            assert payload["dataset"] == FULL and payload["dataset_commit"] == COMMIT
        assert len((out / "episodes.jsonl").read_text().splitlines()) == 4
        if not flags:
            (out / "stats.json").write_text('{"stats":{"completed":4},"task_sources":{"stale":{}}}')
    assert json.loads(result.output)["stats"] == {"completed": 4}


def test_non_directory_suite_link_is_actionable(catalog):
    view = hub.HubClient(catalog).resolve("libero-10")
    link = view / "tasks"
    link.rename(view / "saved-link")
    link.write_text("../../tasks/10")
    for args in (
        ["run", "-d", "libero-10", "--print-config"],
        ["datasets", "pull", "libero-10"],
        ["datasets", "show", "libero-10"],
    ):
        result = runner.invoke(app, [*args, "--registry", str(catalog)])
        assert result.exit_code == 1
        assert str(link) in result.output
        assert all(word in result.output for word in ("POSIX symlinks", "Linux", "WSL2"))


@pytest.mark.parametrize("origin", ["manifest", "episode", "journal"])
def test_conflicting_commits_rejected_before_duplicate_elimination(tmp_path, origin):
    dirs = []
    for i, commit in enumerate((COMMIT, "b" * 40)):
        root = tmp_path / str(i)
        root.mkdir()
        dirs.append(root)
        row = dict(task_id="same", seed=0, status="ok", success=not i)
        if origin == "journal":
            row["dataset_commit"] = commit
        else:
            plan = {"episodes": [row]}
            target = plan if origin == "manifest" else row
            target["dataset_commit"] = commit
            (root / "manifest.json").write_text(json.dumps(plan))
            row.pop("dataset_commit", None)
        (root / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="different dataset commits"):
        score_runs(dirs)
