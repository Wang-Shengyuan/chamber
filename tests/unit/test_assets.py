"""`chamber.assets` (hf:// / https:// sources, cache, pull), `chamber assets list|pull`,
optional bwrap asset mounts, dataset-level `[[assets]]` and the `NativeScene` fidelity fields
(`lighting`, `rendering`, `settle_steps`, per-object `mesh` / `quat`). No network: the
`huggingface_hub` module is replaced by a fake."""

import json
import sys
import types
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from chamber import assets
from chamber.assets import AssetDecl, AssetError, parse_hf
from chamber.cli.main import app
from chamber.datasets import DatasetError, DatasetRegistry, load_dataset
from chamber.engines.native_world import NativeScene, NativeSceneError
from chamber.environments.assets import AssetResolutionError
from chamber.environments.bwrap.environment import _store_binds
from chamber.format.stage import STAGED_HEADER, is_staged_bundle
from chamber.spec.runtime_spec import ResolvedAsset, _resolve_asset
from chamber.spec.schema import AssetRef, InputRef

runner = CliRunner()
REPO = Path(__file__).resolve().parents[2]
HF = "hf://org/repo@abc123"


@pytest.fixture(autouse=True)
def _store(tmp_path: Path, monkeypatch) -> Path:
    store = tmp_path / "store"
    monkeypatch.setenv("CHAMBER_ASSETS_DIR", str(store))
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    return store


@pytest.fixture
def fake_hf(monkeypatch) -> list[dict]:
    """A `huggingface_hub` whose `snapshot_download` writes a tiny repo into `local_dir`."""
    calls: list[dict] = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        root = Path(kwargs["local_dir"])
        (root / "objects").mkdir(parents=True)
        (root / "objects/mug.obj").write_text("v 0 0 0\n")
        (root / "README.md").write_text("repo\n")
        (root / ".cache/huggingface").mkdir(parents=True)
        return str(root)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download)
    )
    return calls


# --------------------------------------------------------------------------- hf:// parsing


def test_parse_hf_sources() -> None:
    assert parse_hf(HF) == assets.HFSource("org/repo", "abc123", "model", None)
    assert parse_hf("hf://datasets/org/data@v1/sub/dir") == assets.HFSource(
        "org/data", "v1", "dataset", "sub/dir"
    )
    assert parse_hf("hf://org/repo").revision is None
    bad_sources = ["https" + "://x.org/a", "hf" + "://org", "hf" + "://org/@rev"]
    bad_sources += ["hf" + "://org/repo@", "hf" + "://o/r/../x"]
    for bad in bad_sources:
        with pytest.raises(AssetError):
            parse_hf(bad)


def test_asset_ref_source_optional_and_subpath() -> None:
    ref = AssetRef(name="objs", version="v1", source=HF, subpath="objects", optional=True)
    assert ref.optional and ref.source == HF
    assert AssetRef(name="u", version="1", source="https://example.com/a.bin").source
    with pytest.raises(ValidationError):
        AssetRef(name="x", version="1", source="s3://bucket/x")
    with pytest.raises(ValidationError, match="store assets"):
        AssetRef(name="x", version="1", source=HF, path="assets/x")
    with pytest.raises(ValidationError, match="needs a `source`"):
        AssetRef(name="x", version="1", subpath="a")
    with pytest.raises(ValidationError):
        AssetRef(name="x", version="1", source=HF, subpath="../a")
    # `optional` reaches the runtime spec, `source` never changes the mount.
    resolved = _resolve_asset(ref, v03=True)
    assert resolved.optional and resolved.mount_path == "/opt/chamber/assets/objs/v1"
    assert not _resolve_asset(AssetRef(name="y", version="1"), v03=True).optional


def test_optional_flag_is_absent_from_lock_payload_unless_used() -> None:
    from chamber.spec.runtime_spec import runtime_payload

    class Spec:  # Minimal stand-in: runtime_payload only reads these.
        spec_version = "chamber.runtime/0.3"
        capture = types.SimpleNamespace(record_steps=False)

        def __init__(self, optional: bool) -> None:
            self.optional = optional

        def model_dump(self, mode: str) -> dict:
            asset = {"name": "a", "version": "1", "optional": self.optional}
            return {"verify": {}, "capture": {}, "readonly_assets": [asset], "deps": None}

    assert "optional" not in runtime_payload(Spec(False))["readonly_assets"][0]  # type: ignore[arg-type]
    assert runtime_payload(Spec(True))["readonly_assets"][0]["optional"] is True  # type: ignore[arg-type]


# --------------------------------------------------------------------------- cache + pull


def test_cache_dir_default_env_and_explicit_override(tmp_path: Path, monkeypatch) -> None:
    assert assets.cache_path("a", "1", {}) == Path("~/.cache/chamber/assets/a/1").expanduser()
    assert assets.cache_path("a", "1") == tmp_path / "store/a/1"
    assert assets.local_path("my-asset", "1") is None
    explicit = tmp_path / "elsewhere"
    explicit.mkdir()
    monkeypatch.setenv("CHAMBER_ASSET_MY_ASSET", str(explicit))
    assert assets.local_path("my-asset", "1") == explicit


def test_pull_hf_subpath_into_cache_and_honours_hf_endpoint(
    fake_hf, monkeypatch, _store: Path
) -> None:
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com")
    decl = AssetDecl("objs", "v1", source=HF, subpath="objects")
    path = assets.pull(decl)
    assert path == _store / "objs/v1" and (path / "mug.obj").read_text() == "v 0 0 0\n"
    (call,) = fake_hf
    assert call["repo_id"] == "org/repo" and call["revision"] == "abc123"
    assert call["repo_type"] == "model" and call["endpoint"] == "https://hf-mirror.com"
    assert call["allow_patterns"] == ["objects", "objects/**"]
    assert not list((_store / "objs").glob(".*"))  # No staging leftovers.
    assert assets.pull(decl) == path and len(fake_hf) == 1  # Cached: no second download.
    assets.pull(decl, force=True)
    assert len(fake_hf) == 2


def test_pull_whole_repo_drops_hf_metadata_and_checks_sha256(fake_hf, _store: Path) -> None:
    path = assets.pull(AssetDecl("repo", "abc", source="hf://datasets/org/repo@abc"))
    assert fake_hf[0]["repo_type"] == "dataset" and "endpoint" not in fake_hf[0]
    assert sorted(p.name for p in path.iterdir()) == ["README.md", "objects"]
    with pytest.raises(AssetError, match="sha256"):
        assets.pull(AssetDecl("bad", "1", source=HF, sha256="0" * 64))
    assert not (_store / "bad/1").exists()


def test_pull_without_source_or_unsupported_source_fails() -> None:
    with pytest.raises(AssetError, match="no `source`"):
        assets.pull(AssetDecl("x", "1"))
    with pytest.raises(AssetError, match="unsupported"):
        assets.pull(AssetDecl("x", "1", source="ftp://x"))


# --------------------------------------------------------------------------- declarations


def _task(root: Path, name: str = "t", assets_toml: str = "") -> Path:
    task = root / name
    task.mkdir(parents=True)
    (task / "task.toml").write_text(
        f'[task]\nname = "suite/{name}"\n[metadata.chamber]\nformat = "chamber/0.4"\n'
        'kind = "world"\nengine = "mujoco@3.2"\n' + assets_toml
    )
    return task


SCENE_ASSETS = f"""
[[metadata.chamber.world.scene.assets]]
name = "objs"
version = "v1"
source = "{HF}"
optional = true

[[metadata.chamber.world.scene.assets]]
name = "local"
version = "v1"
path = "assets/local"
"""


def test_dataset_level_assets_and_task_assets(tmp_path: Path) -> None:
    suite = tmp_path / "suite"
    _task(suite, "t", SCENE_ASSETS)
    (suite / "dataset.toml").write_text(
        '[dataset]\nname = "suite"\n\n[[assets]]\nname = "shared"\nversion = "2"\n'
        f'source = "{HF}"\nsubpath = "objects"\n'
    )
    config = load_dataset(suite / "dataset.toml")
    assert [a.name for a in config.assets] == ["shared"]
    assert config.summary()["assets"] == [
        {"name": "shared", "version": "2", "source": HF, "subpath": "objects"}
    ]
    decls = assets.dataset_assets(config)
    assert [(d.name, d.optional) for d in decls] == [("shared", False), ("objs", True)]
    assert decls[1].origin == "suite/t:world.scene.assets"
    (suite / "dataset.toml").write_text('[dataset]\nname = "suite"\n[[assets]]\nname = "x"\n')
    with pytest.raises(DatasetError):
        load_dataset(suite / "dataset.toml")
    # Every committed dataset still loads, with no dataset-level assets.
    assert all(not c.assets for c in DatasetRegistry().datasets.values())


def test_cli_assets_list_and_pull(fake_hf, tmp_path: Path, monkeypatch, _store: Path) -> None:
    task = _task(tmp_path / "tasks", "t", SCENE_ASSETS)
    out = runner.invoke(app, ["assets", "list", "-p", str(task), "--json"])
    assert out.exit_code == 0, out.output
    (row,) = json.loads(out.output)
    assert row["name"] == "objs" and row["cached"] is False and row["optional"] is True
    pulled = runner.invoke(app, ["assets", "pull", "-p", str(task)])
    assert pulled.exit_code == 0, pulled.output
    assert f"objs@v1\tok\t{_store / 'objs/v1'}" in pulled.output
    listing = runner.invoke(app, ["assets", "list", "-p", str(task)]).output
    assert listing.startswith("objs@v1\tcached\t" + HF)
    assert runner.invoke(app, ["assets", "list"]).exit_code == 1  # Needs -d or -p.
    # A dataset whose store inputs have no source: listed as missing, pull says so.
    shown = runner.invoke(app, ["assets", "list", "-d", "3dcodebench", "--json"])
    rows = json.loads(shown.output)
    assert any(r["name"] == "references" and not r["cached"] for r in rows)
    no_source = runner.invoke(app, ["assets", "pull", "-d", "3dcodebench"])
    assert no_source.exit_code == 1 and "no source" in no_source.output


SHA_A, SHA_B = "a" * 64, "b" * 64
BUILD_INPUTS = f"""
[[metadata.chamber.build.inputs]]
name = "scene.blend"
version = "v1"
source = "{HF}"
subpath = "objects"
sha256 = "{SHA_A}"

[[metadata.chamber.build.inputs]]
name = "target.png"
version = "v2"
sha256 = "{SHA_B}"
"""


def test_build_inputs_take_hf_sources() -> None:
    ref = InputRef(name="scene.blend", version="v1", source=HF, subpath="objects")
    assert ref.source == HF and ref.mount_path == "/app/input/scene.blend"
    with pytest.raises(ValidationError, match="store-backed"):
        InputRef(name="a.png", path="input/a.png", source=HF)
    with pytest.raises(ValidationError, match="needs a `source`"):
        InputRef(name="a.png", version="1", subpath="x")
    with pytest.raises(ValidationError):
        InputRef(name="a.png", version="1", source=HF, subpath="../x")
    with pytest.raises(ValidationError):
        InputRef(name="a.png", version="1", source="s3://bucket/x")


def test_cli_lists_and_pulls_hf_build_inputs(fake_hf, tmp_path: Path, _store: Path) -> None:
    task = _task(tmp_path / "tasks", "b", BUILD_INPUTS)
    decls = assets.task_assets(task)
    assert [(d.name, d.source, d.subpath) for d in decls] == [
        ("scene.blend", HF, "objects"),
        ("target.png", None, None),
    ]
    assert decls[0].origin == "suite/b:build.inputs"
    rows = json.loads(runner.invoke(app, ["assets", "list", "-p", str(task), "--json"]).output)
    assert [(r["name"], r["source"], r["cached"]) for r in rows] == [
        ("scene.blend", HF, False),
        ("target.png", None, False),
    ]
    assets.pull(dataclasses_replace(decls[0], sha256=None))
    assert (_store / "scene.blend/v1/mug.obj").is_file()
    assert fake_hf[0]["allow_patterns"] == ["objects", "objects/**"]


def dataclasses_replace(decl: AssetDecl, **changes) -> AssetDecl:
    import dataclasses

    return dataclasses.replace(decl, **changes)


@pytest.mark.parametrize(
    ("task", "name", "version"),
    [
        ("libero-spatial/spatial-0", "libero-assets", "8f1084e"),
        ("mjwarp/g1-balance", "unitree-g1", "g1_29dof_rev_1_0"),
    ],
)
def test_world_tasks_declare_their_host_assets_as_optional(task, name, version) -> None:
    (decl,) = assets.task_assets(REPO / "benchmarks" / task)
    assert (decl.name, decl.version, decl.optional) == (name, version, True)


# --------------------------------------------------------------------------- bwrap mounts


def _ref(name: str, optional: bool = False) -> ResolvedAsset:
    return ResolvedAsset(
        name=name,
        version="v1",
        source="store",
        mount_path=f"/opt/chamber/assets/{name}/v1",
        optional=optional,
    )


def test_bwrap_skips_missing_optional_assets_and_mounts_present_ones(
    tmp_path: Path, _store: Path
) -> None:
    (_store / "present/v1").mkdir(parents=True)
    binds = _store_binds([_ref("present"), _ref("absent", optional=True)], tmp_path)
    assert [(b.source, b.target, b.read_only) for b in binds] == [
        (str(_store / "present/v1"), "/opt/chamber/assets/present/v1", True)
    ]
    (_store / "absent/v1").mkdir(parents=True)
    assert len(_store_binds([_ref("absent", optional=True)], tmp_path)) == 1
    with pytest.raises(AssetResolutionError):
        _store_binds([_ref("required-missing")], tmp_path)


def test_bwrap_falls_back_to_default_pull_cache(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("CHAMBER_ASSETS_DIR")
    monkeypatch.setenv("HOME", str(tmp_path))
    cached = tmp_path / ".cache/chamber/assets/objs/v1"
    cached.mkdir(parents=True)
    (bind,) = _store_binds([_ref("objs")], tmp_path)
    assert bind.source == str(cached)
    assert _store_binds([_ref("nothing", optional=True)], tmp_path) == []


def test_default_pull_cache_resolves_in_every_host_backend(
    fake_hf, tmp_path: Path, monkeypatch
) -> None:
    """`chamber assets pull` with no `$CHAMBER_ASSETS_DIR` lands in ~/.cache/chamber/assets;
    bwrap binds, Docker's input check, input staging and `generate validate` all find it
    there through the one resolver (`chamber.assets.store_path`)."""
    from types import SimpleNamespace

    from chamber.environments.assets import asset_host_path, stage_inputs, verify_inputs
    from chamber.generate.validate import local_assets
    from chamber.spec.digest import path_digest
    from chamber.spec.runtime_spec import ResolvedInput

    monkeypatch.delenv("CHAMBER_ASSETS_DIR")
    monkeypatch.setenv("HOME", str(tmp_path))
    pulled = assets.pull(AssetDecl("objs", "v1", source=f"{HF}/objects"))
    cache = tmp_path / ".cache/chamber/assets/objs/v1"
    assert pulled == cache == assets.store_path("objs", "v1") == assets.local_path("objs", "v1")

    (bind,) = _store_binds([_ref("objs")], tmp_path)  # bwrap
    assert bind.source == str(cache)
    ref = ResolvedInput(
        name="objs",
        version="v1",
        sha256=path_digest(cache),
        source="store",
        mount_path="/app/input/objs",
    )
    assert asset_host_path(ref, tmp_path) == cache
    spec = SimpleNamespace(readonly_inputs=[ref])
    assert verify_inputs(spec, tmp_path, require_store=True) == ["objs"]  # docker
    assert stage_inputs(spec, tmp_path, tmp_path / "staged") == ["objs"]  # staging
    assert (tmp_path / "staged/objs/mug.obj").read_text() == "v 0 0 0\n"
    scene = SimpleNamespace(assets=[SimpleNamespace(name="objs", version="v1", path=None)])
    assert local_assets(tmp_path, SimpleNamespace(scene=scene)) == {"objs": (str(cache), True)}

    task = tmp_path / "task"
    task.mkdir()
    (task / "task.toml").write_text(
        '[task]\nname = "t"\n[metadata.chamber.world.scene]\n'
        'assets = [{ name = "objs", version = "v1" }]\n'
    )
    result = runner.invoke(app, ["assets", "list", "-p", str(task), "--json"])
    assert result.exit_code == 0, result.output
    (row,) = json.loads(result.output)
    assert row["cached"] and row["path"] == str(cache)


def test_explicit_asset_override_wins_and_is_never_pulled_into(
    fake_hf, tmp_path: Path, monkeypatch, _store: Path
) -> None:
    from chamber.environments.assets import AssetResolutionError, asset_host_path

    (_store / "objs/v1").mkdir(parents=True)
    own = tmp_path / "my-checkout"
    monkeypatch.setenv("CHAMBER_ASSET_OBJS", str(own))
    assert assets.store_path("objs", "v1") == own
    assert assets.local_path("objs", "v1") is None  # The override wins even when absent.
    with pytest.raises(AssetResolutionError, match="does not exist"):
        asset_host_path(_ref("objs"), tmp_path)
    with pytest.raises(AssetError, match="CHAMBER_ASSET_OBJS"):
        assets.pull(AssetDecl("objs", "v1", source=HF))
    own.mkdir()
    (own / "keep.txt").write_text("mine\n")
    assert assets.pull(AssetDecl("objs", "v1", source=HF), force=True) == own
    assert (own / "keep.txt").read_text() == "mine\n" and fake_hf == []
    assert asset_host_path(_ref("objs"), tmp_path) == own


def test_is_staged_bundle(tmp_path: Path) -> None:
    source = _task(tmp_path, "src")
    assert not is_staged_bundle(source)
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "task.toml").write_text(STAGED_HEADER + '[task]\nname = "x"\n')
    assert is_staged_bundle(staged)
    assert not is_staged_bundle(tmp_path / "missing")


# --------------------------------------------------------------------------- NativeScene


BASE = {"objects": {"cube": {"size": [0.02, 0.02, 0.02], "pos": [0, 0, 0.02]}}}


def test_native_scene_fidelity_fields() -> None:
    scene = NativeScene.parse(
        {
            "objects": {
                "mug": {
                    "mesh": "meshes/mug.obj",
                    "size": [0.04, 0.04, 0.05],
                    "quat": [0.7071, 0, 0, 0.7071],
                },
                "bowl": {"mesh": "asset:objs/bowl.usd"},
            },
            "lighting": {
                "dome": {"hdr": "assets/studio.hdr", "intensity": 1000.0},
                "lights": [{"type": "distant", "intensity": 3000}],
            },
            "rendering": {"exposure": -0.5, "tone_mapping": "aces", "samples": 64},
            "settle_steps": 50,
        }
    )
    mug, bowl = scene.objects
    assert mug.mesh == "meshes/mug.obj" and mug.quat == (0.7071, 0.0, 0.0, 0.7071)
    assert bowl.mesh == "asset:objs/bowl.usd" and bowl.quat == (1.0, 0.0, 0.0, 0.0)
    assert scene.lighting["dome"]["intensity"] == 1000.0
    assert scene.rendering["tone_mapping"] == "aces" and scene.settle_steps == 50


def test_native_scene_defaults_are_backward_compatible() -> None:
    scene = NativeScene.parse(BASE)
    assert scene.lighting == {} and scene.rendering == {} and scene.settle_steps == 0
    assert scene.objects[0].mesh is None and scene.objects[0].quat == (1.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "extra",
    [
        {"lighting": "bright"},
        {"lighting": {"dome": {"hdr": "/abs/x.hdr"}}},
        {"lighting": {"lights": "sun"}},
        {"rendering": {"exposure": "high"}},
        {"rendering": {"tone_mapping": 3}},
        {"settle_steps": -1},
        {"settle_steps": True},
        {"objects": {"m": {"mesh": "../escape.obj"}}},
        {"objects": {"m": {"mesh": ""}}},
        {"objects": {"m": {"quat": [0, 0, 0, 0]}}},
        {"objects": {"m": {"quat": [1, 0, 0]}}},
    ],
)
def test_native_scene_rejects_malformed_fidelity_fields(extra) -> None:
    with pytest.raises(NativeSceneError):
        NativeScene.parse({**BASE, **extra})


def test_rollout_workers_resolve_assets_through_the_one_store_resolver(
    _store: Path, monkeypatch
) -> None:
    """P1-9: `chamber.assets` and `chamber.rollout.task_env` share `runtime_spec.store_path`."""
    from chamber.rollout.task_env import resolve_assets
    from chamber.spec import runtime_spec

    assert assets.store_path is runtime_spec.store_path
    assert assets.local_path is runtime_spec.local_path
    assert assets.DEFAULT_ASSETS_DIR == runtime_spec.DEFAULT_ASSETS_DIR
    (_store / "objs" / "v1").mkdir(parents=True)
    declared = {"objs": "/opt/chamber/assets/objs/v1", "gone": "/opt/chamber/assets/gone/v1"}
    resolved = resolve_assets(declared)
    assert resolved == {"objs": str(assets.store_path("objs", "v1")), "gone": declared["gone"]}
    monkeypatch.setenv("CHAMBER_ASSET_GONE", "/data/gone")
    assert resolve_assets(declared)["gone"] == "/data/gone"
    assert resolve_assets(declared, {"objs": "/x"})["objs"] == "/x"


def test_content_digest_skips_git_and_orders_by_posix_relpath(tmp_path: Path) -> None:
    from chamber.spec.digest import content_sha256

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b.txt").write_text("1")
    (tmp_path / "a-b.txt").write_text("2")
    before = content_sha256(tmp_path)
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    assert content_sha256(tmp_path) == before
