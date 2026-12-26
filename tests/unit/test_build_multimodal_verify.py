"""chamber/0.3 multimodal build / verify primitives.

`build.inputs` (read-only `/app/input/<name>` for agent AND verifier, content-hashed),
`build.media` (temporal deliverables), `verify.assets` (offline verifier-only weights at
`/opt/chamber/verify-assets/<name>/<version>`), `verify.judge` (host-side judge over the
verifier's evidence), their lowering, Docker / bwrap wiring, lint rules, the judge runner
and the visual self-check helper.
"""

import asyncio
import copy
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import tomli_w

from chamber.environments.assets import (
    InputIntegrityError,
    stage_inputs,
    verify_asset_mounts,
    verify_inputs,
)
from chamber.environments.docker import check_task_inputs
from chamber.format.build import (
    BUILD_RULES,
    COMPOSE_FILE,
    VERIFIER_COMPOSE_FILE,
    build_task_dir,
    render_verifier_compose,
    verify_env,
)
from chamber.format.lint import lint_chamber_task
from chamber.format.multimodal_lint import (
    INPUTS_VALID,
    JUDGE_VALID,
    VERIFIER_OFFLINE,
    VERIFY_ASSETS_VALID,
)
from chamber.format.runtime_spec import (
    INPUT_DIR,
    canonical_json,
    lower_task_dir,
    runtime_payload,
)
from chamber.format.schema import ChamberMeta, ValidationError
from chamber.plugins import judge as judge_plugin
from chamber.runtime import judge as judge_mod
from chamber.runtime import visual_check as vc
from chamber.runtime.png import encode_png
from chamber.spec.digest import content_sha256

PNG = encode_png(2, 2, bytes([255, 0, 0] * 4), 3)
PNG_SHA = hashlib.sha256(PNG).hexdigest()
WEIGHTS = '{"pool": 2}\n'
RUBRIC = '[[items]]\nkey = "judge_q"\nquestion = "Same?"\nevidence = ["cmp"]\n'
MULTI_RULES = {r.name for r in BUILD_RULES} - {"chamber/build-fresh"}


def _weights_sha(tmp_path: Path) -> str:
    d = tmp_path / "w"
    d.mkdir(exist_ok=True)
    (d / "weights.json").write_text(WEIGHTS)
    return content_sha256(d)


def _task(tmp_path: Path, *, judge: bool = True, network: str = "no-network", **over) -> Path:
    root = tmp_path / over.pop("name", "mm-task")
    files = {
        "instruction.md": "Match the reference.\n",
        "verify/grade.py": "print(1)\n",
        "verify_assets/feat/weights.json": WEIGHTS,
        "judge/rubric.toml": RUBRIC,
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    (root / "input").mkdir(exist_ok=True)
    (root / "input/reference.png").write_bytes(PNG)
    verify: dict[str, Any] = {
        "entry": "verify/grade.py",
        "reward_keys": ["score", "success"],
        "assets": [
            {
                "name": "feat",
                "version": "1",
                "path": "verify_assets/feat",
                "sha256": _weights_sha(tmp_path),
                "format": "data",
            }
        ],
    }
    if judge:
        verify["judge"] = {"rubric": "judge/rubric.toml", "reward_keys": ["judge_q"]}
    data = {
        "schema_version": "1.4",
        "task": {"name": "chamber/mm-task"},
        "environment": {"network_mode": "no-network"},
        "verifier": {"environment_mode": "separate", "network_mode": network},
        "artifacts": ["/app/output/"],
        "metadata": {
            "chamber": {
                "format": "chamber/0.3",
                "kind": "build",
                "engine": "dummy@0.1",
                "verify": verify,
                "build": {
                    "deliverables": ["scene.py", "render.mp4"],
                    "inputs": [
                        {
                            "name": "reference.png",
                            "path": "input/reference.png",
                            "sha256": PNG_SHA,
                            "media_type": "image/png",
                        }
                    ],
                    "media": {"render.mp4": {"type": "video", "frames": 12, "fps": 12}},
                },
            }
        },
    }
    meta = data["metadata"]["chamber"]
    for key, value in over.items():
        meta["build"][key] = value
    (root / "task.toml").write_text(tomli_w.dumps(data))
    return root


def _meta(table: dict) -> ChamberMeta:
    return ChamberMeta.model_validate(table)


BASE = {
    "format": "chamber/0.3",
    "kind": "build",
    "engine": "dummy@0.1",
    "verify": {"entry": "verify/grade.py"},
    "build": {
        "deliverables": ["out.glb"],
        "inputs": [{"name": "ref.png", "path": "input/ref.png", "sha256": "a" * 64}],
    },
}


# --------------------------------------------------------------------------- schema


def test_schema_accepts_inputs_media_assets_and_judge() -> None:
    table = copy.deepcopy(BASE)
    table["build"]["inputs"].append({"name": "scene.blend", "version": "2", "sha256": "b" * 64})
    table["build"]["deliverables"].append("render.mp4")
    table["build"]["media"] = {"render.mp4": {"type": "video", "min_frames": 24}}
    table["verify"] |= {
        "assets": [{"name": "dinov3-vitb16", "version": "1", "sha256": "c" * 64}],
        "judge": {"rubric": "judge/r.toml", "reward_keys": ["vqa"]},
    }
    meta = _meta(table)
    assert [i.mount_path for i in meta.build.inputs] == [
        "/app/input/ref.png",
        "/app/input/scene.blend",
    ]
    assert meta.verify.judge.evidence == "evidence.json"


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda t: t["build"]["inputs"][0].pop("sha256"), "sha256"),
        (lambda t: t["build"]["inputs"][0].pop("path"), "needs a `version`"),
        (lambda t: t["build"]["inputs"][0].update(path="world/ref.png"), "under the task's input/"),
        (lambda t: t["build"]["inputs"][0].update(path="input/../x"), "relative path inside"),
        (lambda t: t["build"]["inputs"][0].update(name="../ref.png"), "String should match"),
        (lambda t: t["build"]["inputs"].append(dict(t["build"]["inputs"][0])), "unique"),
        (lambda t: t["build"].update(output_dir="/app/input"), "overlaps the read-only"),
        (lambda t: t["build"].update(output_dir="/app"), "overlaps the read-only"),
        (lambda t: t["build"].update(deliverables=["/app/input/x"]), "relative to output_dir"),
        (lambda t: t["build"].update(media={"nope.mp4": {"type": "video"}}), "undeclared"),
        (
            lambda t: t["build"].update(media={"out.glb": {"type": "image", "fps": 2}}),
            "no frames",
        ),
        (
            lambda t: t["verify"].update(
                judge={"rubric": "j.toml", "reward_keys": ["success"]}, reward_keys=["success"]
            ),
            "must be its own",
        ),
        (lambda t: t["verify"].update(judge={"rubric": "/abs.toml", "reward_keys": ["q"]}), "rel"),
        (lambda t: t.update(format="chamber/0.2"), "require format"),
    ],
)
def test_schema_rejects(edit, match) -> None:
    table = copy.deepcopy(BASE)
    edit(table)
    with pytest.raises(ValidationError, match=match):
        _meta(table)


def test_verify_assets_and_judge_need_v03_for_world_tasks_too(world_data) -> None:
    meta = world_data["metadata"]["chamber"]
    meta["verify"]["assets"] = [{"name": "raft", "version": "1"}]
    with pytest.raises(ValidationError, match="verify.assets require format"):
        _meta(meta)


# --------------------------------------------------------------------------- lowering


def test_lowering_mounts_inputs_and_verifier_assets(tmp_path) -> None:
    spec = lower_task_dir(_task(tmp_path), write_lock=False).runtime_spec
    (inp,) = spec.readonly_inputs
    assert (inp.source, inp.host_path, inp.mount_path) == (
        "task",
        "input/reference.png",
        "/app/input/reference.png",
    )
    (asset,) = spec.verifier_assets
    assert asset.mount_path == "/opt/chamber/verify-assets/feat/1"
    assert spec.readonly_assets == () and spec.verify.assets == []
    main = spec.process("main").env
    assert main["CHAMBER_INPUT_DIR"] == INPUT_DIR
    assert json.loads(main["CHAMBER_BUILD_MEDIA"]) == {
        "render.mp4": {"fps": 12.0, "frames": 12, "type": "video"}
    }
    venv = verify_env(spec)
    assert venv["CHAMBER_INPUT_DIR"] == INPUT_DIR
    assert venv["CHAMBER_VERIFY_ASSETS_DIR"] == "/opt/chamber/verify-assets"
    assert venv["CHAMBER_EVIDENCE_MANIFEST"] == "/logs/verifier/evidence.json"
    assert "CHAMBER_BUILD_MEDIA" in venv
    # The verifier stays sealed; the judge is data in the lock, not a network grant.
    assert spec.verifier_network_mode == "no-network"
    payload = runtime_payload(spec)
    assert payload["verify"]["judge"]["reward_keys"] == ["judge_q"]
    assert "assets" not in payload["verify"]


def test_unused_primitives_leave_the_payload_unchanged(make_task, build_data) -> None:
    spec = lower_task_dir(make_task(build_data), write_lock=False).runtime_spec
    payload = runtime_payload(spec)
    for key in ("readonly_inputs", "verifier_assets"):
        assert key not in payload
    assert "media" not in payload["build"] and "judge" not in payload["verify"]
    assert "CHAMBER_INPUT_DIR" not in canonical_json(spec)


def test_inputs_and_sha_enter_the_lock(tmp_path) -> None:
    a = lower_task_dir(_task(tmp_path, name="a"), write_lock=False).engine_lock
    b_dir = _task(tmp_path, name="b")
    text = (b_dir / "task.toml").read_text().replace(PNG_SHA, "f" * 64)
    (b_dir / "task.toml").write_text(text)
    assert lower_task_dir(b_dir, write_lock=False).engine_lock != a


# --------------------------------------------------------------------------- docker


def test_build_renders_read_only_binds_for_agent_and_verifier(tmp_path) -> None:
    task = _task(tmp_path)
    build_task_dir(task)
    agent = (task / COMPOSE_FILE).read_text()
    assert '"../input/reference.png:/app/input/reference.png:ro"' in agent
    assert "verify-assets" not in agent  # Weights never reach the agent.
    verifier = (task / VERIFIER_COMPOSE_FILE).read_text()
    assert '"../input/reference.png:/app/input/reference.png:ro"' in verifier
    assert '"../verify_assets/feat:/opt/chamber/verify-assets/feat/1:ro"' in verifier
    assert "network" not in verifier
    assert build_task_dir(task, check=True).stale == ()


def test_store_backed_entries_use_external_volumes(tmp_path) -> None:
    task = _task(tmp_path)
    data = (task / "task.toml").read_text()
    data = data.replace('path = "verify_assets/feat"\n', "")
    (task / "task.toml").write_text(data)
    spec = lower_task_dir(task, write_lock=False).runtime_spec
    compose = render_verifier_compose(spec)
    assert '"chamber-asset-feat-1:/opt/chamber/verify-assets/feat/1:ro"' in compose
    assert 'volumes:\n  "chamber-asset-feat-1":\n    external: true' in compose


def test_dropping_inputs_removes_the_verifier_compose(tmp_path) -> None:
    task = _task(tmp_path, judge=False)
    build_task_dir(task)
    assert (task / VERIFIER_COMPOSE_FILE).is_file()
    raw = (task / "task.toml").read_text()
    data = __import__("tomllib").loads(raw)
    meta = data["metadata"]["chamber"]
    meta["build"].pop("inputs")
    meta["verify"].pop("assets")
    meta.pop("engine_lock", None)
    (task / "task.toml").write_text(tomli_w.dumps(data))
    shutil.rmtree(task / "input")
    result = build_task_dir(task)
    assert VERIFIER_COMPOSE_FILE in result.removed
    assert not (task / VERIFIER_COMPOSE_FILE).exists()


def test_docker_checks_input_hashes_before_start(tmp_path) -> None:
    task = _task(tmp_path)
    assert check_task_inputs(task / "environment") == ["reference.png"]
    assert check_task_inputs(task / "tests") == ["reference.png"]
    (task / "input/reference.png").write_bytes(PNG + b"tampered")
    with pytest.raises(InputIntegrityError, match="content sha256"):
        check_task_inputs(task / "tests")


# --------------------------------------------------------------------------- bwrap


def _bwrap(task: Path, tmp_path: Path, role: str):
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
    from harbor.models.trial.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
    paths = TrialPaths(tmp_path / f"trial-{role}")
    paths.mkdir()
    return EnvironmentFactory.create_environment_from_config(
        config=EnvironmentConfig(import_path="chamber.environments.bwrap:BwrapEnvironment"),
        environment_dir=task / ("environment" if role == "agent" else "tests"),
        environment_name=task.name,
        session_id=f"{task.name}__abc__{role}",
        trial_paths=paths,
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )


@pytest.mark.parametrize("role", ["agent", "verifier"])
def test_bwrap_binds_inputs_read_only_for_both_roles(tmp_path, role) -> None:
    task = _task(tmp_path)
    build_task_dir(task)
    env = _bwrap(task, tmp_path, role)
    layout = env.plan(tmp_path / "sbx")
    assert [(m.target, m.read_only) for m in layout.ro_mounts] == [(INPUT_DIR, True)]
    assets = [b for b in layout.engine_binds if "verify-assets" in b.target]
    if role == "verifier":
        assert [(b.target, b.read_only) for b in assets] == [
            ("/opt/chamber/verify-assets/feat/1", True)
        ]
        assert layout.shadows_opt()
        assert layout.env["CHAMBER_VERIFY_ASSETS_DIR"] == "/opt/chamber/verify-assets"
    else:
        assert assets == []
        assert layout.env["CHAMBER_INPUT_DIR"] == INPUT_DIR
    assert layout.unshare_net
    args = layout.bwrap_args()
    app = args.index(str(layout.host_dir("app")))
    ro = args.index(INPUT_DIR)
    assert args[ro - 2] == "--ro-bind" and ro > app  # Bound over the writable /app.


def test_bwrap_stages_inputs_and_checks_hashes(tmp_path) -> None:
    task = _task(tmp_path)
    build_task_dir(task)
    env = _bwrap(task, tmp_path, "agent")
    dest = tmp_path / "stage"
    env._stage_task_inputs(dest)
    assert (dest / "reference.png").read_bytes() == PNG
    (task / "input/reference.png").write_bytes(b"x")
    with pytest.raises(InputIntegrityError):
        stage_inputs(env.runtime_spec, task, tmp_path / "stage2")


def test_store_inputs_resolve_from_the_asset_store(tmp_path) -> None:
    task = _task(tmp_path)
    store = tmp_path / "store" / "scene.blend" / "2"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"BLENDER")
    data = __import__("tomllib").loads((task / "task.toml").read_text())
    data["metadata"]["chamber"]["build"]["inputs"].append(
        {"name": "scene.blend", "version": "2", "sha256": hashlib.sha256(b"BLENDER").hexdigest()}
    )
    (task / "task.toml").write_text(tomli_w.dumps(data))
    spec = lower_task_dir(task, write_lock=False).runtime_spec
    environ = {"CHAMBER_ASSETS_DIR": str(tmp_path / "store")}
    staged = stage_inputs(spec, task, tmp_path / "s", environ)
    assert staged == ["reference.png", "scene.blend"]
    assert verify_inputs(spec, task, {}) == ["reference.png"]  # Store skipped (a volume).
    with pytest.raises(FileNotFoundError):
        verify_inputs(spec, task, {}, require_store=True)
    assert [m.target for m in verify_asset_mounts(spec, task)] == [
        "/opt/chamber/verify-assets/feat/1"
    ]


# --------------------------------------------------------------------------- lint


def _multi(task: Path) -> list:
    return lint_chamber_task(task, selected_rules=MULTI_RULES, extra_rules=BUILD_RULES)


def test_lint_is_clean_for_a_valid_task(tmp_path) -> None:
    task = _task(tmp_path)
    build_task_dir(task)
    assert _multi(task) == []


def test_lint_inputs_valid(tmp_path) -> None:
    task = _task(tmp_path)
    (task / "input/reference.png").write_bytes(b"other")
    (task / "input/leak.json").write_text("{}")
    messages = [f.message for f in _multi(task) if str(f.rule) == INPUTS_VALID]
    assert any("content sha256" in m for m in messages)
    assert any("input/leak.json is not a declared" in m for m in messages)


def test_lint_input_media_type_must_match(tmp_path) -> None:
    task = _task(tmp_path)
    text = (task / "task.toml").read_text().replace('"image/png"', '"video/mp4"')
    (task / "task.toml").write_text(text)
    assert any("media_type" in f.message for f in _multi(task) if str(f.rule) == INPUTS_VALID)


def test_lint_verify_assets_must_stay_out_of_agent_view(tmp_path) -> None:
    task = _task(tmp_path)
    (task / "world").mkdir()
    shutil.copytree(task / "verify_assets/feat", task / "world/feat")
    text = (task / "task.toml").read_text().replace('"verify_assets/feat"', '"world/feat"')
    (task / "task.toml").write_text(text)
    found = [f.message for f in _multi(task) if str(f.rule) == VERIFY_ASSETS_VALID]
    assert any("the agent can read" in m for m in found)


def test_lint_verifier_must_stay_offline(tmp_path) -> None:
    task = _task(tmp_path, network="public")
    found = [f for f in _multi(task) if str(f.rule) == VERIFIER_OFFLINE]
    assert len(found) == 1 and "verify.assets and verify.judge" in found[0].message


def test_lint_judge_rubric_keys(tmp_path) -> None:
    task = _task(tmp_path)
    (task / "judge/rubric.toml").write_text(RUBRIC.replace("judge_q", "other"))
    found = [f.message for f in _multi(task) if str(f.rule) == JUDGE_VALID]
    assert found and "!= verify.judge.reward_keys" in found[0]


# --------------------------------------------------------------------------- judge


def _verifier_dir(tmp_path: Path, evidence: bool = True) -> Path:
    vdir = tmp_path / "trial" / "verifier"
    (vdir / "evidence").mkdir(parents=True)
    (vdir / "reward.json").write_text(json.dumps({"score": 0.5, "success": 0.0}))
    if evidence:
        (vdir / "evidence/cmp.png").write_bytes(PNG)
        judge_mod.write_evidence_manifest(
            vdir / "evidence.json", [{"id": "cmp", "path": "evidence/cmp.png", "kind": "image"}]
        )
    return vdir


def test_judge_trial_merges_keys_with_a_mock_client(tmp_path) -> None:
    task = _task(tmp_path)
    vdir = _verifier_dir(tmp_path)
    client = judge_mod.MockJudgeClient({"judge_q": 0.75})
    result = judge_plugin.judge_trial(task, vdir.parent, client)
    assert result.scores == {"judge_q": 0.75}
    reward = json.loads((vdir / "reward.json").read_text())
    assert reward == {"score": 0.5, "success": 0.0, "judge_q": 0.75}  # Verifier keys kept.
    (request,) = client.requests
    assert request.question == "Same?" and request.evidence[0].path.name == "cmp.png"
    assert json.loads((vdir / "judge.json").read_text())["items"][0]["score"] == 0.75


def test_judge_scores_zero_without_evidence_or_on_client_errors(tmp_path) -> None:
    task = _task(tmp_path)
    vdir = _verifier_dir(tmp_path, evidence=False)
    assert judge_plugin.judge_trial(task, vdir.parent, judge_mod.MockJudgeClient()).scores == {
        "judge_q": 0.0
    }

    class Broken:
        def score(self, request):
            raise RuntimeError("endpoint down")

    vdir2 = _verifier_dir(tmp_path / "b")
    result = judge_plugin.judge_trial(task, vdir2.parent, Broken())
    assert result.scores == {"judge_q": 0.0} and "endpoint down" in result.details[0]["error"]


def test_judge_refuses_evidence_outside_the_verifier_dir(tmp_path) -> None:
    vdir = _verifier_dir(tmp_path)
    (tmp_path / "secret.png").write_bytes(PNG)
    judge_mod.write_evidence_manifest(
        vdir / "evidence.json", [{"id": "cmp", "path": "../../secret.png"}]
    )
    with pytest.raises(judge_mod.JudgeError, match="relative, inside"):
        judge_mod.load_evidence(vdir)
    (vdir / "evidence/link.png").symlink_to(tmp_path / "secret.png")
    judge_mod.write_evidence_manifest(
        vdir / "evidence.json", [{"id": "cmp", "path": "evidence/link.png"}]
    )
    with pytest.raises(judge_mod.JudgeError, match="symlink"):
        judge_mod.load_evidence(vdir)


def test_task_without_judge_is_a_no_op(make_task, build_data, tmp_path) -> None:
    assert judge_plugin.judge_trial(make_task(build_data), tmp_path) is None


@pytest.mark.parametrize(
    ("text", "score"), [("0.8", 0.8), ("Yes.", 1.0), ("no", 0.0), ("score: 3", 1.0), ("?", 0.0)]
)
def test_parse_score(text, score) -> None:
    assert judge_mod.parse_score(text) == score


def test_judge_plugin_updates_trial_result_after_the_verifier(tmp_path) -> None:
    task = _task(tmp_path)
    vdir = _verifier_dir(tmp_path)
    trial = vdir.parent
    result = SimpleNamespace(
        verifier_result=SimpleNamespace(rewards={"score": 0.5, "success": 0.0}),
        model_dump_json=lambda indent=None: json.dumps({"ok": True}),
    )
    (trial / "result.json").write_text("{}")
    event = SimpleNamespace(
        config=SimpleNamespace(
            task=SimpleNamespace(get_local_path=lambda: task), trials_dir=str(trial.parent)
        ),
        trial_name=trial.name,
        result=result,
    )
    asyncio.run(judge_plugin.JudgePlugin(mock=0.25).on_trial_end(event))
    assert result.verifier_result.rewards == {"score": 0.5, "success": 0.0, "judge_q": 0.25}
    assert json.loads((trial / "result.json").read_text()) == {"ok": True}


# --------------------------------------------------------------------------- visual check

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _frames(n: int, w: int = 32, h: int = 24) -> list[vc.Image]:
    return [vc.Image(w, h, bytes([(20 * i) % 256, 100, 200]) * (w * h)) for i in range(n)]


def test_contact_sheet_and_image_sequence_strip_without_ffmpeg(tmp_path) -> None:
    views = tmp_path / "views"
    for i, img in enumerate(_frames(5)):
        vc.write_image(img, views / f"v{i}.png")
    strip = vc.frame_strip(views, frames=3, cell_width=16)
    assert (strip.width, strip.height) == (3 * 16 + 4 * 2, 12 + 2 * 2)
    sheet = vc.contact_sheet([vc.read_image(p) for p in sorted(views.iterdir())], cols=2)
    assert (sheet.width, sheet.height) == (2 * 32 + 3 * 2, 3 * 24 + 4 * 2)
    assert vc.sample_indices(10, 4) == [0, 3, 6, 9]
    report = vc.check_media(
        tmp_path, {"views": {"type": "image_sequence", "frames": 5, "width": 32}}
    )
    assert report["ok"], report
    args = ["sheet", *map(str, sorted(views.iterdir())), "--cols", "2", "--cell-width", "32"]
    assert vc.main([*args, "--out", str(tmp_path / "s.png")]) == 0
    assert vc.read_image(tmp_path / "s.png") == sheet


@pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg + ffprobe")
def test_temporal_deliverable_probe_strip_compare_and_check(tmp_path, monkeypatch) -> None:
    out = tmp_path / "out"
    vc.write_video(_frames(12), out / "render.mp4", fps=12)
    info = vc.probe_video(out / "render.mp4")
    assert (info.width, info.height, info.frames, info.fps) == (32, 24, 12, 12.0)
    strip = vc.frame_strip(out / "render.mp4", frames=4, cell_width=16)
    assert strip.width == 4 * 16 + 5 * 2
    both = vc.compare(out / "render.mp4", out / "render.mp4", frames=4, cell_width=16)
    assert both.height == 2 * strip.height + 4
    monkeypatch.setenv("CHAMBER_BUILD_OUTPUT_DIR", str(out))
    monkeypatch.setenv(
        "CHAMBER_BUILD_MEDIA",
        json.dumps({"render.mp4": {"type": "video", "frames": 12, "fps": 12, "width": 32}}),
    )
    assert vc.check_media()["ok"]
    assert vc.main(["check"]) == 0
    assert vc.main(["strip", str(out / "render.mp4"), "--out", str(tmp_path / "s.png")]) == 0
    bad = vc.check_media(out, {"render.mp4": {"type": "video", "frames": 48, "fps": 24}})
    assert not bad["ok"]
    assert bad["deliverables"]["render.mp4"]["problems"] == [
        "frames = 12, expected 48",
        "fps = 12.0, expected 24",
    ]
    missing = vc.check_media(out, {"nope.mp4": {"type": "video"}})
    assert missing["deliverables"]["nope.mp4"]["problems"] == ["missing"]
