"""`chamber.runtime.verify_runner`: record authentication, track limits, the `VerifyContext`,
declarative grading and reward validation, in-process and as `python -m` (no sandbox)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from chamber.runtime import verify_runner as vr
from chamber.sdk.mesh import stl_bytes
from chamber.sdk.record import write_signed_record

SECRET = "verify-runner-test-secret"
SCENE = """
stages:
  - name: grasped_cube
    when: {grasped: cube}
success:
  all: [on(cube, plate), upright(cube)]
"""
STATE = {
    "bodies": {
        "cube": {"pos": [0, 0, 0.12], "aabb": [[-0.02, -0.02, 0.1], [0.02, 0.02, 0.14]],
                 "quat": [1, 0, 0, 0]},
        "plate": {"aabb": [[-0.1, -0.1, 0.0], [0.1, 0.1, 0.1]]},
    }
}  # fmt: skip


def _record(**extra) -> dict:
    return {
        "world_id": "w",
        "seed": 0,
        "total_steps": 3,
        "sim_time_s": 0.1,
        "finished": True,
        "metrics": {"success": 1.0, "world_state": STATE, "stages": {"grasped_cube": 2}},
        "track": "coding",
        "used_tools": ["step"],
        **extra,
    }


def _env(tmp_path: Path, keys: str = "success", **extra: str) -> dict[str, str]:
    return {
        "CHAMBER_KIND": "world",
        "CHAMBER_REWARD_KEYS": keys,
        "CHAMBER_REWARD_PATH": str(tmp_path / "verifier" / "reward.json"),
        "CHAMBER_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        "CHAMBER_VERIFY_ENTRY": str(tmp_path / "verify" / "checks.py"),
        "CHAMBER_RECORD_SECRET": SECRET,
        **extra,
    }


def _sign(tmp_path: Path, record: dict, secret: str | None = SECRET) -> None:
    write_signed_record(tmp_path / "artifacts", json.dumps(record).encode(), secret)


def _checks(tmp_path: Path, body: str) -> None:
    (tmp_path / "verify").mkdir(exist_ok=True)
    (tmp_path / "verify" / "checks.py").write_text(body)


def _run(tmp_path: Path, env: dict[str, str], monkeypatch) -> tuple[dict, dict]:
    for key in ("CHAMBER_RECORD_SECRET", "CHAMBER_TRACKS"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    rewards = vr.run(env)
    verifier = tmp_path / "verifier"
    assert json.loads((verifier / "reward.json").read_text()) == rewards
    return rewards, json.loads((verifier / "details.json").read_text())


# --------------------------------------------------------------------------- world tasks


def test_verify_ctx_reads_the_authenticated_record(tmp_path: Path, monkeypatch) -> None:
    _sign(tmp_path, _record())
    _checks(
        tmp_path,
        "def verify(ctx):\n"
        "    ctx.note('steps', ctx.record['total_steps'])\n"
        "    return {'success': float(ctx.world.is_on('cube', 'plate')), 'extra': 1}\n",
    )
    rewards, details = _run(tmp_path, _env(tmp_path), monkeypatch)
    assert rewards == {"success": 1.0}
    assert details["status"] == "ok" and details["steps"] == 3
    assert details["ignored_reward_keys"] == ["extra"]


@pytest.mark.parametrize(
    ("tamper", "reason"),
    [
        ("unsigned", "episode_record.sig missing"),
        ("modified", "mismatch"),
        ("wrong_key", "mismatch"),
        ("unfinished", "episode not finished"),
        ("no_secret", "no CHAMBER_RECORD_SECRET"),
        ("no_record", "finish() was never called"),
    ],
)
def test_untrusted_records_score_zero_on_every_key(
    tmp_path: Path, monkeypatch, tamper: str, reason: str
) -> None:
    record = _record(finished=tamper != "unfinished")
    if tamper != "no_record":
        _sign(tmp_path, record, None if tamper == "unsigned" else "other" if tamper == "wrong_key"
              else SECRET)  # fmt: skip
    if tamper == "modified":
        path = tmp_path / "artifacts" / "episode_record.json"
        path.write_text(path.read_text().replace('"total_steps": 3', '"total_steps": 4'))
    _checks(tmp_path, "def verify(ctx):\n    return {'success': 1.0, 'progress': 1.0}\n")
    env = _env(tmp_path, "success,progress")
    if tamper == "no_secret":
        del env["CHAMBER_RECORD_SECRET"]
    rewards, details = _run(tmp_path, env, monkeypatch)
    assert rewards == {"success": 0.0, "progress": 0.0}
    assert reason in details["status"]


def test_track_violations_score_zero(tmp_path: Path, monkeypatch) -> None:
    _sign(tmp_path, _record(used_tools=["step", "teleport"]))
    _checks(tmp_path, "def verify(ctx):\n    return {'success': 1.0}\n")
    tracks = json.dumps({"coding": {"tools": ["step"], "max_steps": None}})
    rewards, details = _run(tmp_path, _env(tmp_path, CHAMBER_TRACKS=tracks), monkeypatch)
    assert rewards == {"success": 0.0}
    assert "teleport" in details["status"]


def test_declarative_scene_grading_without_checks(tmp_path: Path, monkeypatch) -> None:
    _sign(tmp_path, _record())
    scene = tmp_path / "scene.yaml"
    scene.write_text(SCENE)
    env = _env(tmp_path, "grasped_cube,success", CHAMBER_SCENE_CONFIG=str(scene))
    rewards, details = _run(tmp_path, env, monkeypatch)
    assert rewards == {"grasped_cube": 1.0, "success": 1.0}
    assert details["graded_by"] == "scene"
    tipped = {**STATE, "bodies": {**STATE["bodies"], "cube": {**STATE["bodies"]["cube"],
              "quat": [0.7, 0.7, 0, 0]}}}  # fmt: skip
    record = _record()
    record["metrics"] = {"world_state": tipped}  # And no stage history: final state only.
    _sign(tmp_path, record)
    rewards, _ = _run(tmp_path, env, monkeypatch)
    assert rewards == {"grasped_cube": 0.0, "success": 0.0}


def test_world_metrics_fallback_and_stage_keys(tmp_path: Path, monkeypatch) -> None:
    _sign(tmp_path, _record(metrics={}))
    rewards, details = _run(tmp_path, _env(tmp_path), monkeypatch)
    assert rewards == {"success": 0.0} and not details["reward_valid"]
    _sign(tmp_path, _record())
    rewards, details = _run(tmp_path, _env(tmp_path), monkeypatch)
    assert rewards == {"success": 1.0} and details["reward_valid"]
    assert details["graded_by"] == "world metrics"
    # A declared stage key the grader does not return comes from the stage history.
    _checks(tmp_path, "def verify(ctx):\n    return {'success': 0.25}\n")
    scene = tmp_path / "scene.yaml"
    scene.write_text(SCENE)
    env = _env(
        tmp_path,
        "grasped_cube,success",
        CHAMBER_SCENE_CONFIG=str(scene),
        CHAMBER_VERIFY_STAGES="grasped_cube",
    )
    rewards, _ = _run(tmp_path, env, monkeypatch)
    assert rewards == {"grasped_cube": 1.0, "success": 0.25}


# --------------------------------------------------------------------------- validation


def test_rewards_are_clamped_and_success_defaults_to_all_keys(tmp_path: Path, monkeypatch) -> None:
    _sign(tmp_path, _record())
    _checks(
        tmp_path,
        "def verify(ctx):\n    return {'a': 7, 'b': float('nan'), 'c': -1, 'd': True}\n",
    )
    rewards, details = _run(tmp_path, _env(tmp_path, "a,b,c,d,success"), monkeypatch)
    assert rewards == {"a": 1.0, "b": 0.0, "c": 0.0, "d": 1.0, "success": 0.0}
    assert not details["reward_valid"] and not details["trainable"]
    _checks(tmp_path, "def verify(ctx):\n    return {'a': 1.0, 'b': 0.99995}\n")
    rewards, details = _run(tmp_path, _env(tmp_path, "a,b,success"), monkeypatch)
    assert rewards == {"a": 1.0, "b": 0.99995, "success": 1.0}
    assert details["reward_valid"] and details["trainable"]
    _checks(tmp_path, "def verify(ctx):\n    return {'a': 1.0}\n")  # b missing -> 0.
    rewards, details = _run(tmp_path, _env(tmp_path, "a,b,success"), monkeypatch)
    assert rewards == {"a": 1.0, "b": 0.0, "success": 0.0}
    assert not details["reward_valid"] and not details["trainable"]


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("def verify(ctx):\n    raise RuntimeError('boom')\n", "RuntimeError: boom"),
        ("def verify(ctx):\n    return [1.0]\n", "must return a dict"),
        ("x = 1\n", "defines no `verify(ctx)`"),
        ("def verify(ctx:\n", "SyntaxError"),
    ],
)
def test_broken_graders_score_zero_with_a_reason(
    tmp_path: Path, monkeypatch, body: str, reason: str
) -> None:
    _sign(tmp_path, _record())
    _checks(tmp_path, body)
    rewards, details = _run(tmp_path, _env(tmp_path, "success,progress"), monkeypatch)
    assert rewards == {"success": 0.0, "progress": 0.0}
    assert reason in details["status"]
    assert not details["reward_valid"] and not details["trainable"] and details["error_kind"]
    assert not (tmp_path / "verify" / "__pycache__").exists()


# --------------------------------------------------------------------------- build tasks


CUBE_V = [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
CUBE_F = [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3),
          (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)]  # fmt: skip


def _build_env(tmp_path: Path, keys: str) -> dict[str, str]:
    out, inputs = tmp_path / "out", tmp_path / "input"
    out.mkdir(exist_ok=True)
    inputs.mkdir(exist_ok=True)
    return {
        **_env(tmp_path, keys),
        "CHAMBER_KIND": "build",
        "CHAMBER_BUILD_OUTPUT_DIR": str(out),
        "CHAMBER_INPUT_DIR": str(inputs),
    }


def test_build_context_meshes_files_inputs_and_evidence(tmp_path: Path, monkeypatch) -> None:
    env = _build_env(tmp_path, "watertight,genus0,size,success")
    (tmp_path / "out" / "cube.stl").write_bytes(stl_bytes(CUBE_V, CUBE_F))
    (tmp_path / "input" / "spec.json").write_text('{"size": 1.0}')
    (tmp_path / "verify").mkdir()
    (tmp_path / "verify" / "helper.py").write_text("SCALE = 1.0\n")
    (tmp_path / "verify" / "truth.json").write_text('{"genus": 0}')
    _checks(
        tmp_path,
        "import json\n"
        "import helper\n\n\n"
        "def verify(ctx):\n"
        "    mesh = ctx.mesh('cube.stl')\n"
        "    spec = json.loads(ctx.input('spec.json').read_text())\n"
        "    truth = json.loads(ctx.task_file('truth.json').read_text())\n"
        "    ctx.evidence('mesh', 'mesh.txt', b'ok', kind='text')\n"
        "    return {\n"
        "        'watertight': float(mesh.watertight),\n"
        "        'genus0': float(mesh.genus == truth['genus']),\n"
        "        'size': float(mesh.size[0] == spec['size'] * helper.SCALE),\n"
        "    }\n",
    )
    rewards, _ = _run(tmp_path, env, monkeypatch)
    assert rewards == {"watertight": 1.0, "genus0": 1.0, "size": 1.0, "success": 1.0}
    manifest = json.loads((tmp_path / "verifier" / "evidence.json").read_text())
    assert manifest["items"] == [
        {"id": "mesh", "path": "evidence/mesh.txt", "kind": "text", "description": ""}
    ]


def test_build_context_rejects_escapes_and_missing_deliverables(tmp_path: Path, monkeypatch):
    env = _build_env(tmp_path, "success")
    (tmp_path / "secret.stl").write_bytes(stl_bytes(CUBE_V, CUBE_F))
    for rel, reason in (("../secret.stl", "relative path inside"), ("cube.stl", "missing")):
        _checks(tmp_path, f"def verify(ctx):\n    ctx.mesh({rel!r})\n    return {{}}\n")
        rewards, details = _run(tmp_path, env, monkeypatch)
        assert rewards == {"success": 0.0} and reason in details["status"]
    (tmp_path / "verify" / "checks.py").unlink()
    rewards, details = _run(tmp_path, env, monkeypatch)
    assert rewards == {"success": 0.0} and "nothing to grade" in details["status"]


def test_runner_as_a_module_never_fails(tmp_path: Path) -> None:
    env = {**os.environ, **_build_env(tmp_path, "success"), "PYTHONDONTWRITEBYTECODE": "1"}
    _checks(tmp_path, "def verify(ctx):\n    return {'success': 1.0}\n")
    proc = subprocess.run(
        [sys.executable, "-m", "chamber.runtime.verify_runner"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0 and '"success": 1.0' in proc.stdout
    (tmp_path / "scene.yaml").write_text("success: {hovering: [x]}\n")
    env["CHAMBER_SCENE_CONFIG"] = str(tmp_path / "scene.yaml")
    proc = subprocess.run(
        [sys.executable, "-m", "chamber.runtime.verify_runner"], env=env, capture_output=True
    )
    assert proc.returncode == 0
    details = json.loads((tmp_path / "verifier" / "details.json").read_text())
    assert "scene config unusable" in details["status"]
    assert json.loads((tmp_path / "verifier" / "reward.json").read_text()) == {"success": 0.0}
