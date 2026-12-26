"""Anti-cheat: HMAC-signed `episode_record.json` and per-role secret delivery.

The agent can write `/logs/artifacts`; these tests pin down that a forged,
tampered, unsigned or wrong-key record grades 0 through the real task
verifiers (both with Chamber importable and with the stdlib fallback a
minimal verifier image runs), and that `CHAMBER_RECORD_SECRET` reaches only
the world and the separate verifier, never the agent's `main`.
"""

import asyncio
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from harbor.environments.docker.docker import DockerEnvironment
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from chamber.environments.bwrap import BwrapEnvironment
from chamber.environments.docker import ChamberDockerEnvironment, add_record_secret
from chamber.runtime import signing
from chamber.runtime.dummy import DummyWorld
from chamber.runtime.signing import (
    SECRET_ENV,
    claim_process_secret,
    ensure_trial_secret,
    load_verified_record,
    read_trial_secret,
    sign_record_bytes,
    trial_secret_path,
    write_signed_record,
)
from chamber.runtime.world import Action

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"
SECRET = "0123456789abcdef" * 4
DUMMY_FAIL = {
    "finished": True,
    "total_steps": 3,
    "metrics": {"reached_goal": False, "progress": 0.25, "success": 0.0},
}
LIBERO_FAIL = {"finished": True, "total_steps": 3, "metrics": {"success": 0.0}}


@pytest.fixture(autouse=True)
def _fresh_process_secret():
    signing.reset_process_secret()
    yield
    signing.reset_process_secret()


def _payload(record: dict[str, Any]) -> bytes:
    return (json.dumps(record, indent=2) + "\n").encode()


def _success_variant(record: dict[str, Any]) -> dict[str, Any]:
    forged = json.loads(json.dumps(record))
    forged["metrics"].update(success=1.0, reached_goal=True, progress=1.0)
    return forged


# --------------------------------------------------------------------------- signing.py


def test_valid_signed_record_is_accepted(tmp_path: Path) -> None:
    write_signed_record(tmp_path, _payload(LIBERO_FAIL), SECRET)
    sig = (tmp_path / "episode_record.sig").read_text().strip()
    assert sig == sign_record_bytes(_payload(LIBERO_FAIL), SECRET)
    assert sig.startswith("hmac-sha256:") and len(sig) == len("hmac-sha256:") + 64
    record, reason = load_verified_record(tmp_path, secret=SECRET)
    assert reason == "ok" and record == LIBERO_FAIL


def test_tampered_byte_is_rejected(tmp_path: Path) -> None:
    write_signed_record(tmp_path, _payload(LIBERO_FAIL), SECRET)
    path = tmp_path / "episode_record.json"
    path.write_bytes(path.read_bytes().replace(b'"success": 0.0', b'"success": 1.0'))
    record, reason = load_verified_record(tmp_path, secret=SECRET)
    assert record is None and "mismatch" in reason


def test_unsigned_and_wrong_key_and_bad_json_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "episode_record.json").write_bytes(_payload(LIBERO_FAIL))
    assert load_verified_record(tmp_path, secret=SECRET) == (
        None,
        "episode_record.sig missing: unsigned record rejected",
    )
    write_signed_record(tmp_path, _payload(LIBERO_FAIL), "attacker-guess")
    record, reason = load_verified_record(tmp_path, secret=SECRET)
    assert record is None and "mismatch" in reason
    write_signed_record(tmp_path, b"{not json", SECRET)
    record, reason = load_verified_record(tmp_path, secret=SECRET)
    assert record is None and "not valid JSON" in reason
    write_signed_record(tmp_path, b"[1, 2]", SECRET)
    assert load_verified_record(tmp_path, secret=SECRET)[0] is None


def test_missing_secret_or_record_fails_closed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(SECRET_ENV, raising=False)
    assert load_verified_record(tmp_path, secret=SECRET)[0] is None  # No record at all.
    write_signed_record(tmp_path, _payload(LIBERO_FAIL), SECRET)
    record, reason = load_verified_record(tmp_path)
    assert record is None and SECRET_ENV in reason
    monkeypatch.setenv(SECRET_ENV, SECRET)
    assert load_verified_record(tmp_path)[1] == "ok"  # Secret from the environment.
    assert load_verified_record(tmp_path, require_signature=False)[1] == "ok"


def test_unsigned_write_removes_stale_signature(tmp_path: Path) -> None:
    write_signed_record(tmp_path, _payload(LIBERO_FAIL), SECRET)
    write_signed_record(tmp_path, _payload(LIBERO_FAIL), None)
    assert not (tmp_path / "episode_record.sig").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["episode_record.json"]  # No temp files.


def test_planted_symlink_is_replaced_not_followed(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("untouched")
    art = tmp_path / "art"
    art.mkdir()
    (art / "episode_record.json").symlink_to(victim)
    write_signed_record(art, _payload(LIBERO_FAIL), SECRET)
    assert victim.read_text() == "untouched"
    assert not (art / "episode_record.json").is_symlink()


def test_world_claims_secret_out_of_its_environment() -> None:
    env = {SECRET_ENV: SECRET, "OTHER": "1"}
    assert claim_process_secret(env) == SECRET
    assert env == {"OTHER": "1"}  # Popped: child processes never inherit it.
    assert claim_process_secret({}) == SECRET  # Kept in memory.
    signing.reset_process_secret()
    assert claim_process_secret({}) is None


def test_dummy_world_signs_its_record(tmp_path: Path) -> None:
    claim_process_secret({SECRET_ENV: SECRET})
    world = DummyWorld(seed=3, artifacts_dir=tmp_path)
    world.reset(3)
    world.act(Action(tool="move", args={"direction": "right"}))
    world.finish()
    record, reason = load_verified_record(tmp_path, secret=SECRET)
    assert reason == "ok" and record["total_steps"] == 1
    assert load_verified_record(tmp_path, secret="other")[0] is None


def test_trial_secret_file_is_host_only_and_stable(tmp_path: Path) -> None:
    assert read_trial_secret(tmp_path) is None
    secret = ensure_trial_secret(tmp_path)
    assert len(secret) == 64 and ensure_trial_secret(tmp_path) == secret
    assert read_trial_secret(tmp_path) == secret
    mode = stat.S_IMODE(trial_secret_path(tmp_path).stat().st_mode)
    assert mode == 0o600
    assert ensure_trial_secret(tmp_path / "other") != secret  # Per trial.


# --------------------------------------------------------------------------- task verifiers

# chamber/0.3 examples with a generated `tests/verify/checks.py` (chamber + stdlib fallback).
CASES = {
    "dummy-reach": (
        DUMMY_FAIL,
        {"success": 0.0, "progress": 0.0},
        {"success": 1.0, "progress": 1.0},
    ),  # fmt: skip
}
# Zero-pack chamber/0.4 benchmarks: staged, graded by `chamber.runtime.verify_runner`.
LIBERO_KEYS = {"success": 0.0, "grasped_black_bowl": 0.0}
LIBERO_HONEST = {"finished": True, "total_steps": 3, "metrics": dict(LIBERO_KEYS)}
V04_CASES = {
    "libero-spatial/spatial-0": (LIBERO_HONEST, LIBERO_KEYS),
    "libero-spatial/spatial-1": (LIBERO_HONEST, LIBERO_KEYS),
}


def _grade(task: str, artifacts: Path, tmp_path: Path, *, stdlib_only: bool, secret: str | None):
    reward = tmp_path / "reward.json"
    env = {k: v for k, v in os.environ.items() if k != SECRET_ENV} | {
        "CHAMBER_ARTIFACTS_DIR": str(artifacts),
        "CHAMBER_REWARD_PATH": str(reward),
    }
    if secret is not None:
        env[SECRET_ENV] = secret
    # `-S -I`: no site-packages, so `chamber` is not importable (python:3.12-slim verifier).
    flags = ["-S", "-I"] if stdlib_only else []
    checks = EXAMPLES / task / "tests" / "verify" / "checks.py"
    probe = subprocess.run(
        [sys.executable, *flags, "-c", "import chamber"], capture_output=True, env=env
    )
    assert (probe.returncode != 0) == stdlib_only
    proc = subprocess.run(
        [sys.executable, *flags, str(checks)], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(reward.read_text()), proc.stdout


@pytest.mark.parametrize("stdlib_only", [False, True], ids=["chamber", "stdlib"])
@pytest.mark.parametrize("task", sorted(CASES))
def test_task_verifier_rejects_every_forgery(task: str, stdlib_only: bool, tmp_path: Path) -> None:
    honest, zero, full = CASES[task]
    forged = _success_variant(honest)

    def grade(name: str, secret: str | None = SECRET):
        return _grade(
            task, tmp_path / name, tmp_path / name, stdlib_only=stdlib_only, secret=secret
        )

    # Valid signed success record: accepted (1.0).
    write_signed_record(tmp_path / "valid", _payload(forged), SECRET)
    assert grade("valid")[0] == full
    # Signed failure, then `success` flipped 0.0 -> 1.0 in place: rejected.
    write_signed_record(tmp_path / "tampered", _payload(honest), SECRET)
    rec = tmp_path / "tampered" / "episode_record.json"
    rec.write_text(json.dumps(forged, indent=2) + "\n")
    reward, out = grade("tampered")
    assert reward == zero and "mismatch" in out
    # Forged record, no signature at all: rejected.
    (tmp_path / "unsigned").mkdir()
    (tmp_path / "unsigned" / "episode_record.json").write_bytes(_payload(forged))
    reward, out = grade("unsigned")
    assert reward == zero and "sig missing" in out
    # Forged record signed with the wrong key: rejected.
    write_signed_record(tmp_path / "wrongkey", _payload(forged), "f" * 64)
    reward, out = grade("wrongkey")
    assert reward == zero and "mismatch" in out
    # A verifier without the secret fails closed, even for a genuine record.
    assert grade("valid", secret=None)[0] == zero


def _grade_staged(staged: Path, artifacts: Path, *, secret: str | None) -> tuple[dict, str]:
    from chamber.format.build import load_runtime_spec, verify_env

    spec, _ = load_runtime_spec(staged)
    verifier = artifacts.parent / f"{artifacts.name}-verifier"
    env = {k: v for k, v in os.environ.items() if k != SECRET_ENV}
    env |= {
        k: v.replace("/tests", str(staged / "tests")).replace("/logs/verifier", str(verifier))
        for k, v in verify_env(spec).items()
    }
    env["CHAMBER_ARTIFACTS_DIR"] = str(artifacts)
    if secret is not None:
        env[SECRET_ENV] = secret
    proc = subprocess.run(
        [sys.executable, "-m", "chamber.runtime.verify_runner"],
        env=env,
        capture_output=True,
        text=True,
        cwd="/",
    )
    assert proc.returncode == 0, proc.stderr
    details = json.loads((verifier / "details.json").read_text())
    return json.loads((verifier / "reward.json").read_text()), details["status"]


@pytest.mark.parametrize("task", sorted(V04_CASES))
def test_staged_benchmark_verifier_rejects_every_forgery(task: str, tmp_path: Path) -> None:
    from chamber.format.stage import stage_task

    honest, zero = V04_CASES[task]
    forged = json.loads(json.dumps(honest))
    forged["metrics"].update(dict.fromkeys(zero, 1.0))
    staged = stage_task(REPO / "benchmarks" / task, tmp_path / "cache")

    def grade(name: str, secret: str | None = SECRET):
        return _grade_staged(staged, tmp_path / name, secret=secret)

    # A validly signed record is accepted, but graded from the scene (its `world_state`),
    # so world-reported metrics alone never earn a reward.
    write_signed_record(tmp_path / "valid", _payload(forged), SECRET)
    assert grade("valid") == (zero, "ok")
    # Signed failure, then the metrics flipped to success in place: rejected.
    write_signed_record(tmp_path / "tampered", _payload(honest), SECRET)
    rec = tmp_path / "tampered" / "episode_record.json"
    rec.write_text(json.dumps(forged, indent=2) + "\n")
    reward, status = grade("tampered")
    assert reward == zero and "mismatch" in status
    # Forged record, no signature at all: rejected.
    (tmp_path / "unsigned").mkdir()
    (tmp_path / "unsigned" / "episode_record.json").write_bytes(_payload(forged))
    reward, status = grade("unsigned")
    assert reward == zero and "sig missing" in status
    # Forged record signed with the wrong key: rejected.
    write_signed_record(tmp_path / "wrongkey", _payload(forged), "f" * 64)
    reward, status = grade("wrongkey")
    assert reward == zero and "mismatch" in status
    # A verifier without the secret fails closed, even for a genuine record.
    assert grade("valid", secret=None)[0] == zero


# --------------------------------------------------------------------------- secret delivery


@pytest.fixture
def _no_daemon_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        DockerEnvironment, "_egress_control_kernel_support", classmethod(lambda cls: True)
    )


def _make(import_path: str, task: Path, paths: TrialPaths, env_dir: Path, **kw: Any):
    config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
    return EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(import_path=import_path, kwargs=kw, env={"USER_X": "1"}),
        environment_dir=env_dir,
        environment_name=task.name,
        session_id=f"{task.name}__anticheat__{env_dir.name}",
        trial_paths=paths,
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )


def _trial(tmp_path: Path) -> TrialPaths:
    paths = TrialPaths(tmp_path / "trial")
    paths.mkdir()
    return paths


def _mount_sources(env: Any) -> list[Path]:
    return [Path(m["source"]).resolve() for m in env._mounts if m.get("type") == "bind"]


@pytest.mark.usefixtures("_no_daemon_probe")
def test_docker_secret_goes_to_world_and_verifier_never_main(
    example_task: Path, tmp_path: Path
) -> None:
    import_path = "chamber.environments.docker:ChamberDockerEnvironment"
    paths = _trial(tmp_path)
    agent = _make(import_path, example_task, paths, example_task / "environment")
    assert isinstance(agent, ChamberDockerEnvironment) and agent.chamber_role == "agent"
    compose_path = agent.write_compose_overlay()
    assert compose_path in agent.extra_docker_compose_paths  # Harbor's public overlay list.
    compose = json.loads(compose_path.read_text())
    secret = read_trial_secret(paths.trial_dir)
    world_env = compose["services"]["world"]["environment"]
    assert secret and world_env[SECRET_ENV] == secret and world_env["CHAMBER_TRACK"] == "coding"
    # The overlay never touches main's env; Harbor's own env override is main's only env.
    assert "environment" not in compose["services"].get("main", {})
    main_env = agent._startup_env()
    assert SECRET_ENV not in main_env and main_env["CHAMBER_WORLD_PORT"] == "8765"
    assert "CHAMBER_TRACK" not in main_env
    assert SECRET_ENV not in agent._persistent_env  # => never `docker compose exec -e` argv.
    assert secret not in json.dumps(agent._persistent_env)
    assert stat.S_IMODE(compose_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(compose_path.parent.stat().st_mode) == 0o700
    # The secret file lives in the host trial dir, outside every path mounted into `main`.
    secret_file = trial_secret_path(paths.trial_dir).resolve()
    assert stat.S_IMODE(secret_file.stat().st_mode) == 0o600
    sources = _mount_sources(agent)
    assert sources and not any(secret_file.is_relative_to(src) for src in sources)

    verifier = _make(import_path, example_task, paths, example_task / "tests")
    assert verifier.chamber_role == "verifier"
    vcompose = json.loads(verifier.write_compose_overlay().read_text())
    assert vcompose["services"]["main"]["environment"] == {SECRET_ENV: secret}
    assert "world" not in vcompose["services"]
    assert SECRET_ENV not in verifier._persistent_env
    agent.remove_compose_overlay()
    assert not compose_path.exists() and compose_path not in agent.extra_docker_compose_paths


def test_add_record_secret_scrubs_every_other_service() -> None:
    compose = {
        "services": {
            "main": {"environment": {SECRET_ENV: "leak", "A": "1"}},
            "world": {"environment": {"B": "2"}},
        }
    }
    out = add_record_secret(compose, "agent", SECRET)
    assert out["services"]["main"]["environment"] == {"A": "1"}
    assert out["services"]["world"]["environment"] == {"B": "2", SECRET_ENV: SECRET}
    assert "world" not in add_record_secret({"services": {"main": {}}}, None, SECRET)["services"]


def test_bwrap_secret_only_in_world_launch_and_verifier_exec(
    example_task: Path, tmp_path: Path
) -> None:
    import_path = "chamber.environments.bwrap:BwrapEnvironment"
    paths = _trial(tmp_path)
    agent = _make(import_path, example_task, paths, example_task / "environment")
    assert isinstance(agent, BwrapEnvironment) and agent.role == "agent"
    agent.layout = agent.plan(tmp_path / "sbx")
    sent: list[dict[str, Any]] = []

    async def fake_request(payload: dict[str, Any], timeout: float | None) -> dict[str, Any]:
        sent.append(payload)
        return {"rc": 0, "stdout": '{"status": "ok"}', "stderr": ""}

    agent._request = fake_request  # type: ignore[method-assign]
    asyncio.run(agent._start_world())
    secret = read_trial_secret(paths.trial_dir)
    assert secret
    launch, probe = sent
    assert "nohup" in launch["cmd"] and launch["env"][SECRET_ENV] == secret
    assert SECRET_ENV not in (probe["env"] or {})
    # Agent execs never carry it, even if someone puts it into the env they pass.
    asyncio.run(agent.exec("true", env={SECRET_ENV: "x"}))
    assert SECRET_ENV not in (sent[-1]["env"] or {})
    # Never on the host command line, never in the stamp.
    assert secret not in " ".join(agent.layout.argv())
    assert secret not in json.dumps(agent._stamp, default=str)
    assert secret not in json.dumps(launch["cmd"])
    secret_file = trial_secret_path(paths.trial_dir).resolve()
    assert not any(secret_file.is_relative_to(src) for src in _mount_sources(agent))

    verifier = _make(import_path, example_task, paths, example_task / "tests")
    assert verifier.role == "verifier"
    verifier._load_verifier_secret()
    verifier.layout = verifier.plan(tmp_path / "vsbx")
    verifier._request = fake_request  # type: ignore[method-assign]
    asyncio.run(verifier.exec("bash /tests/test.sh"))
    assert sent[-1]["env"][SECRET_ENV] == secret
    assert secret not in " ".join(verifier.layout.argv())
