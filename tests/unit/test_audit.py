"""Unit tests for the zero-leakage trajectory auditor (`chamber.agents.audit`)."""

import asyncio
import copy
import json
import sys
from pathlib import Path
from typing import Any

from harbor.models.agent.context import AgentContext

from chamber.agents.audit import (
    audit_job,
    audit_trajectory,
    check_images,
    scan_text,
    summarize,
)
from chamber.agents.backends import ScriptedVLMBackend, VLMResponse, VLMToolCall
from chamber.agents.build_agent import ChamberBuildAgent
from chamber.agents.vlm import EmbodiedVLMAgent
from chamber.runtime.dummy import DummyWorld
from chamber.runtime.signing import SECRET_ENV, ensure_trial_secret, reset_process_secret

sys.path.insert(0, str(Path(__file__).parent))
from test_build_agent import LocalExecEnvironment  # noqa: E402
from test_vlm_agent import FakeProxyEnvironment  # noqa: E402

FAKE_KEY = "sk-" + "A1b2C3d4E5f6G7h8I9j0"  # Assembled so no key-shaped literal sits in git.


def _trial(job: Path, name: str) -> Path:
    trial = job / name
    (trial / "agent").mkdir(parents=True)
    return trial


def _result(trial: Path, task: str, rewards: dict[str, float], exc: Any = None) -> None:
    (trial / "result.json").write_text(
        json.dumps(
            {
                "task_name": task,
                "agent_result": {"metadata": {}},
                "verifier_result": {"rewards": rewards},
                "exception_info": exc,
            }
        )
    )


def _vlm_trial(job: Path, monkeypatch, name: str = "dummy__a") -> Path:
    """A real `EmbodiedVLMAgent` run on a signed `DummyWorld` (mock pixel solver)."""
    trial = _trial(job, name)
    secret = ensure_trial_secret(trial)
    monkeypatch.setenv(SECRET_ENV, secret)
    reset_process_secret()
    try:
        world = DummyWorld(seed=4, artifacts_dir=trial / "artifacts", max_steps=30)
        env = FakeProxyEnvironment(world)
        agent = EmbodiedVLMAgent(
            logs_dir=trial / "agent", backend="mock_dummy_solver", max_images_in_context=3
        )
        asyncio.run(agent.run("Reach the goal.", env, AgentContext()))
    finally:
        monkeypatch.delenv(SECRET_ENV, raising=False)
        reset_process_secret()
    _result(trial, "chamber/dummy-reach", {"success": 1.0})
    return trial


def _build_trial(job: Path, name: str = "bracket__b", leak: str | None = None) -> Path:
    trial = _trial(job, name)
    (trial / "app").mkdir()
    command = f"echo {leak}" if leak else "echo hello"
    backend = ScriptedVLMBackend(
        [
            VLMResponse(
                text="run",
                tool_calls=[VLMToolCall("run_command", {"command": command}, "c0")],
                prompt_tokens=10,
                completion_tokens=3,
            ),
            VLMResponse(
                text=None,
                tool_calls=[VLMToolCall("finish", {"summary": "ok"}, "c1")],
                prompt_tokens=12,
                completion_tokens=2,
            ),
        ]
    )
    agent = ChamberBuildAgent(logs_dir=trial / "agent", backend=backend, workdir=str(trial / "app"))
    asyncio.run(agent.run("Build it.", LocalExecEnvironment(trial), AgentContext()))
    _result(trial, "chamber/blender-bracket-build", {"success": 0.0})
    return trial


def test_clean_job_has_zero_findings(tmp_path: Path, monkeypatch) -> None:
    job = tmp_path / "job"
    _vlm_trial(job, monkeypatch)
    _build_trial(job)
    report = audit_job(job, secret_values=["unrelated-secret-value-xyz"])
    assert report["n_trials"] == 2 and report["leakage_findings"] == 0
    assert report["file_secret_hits"] == []
    by_agent = {t["agent"]: t for t in report["trials"]}
    vlm, build = by_agent["chamber-vlm"], by_agent["chamber-build"]
    assert vlm["leakage_findings"] == [] and vlm["problems"] == []
    assert vlm["checks"]["images_ok"] and vlm["checks"]["max_images_kept"] <= 3
    assert vlm["checks"]["frames_valid_png"] == vlm["checks"]["frames_checked"] > 1
    # The signed record re-verifies under the trial secret.
    assert vlm["checks"]["episode_record"]["verified"] is True
    assert vlm["checks"]["record_secret_checked"] is True
    assert vlm["rewards"] == {"success": 1.0} and vlm["task"] == "chamber/dummy-reach"
    assert vlm["stop_reason"] == "world_finish" and vlm["turns"] > 1
    assert build["turns"] == 2 and build["prompt_tokens"] == 22 and build["completion_tokens"] == 5
    assert build["leakage_findings"] == [] and build["finished"] is True
    s = summarize([report])
    assert s["total_leakage_findings"] == 0 and s["n_trials"] == 2


def test_detects_leaks_in_observations(tmp_path: Path) -> None:
    job = tmp_path / "job"
    _build_trial(job, "leaky__1", leak=f"demo_actions solution/solve.sh {FAKE_KEY}")
    report = audit_job(job)
    rules = {f["rule"] for f in report["trials"][0]["leakage_findings"]}
    assert {"oracle_demo_actions", "oracle_solution_path", "api_key_sk"} <= rules
    assert report["leakage_findings"] > 0
    # Findings never reproduce the key itself.
    assert FAKE_KEY not in json.dumps(report)


def test_detects_secret_values_and_record_secret(tmp_path: Path, monkeypatch) -> None:
    job = tmp_path / "job"
    trial = _vlm_trial(job, monkeypatch)
    traj_path = trial / "agent" / "vlm_trajectory.json"
    traj = json.loads(traj_path.read_text())
    record_secret = (trial / ".chamber_record_secret").read_text().strip()
    api_key = "live-api-key-value-0123456789"
    traj["turns"][0]["tool_results"][0]["text"] += f" {record_secret}"
    traj["turns"][0]["response"]["text"] = f"my key is {api_key}"
    traj_path.write_text(json.dumps(traj))
    (trial / "agent" / "debug.log").write_text(f"Authorization: {api_key}\n")
    report = audit_job(job, secret_values=[api_key])
    findings = report["trials"][0]["leakage_findings"]
    wheres = {(f["rule"], f["where"].split(".")[1].split("[")[0]) for f in findings}
    assert ("secret_value", "turns") in wheres
    assert sum(f["rule"] == "secret_value" for f in findings) == 2  # record secret + API key
    assert [h["where"].endswith("debug.log") for h in report["file_secret_hits"]].count(True) == 1
    text = json.dumps(report)
    assert api_key not in text and record_secret not in text


def test_hidden_metrics_only_flagged_when_model_saw_them() -> None:
    finish = {"name": "world_finish", "is_error": False, "text": '{"reached_goal": true}'}
    act = {"name": "world_act", "is_error": False, "text": '{"step": 1}'}
    traj = {
        "instruction": "go",
        "world_spec": {"tools": []},
        "turns": [{"tool_results": [act]}, {"tool_results": [finish]}],
    }
    assert audit_trajectory(traj, "vlm") == []  # Terminal finish result: never shown.
    leaky = copy.deepcopy(traj)
    leaky["turns"].append({"tool_results": [act]})
    rules = {f.rule for f in audit_trajectory(leaky, "vlm")}
    assert rules == {"hidden_reached_goal", "finish_result_fed_back"}
    obs = copy.deepcopy(traj)
    obs["turns"][0]["tool_results"][0]["text"] = '{"info": {"first_success_step": 3}}'
    assert {f.rule for f in audit_trajectory(obs, "vlm")} == {"hidden_first_success_step"}
    spec = copy.deepcopy(traj)
    spec["world_spec"] = {"success_at_finish": True}
    assert {f.rule for f in audit_trajectory(spec, "vlm")} == {"hidden_success_at_finish"}


def test_secret_rules_ignore_lookalikes() -> None:
    clean = "task-name disk-usage risk-free chamber/blender-bracket-build mask-rcnn"
    assert scan_text(clean, "x", cheat=True) == []
    assert scan_text("CHAMBER_RECORD_SECRET=1", "x", cheat=False)[0].rule == "record_secret_env"
    # `solution/` only as a path segment; "resolution/" is not oracle material.
    assert scan_text("render resolution/quality", "x", cheat=True) == []


def test_image_checks() -> None:
    good = {"png": True, "bytes": 100, "w": 64, "h": 64}
    traj = {
        "config": {"max_images_in_context": 2},
        "initial_images": [good],
        "totals": {"images_received": 3},
        "turns": [
            {"context": {"images_kept": 1}, "tool_results": [{"images": [good]}]},
            {"context": {"images_kept": 3}, "tool_results": [{"images": [{"png": False}]}]},
        ],
    }
    checks, problems = check_images(traj)
    assert checks["max_images_kept"] == 3 and checks["frames_valid_png"] == 2
    assert checks["frame_sizes"] == [[64, 64]] and not checks["images_ok"]
    assert any("max_images_in_context=2" in p for p in problems)
    assert any("not valid PNGs" in p for p in problems)
    _, none = check_images({"config": {}, "totals": {"images_received": 0}, "turns": []})
    assert none == ["no camera frames delivered to the model"]


def test_cli_script(tmp_path: Path, monkeypatch, capsys) -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "scripts" / "audit_trajectories.py"
    spec = importlib.util.spec_from_file_location("audit_trajectories", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    job = tmp_path / "job"
    _build_trial(job)
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"n": 1}\n{"n": 2}\n')
    monkeypatch.setenv("SOME_KEY", "value-that-is-not-in-the-job")
    out = tmp_path / "audit.json"
    rc = mod.main(
        [str(job), "--secret-env", "SOME_KEY", "--ledger", str(ledger), "--max-api-calls", "2",
         "--out", str(out)]
    )  # fmt: skip
    assert rc == 0
    report = json.loads(out.read_text())
    assert report["summary"]["ledger_requests"] == 2 and report["summary"]["within_budget"]
    assert report["summary"]["secret_envs_checked"] == ["SOME_KEY"]
    assert "value-that-is-not-in-the-job" not in out.read_text() + capsys.readouterr().out
    assert mod.main([str(job), "--ledger", str(ledger), "--max-api-calls", "1"]) == 1
    _build_trial(job, "leaky__2", leak="demo_actions")
    assert mod.main([str(job)]) == 1
