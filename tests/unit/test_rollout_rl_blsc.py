"""`chamber run --mode rl --env blsc`: the rollout on one BLSC GPU VM, always torn down.

Against the loopback fake BLSC server and a fake `SshRunner` (as `test_blsc_host.py`): no
network, no SSH, no VM, 0.00 CNY.
"""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.cloud import blsc_host
from chamber.cloud.blsc_host import RECORD_FILE, ActiveLedger
from tests.unit.blsc_fake import AK, SK, FakeBlscServer, FakeSsh

REPO = Path(__file__).resolve().parents[2]
WORLD = REPO / "benchmarks" / "metaworld" / "reach"
BUILD = REPO / "benchmarks" / "cadquery" / "flange-mount"
SECRET = "sk-forwarded-policy-key-987654"
runner = CliRunner()


@pytest.fixture
def server():
    with FakeBlscServer() as srv:
        yield srv


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "home" / ".chamber" / "blsc_active.json"
    monkeypatch.setenv("CHAMBER_BLSC_LEDGER", str(path))
    return ActiveLedger(path)


@pytest.fixture(autouse=True)
def _fake_ssh(monkeypatch):
    FakeSsh.instances.clear()
    monkeypatch.setattr(blsc_host, "OpenSshRunner", lambda target, pw: FakeSsh(target, pw))
    monkeypatch.setattr(blsc_host.time, "sleep", lambda s: None)
    yield
    FakeSsh.instances.clear()


def cli_env(server, ledger) -> dict[str, str]:
    return {
        "BLSC_ENDPOINT": server.endpoint,
        "BLSC_ACCESS_KEY": AK,
        "BLSC_SECRET_KEY": SK,
        "CHAMBER_BLSC_LEDGER": str(ledger.path),
    }


def test_mode_rl_env_blsc_runs_the_rollout_on_the_vm_pulls_it_and_deletes_it(
    server, ledger, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    out = runner.invoke(
        app,
        [
            "run", "-p", str(WORLD), "-p", str(BUILD), "--mode", "rl", "--env", "blsc",
            "--agent", "openai-vlm", "--model", "qwen", "--policy-url", "http://10.0.0.5:8000/v1",
            "-k", "3", "--jobs-dir", str(tmp_path / "jobs"), "--job-name", "rl-blsc",
            "--blsc-model", "4090", "--blsc-max-minutes", "30",
            "--blsc-forward-env", "OPENAI_API_KEY",
        ],
        env=cli_env(server, ledger),
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    acts = server.state.actions()
    assert acts.count("RunInstances") == 1 and acts.count("DeleteInstances") == 1
    assert acts.index("InquiryPriceRunInstances") < acts.index("RunInstances")
    assert server.state.instances == {} and ledger.entries() == []

    ssh = FakeSsh.instances[0]
    assert ssh.closed
    uploads = [u[1] for u in ssh.uploads]
    tasks = "/opt/chamber-run/tasks"
    assert uploads[1:] == [f"{tasks}/00-reach", f"{tasks}/01-flange-mount"]
    write = next(c for c in ssh.commands if c.endswith("rl-blsc.rollout.json"))
    assert write.startswith("mkdir -p /opt/chamber-run/jobs && umask 077 && cat > ")
    remote_cfg = json.loads(ssh.inputs[0].decode())
    assert remote_cfg["mode"] == "rl" and "env" not in remote_cfg  # the VM's own sandbox
    assert remote_cfg["paths"] == uploads[1:]
    assert remote_cfg["out"] == "/opt/chamber-run/jobs/rl-blsc"
    assert remote_cfg["jobs_dir"] == "/opt/chamber-run/jobs" and remote_cfg["job_name"] == "rl-blsc"
    assert remote_cfg["policy"] == "openai-vlm" and remote_cfg["policy_model"] == "qwen"
    assert remote_cfg["policy_url"] == "http://10.0.0.5:8000/v1" and remote_cfg["episodes"] == 3
    remote = next(c for c in ssh.commands if "/bin/chamber run " in c)
    assert remote.endswith(
        "/opt/chamber-run/src/.venv/bin/chamber run --mode rl -c "
        "/opt/chamber-run/jobs/rl-blsc.rollout.json"
    )
    assert "--env" not in remote and str(tmp_path) not in remote
    # The forwarded key: over stdin into tmpfs, never in a command or the config.
    assert ssh.inputs[1] == f"export OPENAI_API_KEY={SECRET}\n".encode()
    assert SECRET not in "\n".join(ssh.commands) and SECRET not in ssh.inputs[0].decode()
    # The rollout dir came back; the billing record says the VM is gone.
    assert ssh.downloads == [("/opt/chamber-run/jobs/rl-blsc", str(tmp_path / "jobs"))]
    run_dir = tmp_path / "jobs" / "rl-blsc"
    assert f"rollout_dir: {run_dir}" in out.output
    record = json.loads((run_dir / RECORD_FILE).read_text())
    assert record["deleted"] is True and record["remote_exit_code"] == 0
    assert SECRET not in out.output and AK not in out.output and SK not in out.output


def test_mode_rl_env_blsc_tears_the_vm_down_when_the_remote_rollout_fails(
    server, ledger, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        blsc_host, "OpenSshRunner", lambda t, pw: FakeSsh(t, pw, fail_on="--mode rl")
    )
    out = runner.invoke(
        app,
        ["run", "-p", str(WORLD), "--mode", "rl", "--env", "blsc", "--jobs-dir",
         str(tmp_path / "jobs"), "--job-name", "rl-fail"],
        env=cli_env(server, ledger),
    )  # fmt: skip
    assert out.exit_code != 0
    assert server.state.count("RunInstances") == 1 and server.state.count("DeleteInstances") == 1
    assert server.state.instances == {} and ledger.entries() == []
    record = json.loads((tmp_path / "jobs" / "rl-fail" / RECORD_FILE).read_text())
    assert record["deleted"] is True and "boom" in record["error"]


def test_mode_rl_env_blsc_nonzero_remote_exit_is_the_exit_code(
    server, ledger, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(blsc_host, "OpenSshRunner", lambda t, pw: FakeSsh(t, pw, remote_exit=3))
    out = runner.invoke(
        app,
        ["run", "-p", str(WORLD), "--mode", "rl", "--env", "blsc", "--jobs-dir",
         str(tmp_path / "jobs")],
        env=cli_env(server, ledger),
    )  # fmt: skip
    assert out.exit_code == 3 and server.state.count("DeleteInstances") == 1


def test_mode_rl_env_blsc_dry_run_and_price_cap_create_nothing(server, ledger, tmp_path) -> None:
    base = ["run", "-p", str(WORLD), "--mode", "rl", "--env", "blsc", "--jobs-dir", str(tmp_path)]
    dry = runner.invoke(app, [*base, "--blsc-dry-run"], env=cli_env(server, ledger))
    assert dry.exit_code == 0, dry.output
    assert '"ecs_model": "ecs.gpu.rtx4090.1x"' in dry.output and "nothing billed" in dry.output
    capped = runner.invoke(app, [*base, "--blsc-max-hourly-cny", "2"], env=cli_env(server, ledger))
    assert capped.exit_code == 1 and "above --blsc-max-hourly-cny 2.00" in capped.output
    assert server.state.count("RunInstances") == 0 and ledger.entries() == []
    assert FakeSsh.instances == []


def test_mode_rl_print_config_with_env_blsc_never_touches_blsc(server, ledger) -> None:
    out = runner.invoke(
        app,
        ["run", "-p", str(BUILD), "--mode", "rl", "--env", "blsc", "--print-config"],
        env=cli_env(server, ledger),
    )
    assert out.exit_code == 0, out.output
    doc = json.loads(out.output)
    assert doc["config"]["env"] == "blsc" and doc["plan"]["tasks"][0]["kind"] == "build"
    assert server.state.calls == [] and FakeSsh.instances == []


def test_mode_rl_blsc_flags_need_env_blsc(server, ledger, tmp_path) -> None:
    out = runner.invoke(
        app,
        ["run", "-p", str(WORLD), "--mode", "rl", "--blsc-zone", "cn-zhongwei-b", "--jobs-dir",
         str(tmp_path)],
        env=cli_env(server, ledger),
    )  # fmt: skip
    assert out.exit_code != 0 and "--blsc-zone need --env blsc" in out.output
    assert server.state.calls == []
