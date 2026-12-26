"""`chamber run --mode rl --env blsc-ackcs`: the rollout in one ACKCS vGPU container.

Against the loopback fake ACKCS server and the fake `SshRunner` of `test_blsc_ackcs.py`:
no network, no SSH, no container, 0.00 CNY.
"""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.cloud import blsc_ackcs
from chamber.cloud.blsc_ackcs import RECORD_FILE, AckcsLedger
from tests.unit.blsc_fake import AK, SK
from tests.unit.test_blsc_ackcs import (
    FORWARDED_SECRET,
    SSH_PASSWORD,
    FakeAckcsServer,
    FakeSsh,
)

REPO = Path(__file__).resolve().parents[2]
WORLD = REPO / "benchmarks" / "metaworld" / "reach"
BUILD = REPO / "benchmarks" / "cadquery" / "flange-mount"
runner = CliRunner()


class RolloutSsh(FakeSsh):
    """`download` materializes a rollout dir (stats + ATIF trajectories + a log)."""

    def download(self, remote_dir, local_parent):
        run = Path(local_parent) / remote_dir.rstrip("/").rsplit("/", 1)[1]
        (run / "trajectories").mkdir(parents=True, exist_ok=True)
        (run / "stats.json").write_text('{"stats": {"episodes": 3}}')
        (run / "trajectories" / "reach-0.atif.json").write_text('{"schema_version": "1.6"}')
        (run / "rollout.log").write_text("ok\n")
        self.downloads.append(remote_dir)
        return True


@pytest.fixture
def server():
    with FakeAckcsServer() as srv:
        yield srv


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "home" / ".chamber" / "blsc_ackcs_active.json"
    monkeypatch.setenv("CHAMBER_BLSC_ACKCS_LEDGER", str(path))
    return AckcsLedger()


@pytest.fixture(autouse=True)
def _fake_ssh(monkeypatch):
    FakeSsh.instances.clear()
    monkeypatch.setattr(blsc_ackcs, "OpenSshRunner", lambda t, pw: RolloutSsh(t, pw))
    monkeypatch.setattr(blsc_ackcs.time, "sleep", lambda s: None)
    yield
    FakeSsh.instances.clear()


def cli_env(server, ledger) -> dict[str, str]:
    return {
        "BLSC_ENDPOINT": server.endpoint,
        "BLSC_ACCESS_KEY": AK,
        "BLSC_SECRET_KEY": SK,
        "CHAMBER_BLSC_ACKCS_LEDGER": str(ledger.path),
    }


def _live(ssh_list) -> RolloutSsh:
    [ssh] = [s for s in ssh_list if s.commands]
    return ssh


def test_mode_rl_env_blsc_ackcs_runs_the_rollout_pulls_it_and_deletes(
    server, ledger, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FORWARDED_SECRET)
    out = runner.invoke(
        app,
        [
            "run", "-p", str(WORLD), "-p", str(BUILD), "--mode", "rl", "--env", "blsc-ackcs",
            "-a", "mini-swe-agent", "-m", "qwen", "--policy-url", "http://10.0.0.5:8000/v1",
            "-k", "3", "--calibrate-vram", "--jobs-dir", str(tmp_path / "jobs"),
            "--job-name", "rl-ackcs", "--ackcs-model", "5090", "--ackcs-max-minutes", "20",
            "--ackcs-forward-env", "OPENAI_API_KEY",
        ],
        env=cli_env(server, ledger),
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    st = server.state
    acts = st.actions()
    assert acts.count("CreateServices") == 1 and acts.count("DeleteServices") == 1
    assert acts.index("InquiryPriceCreateServices") < acts.index("CreateServices")
    [create] = [b for _, a, b in st.calls if a == "CreateServices"]
    assert create["billingType"] == "PostPaid" and create["autoContinue"] is False
    assert st.services == {} and ledger.entries() == []

    ssh = _live(FakeSsh.instances)
    assert ssh.password == SSH_PASSWORD and ssh.closed
    tasks = "/opt/chamber-run/tasks"
    task_uploads = [u[1] for u in ssh.uploads if u[1].startswith(tasks)]
    assert task_uploads == [f"{tasks}/00-reach", f"{tasks}/01-flange-mount"]
    write = next(c for c in ssh.commands if c.endswith("rl-ackcs.rollout.json"))
    assert write.startswith("mkdir -p /opt/chamber-run/jobs && umask 077 && cat > ")
    remote_cfg = json.loads(ssh.inputs[0].decode())
    assert remote_cfg["mode"] == "rl" and "env" not in remote_cfg  # the container's sandbox
    assert remote_cfg["paths"] == task_uploads
    assert remote_cfg["out"] == "/opt/chamber-run/jobs/rl-ackcs"
    assert remote_cfg["jobs_dir"] == "/opt/chamber-run/jobs"
    assert remote_cfg["policy"] == "mini-swe-agent" and remote_cfg["policy_model"] == "qwen"
    assert remote_cfg["episodes"] == 3 and remote_cfg["calibrate_vram"] is True
    remote = next(c for c in ssh.commands if "/bin/chamber run " in c)
    assert remote.endswith(
        "/opt/chamber-run/src/.venv/bin/chamber run --mode rl -c "
        "/opt/chamber-run/jobs/rl-ackcs.rollout.json"
    )
    assert "--env" not in remote and "--skip-lint" not in remote and str(tmp_path) not in remote
    # Bootstrap + sandbox-uid check before the run; the key only over stdin into tmpfs.
    perms = next(c for c in ssh.commands if "--reuid" in c)
    assert ssh.commands.index(perms) < ssh.commands.index(remote)
    assert ssh.inputs[1] == f"export OPENAI_API_KEY={FORWARDED_SECRET}\n".encode()
    assert FORWARDED_SECRET not in "\n".join(ssh.commands) + ssh.inputs[0].decode()

    assert ssh.downloads == ["/opt/chamber-run/jobs/rl-ackcs"]
    run_dir = tmp_path / "jobs" / "rl-ackcs"
    assert (run_dir / "stats.json").is_file() and (run_dir / "rollout.log").is_file()
    assert (run_dir / "trajectories" / "reach-0.atif.json").is_file()
    assert f"rollout_dir: {run_dir}" in out.output
    record = json.loads((run_dir / RECORD_FILE).read_text())
    assert record["provider"] == "blsc-ackcs" and record["deleted"] is True
    assert record["remote_exit_code"] == 0
    for secret in (AK, SK, SSH_PASSWORD, FORWARDED_SECRET):
        assert secret not in out.output


def test_mode_rl_env_blsc_ackcs_tears_down_when_the_rollout_fails(
    server, ledger, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        blsc_ackcs, "OpenSshRunner", lambda t, pw: RolloutSsh(t, pw, fail_on="--mode rl")
    )
    out = runner.invoke(
        app,
        ["run", "-p", str(WORLD), "--mode", "rl", "--env", "blsc-ackcs", "--jobs-dir",
         str(tmp_path / "jobs"), "--job-name", "rl-fail"],
        env=cli_env(server, ledger),
    )  # fmt: skip
    assert out.exit_code != 0
    assert server.state.count("CreateServices") == 1 and server.state.count("DeleteServices") == 1
    assert server.state.services == {} and ledger.entries() == []
    record = json.loads((tmp_path / "jobs" / "rl-fail" / RECORD_FILE).read_text())
    assert record["deleted"] is True and "boom" in record["error"]


def test_mode_rl_env_blsc_ackcs_nonzero_remote_exit_still_pulls(
    server, ledger, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(blsc_ackcs, "OpenSshRunner", lambda t, pw: RolloutSsh(t, pw, remote_exit=4))
    out = runner.invoke(
        app,
        ["run", "-p", str(WORLD), "--mode", "rl", "--env", "blsc-ackcs", "--jobs-dir",
         str(tmp_path / "jobs"), "--job-name", "rl-exit"],
        env=cli_env(server, ledger),
    )  # fmt: skip
    assert out.exit_code == 4 and server.state.count("DeleteServices") == 1
    assert (tmp_path / "jobs" / "rl-exit" / "stats.json").is_file()


def test_mode_rl_env_blsc_ackcs_dry_run_and_price_cap_create_nothing(
    server, ledger, tmp_path
) -> None:
    base = ["run", "-p", str(WORLD), "--mode", "rl", "--env", "blsc-ackcs", "--jobs-dir",
            str(tmp_path)]  # fmt: skip
    dry = runner.invoke(app, [*base, "--ackcs-dry-run"], env=cli_env(server, ledger))
    assert dry.exit_code == 0, dry.output
    assert '"service_model": "vgpu.split10.rtx5090.xeon6530.xlarge"' in dry.output
    assert "nothing billed" in dry.output
    capped = runner.invoke(
        app, [*base, "--ackcs-max-hourly-cny", "0.1"], env=cli_env(server, ledger)
    )
    assert capped.exit_code == 1 and "above --ackcs-max-hourly-cny 0.10" in capped.output
    assert server.state.count("CreateServices") == 0 and ledger.entries() == []
    assert FakeSsh.instances == []


def test_mode_rl_print_config_with_env_blsc_ackcs_never_touches_blsc(server, ledger) -> None:
    out = runner.invoke(
        app,
        ["run", "-p", str(BUILD), "--mode", "rl", "--env", "blsc-ackcs", "--ackcs-dry-run",
         "--print-config"],
        env=cli_env(server, ledger),
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    doc = json.loads(out.output)
    assert doc["config"]["env"] == "blsc-ackcs" and doc["plan"]["tasks"][0]["kind"] == "build"
    assert server.state.calls == [] and FakeSsh.instances == []


def test_mode_rl_ackcs_flags_need_env_blsc_ackcs(server, ledger, tmp_path) -> None:
    for env, flag, message in (
        ("bwrap", ["--ackcs-zone", "cn-zhongwei-ec"], "--ackcs-zone need --env blsc-ackcs"),
        ("blsc", ["--ackcs-dry-run"], "--ackcs-dry-run need --env blsc-ackcs"),
        ("blsc-ackcs", ["--blsc-zone", "cn-zhongwei-b"], "--blsc-zone need --env blsc"),
    ):
        out = runner.invoke(
            app,
            ["run", "-p", str(WORLD), "--mode", "rl", "--env", env, *flag, "--jobs-dir",
             str(tmp_path)],
            env=cli_env(server, ledger),
        )  # fmt: skip
        flat = " ".join(out.output.replace("│", " ").split())
        assert out.exit_code != 0 and message in flat
    assert server.state.calls == []


def test_mode_rl_env_blsc_ackcs_installs_an_explicit_wheel(server, ledger, tmp_path) -> None:
    wheel = tmp_path / "dist" / "chamber_framework-0.1.0-py3-none-any.whl"
    wheel.parent.mkdir()
    wheel.write_bytes(b"whl")
    out = runner.invoke(
        app,
        ["run", "-p", str(WORLD), "--mode", "rl", "--env", "blsc-ackcs", "--jobs-dir",
         str(tmp_path / "jobs"), "--job-name", "rl-wheel", "--ackcs-wheel", str(wheel)],
        env=cli_env(server, ledger),
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    ssh = _live(FakeSsh.instances)
    assert ssh.uploads[0] == (str(wheel.parent), "/opt/chamber-run/wheelhouse", (wheel.name,))
    install = next(c for c in ssh.commands if "uv pip install" in c)
    assert "uv pip install --python /opt/chamber-run/src/.venv/bin/python " in install
    assert f"/opt/chamber-run/wheelhouse/{wheel.name}" in install
    assert "uv sync" not in install
    assert server.state.count("DeleteServices") == 1
