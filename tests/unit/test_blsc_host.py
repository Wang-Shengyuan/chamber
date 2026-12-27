"""`BlscEcsHost` lifecycle, billing / anti-orphan guards and `chamber cloud blsc` / `--env blsc`.

Everything runs against the loopback fake BLSC server and a fake `SshRunner`:
no network, no SSH, no VM, 0.00 CNY.
"""

import json
import os
import signal
import stat
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chamber import __version__
from chamber.cli.main import app
from chamber.cloud import blsc_host
from chamber.cloud.blsc import BlscClient, BlscCredentials
from chamber.cloud.blsc_host import (
    RECORD_FILE,
    ActiveLedger,
    BlscEcsHost,
    BlscHostConfig,
    BlscHostError,
    BlscPriceCapError,
    generate_password,
    make_alias,
    valid_password,
)
from tests.unit.blsc_fake import AK, SK, FakeBlscServer, FakeSsh

REPO = Path(__file__).resolve().parents[2]
TASK = REPO / "examples" / "dummy-reach"
PASSWORD = "Fixed1@Pass2word"
FORWARDED_SECRET = "sk-forwarded-model-key-123456"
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
def _reset_fake_ssh():
    FakeSsh.instances.clear()
    yield
    FakeSsh.instances.clear()


def make_host(server, ledger, tmp_path, *, ssh_kwargs=None, logs=None, **config):
    client = BlscClient(BlscCredentials(AK, SK), endpoint=server.endpoint, sleep=lambda s: None)
    cfg = BlscHostConfig(poll_s=0, chamber_source=REPO, **config)
    sink = logs if logs is not None else []
    return BlscEcsHost(
        client,
        cfg,
        job_name="2026-12-20__04-35-58",
        jobs_dir=tmp_path / "jobs",
        ssh_factory=lambda target, pw: FakeSsh(target, pw, **(ssh_kwargs or {})),
        ledger=ledger,
        log=sink.append,
        environ={"OPENAI_API_KEY": FORWARDED_SECRET},
        sleep=lambda s: None,
        password_factory=lambda: PASSWORD,
    )


def assert_no_secrets(text: str) -> None:
    for secret in (AK, SK, PASSWORD, FORWARDED_SECRET):
        assert secret not in text, secret


# --------------------------------------------------------------------------- helpers


def test_generated_passwords_satisfy_blsc_rule() -> None:
    passwords = {generate_password() for _ in range(300)}
    assert len(passwords) == 300
    assert all(valid_password(p) for p in passwords)
    assert not valid_password("short1A@")
    assert not valid_password("NoSpecials12345")
    assert not valid_password("Ab1@@@@cdefghij")  # more than 3 specials


def test_alias_is_prefixed_unique_and_short() -> None:
    a, b = make_alias("2026-12-20__04-35-58"), make_alias("2026-12-20__04-35-58")
    assert a.startswith("chamber-") and a != b and len(a) <= 32


def test_ledger_is_atomic_private_and_keyed_by_alias(ledger) -> None:
    ledger.upsert("chamber-a", status="pending", zone_code="z")
    ledger.upsert("chamber-a", ecs_uuid="ecs-1")
    ledger.upsert("chamber-b", status="pending")
    assert [e["alias"] for e in ledger.entries()] == ["chamber-a", "chamber-b"]
    assert ledger.entries()[0] == {
        "alias": "chamber-a", "status": "pending", "zone_code": "z", "ecs_uuid": "ecs-1",
    }  # fmt: skip
    assert stat.S_IMODE(ledger.path.stat().st_mode) == 0o600
    ledger.remove("chamber-a")
    assert [e["alias"] for e in ledger.entries()] == ["chamber-b"]
    assert not list(ledger.path.parent.glob("*.tmp"))


# --------------------------------------------------------------------------- plan / guards


def test_dry_run_resolves_spec_and_never_calls_run_instances(server, ledger, tmp_path) -> None:
    host = make_host(server, ledger, tmp_path, dry_run=True)
    result = host.run([TASK])
    assert result.dry_run and result.exit_code is None
    plan = result.plan.as_dict()
    assert plan["zone_code"] == "cn-zhongwei-b"
    assert plan["ecs_model"] == "ecs.gpu.rtx4090.1x"  # the 1-GPU type, not the 4x
    assert plan["image_id"] == "img-u2204-gpu"
    assert (plan["root_disk_type"], plan["root_disk_gb"]) == ("SSD", 100)
    assert plan["network_type"] == "BandWidth" and plan["billing_type"] == "PostPaid"
    assert plan["hourly_price_cny"] == 3.5 and plan["max_cost_cny"] == 3.5
    assert server.state.count("RunInstances") == 0
    assert server.state.count("InquiryPriceRunInstances") == 1
    assert ledger.entries() == [] and FakeSsh.instances == []
    assert not (tmp_path / "jobs").exists()


def test_5090_resolves_to_its_default_zone(server, ledger, tmp_path) -> None:
    plan = make_host(server, ledger, tmp_path, model="RTX 5090").plan()
    assert (plan.spec.zone_code, plan.spec.ecs_model) == ("cn-zhongwei-e", "ecs.gpu.rtx5090.1x")


def test_price_cap_fails_before_run_instances(server, ledger, tmp_path) -> None:
    server.state.price = 12.5
    host = make_host(server, ledger, tmp_path)
    with pytest.raises(BlscPriceCapError, match="12.5000 CNY/hour, above"):
        host.run([TASK])
    assert server.state.count("RunInstances") == 0
    assert server.state.count("DeleteInstances") == 0
    assert ledger.entries() == [] and not (tmp_path / "jobs").exists()


def test_low_balance_fails_before_run_instances(server, ledger, tmp_path) -> None:
    server.state.cash_balance = 1.0
    with pytest.raises(BlscHostError, match="balance"):
        make_host(server, ledger, tmp_path, max_minutes=60).run([TASK])
    assert server.state.count("RunInstances") == 0


def test_unknown_gpu_model_is_a_clear_error(server, ledger, tmp_path) -> None:
    with pytest.raises(BlscHostError, match="no GPU instance type matching 'h100'"):
        make_host(server, ledger, tmp_path, model="h100").plan()


# --------------------------------------------------------------------------- lifecycle


def test_full_lifecycle_runs_remote_docker_pulls_and_deletes(server, ledger, tmp_path) -> None:
    seen_ledger: list[list[dict]] = []
    logs: list[str] = []
    host = make_host(
        server,
        ledger,
        tmp_path,
        logs=logs,
        forward_env=("OPENAI_API_KEY",),
        ssh_kwargs={"on_run": lambda cmd: seen_ledger.append(ledger.entries())},
    )
    result = host.run([TASK], ["--agent", "nop", "-k", "2"], n_concurrent=3)
    assert result.exit_code == 0 and result.pulled

    acts = server.state.actions()
    assert acts.count("RunInstances") == 1 and acts.count("DeleteInstances") == 1
    assert acts.index("InquiryPriceRunInstances") < acts.index("RunInstances")
    assert acts.index("RunInstances") < acts.index("DeleteInstances")
    assert server.state.instances == {}  # the VM is gone
    # While the VM lived, the ledger held it (with its id); afterwards it is empty.
    assert seen_ledger and all(
        e and e[0]["ecs_uuid"] == "ecs-1" and e[0]["alias"] == host.alias for e in seen_ledger
    )
    assert ledger.entries() == []

    ssh = FakeSsh.instances[0]
    assert (ssh.target.host, ssh.target.port, ssh.target.user) == ("203.0.113.7", 22, "root")
    assert ssh.closed
    assert any(c.startswith("shutdown -h +75") for c in ssh.commands)  # dead-man timer
    assert any("chamber-blsc-bootstrap-ok" in c for c in ssh.commands)
    assert any("uv sync --frozen --no-dev" in c for c in ssh.commands)
    src_upload, task_upload = ssh.uploads
    assert src_upload[1] == "/opt/chamber-run/src" and "src" in src_upload[2]
    assert task_upload == (str(TASK), "/opt/chamber-run/tasks/00-dummy-reach", None)
    remote = next(c for c in ssh.commands if "/bin/chamber run " in c)
    assert "/opt/chamber-run/tasks/00-dummy-reach --env docker" in remote
    assert "--jobs-dir /opt/chamber-run/jobs --job-name 2026-12-20__04-35-58" in remote
    assert "--n-concurrent 3 --agent nop -k 2" in remote
    # Forwarded credential: over stdin into tmpfs, never in any command line.
    assert ssh.inputs == [f"export OPENAI_API_KEY={FORWARDED_SECRET}\n".encode()]
    assert any(c.startswith("umask 077; cat > /dev/shm/") for c in ssh.commands)
    assert "rm -f /dev/shm/" in remote
    assert_no_secrets("\n".join(ssh.commands))
    assert ssh.password == PASSWORD  # only the SSH runner gets it

    # Results pulled into the local jobs dir + the billing record.
    job_dir = tmp_path / "jobs" / "2026-12-20__04-35-58"
    assert (job_dir / "trial-1" / "verifier" / "reward.json").is_file()
    record_text = (job_dir / RECORD_FILE).read_text()
    assert_no_secrets(record_text)
    record = json.loads(record_text)
    assert record["deleted"] is True and record["ecs_uuid"] == "ecs-1"
    assert record["zone_code"] == "cn-zhongwei-b" and record["ecs_model"] == "ecs.gpu.rtx4090.1x"
    assert record["hourly_price_cny"] == 3.5 and record["duration_s"] >= 0
    assert record["estimated_cost_cny"] is not None and record["remote_exit_code"] == 0
    assert record["forwarded_env"] == ["OPENAI_API_KEY"]
    assert_no_secrets("\n".join(logs))
    # The password reached BLSC only inside the RunInstances body.
    bodies = [b for b in server.state.raw_bodies if PASSWORD in b]
    assert len(bodies) == 1 and '"billingType": "PostPaid"' in bodies[0]


def test_remote_trial_failures_still_pull_and_delete(server, ledger, tmp_path) -> None:
    host = make_host(server, ledger, tmp_path, ssh_kwargs={"remote_exit": 1})
    result = host.run([TASK])
    assert result.exit_code == 1 and result.pulled
    assert server.state.count("DeleteInstances") == 1 and ledger.entries() == []


@pytest.mark.parametrize("step", ["chamber-blsc-bootstrap-ok", "uv sync", "/bin/chamber run"])
def test_any_failure_after_creation_still_deletes(server, ledger, tmp_path, step) -> None:
    host = make_host(server, ledger, tmp_path, ssh_kwargs={"fail_on": step})
    with pytest.raises(RuntimeError, match="boom"):
        host.run([TASK])
    assert server.state.count("DeleteInstances") == 1
    assert server.state.instances == {} and ledger.entries() == []
    record = json.loads((host.job_dir / RECORD_FILE).read_text())
    assert record["deleted"] is True and "RuntimeError: boom" in record["error"]


def test_keyboard_interrupt_and_sigterm_tear_down(server, ledger, tmp_path) -> None:
    def interrupt(cmd: str) -> None:
        if "/bin/chamber run" in cmd:
            os.kill(os.getpid(), signal.SIGTERM)  # -> KeyboardInterrupt via the host's handler

    previous = signal.getsignal(signal.SIGTERM)
    host = make_host(server, ledger, tmp_path, ssh_kwargs={"on_run": interrupt})
    with pytest.raises(KeyboardInterrupt):
        host.run([TASK])
    assert signal.getsignal(signal.SIGTERM) is previous  # restored
    assert server.state.count("DeleteInstances") == 1 and ledger.entries() == []


def test_lost_run_instances_response_is_found_by_alias_and_deleted(
    server, ledger, tmp_path
) -> None:
    server.state.create_then_fail = True  # VM created, response lost (HTTP 500)
    host = make_host(server, ledger, tmp_path)
    with pytest.raises(Exception, match="HTTP 500"):
        host.run([TASK])
    assert server.state.count("RunInstances") == 1  # never retried
    assert server.state.count("DeleteInstances") == 1
    assert server.state.instances == {} and ledger.entries() == []


def test_rejected_run_instances_leaves_nothing(server, ledger, tmp_path) -> None:
    server.state.fail["RunInstances"] = (4001, "insufficient stock")
    host = make_host(server, ledger, tmp_path)
    with pytest.raises(Exception, match="insufficient stock"):
        host.run([TASK])
    assert server.state.count("DeleteInstances") == 0 and ledger.entries() == []


def test_unconfirmed_deletion_keeps_the_ledger_entry(server, ledger, tmp_path) -> None:
    server.state.delete_never_finishes = True
    logs: list[str] = []
    host = make_host(server, ledger, tmp_path, logs=logs, delete_timeout_s=0)
    host.run([TASK])
    [entry] = ledger.entries()
    assert entry["status"] == "delete-failed" and entry["ecs_uuid"] == "ecs-1"
    assert json.loads((host.job_dir / RECORD_FILE).read_text())["deleted"] is False
    assert any("cleanup --yes" in line for line in logs)


def test_gpu_exclusive_caps_concurrency_at_vm_gpus(server, ledger, tmp_path) -> None:
    make_host(server, ledger, tmp_path, gpu_exclusive=True).run([TASK], n_concurrent=4)
    remote = next(c for c in FakeSsh.instances[0].commands if "/bin/chamber run " in c)
    assert "--n-concurrent 1" in remote


def test_atexit_hook_tears_down_an_abandoned_vm(server, ledger, tmp_path) -> None:
    host = make_host(server, ledger, tmp_path)
    host.provision(host.plan())
    assert ledger.entries()[0]["ecs_uuid"] == "ecs-1"
    host._atexit()  # what `atexit` runs if the process exits mid-job
    assert server.state.count("DeleteInstances") == 1 and ledger.entries() == []
    host._atexit()  # idempotent
    assert server.state.count("DeleteInstances") == 1


# --------------------------------------------------------------------------- cleanup


def _orphan(server, ledger, alias: str, *, in_ledger: bool = True) -> str:
    uuid = f"ecs-{alias}"
    server.state.instances[uuid] = {
        "uuid": uuid, "alias": alias, "zoneCode": "cn-zhongwei-b", "status": "Running",
        "billingType": "PostPaid", "ecsModel": "ecs.gpu.rtx4090.1x", "eip": "203.0.113.9",
        "password": None,
    }  # fmt: skip
    if in_ledger:
        ledger.upsert(alias, ecs_uuid=uuid, zone_code="cn-zhongwei-b", status="created")
    return uuid


def _cli_env(server, ledger) -> dict[str, str]:
    return {
        "BLSC_ENDPOINT": server.endpoint,
        "BLSC_ACCESS_KEY": AK,
        "BLSC_SECRET_KEY": SK,
        "CHAMBER_BLSC_LEDGER": str(ledger.path),
    }


def test_cleanup_is_a_preview_unless_yes(server, ledger) -> None:
    _orphan(server, ledger, "chamber-crashed-aaa111")
    _orphan(server, ledger, "chamber-elsewhere-bbb222", in_ledger=False)
    _orphan(server, ledger, "my-own-vm", in_ledger=False)
    ledger.upsert("chamber-stale-ccc333", ecs_uuid="ecs-gone", zone_code="cn-zhongwei-b")
    env = _cli_env(server, ledger)

    preview = runner.invoke(app, ["cloud", "blsc", "cleanup"], env=env)
    assert preview.exit_code == 0, preview.output
    assert "DELETE\tecs-chamber-crashed-aaa111" in preview.output
    assert "DELETE\tecs-chamber-elsewhere-bbb222" in preview.output
    assert "forget\tecs-gone" in preview.output
    assert "my-own-vm" not in preview.output and "dry run" in preview.output
    assert server.state.count("DeleteInstances") == 0 and len(ledger.entries()) == 2

    done = runner.invoke(app, ["cloud", "blsc", "cleanup", "--yes"], env=env)
    assert done.exit_code == 0, done.output
    assert server.state.count("DeleteInstances") == 2
    assert set(server.state.instances) == {"ecs-my-own-vm"}  # never touches non-Chamber VMs
    assert ledger.entries() == []
    assert_no_secrets(preview.output + done.output)


def test_cleanup_ledger_only_skips_unknown_chamber_vms(server, ledger) -> None:
    _orphan(server, ledger, "chamber-crashed-aaa111")
    _orphan(server, ledger, "chamber-elsewhere-bbb222", in_ledger=False)
    out = runner.invoke(
        app, ["cloud", "blsc", "cleanup", "--yes", "--ledger-only"], env=_cli_env(server, ledger)
    )
    assert out.exit_code == 0, out.output
    assert set(server.state.instances) == {"ecs-chamber-elsewhere-bbb222"}


def test_list_zones_gpus_price_commands(server, ledger) -> None:
    _orphan(server, ledger, "chamber-crashed-aaa111")
    _orphan(server, ledger, "my-own-vm", in_ledger=False)
    env = _cli_env(server, ledger)
    mine = runner.invoke(app, ["cloud", "blsc", "list"], env=env)
    assert "[chamber][ledger]\tecs-chamber-crashed-aaa111" in mine.output
    assert "my-own-vm" not in mine.output
    everything = runner.invoke(app, ["cloud", "blsc", "list", "--all"], env=env)
    assert "[other]\tecs-my-own-vm" in everything.output
    zones = runner.invoke(app, ["cloud", "blsc", "zones"], env=env)
    assert "cn-zhongwei-b\tZhongwei B" in zones.output
    gpus = runner.invoke(app, ["cloud", "blsc", "gpus", "--zone", "cn-zhongwei-b"], env=env)
    assert "ecs.gpu.rtx4090.1x\tgpus=1" in gpus.output and "ecs.cpu" not in gpus.output
    price = runner.invoke(app, ["cloud", "blsc", "price", "--model", "5090"], env=env)
    assert price.exit_code == 0, price.output
    assert '"ecs_model": "ecs.gpu.rtx5090.1x"' in price.output and "within" in price.output
    assert server.state.count("RunInstances") == 0


def test_missing_credentials_is_a_clean_cli_error(server, ledger, monkeypatch) -> None:
    monkeypatch.delenv("BLSC_ACCESS_KEY", raising=False)
    monkeypatch.delenv("BLSC_SECRET_KEY", raising=False)
    out = runner.invoke(app, ["cloud", "blsc", "zones"], env={"BLSC_ENDPOINT": server.endpoint})
    assert out.exit_code == 1 and "BLSC_ACCESS_KEY" in out.output


# --------------------------------------------------------------------------- chamber run --env blsc


def test_run_env_blsc_dry_run_creates_nothing(server, ledger, tmp_path) -> None:
    out = runner.invoke(
        app,
        ["run", str(TASK), "--env", "blsc", "--blsc-dry-run", "--jobs-dir", str(tmp_path)],
        env=_cli_env(server, ledger),
    )
    assert out.exit_code == 0, out.output
    assert '"ecs_model": "ecs.gpu.rtx4090.1x"' in out.output
    assert server.state.count("RunInstances") == 0 and ledger.entries() == []


def test_run_env_blsc_price_cap_flag(server, ledger, tmp_path) -> None:
    out = runner.invoke(
        app,
        ["run", str(TASK), "--env", "blsc", "--blsc-max-hourly-cny", "2", "--jobs-dir",
         str(tmp_path)],
        env=_cli_env(server, ledger),
    )  # fmt: skip
    assert out.exit_code == 1 and "above --blsc-max-hourly-cny 2.00" in out.output
    assert server.state.count("RunInstances") == 0


def test_run_env_blsc_end_to_end_passes_flags_through(
    server, ledger, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(blsc_host, "OpenSshRunner", lambda target, pw: FakeSsh(target, pw))
    monkeypatch.setattr(blsc_host.time, "sleep", lambda s: None)
    monkeypatch.setenv("OPENAI_API_KEY", FORWARDED_SECRET)
    out = runner.invoke(
        app,
        [
            "run", str(TASK), "--env", "blsc", "--agent", "nop", "--ek", "foo=1", "-k", "2",
            "--n-concurrent", "2", "--skip-lint", "--jobs-dir", str(tmp_path / "jobs"),
            "--job-name", "blsc-e2e", "--blsc-model", "4090", "--blsc-max-minutes", "30",
            "--blsc-gpu-exclusive", "--blsc-forward-env", "OPENAI_API_KEY",
        ],
        env=_cli_env(server, ledger),
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    remote = next(c for c in FakeSsh.instances[0].commands if "/bin/chamber run " in c)
    assert "--job-name blsc-e2e --n-concurrent 1" in remote
    assert "--agent nop" in remote and "--ek foo=1" in remote and "--n-attempts 2" in remote
    assert "--skip-lint" in remote and "--blsc" not in remote
    assert str(tmp_path) not in remote
    assert FakeSsh.instances[0].inputs == [f"export OPENAI_API_KEY={FORWARDED_SECRET}\n".encode()]
    record = tmp_path / "jobs" / "blsc-e2e" / RECORD_FILE
    assert f"blsc_host: {record}" in out.output
    assert json.loads(record.read_text())["deleted"] is True
    assert server.state.count("DeleteInstances") == 1 and ledger.entries() == []
    assert_no_secrets(out.output + record.read_text())


def test_blsc_flags_need_env_blsc(tmp_path) -> None:
    out = runner.invoke(app, ["run", str(TASK), "--env", "bwrap", "--blsc-zone", "cn-zhongwei-b"])
    assert out.exit_code != 0 and "--blsc-zone need --env blsc" in out.output


def test_env_blsc_refuses_local_policy_files(server, ledger, tmp_path) -> None:
    out = runner.invoke(
        app,
        ["run", str(TASK), "--env", "blsc", "--agent", "policy", "--policy-model",
         "replay:demo.json", "--blsc-dry-run"],
        env=_cli_env(server, ledger),
    )  # fmt: skip
    flat = " ".join(out.output.replace("│", " ").split())
    assert out.exit_code != 0 and "does not sync local --policy-model" in flat
    assert server.state.calls == []


def test_openssh_runner_upload_download_and_sync_tasks_patch(tmp_path) -> None:
    from chamber.cloud.blsc_host import OpenSshRunner, SshTarget

    fake_ssh = tmp_path / "fake_ssh.sh"
    fake_ssh.write_text('#!/bin/bash\neval "${@: -1}"\n')
    fake_ssh.chmod(0o755)
    remote_root = tmp_path / "opt"
    wh = remote_root / "wheelhouse"
    wh.mkdir(parents=True)
    (wh / "chamber_framework-0.1.0-py3-none-any.whl").write_bytes(b"whl-bytes")
    ssh = OpenSshRunner(SshTarget("127.0.0.1"), "Ab1@cd2$ef34gh56", ssh_bin=str(fake_ssh))
    host = BlscEcsHost(
        BlscClient(BlscCredentials(AK, SK)),
        BlscHostConfig(remote_root=str(remote_root)),
        job_name="patch-check",
    )
    try:
        [remote_task] = host.sync_tasks(ssh, [TASK])
        df = (Path(remote_task) / "environment" / "Dockerfile").read_text()
        assert "COPY .chamber_wheel /tmp/.chamber_wheel" in df
        assert "pypi.tuna.tsinghua.edu.cn/simple /tmp/.chamber_wheel/*.whl" in df
        assert "chamber-framework==" not in df
        pulled = tmp_path / "pulled"
        assert ssh.download(remote_task, pulled)
        assert (pulled / Path(remote_task).name / "task.toml").is_file()
    finally:
        ssh.close()


def test_sighup_ignored_by_nohup_is_preserved(server, ledger, tmp_path) -> None:
    prev = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    seen: list[object] = []
    try:
        host = make_host(
            server,
            ledger,
            tmp_path,
            ssh_kwargs={"on_run": lambda cmd: seen.append(signal.getsignal(signal.SIGHUP))},
        )
        host.run([TASK])
        assert seen and all(h == signal.SIG_IGN for h in seen)
    finally:
        signal.signal(signal.SIGHUP, prev)


# --------------------------------------------------------------------------- MTU / MSS clamp


def test_bootstrap_clamps_container_tcp_mss_idempotently(tmp_path) -> None:
    import subprocess

    script = blsc_host.BOOTSTRAP_SCRIPT.format(prelude="", root="/opt/chamber-run")
    rule = 'MSS_RULE="FORWARD -p tcp --tcp-flags SYN,RST SYN -j TCPMSS --clamp-mss-to-pmtu"'
    check = "$SUDO iptables -t mangle -C $MSS_RULE 2>/dev/null"
    add = "|| $SUDO iptables -t mangle -A $MSS_RULE || true"
    assert rule in script and check in script and add in script
    # Checked before it is added (never a duplicate rule), after Docker is (re)started.
    assert script.index(rule) < script.index(check) < script.index(add)
    assert script.index("systemctl restart docker") < script.index(check)
    # The snippet really runs: -C hit -> no -A; -C miss -> one -A; a failing -A never aborts.
    start = script.index(rule)
    snippet = script[start : script.index("|| true", start) + len("|| true")]
    fake = tmp_path / "iptables"
    log = tmp_path / "calls"
    for present, expected in ((True, ["-C"]), (False, ["-C", "-A"])):
        fake.write_text(
            f'#!/bin/sh\necho "$3 $4 $5 $6" >> {log}\n'
            f'[ "$3" = "-C" ] && exit {0 if present else 1}\nexit 1\n'
        )
        fake.chmod(0o755)
        log.write_text("")
        body = f'set -euo pipefail\nSUDO=""\nPATH="{tmp_path}:$PATH"\n{snippet}\necho done\n'
        out = subprocess.run(["bash", "-c", body], capture_output=True, text=True)
        assert out.returncode == 0 and out.stdout.strip() == "done", out.stderr
        calls = log.read_text().split("\n")[:-1]
        assert [c.split()[0] for c in calls] == expected
        assert all(c == f"{c.split()[0]} FORWARD -p tcp" for c in calls)


# --------------------------------------------------------------------------- wheel installs


def _fake_installed_dist(site: Path) -> Path:
    """A minimal installed `chamber-framework` (as uv / pip lay it out) under `site`."""
    import base64
    import hashlib

    files = {
        "chamber/__init__.py": b'__version__ = "0.1.0"\n',
        "chamber/engines/manifests/dummy.toml": b"id = 'dummy'\n",
        "chamber/__pycache__/__init__.cpython-312.pyc": b"bytecode",
        "chamber_framework-0.1.0.dist-info/METADATA": (
            b"Metadata-Version: 2.4\nName: chamber-framework\nVersion: 0.1.0\n"
        ),
        "chamber_framework-0.1.0.dist-info/WHEEL": b"Wheel-Version: 1.0\nTag: py3-none-any\n",
        "chamber_framework-0.1.0.dist-info/entry_points.txt": (
            b"[console_scripts]\nchamber = chamber.cli.main:app\n"
        ),
        "chamber_framework-0.1.0.dist-info/INSTALLER": b"uv\n",
    }
    record = []
    for name, data in files.items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_bytes(data)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append(f"{name},sha256={digest},{len(data)}")
    record += ["../../../bin/chamber,,", "chamber_framework-0.1.0.dist-info/RECORD,,"]
    info = site / "chamber_framework-0.1.0.dist-info"
    (info / "RECORD").write_text("\n".join(record) + "\n")
    return info


def test_repack_installed_wheel_rebuilds_a_valid_wheel(tmp_path) -> None:
    import importlib.metadata as md
    import zipfile

    info = _fake_installed_dist(tmp_path / "site")
    wheel = blsc_host.repack_installed_wheel(tmp_path / "out", md.PathDistribution(info))
    assert wheel.name == "chamber_framework-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as zf:
        names = set(zf.namelist())
        record = zf.read("chamber_framework-0.1.0.dist-info/RECORD").decode()
    assert {"chamber/__init__.py", "chamber/engines/manifests/dummy.toml"} <= names
    assert "chamber_framework-0.1.0.dist-info/WHEEL" in names
    assert "chamber_framework-0.1.0.dist-info/entry_points.txt" in names
    assert not any(".pyc" in n or "INSTALLER" in n or ".." in n for n in names)
    assert "chamber/__init__.py,sha256=" in record and "bin/chamber" not in record


def test_repack_refuses_an_editable_install(tmp_path) -> None:
    import importlib.metadata as md

    info = tmp_path / "site" / "chamber_framework-0.1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.4\nName: chamber-framework\nVersion: 0.1.0\n"
    )
    (info / "RECORD").write_text("_chamber_framework.pth,,\n")
    with pytest.raises(ValueError, match="non-editable"):
        blsc_host.repack_installed_wheel(tmp_path / "out", md.PathDistribution(info))


def test_resolve_chamber_install_order(tmp_path, monkeypatch) -> None:
    wheel = tmp_path / "chamber_framework-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"whl")
    other = tmp_path / "w2" / "chamber_framework-0.1.0-py3-none-any.whl"
    other.parent.mkdir()
    other.write_bytes(b"whl")
    resolve = blsc_host.resolve_chamber_install
    # 1. explicit flag, then $CHAMBER_WHEEL (both beat a source checkout).
    got = resolve(wheel=wheel, source=REPO, environ={"CHAMBER_WHEEL": str(other)})
    assert (got.kind, got.path) == ("wheel", wheel.resolve()) and got.has_wheel
    got = resolve(source=REPO, environ={"CHAMBER_WHEEL": str(other)})
    assert (got.kind, got.path) == ("wheel", other.resolve())
    with pytest.raises(BlscHostError, match="not found"):
        resolve(wheel=tmp_path / "missing.whl", environ={})
    bad = tmp_path / "other-1.0-py3-none-any.whl"
    bad.write_bytes(b"x")
    with pytest.raises(BlscHostError, match="chamber_framework"):
        resolve(wheel=bad, environ={})
    # 2. the source checkout (as today).
    got = resolve(environ={})
    assert (got.kind, got.path) == ("source", REPO) and got.has_wheel
    # 3. outside a checkout (an installed wheel): the installed Chamber re-zipped ...
    monkeypatch.setattr(blsc_host, "chamber_source_root", lambda: None)
    monkeypatch.setattr(blsc_host, "repack_installed_wheel", lambda out: wheel)
    got = resolve(environ={}, workdir=tmp_path / "work")
    assert (got.kind, got.path) == ("wheel", wheel)

    # 4. ... else chamber-framework==<version> from the index (with a warning).
    def no_repack(out):
        raise ValueError("editable")

    monkeypatch.setattr(blsc_host, "repack_installed_wheel", no_repack)
    logs: list[str] = []
    got = resolve(environ={}, workdir=tmp_path / "work", log=logs.append)
    assert got.kind == "pypi" and not got.has_wheel
    assert got.spec == f"chamber-framework=={__version__}"
    assert logs and "editable" in logs[0]


def test_lifecycle_from_an_installed_wheel_uploads_and_installs_it(
    server, ledger, tmp_path, monkeypatch
) -> None:
    """No checkout (`site-packages/chamber`): the re-zipped wheel goes to the wheelhouse."""
    import importlib.metadata as md

    info = _fake_installed_dist(tmp_path / "site")
    monkeypatch.setattr(blsc_host, "chamber_source_root", lambda: None)
    real = blsc_host.repack_installed_wheel
    monkeypatch.setattr(
        blsc_host, "repack_installed_wheel", lambda out: real(out, md.PathDistribution(info))
    )
    host = make_host(server, ledger, tmp_path)
    host.config.chamber_source = None
    result = host.run([TASK])
    assert result.exit_code == 0 and server.state.count("DeleteInstances") == 1
    ssh = FakeSsh.instances[0]
    wheel_upload, task_upload = ssh.uploads
    name = "chamber_framework-0.1.0-py3-none-any.whl"
    assert wheel_upload[1:] == ("/opt/chamber-run/wheelhouse", (name,))
    assert task_upload[1] == "/opt/chamber-run/tasks/00-dummy-reach"
    install = next(c for c in ssh.commands if "uv pip install" in c)
    assert "uv pip install --python /opt/chamber-run/src/.venv/bin/python " in install
    assert install.endswith(f"/opt/chamber-run/wheelhouse/{name}")
    assert "uv sync" not in install and "chamber-framework==" not in install
    assert any("CHAMBER_PATCH_EOF" in c for c in ssh.commands)  # task Dockerfiles get it too
    assert host.install is not None and host.install.kind == "wheel"
    assert not Path(wheel_upload[0]).exists()  # the temp wheel is cleaned up


def test_explicit_blsc_wheel_flag_is_installed_on_the_vm(
    server, ledger, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(blsc_host, "OpenSshRunner", lambda target, pw: FakeSsh(target, pw))
    monkeypatch.setattr(blsc_host.time, "sleep", lambda s: None)
    wheel = tmp_path / "dist" / "chamber_framework-0.1.0-py3-none-any.whl"
    wheel.parent.mkdir()
    wheel.write_bytes(b"whl")
    out = runner.invoke(
        app,
        ["run", str(TASK), "--env", "blsc", "--agent", "nop", "--jobs-dir", str(tmp_path / "j"),
         "--blsc-wheel", str(wheel)],
        env={
            "BLSC_ENDPOINT": server.endpoint, "BLSC_ACCESS_KEY": AK, "BLSC_SECRET_KEY": SK,
            "CHAMBER_BLSC_LEDGER": str(ledger.path),
        },
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    ssh = FakeSsh.instances[0]
    assert ssh.uploads[0] == (str(wheel.parent), "/opt/chamber-run/wheelhouse", (wheel.name,))
    assert any(c.endswith(f"/opt/chamber-run/wheelhouse/{wheel.name}") for c in ssh.commands)
    remote = next(c for c in ssh.commands if "/bin/chamber run " in c)
    assert "--blsc-wheel" not in remote and server.state.count("DeleteInstances") == 1
