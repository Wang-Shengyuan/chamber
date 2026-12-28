"""Offline AutoDL Pro wire, lifecycle, credential, cleanup and CLI tests."""

import json
import os
import shlex
import socket
import stat
import subprocess
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.cloud.autodl import (
    DEFAULT_BASE_IMAGE,
    GPU_SPEC_ALIASES,
    AutodlApiError,
    AutodlBalance,
    AutodlClient,
    AutodlCredentials,
    AutodlCredentialsError,
    AutodlError,
    AutodlGpuStock,
    AutodlLedger,
    AutodlSnapshot,
    AutodlTimeoutError,
    CleanupItem,
    build_pubkey_start_command,
    cleanup,
    parse_endpoint,
    resolve_gpu_spec,
)

TOKEN = "fake-autodl-token"
PASSWORD = "fake-root-password"
JUPYTER = "fake-jupyter-token"
PUBKEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFakeKey user@host"
DEV = "/api/v1/dev"
PRO = DEV + "/instance/pro"
BALANCE = {"assets": 12345, "accumulate": 3007, "voucher_balance": 12}
STOCK = [
    {"RTX 5090": {"total_gpu_num": 8, "idle_gpu_num": 3, "extra": 1}},
    {"H800": {"total_gpu_num": 2, "idle_gpu_num": 0}},
]
SNAPSHOT = {
    "region_sign": "region-a",
    "payg_price": 2567,
    "origin_pay_price": 3100,
    "snapshot_gpu_alias_name": "RTX 5090",
    "proxy_host": "ssh.example.test",
    "ssh_port": 31234,
    "ssh_command": "ssh -p 31234 root@ssh.example.test",
    "root_password": PASSWORD,
    "jupyter_token": JUPYTER,
    "usage_info": {"root_password": PASSWORD, "other": JUPYTER},
}
IMAGE = {
    "image_uuid": "image-a",
    "name": "saved",
    "status": "ready",
    "image_size": 100,
    "create_at": "2026-01-01",
}


def instance(uuid, name, state="running"):
    return {
        "instance_uuid": uuid,
        "instance_name": name,
        "status": state,
        "region_sign": "region-a",
        "snapshot_gpu_alias_name": "RTX 5090",
        "root_password": PASSWORD,
        "jupyter_token": JUPYTER,
    }


def assert_safe(text):
    for secret in (TOKEN, PASSWORD, JUPYTER, "root_password", "jupyter_token"):
        assert secret not in text


class FakeApi:
    def __init__(self):
        self.calls = []
        self.headers = []
        self.responses = deque()

    def reply(self, data=None, *, code="Success", msg="", status=200, request_id="req-1"):
        body = {"code": code, "data": data, "msg": msg, "request_id": request_id}
        self.responses.append((status, json.dumps(body).encode()))


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    """Ignore the real home, credentials and endpoints. Block even DNS for other hosts."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AUTODL_TOKEN", TOKEN)
    monkeypatch.setenv("AUTODL_ENDPOINT", "http://127.0.0.1:1")
    monkeypatch.setenv("CHAMBER_AUTODL_LEDGER", str(tmp_path / "active.json"))
    connect = socket.create_connection

    def local_only(address, *args, **kwargs):
        assert address[0] == "127.0.0.1", "only loopback HTTP is allowed"
        return connect(address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", local_only)


@pytest.fixture
def api(monkeypatch):
    fake = FakeApi()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle_request(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            fake.calls.append((self.command, self.path, json.loads(raw) if raw else None))
            fake.headers.append(self.headers)
            status, body = fake.responses.popleft() if fake.responses else (400, b"unexpected call")
            self.send_response(status)
            if status == 302:
                self.send_header("Location", "/unexpected-redirect")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET = handle_request

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("AUTODL_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield fake
        finally:
            server.shutdown()
            thread.join(timeout=5)


@pytest.fixture
def client(api):
    return AutodlClient(AutodlCredentials.load(), sleep=lambda _: None)


def cli(*args, exit_code=0):
    result = CliRunner().invoke(app, ["cloud", "autodl", *args])
    assert_safe(result.output)
    assert result.exit_code == exit_code, (result.output, result.exception)
    return result.output


# --------------------------------------------------------------------------- credentials


def test_credentials_precedence_and_redaction(tmp_path, monkeypatch):
    default = tmp_path / ".chamber" / "autodl.env"
    default.parent.mkdir()
    default.write_text("  # token\nexport AUTODL_TOKEN='from-home'\n")
    custom = tmp_path / "explicit.env"
    custom.write_text('OTHER=x\nAUTODL_TOKEN="from-file"\n')
    assert AutodlCredentials.load(custom).token == "from-file"
    credentials = AutodlCredentials.load()
    assert credentials.token == TOKEN
    for text in (repr(credentials), str(credentials), repr(AutodlClient(credentials))):
        assert "<redacted>" in text
        assert_safe(text)
    monkeypatch.delenv("AUTODL_TOKEN")
    assert AutodlCredentials.load().token == "from-home"
    custom.write_text("raw-value==\n")
    assert AutodlCredentials.load(custom).token == "raw-value=="
    custom.write_text(f"UNRELATED_KEY={TOKEN}\n")
    with pytest.raises(AutodlCredentialsError) as info:
        AutodlCredentials.load(custom)
    assert_safe(str(info.value))
    with pytest.raises(AutodlCredentialsError):
        AutodlCredentials.load(tmp_path / "missing")


@pytest.mark.parametrize("bad", ["", "a b", "bad\x00key", "bad\r\nHeader: value", "é"])
def test_malformed_credentials_cannot_reach_http(bad):
    with pytest.raises(AutodlCredentialsError):
        AutodlCredentials(bad)


def test_endpoint_scheme_and_loopback_only():
    assert parse_endpoint(None) == ("https", "api.autodl.com", 443)
    assert parse_endpoint("custom.example:8443") == ("https", "custom.example", 8443)
    assert parse_endpoint("http://127.0.0.1:9090/") == ("http", "127.0.0.1", 9090)
    assert parse_endpoint("http://[::1]") == ("http", "::1", 80)
    assert parse_endpoint("http://localhost") == ("http", "localhost", 80)
    for endpoint in (
        "http://api.autodl.com",
        "http://127.0.0.1.evil.test",
        "ftp://localhost",
        f"https://{TOKEN}@example.test",
        f"https://example.test?token={TOKEN}",
        f"https://example.test:{TOKEN}",
    ):
        with pytest.raises(ValueError) as info:
            parse_endpoint(endpoint)
        assert_safe(str(info.value))


# --------------------------------------------------------------------------- wire


def test_balance_stock_status_snapshot_wire_and_secrets(api, client):
    api.reply(BALANCE)
    api.reply(STOCK)
    api.reply("running")
    api.reply(SNAPSHOT)
    assert client.balance() == AutodlBalance(12.345, 3.007, 0.012)
    assert client.gpu_stock("region-a") == [
        AutodlGpuStock("RTX 5090", 8, 3),
        AutodlGpuStock("H800", 2, 0),
    ]
    uuid = "pro-a+b/c&x=?"
    assert client.status(uuid) == "running"
    snap = client.snapshot(uuid)
    query = "?instance_uuid=pro-a%2Bb%2Fc%26x%3D%3F"
    assert api.calls == [
        ("POST", DEV + "/wallet/balance", {}),
        ("POST", DEV + "/machine/region/gpu_stock", {"region_sign": "region-a"}),
        ("GET", PRO + "/status" + query, None),
        ("GET", PRO + "/snapshot" + query, None),
    ]
    for headers in api.headers:
        assert headers["Authorization"] == TOKEN
        assert headers["Content-Type"] == "application/json"
    for headers in api.headers[-2:]:
        assert "Content-Length" not in headers and "Transfer-Encoding" not in headers
    assert snap.instance_uuid == uuid and snap.region_sign == "region-a"
    assert (snap.payg_price_cny, snap.origin_pay_price_cny) == (2.567, 3.1)
    assert (snap.proxy_host, snap.ssh_port) == ("ssh.example.test", 31234)
    assert snap.ssh_command == SNAPSHOT["ssh_command"]
    assert_safe(repr(snap) + repr(vars(snap)) + json.dumps(snap.as_dict()))


def test_secrets_echoed_in_other_fields_never_reach_a_model_or_the_cli(api, client):
    unsafe = {
        **SNAPSHOT,
        "ssh_command": f"sshpass -p '{PASSWORD}' ssh root@example.test # {JUPYTER} {TOKEN}",
    }
    api.reply(unsafe)
    api.reply(unsafe)
    api.reply(unsafe, code="Denied", msg=f"denied {PASSWORD} {JUPYTER} {TOKEN}")
    snap = client.snapshot("pro-1")
    assert_safe(repr(snap) + repr(vars(snap)) + json.dumps(snap.as_dict()))
    cli("snapshot", "pro-1")
    assert "Denied" in cli("snapshot", "pro-1", exit_code=1)
    direct = AutodlSnapshot.parse("pro-1", {**SNAPSHOT, "ssh_command": f"sshpass -p {PASSWORD}"})
    assert_safe(repr(direct) + json.dumps(direct.as_dict()))
    api.reply({**SNAPSHOT, "proxy_host": {"other": PASSWORD}})
    assert "text field" in cli("snapshot", "pro-1", exit_code=1)


def test_create_resolution_and_exact_bodies(api, client):
    expected = {
        "5090": "5090-p",
        "5090-32g": "5090-p",
        "4090-48g": "v-48g",
        "vgpu-48g": "v-48g",
        "4090d": "4090D",
        "4080-32g": "v-32g-p",
        "4080s-32g": "v-32g-p",
        "3090-48g": "v-48g-350w",
        "pro6000": "pro6000-p",
        "pro6000-96g": "pro6000-p",
        "h800": "h800",
    }
    assert expected == GPU_SPEC_ALIASES
    for alias, spec in expected.items():
        assert resolve_gpu_spec(alias.upper()) == spec
    assert resolve_gpu_spec("MyExactId") == "MyExactId"
    api.reply("pro-1")
    api.reply("pro-2")
    assert client.create("5090") == "pro-1"
    assert DEFAULT_BASE_IMAGE == "base-image-l2t43iu6uk"
    assert api.calls[0] == (
        "POST",
        PRO + "/create",
        {
            "req_gpu_amount": 1,
            "expand_system_disk_by_gb": 0,
            "gpu_spec_uuid": "5090-p",
            "image_uuid": DEFAULT_BASE_IMAGE,
            "cuda_v_from": 120,
        },
    )
    custom = {
        "gpu_spec_uuid": "MyExactId",
        "req_gpu_amount": 2,
        "expand_system_disk_by_gb": 20,
        "image_uuid": "image-1",
        "cuda_v_from": 124,
        "data_center_list": ["region-a", "region-b"],
        "instance_name": "chamber-abc",
        "start_command": "echo ready",
    }
    assert client.create(**custom) == "pro-2"
    assert api.calls[1] == ("POST", PRO + "/create", custom)
    with pytest.raises(ValueError):
        client.create("5090", req_gpu_amount=0)
    with pytest.raises(ValueError):
        client.create("5090", req_gpu_amount=1.5)
    with pytest.raises(ValueError):
        client.create("5090", expand_system_disk_by_gb=-1)
    with pytest.raises(ValueError):
        client.create(" ")
    with pytest.raises(ValueError):
        client.create("5090", data_center_list="not-a-list")
    assert len(api.calls) == 2


def test_lifecycle_save_image_nfs_bodies(api, client):
    for data in [None, None, None, None, {"image_uuid": "img-1"}, None, None]:
        api.reply(data)
    client.power_on("pro-1")
    client.power_on("pro-1", start_command="echo hello")
    client.power_off("pro-1")
    client.release("pro-1")
    assert client.save_image("pro-1", "my image") == "img-1"
    client.mount_nfs("region-a", True)
    client.mount_nfs("region-a", False)
    base = {"instance_uuid": "pro-1"}
    assert api.calls == [
        ("POST", PRO + "/power_on", {**base, "payload": "gpu"}),
        ("POST", PRO + "/power_on", {**base, "payload": "gpu", "start_command": "echo hello"}),
        ("POST", PRO + "/power_off", base),
        ("POST", PRO + "/release", base),
        ("POST", PRO + "/image/save", {**base, "image_name": "my image"}),
        ("POST", DEV + "/exclusive_nfs/mount", {"data_center": "region-a", "mountable": 1}),
        ("POST", DEV + "/exclusive_nfs/mount", {"data_center": "region-a", "mountable": -1}),
    ]


def test_save_image_stop_first_waits_for_shutdown(api, client):
    api.reply("running")
    api.reply()
    api.reply("stopping")
    api.reply("shutdown")
    api.reply({"image_uuid": "img-stopped"})
    assert client.save_image("pro-1", "chamber-libero-v1", stop_first=True) == "img-stopped"
    base = {"instance_uuid": "pro-1"}
    assert api.calls == [
        ("GET", PRO + "/status?instance_uuid=pro-1", None),
        ("POST", PRO + "/power_off", base),
        ("GET", PRO + "/status?instance_uuid=pro-1", None),
        ("GET", PRO + "/status?instance_uuid=pro-1", None),
        ("POST", PRO + "/image/save", {**base, "image_name": "chamber-libero-v1"}),
    ]


def test_save_image_stop_first_rejects_released_instance(api, client):
    api.reply("released")
    with pytest.raises(AutodlApiError, match="already released"):
        client.save_image("pro-1", "chamber-libero-v1", stop_first=True)
    assert len(api.calls) == 1


def test_nfs_accepts_explicit_negative_one_without_inverting_it(api, client):
    api.reply()
    client.mount_nfs("region-a", -1)
    assert api.calls[0][2]["mountable"] == -1
    with pytest.raises(ValueError):
        client.mount_nfs("region-a", 2)
    assert len(api.calls) == 1


def test_paginated_instance_and_private_image_lists(api, client):
    for i in (1, 2):
        row = instance(f"pro-{i}", "chamber-repeated-name")
        api.reply({"list": [row], "result_total": 2, "max_page": 2})
    api.reply({"list": [IMAGE], "result_total": 2})
    api.reply({"list": [{**IMAGE, "image_uuid": "image-b"}], "result_total": 2})
    instances = client.list_instances(page_size=1)
    assert [i.instance_uuid for i in instances] == ["pro-1", "pro-2"]
    assert_safe(repr(instances))
    images = client.list_private_images(page_size=1)
    assert [i.image_uuid for i in images] == ["image-a", "image-b"]
    assert vars(images[0]) == IMAGE
    assert api.calls == [
        ("POST", PRO + suffix, {"page_index": index, "page_size": 1})
        for suffix in ("/list", "/image/private/list")
        for index in (1, 2)
    ]


@pytest.mark.parametrize("rows", [None, []])
def test_null_or_empty_pages_stop_immediately(api, client, rows):
    for _ in range(2):
        api.reply({"list": rows, "result_total": 0, "max_page": 0})
    assert client.list_instances() == client.list_private_images() == []
    assert len(api.calls) == 2


def test_errors_do_not_expose_tokens_payloads_or_response_bodies(api, client):
    command = "echo sensitive-script"
    api.reply(
        SNAPSHOT,
        code="InsufficientStock",
        msg=f"sold out: {TOKEN} {command}",
        request_id=TOKEN,
    )
    with pytest.raises(AutodlApiError, match="sold out") as info:
        client.create("5090", start_command=command)
    err = info.value
    assert err.code == "InsufficientStock" and err.action.endswith("/create")
    assert_safe(str(err) + repr(vars(err)))
    assert command not in str(err)
    api.responses.append((403, f"{TOKEN} {PASSWORD}".encode()))
    with pytest.raises(AutodlApiError, match="HTTP 403") as info:
        client.snapshot("pro-1")
    assert_safe(str(info.value))
    api.reply(code="RequestParameterIsWrong", msg=f"root_password={PASSWORD}")
    with pytest.raises(AutodlApiError, match="RequestParameterIsWrong") as info:
        client.status("pro-1")
    assert_safe(str(info.value))


@pytest.mark.parametrize("http_status", [302, 502])
def test_billable_requests_never_retry_or_follow_redirects(api, client, http_status):
    api.reply(code="ServerError", status=http_status)
    api.reply("would-be-a-second-instance")
    with pytest.raises(AutodlApiError, match=f"HTTP {http_status}"):
        client.create("5090")
    assert len(api.calls) == 1


def test_retry_only_reads_and_reject_bad_success_payloads(api, client):
    api.reply(status=503)
    api.reply(BALANCE)
    assert client.balance().assets_cny == 12.345
    assert len(api.calls) == 2
    api.reply(status=503)
    with pytest.raises(AutodlApiError, match="HTTP 503"):
        client.release("pro-1")
    assert len(api.calls) == 3
    for fn in (
        lambda: client.create("5090"),
        lambda: client.status("pro-1"),
        client.list_instances,
    ):
        api.reply(SNAPSHOT)
        with pytest.raises(AutodlApiError) as info:
            fn()
        assert_safe(str(info.value))


def test_network_failure_never_retries_create(api, client, monkeypatch):
    attempts = []

    def disconnect(*args, **kwargs):
        attempts.append(1)
        raise ConnectionResetError(TOKEN)

    monkeypatch.setattr(socket, "create_connection", disconnect)
    with pytest.raises(AutodlApiError, match="network error") as info:
        client.create("5090")
    assert_safe(str(info.value))
    assert len(attempts) == 1


# --------------------------------------------------------------------------- waits


def test_stop_and_release_observes_shutdown_before_release(api, client):
    for data in ("running", None, "stopping", "shutdown", None):
        api.reply(data)
    client.stop_and_release("pro-1", poll_s=0)
    status = ("GET", PRO + "/status?instance_uuid=pro-1", None)
    assert api.calls == [
        status,
        ("POST", PRO + "/power_off", {"instance_uuid": "pro-1"}),
        status,
        status,
        ("POST", PRO + "/release", {"instance_uuid": "pro-1"}),
    ]


@pytest.mark.parametrize(
    ("states", "actions"),
    [
        (["stopped", None], ["release"]),
        (["shutdown", None], ["release"]),
        (["released"], []),
        (["removing", "released"], []),
        (["running", None, "released"], ["power_off"]),
    ],
)
def test_stop_and_release_avoids_duplicate_mutations(api, client, states, actions):
    for state in states:
        api.reply(state)
    client.stop_and_release("pro-1", poll_s=0)
    assert [path for method, path, _ in api.calls if method == "POST"] == [
        f"{PRO}/{action}" for action in actions
    ]


def test_timeout_never_releases_a_running_instance(api, client):
    for data in ("running", None, "running", "stopping"):
        api.reply(data)
    client.clock = iter([0, 1, 2]).__next__
    with pytest.raises(AutodlTimeoutError, match="not stopped"):
        client.stop_and_release("pro-1", timeout_s=2, poll_s=0)
    assert not any(path.endswith("/release") for _, path, _ in api.calls)


def test_wait_running_transitions_terminal_state_and_timeout(api, client):
    for state in ("creating", "starting", "running", "released", "creating"):
        api.reply(state)
    assert client.wait_running("pro-1", poll_s=0) == "running"
    with pytest.raises(AutodlApiError, match="released"):
        client.wait_running("pro-1")
    with pytest.raises(AutodlTimeoutError, match="not running"):
        client.wait_running("pro-1", timeout_s=0)


# --------------------------------------------------------------------------- SSH key setup


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        "not a key",
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        'command="echo bad" ' + PUBKEY,
        PUBKEY + "\x00",
        PUBKEY + "\r",
        PUBKEY + "\n",
        PUBKEY + "\n" + PUBKEY,
    ],
)
def test_pubkey_rejects_options_private_keys_and_multiline_input(invalid):
    with pytest.raises(ValueError, match="OpenSSH public key"):
        build_pubkey_start_command(invalid)


def test_pubkey_shell_quoting_permissions_and_idempotence(tmp_path):
    key = PUBKEY + "'; touch injected; # $(touch substituted) `touch backtick`"
    command = build_pubkey_start_command(key, "printf '%s\\n' 'hello world' >> ran")
    assert shlex.quote(key) in command
    directory = tmp_path / ".ssh"
    directory.mkdir()
    keys = directory / "authorized_keys"
    keys.write_text("existing-key-without-newline")
    keys.chmod(0o644)
    local_command = command.replace("/root/.ssh", shlex.quote(str(directory)))
    assert "/root" not in local_command
    for _ in range(2):
        subprocess.run(
            ["/bin/sh", "-c", local_command],
            cwd=tmp_path,
            env={"PATH": "/bin:/usr/bin"},
            check=True,
        )
    assert keys.read_text() == f"existing-key-without-newline\n{key}\n"
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(keys.stat().st_mode) == 0o600
    assert (tmp_path / "ran").read_text() == "hello world\n" * 2
    assert not any((tmp_path / f).exists() for f in ("injected", "substituted", "backtick"))


# --------------------------------------------------------------------------- ledger


def test_ledger_private_concurrent_and_keyed_by_uuid(tmp_path, monkeypatch):
    ledger = AutodlLedger()
    assert ledger.path == tmp_path / "active.json"
    monkeypatch.delenv("CHAMBER_AUTODL_LEDGER")
    assert AutodlLedger().path == tmp_path / ".chamber" / "autodl_active.json"

    def record(i):
        AutodlLedger(ledger.path).upsert("chamber-same", instance_uuid=f"pro-{i}")

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(record, range(12)))
    ledger.upsert("chamber-renamed", instance_uuid="pro-7")
    assert len(ledger.entries()) == 12
    assert ledger.entries()[-1] == {"alias": "chamber-renamed", "instance_uuid": "pro-7"}
    assert stat.S_IMODE(ledger.path.stat().st_mode) == 0o600
    ledger.remove("pro-2")
    assert {e["instance_uuid"] for e in ledger.entries()} == {f"pro-{i}" for i in range(12)} - {
        "pro-2"
    }
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(AutodlError):
        ledger.upsert("unrelated", instance_uuid="pro-1")


def test_failed_ledger_replace_preserves_previous_file(tmp_path, monkeypatch):
    ledger = AutodlLedger()
    ledger.upsert("chamber-1", instance_uuid="pro-1")
    previous = ledger.path.read_bytes()

    def broken_replace(src, dst):
        assert Path(dst) == ledger.path
        assert stat.S_IMODE(Path(src).stat().st_mode) == 0o600
        raise OSError("simulated interrupted update")

    monkeypatch.setattr(os, "replace", broken_replace)
    with pytest.raises(AutodlError, match="ledger"):
        ledger.remove("pro-1")
    assert ledger.path.read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))


def test_unsafe_cleanup_item_cannot_release_an_unrelated_instance(api, client):
    item = CleanupItem("personal", "pro-other", "running", "api")
    cleanup(client, AutodlLedger(), [item])
    assert item.error and "refusing" in item.error
    assert not api.calls


# --------------------------------------------------------------------------- CLI


def test_cli_specs_and_missing_credentials_are_offline(api, monkeypatch):
    monkeypatch.delenv("AUTODL_TOKEN")
    specs = cli("specs")
    assert "5090\t5090-p" in specs and DEFAULT_BASE_IMAGE in specs
    assert "AUTODL_TOKEN" in cli("balance", exit_code=1)
    assert not api.calls


def test_cli_read_commands_and_explicit_credential(api, tmp_path):
    credentials = tmp_path / "custom.env"
    credentials.write_text("export AUTODL_TOKEN='file-token'\n")
    api.reply(BALANCE)
    api.reply(STOCK)
    api.reply({"list": [IMAGE]})
    api.reply(SNAPSHOT)
    balance = cli("balance", "--credentials-file", str(credentials))
    assert "12.345 CNY" in balance and "file-token" not in balance
    assert api.headers[0]["Authorization"] == "file-token"
    assert "RTX 5090\tidle=3\ttotal=8" in cli("stock", "--region", "region-a")
    assert "image-a\tsaved\tready" in cli("images")
    snapshot = json.loads(cli("snapshot", "pro-1"))
    assert snapshot["ssh_port"] == 31234 and snapshot["payg_price_cny"] == 2.567


def test_cli_create_records_before_wait_and_injects_default_key(api, tmp_path, monkeypatch):
    key = tmp_path / ".ssh" / "id_ed25519.pub"
    key.parent.mkdir()
    key.write_bytes((PUBKEY + "\r\n").encode())
    api.reply("pro-1")
    api.reply("running")
    api.reply(SNAPSHOT)
    ledger = AutodlLedger()
    original = AutodlClient.status

    def check_ledger(self, uuid):
        assert ledger.entries() == [{"alias": "chamber-run", "instance_uuid": "pro-1"}]
        return original(self, uuid)

    monkeypatch.setattr(AutodlClient, "status", check_ledger)
    out = cli(
        "create", "--model", "4090d", "--gpus", "2", "--disk-gb", "20", "--cuda-v-from", "124",
        "--image", "private", "--region", "a", "--region", "b", "--name", "run",
        "--start-command", "echo ready", "--wait",
    )  # fmt: skip
    assert "created\tpro-1\tchamber-run" in out and "ssh.example.test:31234" in out
    assert api.calls[0] == (
        "POST",
        PRO + "/create",
        {
            "gpu_spec_uuid": "4090D",
            "req_gpu_amount": 2,
            "image_uuid": "private",
            "expand_system_disk_by_gb": 20,
            "cuda_v_from": 124,
            "data_center_list": ["a", "b"],
            "instance_name": "chamber-run",
            "start_command": build_pubkey_start_command(PUBKEY, "echo ready"),
        },
    )
    assert_safe(ledger.path.read_text())
    assert PUBKEY not in out + ledger.path.read_text()
    assert "echo ready" not in out + ledger.path.read_text()


def test_cli_create_custom_key_opt_out_and_no_duplicate_prefix(api, tmp_path):
    key = tmp_path / "custom.pub"
    key.write_text(PUBKEY + "\n")
    api.reply("pro-1")
    api.reply("pro-2")
    api.reply("pro-3")
    cli("create", "--name", "chamber-first", "--pubkey-file", str(key))
    assert api.calls[0][2]["start_command"] == build_pubkey_start_command(PUBKEY)
    assert api.calls[0][2]["instance_name"] == "chamber-first"
    cli("create")
    assert "start_command" not in api.calls[1][2]
    assert api.calls[1][2]["instance_name"].startswith("chamber-")
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh" / "id_ed25519.pub").write_text(PUBKEY)
    cli("create", "--no-pubkey", "--start-command", "echo ok")
    assert api.calls[2][2]["start_command"] == "echo ok"
    assert len(api.calls) == 3 and len(AutodlLedger().entries()) == 3


def test_command_substring_cannot_change_a_created_instance_uuid(api):
    api.reply("pro-valid-id")
    assert "pro-valid-id" in cli("create", "--no-pubkey", "--start-command", "id")
    assert AutodlLedger().entries()[0]["instance_uuid"] == "pro-valid-id"


def test_cli_create_invalid_key_or_ledger_fails_before_billing(api, tmp_path):
    key = tmp_path / "bad.pub"
    assert "cannot read" in cli("create", "--pubkey-file", str(key), exit_code=1)
    key.write_text(f"{PUBKEY}\n{PASSWORD}\n")
    assert "single-line" in cli("create", "--pubkey-file", str(key), exit_code=1)
    assert "mutually exclusive" in cli(
        "create", "--pubkey-file", str(key), "--no-pubkey", exit_code=1
    )
    AutodlLedger().path.write_text(f"not JSON {TOKEN}")
    assert "ledger" in cli("create", "--no-pubkey", exit_code=1)
    assert not api.calls


def test_cli_lost_response_or_failed_wait_provides_recovery_information(api):
    api.reply(code="Unknown", status=502, msg=TOKEN)
    out = cli("create", "--name", "lost", exit_code=1)
    assert "chamber-lost" in out and "before retrying" in out
    assert len(api.calls) == 1 and AutodlLedger().entries() == []
    api.reply("pro-1")
    api.reply("shutdown")
    out = cli("create", "--wait", exit_code=1)
    assert "pro-1" in out and "shutdown" in out
    assert AutodlLedger().entries()[0]["instance_uuid"] == "pro-1"


def test_cli_ledger_write_failure_after_create_still_prints_uuid(api, monkeypatch):
    def fail_write(self, entries):
        raise OSError(28, "no space")

    api.reply("pro-paid")
    monkeypatch.setattr(AutodlLedger, "_write", fail_write)
    out = cli("create", "--wait", exit_code=1)
    assert "chamber cloud autodl release pro-paid" in out
    assert len(api.calls) == 1


def test_cli_power_save_and_release_removes_only_matching_uuid(api):
    ledger = AutodlLedger()
    for uuid in ("pro-1", "pro-2"):
        ledger.upsert("chamber-test", instance_uuid=uuid)
    for data in [None, None, {"image_uuid": "img-a"}, "running", None, "shutdown", None]:
        api.reply(data)
    cli("power-on", "pro-1", "--start-command", "echo ready")
    cli("power-off", "pro-1")
    assert "img-a" in cli("save-image", "pro-1", "--name", "image")
    assert len(ledger.entries()) == 2
    assert "released\tpro-1" in cli("release", "pro-1")
    assert [e["instance_uuid"] for e in ledger.entries()] == ["pro-2"]
    assert api.calls[0][2]["start_command"] == "echo ready"
    assert api.calls[2][2]["image_name"] == "image"
    assert api.calls[-1] == ("POST", PRO + "/release", {"instance_uuid": "pro-1"})


def test_cli_list_and_cleanup_dry_run_then_apply(api):
    ledger = AutodlLedger()
    ledger.upsert("chamber-mine", instance_uuid="pro-1")
    ledger.upsert("chamber-stale", instance_uuid="pro-missing")
    ledger.upsert("chamber-gone", instance_uuid="pro-gone")
    ledger.upsert("chamber-renamed", instance_uuid="pro-renamed")
    rows = [
        instance("pro-1", "chamber-mine"),
        instance("pro-2", "chamber-elsewhere", "shutdown"),
        instance("pro-other", "personal"),
        instance("pro-renamed", "renamed-by-user"),
        instance("pro-gone", "chamber-gone", "released"),
    ]
    for _ in range(4):
        api.reply({"list": rows})
    mine = cli("list")
    assert "[chamber][ledger]\tpro-1" in mine and "personal" not in mine
    assert "[other]\tpro-other" in cli("list", "--all")
    before = ledger.path.read_bytes()
    preview = cli("cleanup")
    assert "RELEASE\tpro-1" in preview and "RELEASE\tpro-2" in preview
    assert "forget\tpro-missing" in preview and "forget\tpro-gone" in preview
    assert "dry run" in preview and "pro-other" not in preview and "pro-renamed" not in preview
    assert ledger.path.read_bytes() == before
    assert all(path == PRO + "/list" for _, path, _ in api.calls)

    for data in ["running", None, "shutdown", None, "shutdown", None]:
        api.reply(data)
    done = cli("cleanup", "--yes")
    assert "released\tpro-1" in done and "released\tpro-2" in done
    assert [body["instance_uuid"] for _, path, body in api.calls if path == PRO + "/release"] == [
        "pro-1",
        "pro-2",
    ]
    assert ledger.entries() == [{"alias": "chamber-renamed", "instance_uuid": "pro-renamed"}]


def test_cli_ledger_only_keeps_failures_and_continues_with_other_instances(api):
    ledger = AutodlLedger()
    rows = []
    for uuid in ("pro-fail", "pro-ok", "pro-elsewhere"):
        rows.append(instance(uuid, "chamber-same-name", "shutdown"))
        if uuid != "pro-elsewhere":
            ledger.upsert("chamber-same-name", instance_uuid=uuid)
    api.reply({"list": rows})
    api.reply("shutdown")
    api.reply(code="Busy", msg="try later")
    api.reply("shutdown")
    api.reply()
    out = cli("cleanup", "--yes", "--ledger-only", exit_code=1)
    assert "pro-elsewhere" not in out and "failed: pro-fail" in out and "released\tpro-ok" in out
    assert [e["instance_uuid"] for e in ledger.entries()] == ["pro-fail"]
    assert len(api.calls) == 5


def test_bad_list_or_failed_release_never_discards_entry(api):
    ledger = AutodlLedger()
    ledger.upsert("chamber-a", instance_uuid="pro-1")
    api.reply({"list": "unparseable"})
    assert "expected a list" in cli("cleanup", "--yes", exit_code=1)
    api.reply("shutdown")
    api.reply(code="NotStopped", msg="busy")
    assert "NotStopped" in cli("release", "pro-1", exit_code=1)
    assert ledger.entries() == [{"alias": "chamber-a", "instance_uuid": "pro-1"}]


def test_successful_release_reports_a_subsequent_local_ledger_failure(api):
    AutodlLedger().path.write_text("invalid")
    api.reply("stopped")
    api.reply()
    out = cli("release", "pro-1", exit_code=1)
    assert "released pro-1" in out and "ledger" in out
    assert len(api.calls) == 2


def test_incomplete_list_never_becomes_a_destructive_cleanup(api):
    ledger = AutodlLedger()
    ledger.upsert("chamber-missing", instance_uuid="pro-missing")
    api.reply({"list": [instance("pro-1", "chamber-found")], "max_page": 2, "result_total": 2})
    api.reply({"list": None, "max_page": 2, "result_total": 2})
    assert "incomplete" in cli("cleanup", "--yes", exit_code=1)
    assert len(api.calls) == 2
    assert ledger.entries() == [{"alias": "chamber-missing", "instance_uuid": "pro-missing"}]
