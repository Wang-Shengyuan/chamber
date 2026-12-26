"""`BlscAckcsHost` (`--env blsc-ackcs`) and `chamber cloud ackcs`, fully offline.

A loopback fake of the ACKCS / ACK OpenAPI (signatures verified with the
independent reference signer from `blsc_fake`) plus a fake `SshRunner`: no
network, no SSH, no container, 0.00 CNY.
"""

import json
import os
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.cloud import blsc_ackcs
from chamber.cloud.blsc import BlscClient, BlscCredentials
from chamber.cloud.blsc_ackcs import (
    RECORD_FILE,
    AckcsClient,
    AckcsError,
    AckcsLedger,
    BlscAckcsConfig,
    BlscAckcsHost,
    CreateServicesSpec,
    guard_create_body,
    parse_ssh_url,
    password_candidates,
)
from chamber.cloud.blsc_host import BlscPriceCapError, SshResult
from tests.unit.blsc_fake import AK, SK, reference_signature

REPO = Path(__file__).resolve().parents[2]
TASK = REPO / "examples" / "dummy-reach"
SSH_PASSWORD = "Real1@Pass2word"
SSH_PASSWORD_HEX = SSH_PASSWORD.encode().hex()
FORWARDED_SECRET = "sk-forwarded-model-key-123456"
JOB = "2026-12-20__04-35-58"
runner = CliRunner()

SERVICE_TYPES = [
    {"zone": {"zoneCode": "cn-zhongwei-ec"}, "serviceModel": "vgpu.split10.rtx5090.xeon6530.xlarge",
     "serviceType": "rtx5090-pcie", "serviceCpus": 4, "serviceMemory": 16, "serviceGpus": 0.1,
     "serviceGpumem": 3.2},
    {"zone": {"zoneCode": "cn-zhongwei-ec"}, "serviceModel": "vgpu.split4.rtx5090.xeon6530.2xlarge",
     "serviceType": "rtx5090-pcie", "serviceCpus": 8, "serviceMemory": 32, "serviceGpus": 0.25,
     "serviceGpumem": 8},
    {"zone": {"zoneCode": "cn-zhongwei-ec"}, "serviceModel": "vgpu.split2.rtx5090.xeon6530.4xlarge",
     "serviceType": "rtx5090-pcie", "serviceCpus": 8, "serviceMemory": 48, "serviceGpus": 0.5,
     "serviceGpumem": 16},
    {"zone": {"zoneCode": "cn-zhongwei-ec"}, "serviceModel": "gpu.rtx5090.xeon6530.8xlarge",
     "serviceType": "rtx5090-pcie", "serviceCpus": 16, "serviceMemory": 96, "serviceGpus": 1,
     "serviceGpumem": 32},
    {"zone": {"zoneCode": "cn-zhongwei-ec"}, "serviceModel": "cpu.xeon.large",
     "serviceType": "cpu", "serviceCpus": 2, "serviceMemory": 4, "serviceGpus": 0},
    {"zone": {"zoneCode": "cn-zhongwei-bc"}, "serviceModel": "vgpu.split10.rtx4090.xlarge",
     "serviceType": "rtx4090-pcie", "serviceCpus": 4, "serviceMemory": 16, "serviceGpus": 0.1,
     "serviceGpumem": 2.4},
]  # fmt: skip
IMAGES = {
    "cn-zhongwei-ec": [
        {"imageUuid": "img-centos", "imageName": "CentOS 7 CUDA", "imageOs": "CentOS",
         "vhostType": "rtx5090-pcie"},
        {"imageUuid": "img-pt-5090", "imageName": "PyTorch-25.01-py3", "imageOs": "Ubuntu 24.04",
         "vhostType": "rtx5090-pcie,rtx5090d-pcie"},
        {"imageUuid": "img-pt-4090", "imageName": "PyTorch-24.01-py3", "imageOs": "Ubuntu 22.04",
         "vhostType": "rtx4090-pcie,rtx4090d-pcie"},
    ],
    "cn-zhongwei-bc": [
        {"imageUuid": "img-bc-pt", "imageName": "PyTorch-24.01-py3", "imageOs": "Ubuntu 22.04",
         "vhostType": "rtx4090-pcie,rtx4090d-pcie"},
    ],
}  # fmt: skip


class FakeAckcs:
    """ACKCS state machine behind the fake HTTP server (calls keyed by service/action)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.raw_bodies: list[str] = []
        self.prices = {
            "vgpu.split10.rtx5090.xeon6530.xlarge": 0.30,
            "vgpu.split4.rtx5090.xeon6530.2xlarge": 0.75,
            "vgpu.split2.rtx5090.xeon6530.4xlarge": 1.5,
            "gpu.rtx5090.xeon6530.8xlarge": 3.0,
            "vgpu.split10.rtx4090.xlarge": 0.45,
        }
        self.cash_balance: float | None = 100.0
        self.stock_http_500 = True  # live BLSC: "获取资源售罄失败"
        self.sold_out: dict[str, str] = {}
        self.services: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.jobs_vanish = False
        self.create_then_fail = False
        self.delete_never_finishes = False
        self.ssh_password = SSH_PASSWORD_HEX
        self.custom_images: dict[str, dict[str, Any]] = {
            "img-custom-1": {
                "imageUuid": "img-custom-1", "imageName": "chamber-warm", "imageType": "private",
                "imageOs": "Ubuntu 24.04", "imageVersion": "1", "imageArch": "x86_64",
                "imageDesc": "warm uv cache", "minDiskSize": 50, "vhostType": "rtx5090-pcie",
                "platformName": "PyTorch", "platformVersion": "25.01",
                "zone": {"zoneCode": "cn-zhongwei-ec"},
            }
        }  # fmt: skip
        self._n = 0

    def actions(self) -> list[str]:
        return [a for _, a, _ in self.calls]

    def count(self, action: str) -> int:
        return self.actions().count(action)

    def _next(self, prefix: str) -> str:
        self._n += 1
        return f"{prefix}-{self._n}"

    def handle(self, service: str, action: str, body: dict[str, Any]):
        with self.lock:
            self.calls.append((service, action, body))
            if action == "DescribeACKAvailableResources" and self.stock_http_500:
                return 500, {"code": 500, "message": "获取资源售罄失败"}
            handler = getattr(self, f"_{service}__{action}", None)
            if handler is None:
                return 200, {"code": 404, "message": f"no fake for {service}/{action}"}
            data = handler(body)
            if action == "CreateServices" and self.create_then_fail:
                return 500, {"code": 500, "message": "gateway timeout"}
            return 200, {"code": 200, "message": "success", "data": data}

    def _ack_product__DescribeACKServiceTypes(self, body):
        zone = body.get("zoneCode")
        return [t for t in SERVICE_TYPES if not zone or t["zone"]["zoneCode"] == zone]

    def _ack_product__DescribeACKAvailableResources(self, body):
        return [
            {**m, "soldOut": self.sold_out.get(m["serviceModel"], "false")}
            for m in body["serviceModels"]
        ]

    def _ack_product__DescribeACKPublicImages(self, body):
        zone = body["zoneCode"]
        return [{**i, "zone": {"zoneCode": zone}} for i in IMAGES.get(zone, [])]

    def _ackcs__InquiryPriceCreateServices(self, body):
        return {"originPrice": self.prices[body["serviceModel"]], "cashBalance": self.cash_balance}

    def _ackcs__CreateServices(self, body):
        uuid = self._next("ackcs")
        job = self._next("job")
        self.services[uuid] = {
            "uuid": uuid, "alias": body["aliasName"], "zoneCode": body["zoneCode"],
            "status": "Creating", "billingType": body["billingType"],
            "model": body["serviceModel"],
        }  # fmt: skip
        self.jobs[job] = {"uuid": uuid, "polls": 0}
        return [{"jobUuid": job, "resourceUuid": uuid, "type": "CreateServices", "done": False}]

    def _ack_job__DescribeJobs(self, body):
        job = self.jobs.get(body.get("jobUuid"))
        if job is None:
            return []
        job["polls"] += 1
        if job["uuid"] in self.services:
            self.services[job["uuid"]]["status"] = "Running"
        if self.jobs_vanish:
            return []
        return [
            {"jobUuid": body["jobUuid"], "resourceUuid": job["uuid"], "type": "CreateServices",
             "progress": 100, "done": True, "success": True}
        ]  # fmt: skip

    def _ackcs__DescribeServices(self, body):
        rows = [
            {
                "serviceUuid": s["uuid"], "aliasName": s["alias"], "serviceStatus": s["status"],
                "zone": {"zoneCode": s["zoneCode"]}, "billingType": s["billingType"],
                "instanceType": {"serviceModel": s["model"]}, "createdTime": "2026-12-20 04:00",
            }
            for s in self.services.values()
            if (not body.get("zoneCode") or s["zoneCode"] == body["zoneCode"])
            and (not body.get("serviceUuid") or s["uuid"] == body["serviceUuid"])
            and (not body.get("aliasName") or s["alias"] == body["aliasName"])
        ]  # fmt: skip
        return {"pageNum": body.get("pageNum", 1), "total": len(rows), "rows": rows}

    def _ackcs__DescribeServicesSSH(self, body):
        return {
            "sshes": [
                {"serviceUuid": u, "url": f"root@{u}@ssh.zw1.paratera.com:2222",
                 "password": self.ssh_password, "failReason": None}
                for u in body["serviceUuids"]
                if u in self.services
            ]
        }  # fmt: skip

    def _ackci__CreateImages(self, body):
        uuid = self._next("img")
        job = self._next("job")
        self.custom_images[uuid] = {
            "imageUuid": uuid, "imageName": body["aliasName"], "imageDesc": body["imageDesc"],
            "imageType": "private", "zone": {"zoneCode": body["zoneCode"]},
        }  # fmt: skip
        self.jobs[job] = {"uuid": uuid, "polls": 0}
        return [{"jobUuid": job, "resourceUuid": uuid, "type": "CreateImages", "done": False}]

    def _ackci__DescribeImages(self, body):
        rows = [
            i
            for i in self.custom_images.values()
            if i["zone"]["zoneCode"] == body["zoneCode"]
            and (not body.get("imageUuid") or i["imageUuid"] == body["imageUuid"])
            and (not body.get("aliasName") or i["imageName"] == body["aliasName"])
        ]
        return {"pageNum": body.get("pageNum", 1), "total": len(rows), "list": rows}

    def _ackci__DeleteImages(self, body):
        for uuid in body["imageUuids"]:
            self.custom_images.pop(uuid, None)
        return None

    def _ackcs__DeleteServices(self, body):
        for uuid in body["serviceUuids"]:
            if uuid in self.services:
                if self.delete_never_finishes:
                    self.services[uuid]["status"] = "Running"
                else:
                    del self.services[uuid]
        return [{"jobUuid": self._next("job"), "done": False}]


class FakeAckcsServer:
    def __init__(self) -> None:
        self.state = FakeAckcs()
        self.bad_signatures = 0
        state, server = self.state, self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
                _, _, _, service, action = self.path.split("/")
                expected = reference_signature(
                    SK, AK, service, self.path, self.headers["Host"],
                    self.headers["Content-Type"], raw,
                )  # fmt: skip
                state.raw_bodies.append(raw)
                if self.headers.get("X-AIC-Signature") != expected:
                    server.bad_signatures += 1
                    status, payload = 200, {"code": 401, "message": "signature mismatch"}
                else:
                    status, payload = state.handle(service, action, json.loads(raw or "{}"))
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.endpoint = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class FakeSsh:
    """Accepts only `accept` as password; records commands / uploads; fakes the job pull."""

    instances: list["FakeSsh"] = []

    def __init__(self, target, password, *, accept=SSH_PASSWORD, remote_exit=0, fail_on=None,
                 on_run=None, outputs=None):  # fmt: skip
        self.target, self.password, self.accept = target, password, accept
        self.commands: list[str] = []
        self.inputs: list[bytes] = []
        self.uploads: list[tuple[str, str, tuple | None]] = []
        self.downloads: list[str] = []
        self.remote_exit, self.fail_on, self.on_run = remote_exit, fail_on, on_run
        self.outputs: dict[str, str] = outputs or {}  # command substring -> stdout
        self.closed = False
        FakeSsh.instances.append(self)

    def run(self, command, *, input=None, timeout=None, on_line=None):
        if self.password != self.accept:
            return SshResult(255, "", "Permission denied (password)")
        self.commands.append(command)
        if input is not None:
            self.inputs.append(input)
        if self.on_run:
            self.on_run(command)
        if self.fail_on and self.fail_on in command:
            raise RuntimeError(f"boom while running {self.fail_on}")
        out = blsc_ackcs.SANDBOX_UID_OK if "--reuid" in command else "ok"
        out = next((v for k, v in self.outputs.items() if k in command), out)
        if on_line:
            on_line(out)
        if "/bin/chamber run " in command:
            return SshResult(self.remote_exit, "done")
        return SshResult(0, out)

    def upload(self, local_dir, remote_dir, *, include=None):
        self.uploads.append((str(local_dir), remote_dir, tuple(include) if include else None))

    def download(self, remote_dir, local_parent):
        job = Path(local_parent) / remote_dir.rstrip("/").rsplit("/", 1)[1]
        (job / "trial-1" / "verifier").mkdir(parents=True, exist_ok=True)
        (job / "trial-1" / "verifier" / "reward.json").write_text('{"reward": 1.0}')
        self.downloads.append(remote_dir)
        return True

    def close(self):
        self.closed = True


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
def _reset_fake_ssh():
    FakeSsh.instances.clear()
    yield
    FakeSsh.instances.clear()


def _client(server) -> BlscClient:
    return BlscClient(BlscCredentials(AK, SK), endpoint=server.endpoint, sleep=lambda s: None)


def make_host(server, ledger, tmp_path, *, ssh_kwargs=None, logs=None, **config):
    cfg = BlscAckcsConfig(poll_s=0, chamber_source=REPO, **config)
    return BlscAckcsHost(
        _client(server),
        cfg,
        job_name=JOB,
        jobs_dir=tmp_path / "jobs",
        ssh_factory=lambda target, pw: FakeSsh(target, pw, **(ssh_kwargs or {})),
        ledger=ledger,
        log=(logs if logs is not None else []).append,
        environ={"OPENAI_API_KEY": FORWARDED_SECRET},
        sleep=lambda s: None,
    )


def assert_no_secrets(text: str) -> None:
    for secret in (AK, SK, SSH_PASSWORD, SSH_PASSWORD_HEX, FORWARDED_SECRET):
        assert secret not in text, secret


def _remote_run(ssh: FakeSsh) -> str:
    return next(c for c in ssh.commands if "/bin/chamber run " in c)


# --------------------------------------------------------------------------- parsing / guards


def test_ssh_url_with_at_in_user_splits_at_the_last_at() -> None:
    t = parse_ssh_url("root@ackcs-14o6sp1nqnt8f6du@ssh.zw1.paratera.com:2222")
    assert (t.user, t.host, t.port) == ("root@ackcs-14o6sp1nqnt8f6du", "ssh.zw1.paratera.com", 2222)
    t = parse_ssh_url("ssh -p 31022 root@1.2.3.4")
    assert (t.user, t.host, t.port) == ("root", "1.2.3.4", 31022)
    t = parse_ssh_url("ssh://u@h.example:2200")
    assert (t.user, t.host, t.port) == ("u", "h.example", 2200)
    t = parse_ssh_url("h.example:2201")
    assert (t.user, t.host, t.port) == ("root", "h.example", 2201)
    with pytest.raises(AckcsError):
        parse_ssh_url("")


def test_password_candidates_try_hex_decoded_first() -> None:
    assert password_candidates(SSH_PASSWORD_HEX) == [SSH_PASSWORD, SSH_PASSWORD_HEX]
    assert password_candidates(SSH_PASSWORD) == [SSH_PASSWORD]
    assert password_candidates("deadbeef00") == ["deadbeef00"]  # not printable when decoded


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"billing_type": "PrePaid"}, "only creates PostPaid"),
        ({"billing_type": "Weird"}, "unknown billingType"),
        ({"auto_continue": True}, "autoContinue"),
        ({"count": 2}, "count != 1"),
        ({"alias": "someone-else"}, "prefix"),
    ],
)
def test_create_guard_refuses_unsafe_bodies_without_calling_the_api(server, change, match) -> None:
    spec = CreateServicesSpec(
        **{"zone_code": "cn-zhongwei-ec", "service_model": "m", "image_uuid": "i",
           "alias": "chamber-x-abc123", **change}
    )  # fmt: skip
    with pytest.raises(ValueError, match=match):
        AckcsClient(_client(server)).create_service(spec)
    assert server.state.calls == []
    guard_create_body(CreateServicesSpec("z", "m", "i", "chamber-ok").body())


# --------------------------------------------------------------------------- plan


def test_dry_run_discovers_ackcs_zones_and_creates_nothing(server, ledger, tmp_path) -> None:
    logs: list[str] = []
    result = make_host(server, ledger, tmp_path, dry_run=True, logs=logs).run([TASK])
    assert result.dry_run and result.exit_code is None
    plan = result.plan.as_dict()
    assert plan["zone_code"] == "cn-zhongwei-ec"
    assert plan["service_model"] == "vgpu.split10.rtx5090.xeon6530.xlarge"
    assert plan["gpus"] == 0.1 and plan["image_uuid"] == "img-pt-5090"
    assert plan["billing_type"] == "PostPaid" and plan["hourly_price_cny"] == 0.30
    assert plan["max_cost_cny"] == 0.15  # 30 minutes
    assert plan["sold_out"] is None  # the stock check failed (HTTP 500) and only warned
    assert {q["service_model"] for q in plan["quoted"]} == {
        "vgpu.split10.rtx5090.xeon6530.xlarge", "vgpu.split10.rtx4090.xlarge",
    }  # fmt: skip
    st = server.state
    assert st.calls[0][:3] == ("ack_product", "DescribeACKServiceTypes", {})
    assert "DescribeZones" not in st.actions()
    assert st.count("DescribeACKAvailableResources") == 2  # once per zone, never retried
    assert st.count("CreateServices") == 0 and server.bad_signatures == 0
    assert any("stock check unavailable" in line for line in logs)
    assert ledger.entries() == [] and FakeSsh.instances == []
    assert not (tmp_path / "jobs").exists()


def test_model_gpus_and_exact_model_selection(server, ledger, tmp_path) -> None:
    p = make_host(server, ledger, tmp_path, model="4090").plan()
    assert (p.spec.zone_code, p.spec.service_model) == (
        "cn-zhongwei-bc",
        "vgpu.split10.rtx4090.xlarge",
    )
    assert p.image.image_uuid == "img-bc-pt"
    p = make_host(server, ledger, tmp_path, model="5090", gpus=0.2).plan()  # next size up
    assert p.spec.service_model == "vgpu.split4.rtx5090.xeon6530.2xlarge"
    p = make_host(server, ledger, tmp_path, model="gpu.rtx5090.xeon6530.8xlarge").plan()
    assert p.service_type.gpus == 1
    p = make_host(server, ledger, tmp_path, zone="cn-zhongwei-ec", image="PyTorch-24").plan()
    assert p.image.image_uuid == "img-pt-4090"  # an explicit --ackcs-image wins
    with pytest.raises(AckcsError, match="no ACKCS GPU service type"):
        make_host(server, ledger, tmp_path, model="h100").plan()


def test_sold_out_types_are_skipped_when_stock_answers(server, ledger, tmp_path) -> None:
    server.state.stock_http_500 = False
    server.state.sold_out = {"vgpu.split10.rtx5090.xeon6530.xlarge": "true"}
    plan = make_host(server, ledger, tmp_path).plan()
    assert plan.spec.service_model == "vgpu.split10.rtx4090.xlarge" and plan.sold_out is False


def test_price_cap_and_balance_fail_before_create(server, ledger, tmp_path) -> None:
    with pytest.raises(BlscPriceCapError, match="above --ackcs-max-hourly-cny 0.20"):
        make_host(server, ledger, tmp_path, max_hourly_cny=0.2).run([TASK])
    server.state.cash_balance = 0.01
    with pytest.raises(AckcsError, match="balance"):
        make_host(server, ledger, tmp_path).run([TASK])
    assert server.state.count("CreateServices") == 0 and server.state.count("DeleteServices") == 0
    assert ledger.entries() == [] and not (tmp_path / "jobs").exists()


# --------------------------------------------------------------------------- lifecycle


def test_full_lifecycle_runs_bwrap_in_the_container_and_deletes(server, ledger, tmp_path) -> None:
    seen_ledger: list[list[dict]] = []
    logs: list[str] = []
    host = make_host(
        server, ledger, tmp_path, logs=logs, forward_env=("OPENAI_API_KEY",),
        ssh_kwargs={"on_run": lambda cmd: seen_ledger.append(ledger.entries())},
    )  # fmt: skip
    result = host.run([TASK], ["--agent", "oracle", "-k", "2"], n_concurrent=2)
    assert result.exit_code == 0 and result.pulled

    st = server.state
    acts = st.actions()
    assert acts.count("CreateServices") == 1 and acts.count("DeleteServices") == 1
    assert acts.index("InquiryPriceCreateServices") < acts.index("CreateServices")
    assert acts.index("CreateServices") < acts.index("DeleteServices")
    assert ("ack_job", "DescribeJobs") in {(s, a) for s, a, _ in st.calls}
    [create] = [b for _, a, b in st.calls if a == "CreateServices"]
    assert create["billingType"] == "PostPaid" and create["autoContinue"] is False
    assert create["count"] == 1 and create["aliasName"] == host.alias
    assert host.alias.startswith("chamber-")
    assert st.services == {} and ledger.entries() == []
    assert seen_ledger and all(
        e and e[0]["service_uuid"] == "ackcs-1" and e[0]["alias"] == host.alias for e in seen_ledger
    )

    # Hex-decoded password tried first; the user name contains '@'.
    good = [s for s in FakeSsh.instances if s.commands]
    assert len(good) == 1 and good[0].password == SSH_PASSWORD
    ssh = good[0]
    assert (ssh.target.user, ssh.target.host, ssh.target.port) == (
        "root@ackcs-1", "ssh.zw1.paratera.com", 2222,
    )  # fmt: skip
    assert ssh.closed

    joined = "\n".join(ssh.commands)
    assert "bubblewrap" in joined and "mirrors.tuna.tsinghua.edu.cn" in joined
    assert "bwrap --version" in joined and "docker" not in joined
    assert "uv sync --frozen --no-dev --python 3.12" in joined
    assert "files.pythonhosted.org/packages/#pypi.tuna.tsinghua.edu.cn/packages/" in joined
    assert "UV_PYTHON_INSTALL_DIR=/opt/chamber-run/python" in joined
    assert "UV_PYTHON_INSTALL_MIRROR" in joined and "pypi.tuna.tsinghua.edu.cn/simple" in joined
    # uid-62900 access: venv, managed Python and source made a+rX, then proven via setpriv.
    perms = next(c for c in ssh.commands if "--reuid" in c)
    assert "chmod a+rx /opt /opt/chamber-run" in perms
    assert "chmod -R a+rX /opt/chamber-run/src /opt/chamber-run/python" in perms
    assert "--reuid=62900 --regid=62900 --clear-groups" in perms
    assert "/opt/chamber-run/src/.venv/bin/python -c 'import chamber" in perms
    assert any("chmod -R a+rX /opt/chamber-run/tasks" in c for c in ssh.commands)
    src_upload, task_upload = ssh.uploads
    assert src_upload[1] == "/opt/chamber-run/src" and "src" in src_upload[2]
    assert task_upload == (str(TASK), "/opt/chamber-run/tasks/00-dummy-reach", None)
    assert ssh.commands.index(perms) < ssh.commands.index(_remote_run(ssh))

    remote = _remote_run(ssh)
    assert (
        "/opt/chamber-run/src/.venv/bin/chamber run /opt/chamber-run/tasks/00-dummy-reach" in remote
    )
    assert "--env bwrap --jobs-dir /opt/chamber-run/jobs --job-name 2026-12-20__04-35-58" in remote
    assert "--n-concurrent 2 --agent oracle -k 2 --skip-lint" in remote
    assert "HARBOR_TELEMETRY=0" in remote and "rm -f /dev/shm/" in remote
    assert ssh.inputs == [f"export OPENAI_API_KEY={FORWARDED_SECRET}\n".encode()]
    assert ssh.downloads == [f"/opt/chamber-run/jobs/{JOB}"]

    job_dir = tmp_path / "jobs" / JOB
    assert (job_dir / "trial-1" / "verifier" / "reward.json").is_file()
    record_text = (job_dir / RECORD_FILE).read_text()
    record = json.loads(record_text)
    assert record["provider"] == "blsc-ackcs" and record["deleted"] is True
    assert record["service_uuid"] == "ackcs-1" and record["zone_code"] == "cn-zhongwei-ec"
    assert record["hourly_price_cny"] == 0.30 and record["estimated_cost_cny"] is not None
    assert record["remote_env"] == "bwrap" and record["remote_exit_code"] == 0
    assert record["forwarded_env"] == ["OPENAI_API_KEY"]
    assert record["ssh_endpoint"] == "ssh.zw1.paratera.com:2222"
    assert_no_secrets(joined + "\n".join(logs) + record_text)
    assert not any(SSH_PASSWORD in b for b in st.raw_bodies)  # we never send a password


def test_raw_password_is_used_when_hex_decoding_is_wrong(server, ledger, tmp_path) -> None:
    host = make_host(server, ledger, tmp_path, ssh_kwargs={"accept": SSH_PASSWORD_HEX})
    assert host.run([TASK]).exit_code == 0
    [good] = [s for s in FakeSsh.instances if s.commands]
    assert good.password == SSH_PASSWORD_HEX
    assert all(s.closed for s in FakeSsh.instances)


def test_remote_trial_failures_still_pull_and_delete(server, ledger, tmp_path) -> None:
    result = make_host(server, ledger, tmp_path, ssh_kwargs={"remote_exit": 1}).run([TASK])
    assert result.exit_code == 1 and result.pulled
    assert server.state.count("DeleteServices") == 1 and ledger.entries() == []


@pytest.mark.parametrize("step", ["bwrap --version", "uv sync", "--reuid", "/bin/chamber run"])
def test_any_failure_after_creation_still_deletes(server, ledger, tmp_path, step) -> None:
    host = make_host(server, ledger, tmp_path, ssh_kwargs={"fail_on": step})
    with pytest.raises(RuntimeError, match="boom"):
        host.run([TASK])
    assert server.state.count("DeleteServices") == 1
    assert server.state.services == {} and ledger.entries() == []
    record = json.loads((host.job_dir / RECORD_FILE).read_text())
    assert record["deleted"] is True and "RuntimeError: boom" in record["error"]


def test_sigterm_mid_run_tears_down_and_restores_handlers(server, ledger, tmp_path) -> None:
    def interrupt(cmd: str) -> None:
        if "/bin/chamber run" in cmd:
            os.kill(os.getpid(), signal.SIGTERM)

    previous = signal.getsignal(signal.SIGTERM)
    host = make_host(server, ledger, tmp_path, ssh_kwargs={"on_run": interrupt})
    with pytest.raises(KeyboardInterrupt):
        host.run([TASK])
    assert signal.getsignal(signal.SIGTERM) is previous
    assert server.state.count("DeleteServices") == 1 and ledger.entries() == []
    assert json.loads((host.job_dir / RECORD_FILE).read_text())["deleted"] is True


def test_sighup_ignored_by_nohup_is_preserved(server, ledger, tmp_path) -> None:
    prev = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    seen: list[object] = []
    try:
        host = make_host(
            server, ledger, tmp_path,
            ssh_kwargs={"on_run": lambda cmd: seen.append(signal.getsignal(signal.SIGHUP))},
        )  # fmt: skip
        host.run([TASK])
        assert seen and all(h == signal.SIG_IGN for h in seen)
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, prev)


def test_lost_create_response_is_found_by_alias_and_deleted(server, ledger, tmp_path) -> None:
    server.state.create_then_fail = True  # container created, response lost (HTTP 500)
    host = make_host(server, ledger, tmp_path)
    with pytest.raises(Exception, match="HTTP 500"):
        host.run([TASK])
    assert server.state.count("CreateServices") == 1  # never retried
    assert server.state.count("DeleteServices") == 1
    assert server.state.services == {} and ledger.entries() == []


def test_vanished_job_falls_back_to_the_service(server, ledger, tmp_path) -> None:
    server.state.jobs_vanish = True
    logs: list[str] = []
    assert make_host(server, ledger, tmp_path, logs=logs).run([TASK]).exit_code == 0
    assert any("no longer listed" in line for line in logs)
    assert server.state.count("DeleteServices") == 1 and ledger.entries() == []


def test_unconfirmed_deletion_keeps_the_ledger_entry(server, ledger, tmp_path) -> None:
    server.state.delete_never_finishes = True
    logs: list[str] = []
    host = make_host(server, ledger, tmp_path, logs=logs, delete_timeout_s=0)
    host.run([TASK])
    [entry] = ledger.entries()
    assert entry["status"] == "delete-failed" and entry["service_uuid"] == "ackcs-1"
    assert json.loads((host.job_dir / RECORD_FILE).read_text())["deleted"] is False
    assert any("chamber cloud ackcs cleanup --yes" in line for line in logs)


def test_atexit_hook_tears_down_an_abandoned_container(server, ledger, tmp_path) -> None:
    host = make_host(server, ledger, tmp_path)
    host.provision(host.plan())
    assert ledger.entries()[0]["service_uuid"] == "ackcs-1"
    host._atexit()
    assert server.state.count("DeleteServices") == 1 and ledger.entries() == []
    host._atexit()  # idempotent
    assert server.state.count("DeleteServices") == 1


# --------------------------------------------------------------------------- CLI


def _cli_env(server, ledger) -> dict[str, str]:
    return {
        "BLSC_ENDPOINT": server.endpoint,
        "BLSC_ACCESS_KEY": AK,
        "BLSC_SECRET_KEY": SK,
        "CHAMBER_BLSC_ACKCS_LEDGER": str(ledger.path),
    }


def _orphan(server, ledger, alias: str, *, in_ledger: bool = True) -> str:
    uuid = f"ackcs-{alias}"
    server.state.services[uuid] = {
        "uuid": uuid, "alias": alias, "zoneCode": "cn-zhongwei-ec", "status": "Running",
        "billingType": "PostPaid", "model": "vgpu.split10.rtx5090.xeon6530.xlarge",
    }  # fmt: skip
    if in_ledger:
        ledger.upsert(alias, service_uuid=uuid, zone_code="cn-zhongwei-ec", status="created")
    return uuid


def test_cloud_ackcs_read_only_commands(server, ledger) -> None:
    env = _cli_env(server, ledger)
    zones = runner.invoke(app, ["cloud", "ackcs", "zones"], env=env)
    assert zones.exit_code == 0, zones.output
    assert "cn-zhongwei-ec\tservice_types=5\tgpu_types=4" in zones.output
    assert "cn-zhongwei-bc\tservice_types=1\tgpu_types=1" in zones.output
    gpus = runner.invoke(app, ["cloud", "ackcs", "gpus", "--model", "5090"], env=env)
    assert "vgpu.split10.rtx5090.xeon6530.xlarge\tgpus=0.1" in gpus.output
    assert "4090" not in gpus.output and "cpu.xeon" not in gpus.output
    images = runner.invoke(app, ["cloud", "ackcs", "images", "--zone", "cn-zhongwei-ec"], env=env)
    assert "img-pt-5090\tPyTorch-25.01-py3" in images.output
    price = runner.invoke(app, ["cloud", "ackcs", "price"], env=env)
    assert price.exit_code == 0, price.output
    assert '"service_model": "vgpu.split10.rtx5090.xeon6530.xlarge"' in price.output
    assert "0.3000 CNY/hour: within the 5.00 cap" in price.output
    assert server.state.count("CreateServices") == 0
    assert_no_secrets(zones.output + gpus.output + images.output + price.output)


def test_cloud_ackcs_list_and_cleanup_only_touch_chamber_services(server, ledger) -> None:
    _orphan(server, ledger, "chamber-crashed-aaa111")
    _orphan(server, ledger, "chamber-elsewhere-bbb222", in_ledger=False)
    _orphan(server, ledger, "my-own-notebook", in_ledger=False)
    ledger.upsert("chamber-stale-ccc333", service_uuid="ackcs-gone", zone_code="cn-zhongwei-ec")
    env = _cli_env(server, ledger)

    mine = runner.invoke(app, ["cloud", "ackcs", "list"], env=env)
    assert "[chamber][ledger]\tackcs-chamber-crashed-aaa111" in mine.output
    assert "my-own-notebook" not in mine.output
    everything = runner.invoke(app, ["cloud", "ackcs", "list", "--all"], env=env)
    assert "[other]\tackcs-my-own-notebook" in everything.output

    preview = runner.invoke(app, ["cloud", "ackcs", "cleanup"], env=env)
    assert preview.exit_code == 0, preview.output
    assert "DELETE\tackcs-chamber-crashed-aaa111" in preview.output
    assert "DELETE\tackcs-chamber-elsewhere-bbb222" in preview.output
    assert "forget\tackcs-gone" in preview.output
    assert "my-own-notebook" not in preview.output and "dry run" in preview.output
    assert server.state.count("DeleteServices") == 0 and len(ledger.entries()) == 2

    only = runner.invoke(app, ["cloud", "ackcs", "cleanup", "--yes", "--ledger-only"], env=env)
    assert only.exit_code == 0, only.output
    assert "ackcs-chamber-elsewhere-bbb222" in server.state.services
    assert ledger.entries() == []

    done = runner.invoke(app, ["cloud", "ackcs", "cleanup", "--yes"], env=env)
    assert done.exit_code == 0, done.output
    assert set(server.state.services) == {"ackcs-my-own-notebook"}  # never touched
    assert server.state.count("DeleteServices") == 2


def test_run_env_blsc_ackcs_dry_run_and_price_cap(server, ledger, tmp_path) -> None:
    env = _cli_env(server, ledger)
    out = runner.invoke(
        app,
        ["run", str(TASK), "--env", "blsc-ackcs", "--ackcs-dry-run", "--ackcs-model", "5090",
         "--jobs-dir", str(tmp_path)],
        env=env,
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    assert '"service_model": "vgpu.split10.rtx5090.xeon6530.xlarge"' in out.output
    capped = runner.invoke(
        app,
        ["run", str(TASK), "--env", "blsc-ackcs", "--ackcs-max-hourly-cny", "0.1",
         "--jobs-dir", str(tmp_path)],
        env=env,
    )  # fmt: skip
    assert capped.exit_code == 1 and "above --ackcs-max-hourly-cny 0.10" in capped.output
    assert server.state.count("CreateServices") == 0 and ledger.entries() == []


def test_run_env_blsc_ackcs_end_to_end_passes_flags_through(
    server, ledger, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(blsc_ackcs, "OpenSshRunner", lambda target, pw: FakeSsh(target, pw))
    monkeypatch.setenv("OPENAI_API_KEY", FORWARDED_SECRET)
    out = runner.invoke(
        app,
        [
            "run", str(TASK), "--env", "blsc-ackcs", "--agent", "oracle", "--ek", "foo=1",
            "-k", "2", "--n-concurrent", "2", "--skip-lint", "--jobs-dir", str(tmp_path / "jobs"),
            "--job-name", "ackcs-e2e", "--ackcs-gpus", "0.1", "--ackcs-max-minutes", "20",
            "--ackcs-forward-env", "OPENAI_API_KEY",
        ],
        env=_cli_env(server, ledger),
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    [ssh] = [s for s in FakeSsh.instances if s.commands]
    remote = _remote_run(ssh)
    assert "--env bwrap" in remote and "--job-name ackcs-e2e --n-concurrent 2" in remote
    assert "--agent oracle" in remote and "--ek foo=1" in remote and "--n-attempts 2" in remote
    assert "--skip-lint" in remote and "--ackcs" not in remote and "--blsc" not in remote
    assert str(tmp_path) not in remote
    assert ssh.inputs == [f"export OPENAI_API_KEY={FORWARDED_SECRET}\n".encode()]
    record = tmp_path / "jobs" / "ackcs-e2e" / RECORD_FILE
    assert f"blsc_ackcs_host: {record}" in out.output
    assert json.loads(record.read_text())["deleted"] is True
    assert server.state.count("DeleteServices") == 1 and ledger.entries() == []
    assert_no_secrets(out.output + record.read_text())


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (
            ["--env", "bwrap", "--ackcs-zone", "cn-zhongwei-ec"],
            "--ackcs-zone need --env blsc-ackcs",
        ),
        (["--env", "blsc", "--ackcs-dry-run"], "--ackcs-dry-run need --env blsc-ackcs"),
        (["--env", "blsc-ackcs", "--blsc-zone", "cn-zhongwei-b"], "--blsc-zone need --env blsc"),
    ],
)
def test_cloud_flags_need_their_env(argv, message) -> None:
    out = runner.invoke(app, ["run", str(TASK), *argv])
    flat = " ".join(out.output.replace("│", " ").split())
    assert out.exit_code != 0 and message in flat


# --------------------------------------------------------------------------- auto-VRAM tier


def make_task(tmp_path: Path, name: str, resources: str) -> Path:
    """A copy of dummy-reach's `task.toml` with a different `[metadata.chamber.resources]`."""
    text = (TASK / "task.toml").read_text()
    old = "[metadata.chamber.resources]\ngpus = 0\ncpus = 2\nmemory_mb = 4096\n"
    assert old in text
    task = tmp_path / "tasks" / name
    task.mkdir(parents=True)
    (task / "task.toml").write_text(
        text.replace(old, f"[metadata.chamber.resources]\ncpus = 2\n{resources}\n")
    )
    return task


def _vram_task(tmp_path: Path, gb: float) -> Path:
    if gb == 0:
        return make_task(tmp_path, "no-gpu", "gpus = 0")
    return make_task(tmp_path, f"vram-{gb:g}", f"gpus = 1\nvram_gb = {gb}")


def test_infer_required_vram_reads_agent_verifier_and_defaults(tmp_path) -> None:
    from chamber.cloud.blsc_ackcs import DEFAULT_GPU_VRAM_GB, infer_required_vram_gb

    none = make_task(tmp_path, "cpu", "gpus = 0")
    implicit = make_task(tmp_path, "gpu-no-vram", "gpus = 1")
    agent = make_task(tmp_path, "agent-6", "gpus = 1\nvram_gb = 6")
    verifier = make_task(
        tmp_path, "verifier-12", "gpus = 1\nvram_gb = 4\nverifier_gpus = 1\nverifier_vram_gb = 12"
    )
    assert infer_required_vram_gb([none]).required_gb == 0.0
    assert infer_required_vram_gb([TASK]).by_task == {"dummy-reach": 0.0}
    assert infer_required_vram_gb([implicit]).required_gb == DEFAULT_GPU_VRAM_GB == 2.0
    batch = infer_required_vram_gb([none, implicit, agent, verifier])
    assert batch.required_gb == 12.0  # the largest single task, not a sum
    assert batch.by_task == {"cpu": 0.0, "gpu-no-vram": 2.0, "agent-6": 6.0, "verifier-12": 12.0}
    assert infer_required_vram_gb([]).required_gb == 0.0
    with pytest.raises(AckcsError, match="cannot read the task's resources"):
        infer_required_vram_gb([tmp_path / "missing"])


@pytest.mark.parametrize(
    ("gb", "model", "gpus", "tier_gb", "min_gb"),
    [
        (0, "vgpu.split10.rtx5090.xeon6530.xlarge", 0.1, 3.2, 0.0),
        (2.5, "vgpu.split10.rtx5090.xeon6530.xlarge", 0.1, 3.2, 2.75),  # 4090 0.1 = 2.4 GB
        (3.2, "vgpu.split4.rtx5090.xeon6530.2xlarge", 0.25, 8.0, 3.52),  # headroom: not 0.1
        (6, "vgpu.split4.rtx5090.xeon6530.2xlarge", 0.25, 8.0, 6.6),
        (12, "vgpu.split2.rtx5090.xeon6530.4xlarge", 0.5, 16.0, 13.2),
        (24, "gpu.rtx5090.xeon6530.8xlarge", 1.0, 32.0, 26.4),
    ],
)
def test_auto_vram_picks_the_cheapest_tier_that_fits(
    server, ledger, tmp_path, gb, model, gpus, tier_gb, min_gb
) -> None:
    logs: list[str] = []
    host = make_host(server, ledger, tmp_path, logs=logs)
    plan = host.plan(task_dirs=[_vram_task(tmp_path, gb)])
    assert plan.spec.service_model == model
    assert plan.service_type.gpus == gpus and plan.service_type.vram_gb == tier_gb
    d = plan.as_dict()
    assert d["selection_mode"] == "auto" and d["requested_vram_gb"] == gb
    assert d["min_vram_gb"] == min_gb
    note = f"auto-selected {gpus:g} GPU ({tier_gb:g} GB VRAM >= {min_gb:g} GB required"
    assert d["selection"].startswith(note) and any(note in line for line in logs)
    # Only the smallest fitting size per GPU kind is quoted (never a bigger 5090 slice).
    quoted = [q["service_model"] for q in d["quoted"] if "5090" in q["service_model"]]
    assert quoted == [model]


def test_auto_vram_uses_the_largest_task_of_the_batch(server, ledger, tmp_path) -> None:
    tasks = [_vram_task(tmp_path, 0), _vram_task(tmp_path, 6), TASK]
    plan = make_host(server, ledger, tmp_path).plan(task_dirs=tasks)
    assert plan.spec.service_model == "vgpu.split4.rtx5090.xeon6530.2xlarge"
    assert plan.as_dict()["vram_by_task"] == {"no-gpu": 0.0, "vram-6": 6.0, "dummy-reach": 0.0}


def test_auto_vram_above_the_largest_tier_fails_before_quoting(server, ledger, tmp_path) -> None:
    host = make_host(server, ledger, tmp_path)
    with pytest.raises(AckcsError, match=r"need 30 GB VRAM \(33 GB with headroom\).*has 32 GB"):
        host.run([_vram_task(tmp_path, 30)])
    with pytest.raises(AckcsError, match="has 32 GB"):  # > 32 GB, no headroom involved
        make_host(server, ledger, tmp_path, vram_headroom=1.0).plan(
            task_dirs=[make_task(tmp_path, "huge", "gpus = 1\nvram_gb = 40")]
        )
    assert server.state.count("InquiryPriceCreateServices") == 0
    assert server.state.count("CreateServices") == 0 and ledger.entries() == []


def test_auto_vram_headroom_is_configurable(server, ledger, tmp_path) -> None:
    host = make_host(server, ledger, tmp_path, vram_headroom=1.0)
    plan = host.plan(task_dirs=[_vram_task(tmp_path, 3.2)])
    assert plan.spec.service_model == "vgpu.split10.rtx5090.xeon6530.xlarge"  # 3.2 >= 3.2
    with pytest.raises(ValueError, match="vram_headroom"):
        BlscAckcsConfig(vram_headroom=0.5)


def test_explicit_gpus_overrides_auto_vram_with_a_warning(server, ledger, tmp_path) -> None:
    logs: list[str] = []
    host = make_host(server, ledger, tmp_path, logs=logs, gpus=0.1, model="5090")
    plan = host.plan(task_dirs=[_vram_task(tmp_path, 12)])
    assert plan.spec.service_model == "vgpu.split10.rtx5090.xeon6530.xlarge"
    d = plan.as_dict()
    assert d["selection_mode"] == "explicit" and d["selection"] == "explicit 0.1 GPU (3.2 GB VRAM)"
    assert d["requested_vram_gb"] == 12
    assert any("warning" in line and "declare 12 GB" in line for line in logs)
    # An exact serviceModel is explicit too, even without --ackcs-gpus.
    exact = make_host(server, ledger, tmp_path, model="gpu.rtx5090.xeon6530.8xlarge").plan(
        task_dirs=[_vram_task(tmp_path, 6)]
    )
    assert exact.selection_mode == "explicit" and exact.service_type.gpus == 1
    assert BlscAckcsConfig(gpus=0.1).gpus == 0.1 and BlscAckcsConfig().gpus is None
    with pytest.raises(ValueError, match="gpus must be > 0"):
        BlscAckcsConfig(gpus=0)


def test_service_type_vram_falls_back_to_the_gpu_fraction() -> None:
    from chamber.cloud.blsc_ackcs import AckServiceType, pick_vram_types

    raw = {"zone": {"zoneCode": "z"}, "serviceModel": "m", "serviceGpus": 0.5}
    st = AckServiceType.parse(raw)
    assert st.gpu_memory_gb is None and st.vram_gb == 12.0
    assert AckServiceType.parse({**raw, "serviceGpumem": "16"}).vram_gb == 16.0
    assert pick_vram_types([st], model=None, min_vram_gb=12.0) == [st]
    assert pick_vram_types([st], model=None, min_vram_gb=13.0) == []


def test_record_and_dry_run_show_the_vram_selection(server, ledger, tmp_path) -> None:
    host = make_host(server, ledger, tmp_path)
    task = _vram_task(tmp_path, 6)
    assert host.run([task]).exit_code == 0
    record = json.loads((host.job_dir / RECORD_FILE).read_text())
    assert record["selection_mode"] == "auto" and record["requested_vram_gb"] == 6
    assert record["min_vram_gb"] == 6.6 and record["gpus"] == 0.25
    assert record["selection"].startswith("auto-selected 0.25 GPU (8 GB VRAM >= 6.6 GB")
    [create] = [b for _, a, b in server.state.calls if a == "CreateServices"]
    assert create["serviceModel"] == "vgpu.split4.rtx5090.xeon6530.2xlarge"


def test_run_env_blsc_ackcs_auto_vram_and_explicit_gpus(server, ledger, tmp_path) -> None:
    env = _cli_env(server, ledger)
    task = _vram_task(tmp_path, 12)
    auto = runner.invoke(app, ["run", str(task), "--env", "blsc-ackcs", "--ackcs-dry-run"], env=env)
    assert auto.exit_code == 0, auto.output
    assert '"service_model": "vgpu.split2.rtx5090.xeon6530.4xlarge"' in auto.output
    assert '"selection_mode": "auto"' in auto.output and '"requested_vram_gb": 12.0' in auto.output
    assert "auto-selected 0.5 GPU (16 GB VRAM >= 13.2 GB required" in auto.output
    explicit = runner.invoke(
        app,
        ["run", str(task), "--env", "blsc-ackcs", "--ackcs-dry-run", "--ackcs-gpus", "1"],
        env=env,
    )
    assert explicit.exit_code == 0, explicit.output
    assert '"service_model": "gpu.rtx5090.xeon6530.8xlarge"' in explicit.output
    assert '"selection_mode": "explicit"' in explicit.output
    too_big = runner.invoke(
        app,
        ["run", str(_vram_task(tmp_path, 40)), "--env", "blsc-ackcs", "--ackcs-dry-run"],
        env=env,
    )
    assert too_big.exit_code == 1 and "need 40 GB VRAM" in too_big.output
    price = runner.invoke(app, ["cloud", "ackcs", "price", str(task)], env=env)
    assert price.exit_code == 0, price.output
    assert '"service_model": "vgpu.split2.rtx5090.xeon6530.4xlarge"' in price.output
    assert server.state.count("CreateServices") == 0


# --------------------------------------------------------------------------- shared NVMe cache

CACHE = "/root/shared-nvme/chamber-cache"
CACHE_OK = {".chamber-write-probe": f"{blsc_ackcs.SHARED_CACHE_MARK} {CACHE}"}


def _install(ssh: FakeSsh) -> str:
    return next(c for c in ssh.commands if "uv sync --frozen" in c)


def test_shared_nvme_cache_is_used_without_the_root_traversal_trap(
    server, ledger, tmp_path
) -> None:
    logs: list[str] = []
    host = make_host(server, ledger, tmp_path, logs=logs, ssh_kwargs={"outputs": CACHE_OK})
    assert host.run([TASK]).exit_code == 0
    [ssh] = [s for s in FakeSsh.instances if s.commands]
    probe = next(c for c in ssh.commands if ".chamber-write-probe" in c)
    assert "[ -d /root/shared-nvme ] && [ -w /root/shared-nvme ]" in probe
    assert f"mkdir -p {CACHE}/uv-cache {CACHE}/uv-python {CACHE}/assets" in probe
    assert f"chmod a+rX {CACHE} {CACHE}/uv-cache" in probe
    assert "rm -rf" not in probe and "chmod -R" not in probe
    assert "chmod a+rX /root/shared-nvme " not in probe and "chmod a+x /root" not in probe
    install = _install(ssh)
    assert f"UV_CACHE_DIR={CACHE}/uv-cache" in install
    assert f"UV_PYTHON_CACHE_DIR={CACHE}/uv-python" in install
    assert "UV_LINK_MODE=copy" in install
    # The interpreter and venv stay under /opt/chamber-run (reachable by uid 62900).
    assert "UV_PYTHON_INSTALL_DIR=/opt/chamber-run/python" in install
    assert f'readlink -f /opt/chamber-run/src/.venv/bin/python)" in {CACHE}/*|/root/*)' in install
    assert ssh.commands.index(probe) < ssh.commands.index(install)
    perms = next(c for c in ssh.commands if "--reuid" in c)
    assert "/root" not in perms and "--reuid=62900" in perms
    assert any(f"reusing the zone's persistent uv cache at {CACHE}" in line for line in logs)
    record = json.loads((host.job_dir / RECORD_FILE).read_text())
    assert record["shared_cache_used"] is True and record["shared_cache_path"] == CACHE


@pytest.mark.parametrize("disabled", [True, False])
def test_shared_cache_falls_back_when_absent_or_disabled(
    server, ledger, tmp_path, disabled
) -> None:
    logs: list[str] = []
    config = {"shared_cache_dir": None} if disabled else {}
    host = make_host(server, ledger, tmp_path, logs=logs, **config)  # probe prints "ok"
    assert host.run([TASK]).exit_code == 0
    [ssh] = [s for s in FakeSsh.instances if s.commands]
    assert any(".chamber-write-probe" in c for c in ssh.commands) is not disabled
    install = _install(ssh)
    assert "UV_CACHE_DIR" not in install and "UV_LINK_MODE" not in install
    assert "UV_PYTHON_INSTALL_DIR=/opt/chamber-run/python" in install
    assert "shared-nvme" not in install
    expected = "shared cache disabled" if disabled else "not mounted or not writable"
    assert any(expected in line for line in logs)
    record = json.loads((host.job_dir / RECORD_FILE).read_text())
    assert record["shared_cache_used"] is False and record["shared_cache_path"] is None


def test_shared_cache_probe_script_really_runs_in_a_shell(tmp_path) -> None:
    import subprocess

    from chamber.cloud.blsc_ackcs import parse_shared_cache_probe, shared_cache_probe_script

    mount = tmp_path / "shared-nvme"
    cache = f"{mount}/chamber-cache"
    script = shared_cache_probe_script(cache)
    absent = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
    assert parse_shared_cache_probe(absent.stdout) is None and not mount.exists()
    mount.mkdir()
    (mount / "someone-elses-data").write_text("keep")
    ok = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
    assert parse_shared_cache_probe(ok.stdout) == cache
    assert sorted(p.name for p in Path(cache).iterdir()) == ["assets", "uv-cache", "uv-python"]
    assert sorted(p.name for p in mount.iterdir()) == ["chamber-cache", "someone-elses-data"]
    mount.chmod(0o555)  # read-only mount: falls back, never fails
    try:
        cache2 = f"{mount}/other-cache"
        ro = subprocess.run(
            ["bash", "-c", shared_cache_probe_script(cache2)],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        if os.geteuid() != 0:
            assert parse_shared_cache_probe(ro.stdout) is None
    finally:
        mount.chmod(0o755)


def test_venv_check_rejects_an_interpreter_inside_root(tmp_path) -> None:
    import subprocess

    from chamber.cloud.blsc_ackcs import venv_outside_cache_check

    root = tmp_path / "opt"
    cache = tmp_path / "cache"
    (root / "src" / ".venv" / "bin").mkdir(parents=True)
    (cache / "uv-python").mkdir(parents=True)
    (cache / "uv-python" / "python3").write_text("")
    link = root / "src" / ".venv" / "bin" / "python"
    link.symlink_to(cache / "uv-python" / "python3")
    script = venv_outside_cache_check(str(root), str(cache.resolve()))
    assert subprocess.run(["bash", "-c", script], capture_output=True).returncode == 1
    link.unlink()
    (root / "python").mkdir()
    (root / "python" / "python3").write_text("")
    link.symlink_to(root / "python" / "python3")
    assert subprocess.run(["bash", "-c", script], capture_output=True).returncode == 0


@pytest.mark.parametrize("bad", ["relative/cache", "/root", "/root/../etc/x", "/root/a b", ""])
def test_shared_cache_dir_is_validated(bad) -> None:
    with pytest.raises(ValueError, match="shared_cache_dir"):
        BlscAckcsConfig(shared_cache_dir=bad)
    assert (
        BlscAckcsConfig(shared_cache_dir="/mnt/nvme/cache/").shared_cache_dir == "/mnt/nvme/cache"
    )


def test_run_env_blsc_ackcs_no_shared_cache_flag(server, ledger, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        blsc_ackcs, "OpenSshRunner", lambda target, pw: FakeSsh(target, pw, outputs=CACHE_OK)
    )
    argv = ["run", str(TASK), "--env", "blsc-ackcs", "--skip-lint", "--agent", "oracle"]
    off = runner.invoke(
        app,
        [*argv, "--jobs-dir", str(tmp_path / "a"), "--no-ackcs-shared-cache"],
        env=_cli_env(server, ledger),
    )
    assert off.exit_code == 0, off.output
    [ssh] = [s for s in FakeSsh.instances if s.commands]
    assert not any(".chamber-write-probe" in c for c in ssh.commands)
    assert "UV_CACHE_DIR" not in _install(ssh)
    assert "--ackcs" not in _remote_run(ssh) and "shared-cache" not in _remote_run(ssh)
    FakeSsh.instances.clear()
    on = runner.invoke(
        app, [*argv, "--jobs-dir", str(tmp_path / "b")], env=_cli_env(server, ledger)
    )
    assert on.exit_code == 0, on.output
    [ssh] = [s for s in FakeSsh.instances if s.commands]
    assert f"UV_CACHE_DIR={CACHE}/uv-cache" in _install(ssh)


# --------------------------------------------------------------------------- ackci images


def test_ackci_client_create_describe_delete(server) -> None:
    api = AckcsClient(_client(server))
    [job] = api.create_image("cn-zhongwei-ec", "ackcs-9", "chamber-snap", "warm")
    assert job.job_uuid and job.resource_uuid == "img-1"
    st = server.state
    assert st.calls[-1] == (
        "ackci", "CreateImages",
        {"zoneCode": "cn-zhongwei-ec", "aliasName": "chamber-snap", "serviceUuid": "ackcs-9",
         "imageDesc": "warm"},
    )  # fmt: skip
    images = api.describe_custom_images("cn-zhongwei-ec")
    assert {i.image_uuid for i in images} == {"img-custom-1", "img-1"}
    [custom] = api.describe_custom_images("cn-zhongwei-ec", image_uuid="img-custom-1")
    assert (custom.name, custom.arch, custom.min_disk_size) == ("chamber-warm", "x86_64", 50.0)
    assert custom.platform_name == "PyTorch" and custom.zone_code == "cn-zhongwei-ec"
    assert custom.as_image().source == "custom" and custom.as_image().platform == "PyTorch 25.01"
    body = st.calls[-1][2]
    assert body == {
        "zoneCode": "cn-zhongwei-ec", "pageNum": 1, "pageSize": 200, "imageUuid": "img-custom-1",
    }  # fmt: skip
    [snap] = api.describe_custom_images("cn-zhongwei-ec", alias_name="chamber-snap")
    assert snap.image_uuid == "img-1"
    assert api.describe_custom_images("cn-zhongwei-bc") == []
    api.delete_images("cn-zhongwei-ec", ["img-1"])
    assert st.calls[-1] == (
        "ackci",
        "DeleteImages",
        {"zoneCode": "cn-zhongwei-ec", "imageUuids": ["img-1"]},
    )
    assert "img-1" not in st.custom_images
    with pytest.raises(ValueError):
        api.delete_images("cn-zhongwei-ec", [])
    with pytest.raises(ValueError):
        api.create_image("cn-zhongwei-ec", "", "x")
    assert server.bad_signatures == 0


def test_ackci_mutations_are_never_retried(server) -> None:
    calls: list[tuple] = []

    class Recorder:
        credentials = None

        def call(self, service, action, body=None, *, retry=True):
            calls.append((service, action, retry))
            return []

    api = AckcsClient(Recorder())  # type: ignore[arg-type]
    api.create_image("z", "s", "a")
    api.delete_images("z", ["i"])
    api.describe_custom_images("z")
    assert calls == [
        ("ackci", "CreateImages", False),
        ("ackci", "DeleteImages", False),
        ("ackci", "DescribeImages", True),
    ]


def test_plan_matches_a_custom_image_by_uuid_or_name(server, ledger, tmp_path) -> None:
    plan = make_host(server, ledger, tmp_path, image="img-custom-1").plan()
    assert plan.spec.image_uuid == "img-custom-1" and plan.image.source == "custom"
    assert plan.as_dict()["image_source"] == "custom"
    assert plan.spec.zone_code == "cn-zhongwei-ec"  # the bc zone has no such image
    by_name = make_host(server, ledger, tmp_path, image="chamber-warm").plan()
    assert by_name.spec.image_uuid == "img-custom-1"
    public = make_host(server, ledger, tmp_path, image="img-pt-5090").plan()
    assert public.spec.image_uuid == "img-pt-5090" and public.image.source == "public"
    before = server.state.count("DescribeImages")
    default = make_host(server, ledger, tmp_path).plan()  # no --ackcs-image: public only
    assert default.image.source == "public" and server.state.count("DescribeImages") == before
    with pytest.raises(AckcsError, match="no matching public or custom image"):
        make_host(server, ledger, tmp_path, image="img-nope").plan()


def test_cloud_ackcs_custom_images_command(server, ledger) -> None:
    env = _cli_env(server, ledger)
    table = runner.invoke(
        app, ["cloud", "ackcs", "custom-images", "--zone", "cn-zhongwei-ec"], env=env
    )
    assert table.exit_code == 0, table.output
    assert "img-custom-1\tchamber-warm\t" in table.output and "1 custom image(s)" in table.output
    as_json = runner.invoke(
        app, ["cloud", "ackcs", "custom-images", "--zone", "cn-zhongwei-ec", "--json"], env=env
    )
    assert as_json.exit_code == 0, as_json.output
    rows = json.loads(as_json.stdout)
    assert rows[0]["image_uuid"] == "img-custom-1" and rows[0]["arch"] == "x86_64"
    assert_no_secrets(table.output + as_json.output)


def test_cloud_ackcs_snapshot_waits_for_the_job(server, ledger) -> None:
    env = _cli_env(server, ledger)
    out = runner.invoke(
        app,
        ["cloud", "ackcs", "snapshot", "ackcs-7", "--zone", "cn-zhongwei-ec", "--name",
         "chamber-warm2", "--desc", "uv warm", "--timeout", "30"],
        env=env,
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    result = json.loads(out.stdout)
    assert result["image_uuid"] == "img-1" and result["done"] is True
    assert result["success"] is True and result["alias_name"] == "chamber-warm2"
    st = server.state
    assert st.count("CreateImages") == 1 and st.count("DescribeJobs") >= 1
    [body] = [b for _, a, b in st.calls if a == "CreateImages"]
    assert body["serviceUuid"] == "ackcs-7" and body["imageDesc"] == "uv warm"
    nowait = runner.invoke(
        app,
        ["cloud", "ackcs", "snapshot", "ackcs-7", "--zone", "cn-zhongwei-ec", "--name", "n2",
         "--no-wait"],
        env=env,
    )  # fmt: skip
    assert nowait.exit_code == 0, nowait.output
    assert json.loads(nowait.stdout)["done"] is False
    assert st.count("CreateImages") == 2 and st.count("DescribeJobs") == 1


def test_cloud_ackcs_delete_image_needs_yes(server, ledger) -> None:
    env = _cli_env(server, ledger)
    argv = ["cloud", "ackcs", "delete-image", "img-custom-1", "--zone", "cn-zhongwei-ec"]
    preview = runner.invoke(app, argv, env=env)
    assert preview.exit_code == 0, preview.output
    assert "DELETE\timg-custom-1\tchamber-warm" in preview.output and "dry run" in preview.output
    assert server.state.count("DeleteImages") == 0 and "img-custom-1" in server.state.custom_images
    done = runner.invoke(app, [*argv, "--yes"], env=env)
    assert done.exit_code == 0, done.output
    assert "deleted img-custom-1" in done.output and server.state.count("DeleteImages") == 1
    assert server.state.custom_images == {}
    missing = runner.invoke(app, [*argv, "--yes"], env=env)
    assert missing.exit_code == 1 and "no custom image img-custom-1" in missing.output
    assert server.state.count("DeleteImages") == 1


def test_bootstrap_script_skips_apt_and_pip_when_tools_preinstalled() -> None:
    """A baked custom image (bwrap/setpriv/python3/uv present) must not apt-get or pip install."""
    script = blsc_ackcs.bootstrap_script("/opt/chamber-run")
    # Every apt-get / pip install sits behind a "tool missing" guard.
    assert 'command -v bwrap >/dev/null 2>&1 || NEED="$NEED bubblewrap"' in script
    assert 'command -v setpriv >/dev/null 2>&1 || NEED="$NEED util-linux"' in script
    assert '[ -x /usr/bin/python3 ] || NEED="$NEED python3"' in script
    assert 'if [ -n "$NEED" ]; then' in script
    assert 'if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then' in script
    head, _, tail = script.partition('if [ -n "$NEED" ]; then')
    assert "apt-get" not in head and "pip install" not in head
    guarded_apt, _, rest = tail.partition("\nfi\n")
    assert "apt-get update" in guarded_apt
    assert "apt-get" not in rest.split("if ! command -v uv")[0]


def test_stop_services_body_and_stopped_statuses() -> None:
    calls: list[tuple[str, str, dict[str, Any], bool]] = []

    class FakeClient:
        def call(self, service: str, action: str, body: dict[str, Any], retry: bool = True) -> Any:
            calls.append((service, action, body, retry))
            return [{"jobUuid": "j1", "resourceUuid": "s1"}]

    api = blsc_ackcs.AckcsClient(FakeClient())  # type: ignore[arg-type]
    jobs = api.stop_services(["s1"], "z1")
    assert [j.job_uuid for j in jobs] == ["j1"]
    assert calls == [
        (
            "ackcs",
            "StopServices",
            {"serviceUuids": ["s1"], "saveEnv": True, "zoneCode": "z1"},
            False,
        )
    ]
    assert "stopped" in blsc_ackcs.STOPPED_STATUSES
