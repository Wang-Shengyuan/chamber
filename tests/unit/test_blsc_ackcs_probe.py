"""`scripts/probe_blsc_ackcs_bwrap.py` against a loopback fake of the ACKCS OpenAPI.

The fake verifies every request's V3 signature (independent reference signer from
`blsc_fake`), mimics the "Describe* ignores zoneCode" quirk and returns a hex
SSH password. Nothing here reaches `ai.blsc.cn` or runs ssh.
"""

import importlib.util
import json
import os
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from chamber.cloud.blsc import BlscClient, BlscCredentials
from chamber.cloud.blsc_host import SshResult
from tests.unit.blsc_fake import AK, SK, reference_signature

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "probe_blsc_ackcs_bwrap", REPO / "scripts" / "probe_blsc_ackcs_bwrap.py"
)
probe = importlib.util.module_from_spec(_spec)
sys.modules["probe_blsc_ackcs_bwrap"] = probe
_spec.loader.exec_module(probe)

SSH_PASSWORD = "Probe@Pass1234x"
SSH_PASSWORD_HEX = SSH_PASSWORD.encode().hex()
ZB, ZE = "cn-zhongwei-b", "cn-zhongwei-e"


def _stype(zone, model, gpus, stype="GPU"):
    return {
        "zone": {"zoneCode": zone, "regionCode": "cn-zhongwei"},
        "serviceModel": model,
        "serviceType": stype,
        "serviceCpus": 8,
        "serviceMemory": 32 * 1024**3,
        "serviceGpus": gpus,
        "serviceGpumem": 24 * 1024**3,
        "localSysdiskType": "SSD",
        "localSysdiskSize": 50,
    }


SERVICE_TYPES = [
    _stype(ZB, "ack.cpu.8c32g", 0, "CPU"),
    _stype(ZB, "ack.gpu.rtx4090.q", 0.25),
    _stype(ZB, "ack.gpu.rtx3090.h", 0.5),
    _stype(ZB, "ack.gpu.a800.x8", 8),
    _stype(ZE, "ack.gpu.rtx5090.x1", 1),
]
PRICES = {
    "ack.gpu.rtx4090.q": 0.8,
    "ack.gpu.rtx3090.h": 0.4,  # cheapest, but sold out
    "ack.gpu.a800.x8": 60.0,
    "ack.gpu.rtx5090.x1": 3.2,
}
SOLD_OUT = {"ack.gpu.rtx3090.h": "true"}
IMAGES = [
    {"imageUuid": "ci-centos", "imageName": "CentOS 7 CUDA 11", "imageOs": "CentOS",
     "vhostType": "GPU"},
    {"imageUuid": "ci-u2204-torch", "imageName": "Ubuntu 22.04 PyTorch 2.4 CUDA 12.4",
     "imageOs": "Ubuntu", "vhostType": "GPU"},
]  # fmt: skip


class FakeAckcs:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.services: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.create_then_fail = False
        self.job_polls_until_done = 2
        self._n = 0

    def count(self, action: str) -> int:
        return sum(1 for _, a, _ in self.calls if a == action)

    def bodies(self, action: str) -> list[dict[str, Any]]:
        return [b for _, a, b in self.calls if a == action]

    def _next(self, prefix: str) -> str:
        self._n += 1
        return f"{prefix}-{self._n}"

    def handle(self, service: str, action: str, body: dict[str, Any]):
        with self.lock:
            self.calls.append((service, action, body))
            handler = getattr(self, f"_{service}_{action}", None)
            if handler is None:
                return 200, {"code": 404, "message": f"no such action {service}/{action}"}
            data = handler(body)
            if action == "CreateServices" and self.create_then_fail:
                return 500, {"code": 500, "message": "gateway timeout"}
            return 200, {"code": 200, "message": "success", "data": data}

    def _region_DescribeZones(self, body):
        return [{"zoneCode": ZB, "regionCode": "cn-zhongwei"},
                {"zoneCode": ZE, "regionCode": "cn-zhongwei"}]  # fmt: skip

    def _ack_product_DescribeACKServiceTypes(self, body):
        return SERVICE_TYPES  # quirk: ignores zoneCode

    def _ack_product_DescribeACKAvailableResources(self, body):
        return [
            {**m, "soldOut": SOLD_OUT.get(m["serviceModel"], "false")}
            for m in body["serviceModels"]
        ]

    def _ack_product_DescribeACKPublicImages(self, body):
        return [{**i, "zone": {"zoneCode": body["zoneCode"]}} for i in IMAGES]

    def _ackcs_InquiryPriceCreateServices(self, body):
        price = PRICES[body["serviceModel"]]
        return {"cashBalance": 100.0, "originPrice": price,
                "items": [{"resourceType": "ACKCS", "originPrice": price}]}  # fmt: skip

    def _ackcs_CreateServices(self, body):
        uuid, job = self._next("svc"), self._next("job")
        self.services[uuid] = {
            "serviceUuid": uuid,
            "aliasName": body["aliasName"],
            "zone": {"zoneCode": body["zoneCode"]},
            "serviceStatus": "Creating",
            "billingType": body["billingType"],
            "instanceType": {"serviceModel": body["serviceModel"]},
        }
        self.jobs[job] = {"uuid": uuid, "polls": 0}
        return [{"jobUuid": job, "resourceUuid": uuid, "type": "CreateServices", "done": False}]

    def _ack_job_DescribeJobs(self, body):
        job = self.jobs.get(body["jobUuid"])
        if job is None:
            return []
        job["polls"] += 1
        done = job["polls"] >= self.job_polls_until_done
        if done and job["uuid"] in self.services:
            self.services[job["uuid"]]["serviceStatus"] = "Running"
        return [{"jobUuid": body["jobUuid"], "resourceUuid": job["uuid"], "done": done,
                 "success": True if done else None, "progress": 100 if done else 30}]  # fmt: skip

    def _ackcs_DescribeServices(self, body):
        rows = [  # quirk: ignores zoneCode
            s
            for s in self.services.values()
            if (not body.get("serviceUuid") or s["serviceUuid"] == body["serviceUuid"])
        ]
        return {"pageNum": 1, "pageSize": 200, "total": len(rows), "rows": rows}

    def _ackcs_DescribeServicesSSH(self, body):
        return {
            "sshes": [
                {"serviceUuid": u, "url": "ssh -p 31022 root@203.0.113.9",
                 "password": SSH_PASSWORD_HEX, "failReason": None}
                for u in body["serviceUuids"]
            ]
        }  # fmt: skip

    def _ackcs_DeleteServices(self, body):
        for uuid in body["serviceUuids"]:
            self.services.pop(uuid, None)
        return [{"jobUuid": self._next("job"), "resourceUuid": u} for u in body["serviceUuids"]]


@pytest.fixture
def fake():
    state = FakeAckcs()
    bad = []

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
            if self.headers.get("X-AIC-Signature") != expected:
                bad.append(self.path)
                status, payload = 200, {"code": 401, "message": "signature mismatch"}
            else:
                status, payload = state.handle(service, action, json.loads(raw or "{}"))
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    state.endpoint = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield state
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)
    assert not bad, bad


# --------------------------------------------------------------------------- fake ssh

GPU = "GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-1234)"
INNER_OK = (
    "uid=0(root) gid=0(root)\nUID_MAP: 0 62900 1\nRO_WRITE_BLOCKED\nRO_WRITE_BLOCKED\n"
    f"TMP_WRITABLE\nNET_BLOCKED gaierror no route\nIFACES: lo\n{GPU}\nNVSMI_RC=0\n"
    "DUMPABLE_OK 0 0 0"
)
SUPPORTED = {
    # The container echoes the password once: the report must still redact it.
    "env.id": f"uid=0(root) gid=0(root) groups=0(root) {SSH_PASSWORD}",
    "env.uname": "Linux probe 5.15.0 #1 SMP x86_64 GNU/Linux",
    "env.os_release": 'NAME="Ubuntu"\nVERSION_ID="22.04"',
    "env.nvidia_smi": GPU,
    "env.proc_status": "Seccomp:\t0\nNoNewPrivs:\t0\nCapPrm:\t00000000a80425fb\n"
    "CapEff:\t00000000a80425fb\nCapBnd:\t00000000a80425fb",
    "env.unprivileged_userns_clone": "N/A",
    "env.apparmor_restrict_unprivileged_userns": "N/A",
    "env.max_user_namespaces": "254372",
    "env.net_control": "NET_REACHABLE\nIFACES: lo eth0",
    "unshare_user": "uid=0(root) gid=0(root)",
    "unshare_mount_net_pid": "UNSHARE_OK",
    "bwrap_install": "BWRAP_INSTALLED_APT\nBWRAP_PATH=/usr/bin/bwrap\nbubblewrap 0.6.1",
    "bwrap_basic": "ok\nuid=0(root) gid=0(root)",
    "bwrap_unshare_net": "1: lo: <LOOPBACK> mtu 65536\nNET_BLOCKED gaierror\nIFACES: lo",
    "bwrap_ro_and_gpu": "touch: cannot touch '/etc/should_fail': Read-only file system\n"
    f"RO_WRITE_BLOCKED\n{GPU}\nNVSMI_RC=0",
    "bwrap_chamber_layout": INNER_OK,
    "bwrap_setpriv_unpriv": INNER_OK + "\nBWRAP_RC=0",
    "pr_set_dumpable": "DUMPABLE_OK 0 0 0",
    "docker_check": "DOCKER_BIN=missing\nls: cannot access '/var/run/docker.sock'",
}
COMMAND_NAMES = {c.command: c.name for c in probe.probe_checks()}


class FakeProbeSsh:
    instances: list["FakeProbeSsh"] = []

    def __init__(self, target, password, *, outputs=None, fail_on=None, on_check=None):
        self.target, self.password = target, password
        self.outputs = outputs if outputs is not None else SUPPORTED
        self.fail_on, self.on_check = fail_on, on_check
        self.checks: list[str] = []
        self.closed = False
        FakeProbeSsh.instances.append(self)

    def run(self, command, *, input=None, timeout=None, on_line=None):
        if command == "true":  # only the hex-decoded password authenticates
            return SshResult(0 if self.password == SSH_PASSWORD else 255, "", "denied")
        name = COMMAND_NAMES[command]
        self.checks.append(name)
        if self.on_check:
            self.on_check(name)
        if name == self.fail_on:
            raise RuntimeError(f"ssh dropped during {name}")
        out = self.outputs.get(name, "")
        if isinstance(out, SshResult):
            return out
        return SshResult(0, out, "")

    def upload(self, *a, **k):  # pragma: no cover - unused
        raise AssertionError

    def download(self, *a, **k):  # pragma: no cover - unused
        raise AssertionError

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _reset():
    FakeProbeSsh.instances.clear()
    yield
    FakeProbeSsh.instances.clear()


def run_main(fake, *args, ssh_kwargs=None):
    out, err = [], []
    client = BlscClient(BlscCredentials(AK, SK), endpoint=fake.endpoint, sleep=lambda s: None)
    code = probe.main(
        list(args),
        client=client,
        ssh_factory=lambda t, pw: FakeProbeSsh(t, pw, **(ssh_kwargs or {})),
        sleep=lambda s: None,
        poll_s=0,
        out=out.append,
        err=err.append,
    )
    return code, "\n".join(out), "\n".join(err)


def report_of(stdout: str) -> dict[str, Any]:
    end = stdout.rindex("\n}") + 2
    return json.loads(stdout[:end])


def assert_no_secrets(*texts: str) -> None:
    for text in texts:
        for secret in (AK, SK, SSH_PASSWORD, SSH_PASSWORD_HEX):
            assert secret not in text, secret


# --------------------------------------------------------------------------- tests


def test_dry_run_plans_cheapest_in_stock_and_creates_nothing(fake) -> None:
    code, out, err = run_main(fake, "--dry-run")
    assert code == 0, err
    assert fake.count("CreateServices") == 0
    assert fake.count("DeleteServices") == 0
    plan = report_of(out)["plan"]
    # rtx3090 is cheaper but sold out; a800 exceeds --max-gpus; CPU types are skipped.
    assert plan["serviceModel"] == "ack.gpu.rtx4090.q"
    assert plan["zone"] == ZB
    assert plan["gpus"] == 0.25
    assert plan["hourlyPriceCny"] == 0.8
    assert plan["image"]["image_uuid"] == "ci-u2204-torch"
    body = plan["createServicesBody"]
    assert body["billingType"] == "PostPaid" and body["autoContinue"] is False
    assert body["count"] == 1 and body["aliasName"].startswith("chamber-ackcs-probe-")
    assert {m["serviceModel"] for b in fake.bodies("DescribeACKAvailableResources")
            for m in b["serviceModels"]} >= {"ack.gpu.rtx3090.h"}  # fmt: skip
    priced = {b["serviceModel"] for b in fake.bodies("InquiryPriceCreateServices")}
    assert "ack.gpu.rtx3090.h" not in priced and "ack.gpu.a800.x8" not in priced
    assert "DRY RUN" in out and "nothing was created" in out
    assert_no_secrets(out, err)


def test_default_mode_is_dry_run(fake) -> None:
    code, out, _ = run_main(fake)
    assert code == 0 and fake.count("CreateServices") == 0
    assert report_of(out)["mode"] == "dry-run"


def test_model_filter_and_price_cap(fake) -> None:
    code, out, _ = run_main(fake, "--model", "5090", "--max-hourly-cny", "3.0")
    assert code == 2 and fake.count("CreateServices") == 0
    assert "above the --max-hourly-cny cap" in report_of(out)["error"]
    code, out, _ = run_main(fake, "--live", "--model", "5090", "--max-hourly-cny", "3.0")
    assert code == 2 and fake.count("CreateServices") == 0


def test_live_happy_path_probes_reports_and_deletes(fake) -> None:
    code, out, err = run_main(fake, "--live", "--timeout-s", "60")
    assert code == 0, err
    assert fake.count("CreateServices") == 1
    body = fake.bodies("CreateServices")[0]
    assert body == {
        "zoneCode": ZB,
        "aliasName": body["aliasName"],
        "autoContinue": False,
        "billingType": "PostPaid",
        "count": 1,
        "imageUuid": "ci-u2204-torch",
        "payPeriod": 0,
        "serviceModel": "ack.gpu.rtx4090.q",
    }
    services = {s for s, a, _ in fake.calls if a == "DescribeJobs"}
    assert services == {"ack_job"}
    assert fake.count("DescribeServicesSSH") >= 1
    assert fake.count("DeleteServices") == 1
    assert fake.services == {}
    # Connected with the hex-decoded password, ran the whole battery, closed.
    used = [s for s in FakeProbeSsh.instances if s.checks]
    assert len(used) == 1 and used[0].password == SSH_PASSWORD
    assert used[0].target.host == "203.0.113.9" and used[0].target.port == 31022
    assert used[0].checks == [c.name for c in probe.probe_checks()]
    assert all(s.closed for s in FakeProbeSsh.instances)
    report = report_of(out)
    assert report["deleted"] is True and report["serviceUuid"].startswith("svc-")
    analysis = report["analysis"]
    assert analysis["CHAMBER_BWRAP_SUPPORTED"] is True, analysis
    assert analysis["blockers"] == []
    assert analysis["facts"]["cap_sys_admin"] is False  # Docker default caps (0xa80425fb)
    assert "CHAMBER_BWRAP_SUPPORTED = True" in out
    assert "<redacted>" in out  # the echoed password was scrubbed
    assert_no_secrets(out, err)


def test_live_probe_failure_still_deletes(fake) -> None:
    code, out, err = run_main(fake, "--live", ssh_kwargs={"fail_on": "bwrap_basic"})
    assert code == 1
    assert fake.count("CreateServices") == 1 and fake.count("DeleteServices") == 1
    assert fake.services == {}
    report = report_of(out)
    assert "ssh dropped during bwrap_basic" in report["error"]
    assert report["deleted"] is True
    assert "PROBE FAILED" in out
    assert_no_secrets(out, err)


def test_live_ssh_never_ready_still_deletes(fake) -> None:
    # Wrong password for every candidate -> SSH never authenticates.
    fake._ackcs_DescribeServicesSSH = lambda body: {
        "sshes": [{"serviceUuid": u, "url": "root@203.0.113.9:31022", "password": "nope-nope"}
                  for u in body["serviceUuids"]]
    }  # fmt: skip
    fake.job_polls_until_done = 1
    code, out, err = run_main(fake, "--live", "--timeout-s", "0")
    assert code == 1
    assert "not ready" in report_of(out)["error"]
    assert fake.count("DeleteServices") == 1 and fake.services == {}


def test_sigterm_during_probe_deletes_and_exits_130(fake) -> None:
    def on_check(name):
        if name == "unshare_user":
            os.kill(os.getpid(), signal.SIGTERM)

    before = signal.getsignal(signal.SIGTERM)
    code, out, err = run_main(fake, "--live", ssh_kwargs={"on_check": on_check})
    assert code == 130
    assert report_of(out)["interrupted"] is True
    assert fake.count("DeleteServices") == 1 and fake.services == {}
    assert signal.getsignal(signal.SIGTERM) == before


def test_lost_create_response_is_found_by_alias_and_deleted(fake) -> None:
    fake.create_then_fail = True
    code, out, err = run_main(fake, "--live")
    assert code == 1
    assert fake.count("CreateServices") == 1  # never retried
    assert fake.count("DeleteServices") == 1 and fake.services == {}
    assert report_of(out)["deleted"] is True


def test_unconfirmed_deletion_is_loud_and_exits_3(fake) -> None:
    fake._ackcs_DeleteServices = lambda body: []  # accepted, but never goes away
    clock = iter(range(0, 10_000, 50))
    out, err = [], []
    client = BlscClient(BlscCredentials(AK, SK), endpoint=fake.endpoint, sleep=lambda s: None)
    code = probe.main(
        ["--live"],
        client=client,
        ssh_factory=lambda t, pw: FakeProbeSsh(t, pw),
        sleep=lambda s: None,
        clock=lambda: next(clock),
        poll_s=0,
        out=out.append,
        err=err.append,
    )
    assert code == 3
    assert "DELETION NOT CONFIRMED" in "\n".join(out)
    assert "--cleanup --yes" in "\n".join(err)


def test_cleanup_previews_then_deletes_with_yes(fake) -> None:
    fake.services["svc-old"] = {
        "serviceUuid": "svc-old", "aliasName": "chamber-ackcs-probe-dead", "zone": {"zoneCode": ZE},
        "serviceStatus": "Running", "billingType": "PostPaid",
    }  # fmt: skip
    fake.services["svc-user"] = {
        "serviceUuid": "svc-user", "aliasName": "my-notebook", "zone": {"zoneCode": ZB},
        "serviceStatus": "Running", "billingType": "PostPaid",
    }  # fmt: skip
    code, out, _ = run_main(fake, "--cleanup")
    assert code == 0 and fake.count("DeleteServices") == 0
    assert [s["uuid"] for s in report_of(out)["services"]] == ["svc-old"]
    code, out, _ = run_main(fake, "--cleanup", "--yes")
    assert code == 0 and report_of(out)["deleted"] == ["svc-old"]
    assert set(fake.services) == {"svc-user"}


def test_create_guard_refuses_non_postpaid() -> None:
    body = probe.create_body(ZB, "m", "img", "chamber-ackcs-probe-x")
    probe.guard_create_body(body)
    for key, value in (("billingType", "PrePaid"), ("autoContinue", True), ("count", 2),
                       ("aliasName", "someone-else")):  # fmt: skip
        with pytest.raises(probe.ProbeError):
            probe.guard_create_body({**body, key: value})


@pytest.mark.parametrize(
    ("url", "host", "port", "user"),
    [
        ("ssh -p 31022 root@1.2.3.4", "1.2.3.4", 31022, "root"),
        ("ssh root@h.example.cn -p 2222", "h.example.cn", 2222, "root"),
        ("ssh://ubuntu@h.example.cn:2200", "h.example.cn", 2200, "ubuntu"),
        ("root@1.2.3.4:31022", "1.2.3.4", 31022, "root"),
        ("1.2.3.4:31022", "1.2.3.4", 31022, "root"),
        ("1.2.3.4", "1.2.3.4", 22, "root"),
    ],
)
def test_parse_ssh_url(url, host, port, user) -> None:
    target = probe.parse_ssh_url(url)
    assert (target.host, target.port, target.user) == (host, port, user)


def test_password_candidates() -> None:
    assert probe.password_candidates(SSH_PASSWORD_HEX) == [SSH_PASSWORD, SSH_PASSWORD_HEX]
    assert probe.password_candidates(SSH_PASSWORD) == [SSH_PASSWORD]
    assert probe.password_candidates("deadbeef") == ["deadbeef"]  # not printable utf-8


def test_sold_out_parsing() -> None:
    assert probe.parse_sold_out("false") is False and probe.parse_sold_out(False) is False
    assert probe.parse_sold_out("true") is True and probe.parse_sold_out("1") is True
    assert probe.parse_sold_out(None) is None and probe.parse_sold_out("17") is None


def _results(outputs: dict[str, Any]) -> dict[str, Any]:
    res = {}
    for name, value in outputs.items():
        rc, text = value if isinstance(value, tuple) else (0, value)
        res[name] = probe.CheckResult(name, rc, text, "")
    return res


def test_analyze_userns_denied_is_false_with_blockers() -> None:
    outputs = dict(SUPPORTED)
    outputs["env.proc_status"] = "Seccomp:\t2\nNoNewPrivs:\t1\nCapEff:\t00000000a80425fb"
    outputs["unshare_user"] = (1, "unshare: unshare failed: Operation not permitted")
    outputs["unshare_mount_net_pid"] = (1, "unshare: unshare failed: Operation not permitted")
    deny = (1, "bwrap: No permissions to creating new namespace: Operation not permitted")
    for name in ("bwrap_basic", "bwrap_unshare_net", "bwrap_ro_and_gpu",
                 "bwrap_chamber_layout", "pr_set_dumpable"):  # fmt: skip
        outputs[name] = deny
    outputs["bwrap_setpriv_unpriv"] = (0, deny[1] + "\nBWRAP_RC=1")
    analysis = probe.analyze(_results(outputs))
    assert analysis["CHAMBER_BWRAP_SUPPORTED"] is False
    text = " | ".join(analysis["blockers"])
    assert "EPERM on CLONE_NEWUSER" in text
    assert "Seccomp=2" in text and "NoNewPrivs=1" in text
    assert "bwrap_basic failed" in text
    assert "CHAMBER_BWRAP_SUPPORTED = False" in probe.verdict_text(analysis)


def test_analyze_bwrap_without_gpu_or_net_isolation_is_partial() -> None:
    outputs = dict(SUPPORTED)
    outputs["bwrap_ro_and_gpu"] = "RO_WRITE_BLOCKED\nNo devices were found\nNVSMI_RC=6"
    outputs["bwrap_chamber_layout"] = INNER_OK.replace(GPU, "No devices were found")
    outputs["bwrap_setpriv_unpriv"] = outputs["bwrap_chamber_layout"] + "\nBWRAP_RC=0"
    outputs["bwrap_unshare_net"] = "NET_BLOCKED\nIFACES: lo eth0"  # eth0 leaked in
    analysis = probe.analyze(_results(outputs))
    assert analysis["CHAMBER_BWRAP_SUPPORTED"] == "Partial"
    assert analysis["checks"]["bwrap_gpu"] is False
    assert analysis["checks"]["bwrap_unshare_net_severed"] is False
    assert analysis["checks"]["bwrap_setpriv_gpu"] is False


def test_probe_commands_are_quoted_shell() -> None:
    import shlex
    import subprocess

    for check in probe.probe_checks():
        outer = f"bash -c {shlex.quote(check.command)}"
        res = subprocess.run(["bash", "-n", "-c", outer], capture_output=True, text=True)
        assert res.returncode == 0, (check.name, res.stderr)
