"""In-process fake of the BLSC OpenAPI 3.0 (loopback HTTP) and a fake `SshRunner`.

The fake server verifies every request's V3 HMAC-SHA256 signature with its own
implementation of the documented algorithm (not Chamber's), records each call
and simulates the ECS lifecycle. Nothing here ever reaches `ai.blsc.cn`.
"""

import hashlib
import hmac
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from chamber.cloud.blsc_host import SshResult

AK = "AKfake0123456789"
SK = "SKfake-super-secret-9876543210"

ZONES = [
    {"regionCode": "cn-zhongwei", "regionName": "Zhongwei", "zoneCode": "cn-zhongwei-b",
     "zoneName": "Zhongwei B"},
    {"regionCode": "cn-zhongwei", "regionName": "Zhongwei", "zoneCode": "cn-zhongwei-e",
     "zoneName": "Zhongwei E"},
]  # fmt: skip
INSTANCE_TYPES = {
    "cn-zhongwei-b": [
        {"vhostModel": "ecs.cpu.calc.4c8g", "vhostType": "CPU", "vhostCpus": 4,
         "vhostMemory": 8, "vhostGpus": 0, "rootDiskTypes": ["HDD"]},
        {"vhostModel": "ecs.gpu.rtx4090.4x", "vhostType": "GPU", "vhostCpus": 64,
         "vhostMemory": 256, "vhostGpus": 4, "vhostGpumem": 24, "rootDiskTypes": ["SSD"]},
        {"vhostModel": "ecs.gpu.rtx4090.1x", "vhostType": "GPU", "vhostCpus": 16,
         "vhostMemory": 64, "vhostGpus": 1, "vhostGpumem": 24, "rootDiskTypes": ["HDD", "SSD"]},
    ],
    "cn-zhongwei-e": [
        {"vhostModel": "ecs.gpu.rtx5090.1x", "vhostType": "GPU", "vhostCpus": 16,
         "vhostMemory": 96, "vhostGpus": 1, "vhostGpumem": 32, "rootDiskTypes": ["SSD"]},
    ],
}  # fmt: skip
IMAGES = [
    {"imageId": "img-centos", "imageName": "CentOS 7.9", "imageOs": "CentOS", "vhostType": "GPU",
     "minDiskSize": 40},
    {"imageId": "img-u2004-cpu", "imageName": "Ubuntu 20.04", "imageOs": "Ubuntu",
     "vhostType": "CPU", "minDiskSize": 40},
    {"imageId": "img-u2204-gpu", "imageName": "Ubuntu 22.04 CUDA 12.4", "imageOs": "Ubuntu",
     "vhostType": "GPU", "minDiskSize": 50},
]  # fmt: skip


def reference_signature(sk: str, ak: str, service: str, path: str, host: str, ct: str, body: str):
    """Independent re-implementation of the SDK's signer (port stripped from host)."""
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
    cr = (
        f"POST\n{path}\n\ncontent-type:{ct}\nhost:{host.split(':')[0]}"
        f"\ncontent-type;host\n{sha(body)}"
    )
    sts = f"HmacSHA256\nV3\n{ak}\n{service}\nparatera/aicloud/{service}\n{sha(cr)}"
    return hmac.new(f"BC_SIGNATURE&{sk}".encode(), sts.encode(), hashlib.sha256).hexdigest()


class FakeBlsc:
    """ECS state machine behind the fake HTTP server."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.raw_bodies: list[str] = []
        self.headers: list[dict[str, str]] = []
        self.price = 3.5
        self.cash_balance: float | None = 500.0
        self.instances: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.job_polls_until_done = 1
        self.fail: dict[str, tuple[int, str]] = {}  # action -> (code, message)
        self.http_fail: dict[str, int] = {}  # action -> HTTP status (one-shot unless sticky)
        self.http_fail_sticky = False
        self.create_then_fail = False  # RunInstances creates the VM, then answers HTTP 500
        self.delete_never_finishes = False
        self._n = 0

    def actions(self) -> list[str]:
        return [a for a, _ in self.calls]

    def count(self, action: str) -> int:
        return self.actions().count(action)

    def _next(self, prefix: str) -> str:
        self._n += 1
        return f"{prefix}-{self._n}"

    def _row(self, inst: dict[str, Any]) -> dict[str, Any]:
        return {
            "zone": {"zoneCode": inst["zoneCode"], "regionCode": "cn-zhongwei"},
            "resourceUuid": inst["uuid"],
            "aliasName": inst["alias"],
            "resourceStatus": inst["status"],
            "billingType": inst["billingType"],
            "eip": inst["eip"] if inst["status"] == "Running" else None,
            "ip": "10.0.0.5",
            "loginName": "root",
            "loginPort": 22,
            "loginPassword": inst["password"],  # the real API echoes it; Chamber must drop it
            "instanceType": {"vhostModel": inst["ecsModel"]},
            "createdTime": "2026-12-20 04:00:00",
            "ebsList": [],
            "eipList": [],
        }

    def handle(self, action: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self.lock:
            self.calls.append((action, body))
            if action in self.http_fail:
                status = self.http_fail[action]
                if not self.http_fail_sticky:
                    del self.http_fail[action]
                return status, {"code": status, "message": "upstream error"}
            if action in self.fail:
                code, message = self.fail[action]
                return 200, {"code": code, "message": message}
            data = getattr(self, f"_{action}")(body)
            if action == "RunInstances" and self.create_then_fail:
                return 500, {"code": 500, "message": "gateway timeout"}
            return 200, {"code": 200, "message": "success", "data": data}

    def _DescribeZones(self, body):
        return ZONES

    def _DescribeInstanceTypes(self, body):
        return INSTANCE_TYPES.get(body.get("zoneCode"), [])

    def _DescribeImages(self, body):
        return [{**i, "zone": {"zoneCode": body.get("zoneCode")}} for i in IMAGES]

    def _DescribeDiskTypes(self, body):
        return [{"diskType": "HDD", "diskSize": "20-2000"}, {"diskType": "SSD"}]

    def _DescribeNetworkTypes(self, body):
        return [{"networkType": "Flow"}, {"networkType": "BandWidth", "networkSize": "1-200"}]

    def _InquiryPriceRunInstances(self, body):
        return {
            "originPrice": self.price,
            "cashBalance": self.cash_balance,
            "items": [{"resourceType": "ECS", "originPrice": self.price}],
        }

    def _RunInstances(self, body):
        uuid = self._next("ecs")
        job = self._next("job")
        self.instances[uuid] = {
            "uuid": uuid,
            "alias": body.get("aliasName"),
            "zoneCode": body["zoneCode"],
            "status": "Creating",
            "billingType": body["billingType"],
            "ecsModel": body["ecsModel"],
            "eip": "203.0.113.7",
            "password": body.get("password"),
        }
        self.jobs[job] = {"uuid": uuid, "type": "RunInstances", "polls": 0}
        return [{"jobUuid": job, "resourceUuid": uuid, "type": "RunInstances", "done": False}]

    def _DescribeJobs(self, body):
        job = self.jobs.get(body.get("jobUuid"))
        if job is None:
            return []
        job["polls"] += 1
        done = job["polls"] >= self.job_polls_until_done
        if done and job["type"] == "RunInstances" and job["uuid"] in self.instances:
            self.instances[job["uuid"]]["status"] = "Running"
        return [
            {"jobUuid": body["jobUuid"], "resourceUuid": job["uuid"], "type": job["type"],
             "progress": 100 if done else 10, "done": done, "success": True if done else None}
        ]  # fmt: skip

    def _DescribeInstances(self, body):
        rows = [
            self._row(i)
            for i in self.instances.values()
            if (not body.get("zoneCode") or i["zoneCode"] == body["zoneCode"])
            and (not body.get("ecsUuid") or i["uuid"] == body["ecsUuid"])
            and (not body.get("aliasName") or i["alias"] == body["aliasName"])
        ]
        return {
            "pageNum": body.get("pageNum", 1),
            "pageSize": 100,
            "total": len(rows),
            "rows": rows,
        }

    def _DeleteInstances(self, body):
        jobs = []
        for uuid in body["ecsUuids"]:
            if uuid in self.instances:
                if self.delete_never_finishes:
                    self.instances[uuid]["status"] = "Running"
                else:
                    del self.instances[uuid]
            jobs.append({"jobUuid": self._next("job"), "resourceUuid": uuid, "done": False})
        return jobs

    def _lifecycle(self, body, status):
        jobs = []
        for uuid in body["ecsUuids"]:
            if uuid in self.instances:
                self.instances[uuid]["status"] = status
            jobs.append({"jobUuid": self._next("job"), "resourceUuid": uuid, "done": False})
        return jobs

    def _StartInstances(self, body):
        return self._lifecycle(body, "Running")

    def _StopInstances(self, body):
        return self._lifecycle(body, "Stopped")

    def _RebootInstances(self, body):
        return self._lifecycle(body, "Running")


class FakeBlscServer:
    def __init__(self) -> None:
        self.state = FakeBlsc()
        self.bad_signatures = 0
        state, server = self.state, self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
                parts = self.path.split("/")  # /platform/v3/{service}/{action}
                service, action = parts[3], parts[4]
                expected = reference_signature(
                    SK, AK, service, self.path, self.headers["Host"],
                    self.headers["Content-Type"], raw,
                )  # fmt: skip
                ok = (
                    self.headers.get("X-AIC-Signature") == expected
                    and self.headers.get("X-AIC-Accesskey") == AK
                    and self.headers.get("X-AIC-Service") == service
                    and self.headers.get("X-AIC-Action") == action
                    and self.headers.get("X-AIC-Version") == "V3"
                    and self.headers.get("X-AIC-Signedheaders") == "content-type;host"
                )
                state.raw_bodies.append(raw)
                state.headers.append(dict(self.headers))
                if not ok:
                    server.bad_signatures += 1
                    status, payload = 200, {"code": 401, "message": "signature mismatch"}
                else:
                    status, payload = state.handle(action, json.loads(raw or "{}"))
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.endpoint = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "FakeBlscServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class FakeSsh:
    """Records every command / transfer; `download` materializes a fake job dir."""

    instances: list["FakeSsh"] = []

    def __init__(self, target, password, *, remote_exit=0, fail_on=None, on_run=None):
        self.target = target
        self.password = password
        self.commands: list[str] = []
        self.inputs: list[bytes] = []
        self.uploads: list[tuple[str, str, tuple | None]] = []
        self.downloads: list[tuple[str, str]] = []
        self.remote_exit = remote_exit
        self.fail_on = fail_on  # substring of a command -> raise RuntimeError
        self.on_run = on_run  # callback(command) for injected behaviour
        self.closed = False
        FakeSsh.instances.append(self)

    def run(self, command, *, input=None, timeout=None, on_line=None):
        self.commands.append(command)
        if input is not None:
            self.inputs.append(input)
        if self.on_run:
            self.on_run(command)
        if self.fail_on and self.fail_on in command:
            raise RuntimeError(f"boom while running {self.fail_on}")
        if on_line:
            on_line("ok")
        if " run " in command and "chamber" in command:
            return SshResult(self.remote_exit, "done")
        return SshResult(0, "chamber-blsc-bootstrap-ok")

    def upload(self, local_dir, remote_dir, *, include=None):
        self.uploads.append((str(local_dir), remote_dir, tuple(include) if include else None))

    def download(self, remote_dir, local_parent):
        name = remote_dir.rstrip("/").rsplit("/", 1)[1]
        job = Path(local_parent) / name
        (job / "trial-1" / "verifier").mkdir(parents=True, exist_ok=True)
        (job / "trial-1" / "verifier" / "reward.json").write_text('{"reward": 1.0}')
        (job / "chamber-gpu-scheduler.json").write_text("{}")
        self.downloads.append((remote_dir, str(local_parent)))
        return True

    def close(self):
        self.closed = True
