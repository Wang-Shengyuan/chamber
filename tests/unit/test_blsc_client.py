"""`chamber.cloud.blsc`: V3 signing, every endpoint against a loopback fake, billing guards."""

import json

import pytest

from chamber.cloud.blsc import (
    BlscApiError,
    BlscClient,
    BlscCredentials,
    BlscCredentialsError,
    BlscTimeoutError,
    RunInstancesSpec,
    canonical_request,
    parse_endpoint,
    sign,
)
from tests.unit.blsc_fake import AK, SK, FakeBlscServer


@pytest.fixture
def server():
    with FakeBlscServer() as srv:
        yield srv


@pytest.fixture
def client(server):
    return BlscClient(BlscCredentials(AK, SK), endpoint=server.endpoint, sleep=lambda s: None)


def spec(**kw) -> RunInstancesSpec:
    base = dict(
        zone_code="cn-zhongwei-b",
        ecs_model="ecs.gpu.rtx4090.1x",
        image_uuid="img-u2204-gpu",
        root_disk_type="SSD",
        root_disk_size=100,
        network_type="BandWidth",
        network_size=20,
        alias="chamber-test",
    )
    return RunInstancesSpec(**{**base, **kw})


# --------------------------------------------------------------------------- signing


def test_signature_matches_upstream_sdk_golden_vector() -> None:
    # Computed with the public aicloud-sdk-python 3.0 wheel's own AICloudClientSigner
    # (its `_sha256` import swapped for hashlib), for this exact request.
    body = json.dumps({"zoneCode": "cn-zhongwei-b", "pageNum": 1, "pageSize": 50})
    creds = BlscCredentials("test-ak", "test-sk")
    path = "/platform/v3/ecs/DescribeInstances"
    assert canonical_request(path, "ai.blsc.cn:443", body) == (
        "POST\n/platform/v3/ecs/DescribeInstances\n\ncontent-type:application/json; "
        "charset=utf-8\nhost:ai.blsc.cn\ncontent-type;host\n"
        "0f5ac82cd59386ed0bbe81547f4197631317a4a6bb85d8b4eb9a368154b4b60c"
    )
    signature = sign(creds, service="ecs", servlet_path=path, host="ai.blsc.cn", payload=body)
    assert signature == "ee31093a95ffa4e1d98efdbc568a30fb9b6b5e2805dc947eb05cef7767f88c84"


def test_every_request_is_signed_and_verified_by_the_fake(server, client) -> None:
    client.describe_zones()
    client.describe_instance_types("cn-zhongwei-b")
    client.describe_instances(zone_code="cn-zhongwei-b")
    assert server.bad_signatures == 0
    # HTTP header names are case-insensitive (urllib sends `X-aic-service`).
    h = {k.lower(): v for k, v in server.state.headers[0].items()}
    assert h["host"] == f"127.0.0.1:{server.httpd.server_address[1]}"
    assert h["content-type"] == "application/json; charset=utf-8"
    assert h["x-aic-service"] == "region" and h["x-aic-action"] == "DescribeZones"
    assert h["x-aic-timestamp"].isdigit()


def test_wrong_secret_is_rejected(server) -> None:
    bad = BlscClient(BlscCredentials(AK, "wrong"), endpoint=server.endpoint, sleep=lambda s: None)
    with pytest.raises(BlscApiError, match="signature mismatch") as info:
        bad.describe_zones()
    assert info.value.code == 401
    assert server.bad_signatures == 1


# --------------------------------------------------------------------------- endpoints


def test_read_only_endpoints_parse_sdk_field_names(client) -> None:
    zones = client.describe_zones()
    assert [z.zone_code for z in zones] == ["cn-zhongwei-b", "cn-zhongwei-e"]
    types = client.describe_instance_types("cn-zhongwei-b")
    one = next(t for t in types if t.model == "ecs.gpu.rtx4090.1x")
    assert (one.gpus, one.gpu_memory_gb, one.cpus, one.root_disk_types) == (
        1.0, 24, 16, ("HDD", "SSD"),
    )  # fmt: skip
    images = client.describe_images("cn-zhongwei-b")
    assert {i.image_id for i in images} >= {"img-u2204-gpu"}
    assert images[0].zone_code == "cn-zhongwei-b"
    assert [d.disk_type for d in client.describe_disk_types("cn-zhongwei-b")] == ["HDD", "SSD"]
    nets = client.describe_network_types("cn-zhongwei-b")
    assert [n.network_type for n in nets] == ["Flow", "BandWidth"]


def test_price_run_describe_jobs_delete_lifecycle(server, client) -> None:
    quote = client.inquiry_price_run_instances(spec())
    assert quote.price_cny == 3.5 and quote.cash_balance_cny == 500.0
    jobs = client.run_instances(spec(), password="Ab1@cdefghijkl")
    assert jobs[0].job_uuid and jobs[0].resource_uuid
    body = server.state.calls[-1][1]
    assert body == {
        "zoneCode": "cn-zhongwei-b",
        "count": 1,
        "ecsModel": "ecs.gpu.rtx4090.1x",
        "imageUuid": "img-u2204-gpu",
        "rootDiskType": "SSD",
        "rootDiskSize": 100,
        "billingType": "PostPaid",
        "autoContinue": False,
        "payPeriod": 0,
        "ebs": [],
        "aliasName": "chamber-test",
        "eip": {"networkType": "BandWidth", "networkSize": 20},
        "password": "Ab1@cdefghijkl",
    }
    done = client.wait_job(jobs[0].job_uuid, poll_s=0)
    assert done.done and done.success
    inst = client.wait_instance_running(jobs[0].resource_uuid, poll_s=0)
    assert inst.running and inst.eip == "203.0.113.7" and inst.login_name == "root"
    assert "loginPassword" not in repr(inst) and "Ab1@" not in repr(inst)
    assert client.list_instances(alias="chamber-test")[0].ecs_uuid == inst.ecs_uuid
    client.delete_instances([inst.ecs_uuid], zone_code="cn-zhongwei-b")
    assert server.state.calls[-1][1] == {
        "ecsUuids": [inst.ecs_uuid], "deleteEip": True, "deleteEbs": True,
        "zoneCode": "cn-zhongwei-b",
    }  # fmt: skip
    client.wait_instance_deleted(inst.ecs_uuid, poll_s=0)
    assert client.get_instance(inst.ecs_uuid) is None


# --------------------------------------------------------------------------- billing guards


@pytest.mark.parametrize("billing", ["PrePaid", "PreDay", "PreWeek", "PreYear"])
def test_run_instances_rejects_prepaid_without_any_http_call(server, client, billing) -> None:
    with pytest.raises(ValueError, match="PostPaid"):
        client.run_instances(spec(billing_type=billing))
    assert server.state.calls == []


def test_run_instances_rejects_auto_renew_and_unknown_billing(server, client) -> None:
    with pytest.raises(ValueError, match="autoContinue"):
        client.run_instances(spec(auto_continue=True))
    with pytest.raises(ValueError, match="unknown billingType"):
        client.run_instances(spec(billing_type="Monthly"))
    assert server.state.calls == []


def test_prepaid_needs_explicit_override(server, client) -> None:
    client.run_instances(spec(billing_type="PrePaid", pay_period=1), allow_prepaid=True)
    assert server.state.count("RunInstances") == 1


def test_run_instances_is_never_retried_but_reads_are(server, client) -> None:
    server.state.http_fail["RunInstances"] = 502
    with pytest.raises(BlscApiError, match="HTTP 502"):
        client.run_instances(spec(), password="Ab1@cdefghijkl")
    assert server.state.count("RunInstances") == 1
    server.state.http_fail["DescribeZones"] = 503
    assert client.describe_zones()
    assert server.state.count("DescribeZones") == 2


# --------------------------------------------------------------------------- errors / waits


def test_api_error_carries_code_and_message_but_never_the_body(server, client) -> None:
    server.state.fail["RunInstances"] = (4001, "insufficient stock")
    with pytest.raises(BlscApiError) as info:
        client.run_instances(spec(), password="Zz9$secretpass")
    err = info.value
    assert err.code == 4001 and err.action == "RunInstances"
    assert "insufficient stock" in str(err)
    assert "Zz9$secretpass" not in str(err) and SK not in str(err) and AK not in str(err)


def test_network_error_is_a_clean_api_error() -> None:
    client = BlscClient(
        BlscCredentials(AK, SK), endpoint="http://127.0.0.1:1", sleep=lambda s: None, timeout_s=2
    )
    with pytest.raises(BlscApiError, match="network error"):
        client.describe_zones()


def test_wait_job_times_out_and_reports_failures(server, client) -> None:
    server.state.job_polls_until_done = 10**6
    jobs = client.run_instances(spec(), password="Ab1@cdefghijkl")
    ticks = iter(range(1000))
    client.clock = lambda: next(ticks)
    with pytest.raises(BlscTimeoutError, match="not done after 3s"):
        client.wait_job(jobs[0].job_uuid, timeout_s=3, poll_s=0)
    with pytest.raises(BlscTimeoutError, match="not Running"):
        client.wait_instance_running(jobs[0].resource_uuid, timeout_s=3, poll_s=0)


def test_wait_job_fails_fast_when_job_vanishes_and_parses_result(server, client) -> None:
    from chamber.cloud.blsc import Job

    parsed = Job.parse(
        {
            "jobUuid": "j-1",
            "type": "CreateECS",
            "done": True,
            "success": False,
            "result": "sold out",
        }
    )
    assert parsed.errmsg == "sold out"
    with pytest.raises(BlscApiError, match="no longer listed"):
        client.wait_job("job-does-not-exist", poll_s=0, max_missing_polls=2)


# --------------------------------------------------------------------------- credentials


def test_credentials_repr_redacts_both_keys() -> None:
    creds = BlscCredentials(AK, SK)
    for text in (repr(creds), str(creds), repr(BlscClient(creds))):
        assert AK not in text and SK not in text and "<redacted>" in text


def test_credentials_from_env_and_files(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("BLSC_ACCESS_KEY", raising=False)
    monkeypatch.delenv("BLSC_SECRET_KEY", raising=False)
    with pytest.raises(BlscCredentialsError, match="BLSC_ACCESS_KEY"):
        BlscCredentials.from_env()
    assert BlscCredentials.from_env({"BLSC_ACCESS_KEY": "a", "BLSC_SECRET_KEY": "b"}).secrets == (
        "a", "b",
    )  # fmt: skip
    env_file = tmp_path / "blsc.env"
    env_file.write_text(f"# comment\nexport BLSC_ACCESS_KEY={AK}\nBLSC_SECRET_KEY='{SK}'\n")
    assert BlscCredentials.from_file(env_file).secrets == (AK, SK)
    js = tmp_path / "blsc.json"
    js.write_text(json.dumps({"accessKey": AK, "secretKey": SK}))
    assert BlscCredentials.load(js).secrets == (AK, SK)
    bad = tmp_path / "bad"
    bad.write_text(f"something={SK}\n")
    with pytest.raises(BlscCredentialsError) as info:
        BlscCredentials.from_file(bad)
    assert SK not in str(info.value)
    with pytest.raises(BlscCredentialsError):
        BlscCredentials("", "x")


def test_endpoint_parsing_refuses_plain_http_off_loopback() -> None:
    assert parse_endpoint(None) == ("https", "ai.blsc.cn", 443)
    assert parse_endpoint("ai.blsc.cn") == ("https", "ai.blsc.cn", 443)
    assert parse_endpoint("http://127.0.0.1:8899") == ("http", "127.0.0.1", 8899)
    with pytest.raises(ValueError, match="https"):
        parse_endpoint("http://ai.blsc.cn")


# --------------------------------------------------------------------------- lifecycle actions


def _running(client) -> str:
    jobs = client.run_instances(spec(), password="Ab1@cdefghijkl")
    client.wait_job(jobs[0].job_uuid, poll_s=0)
    return jobs[0].resource_uuid


def test_stop_start_reboot_send_the_official_sdk_bodies(server, client) -> None:
    uuid = _running(client)
    stopped = client.stop_instances([uuid], zone_code="cn-zhongwei-b")
    assert stopped[0].resource_uuid == uuid
    assert server.state.calls[-1] == (
        "StopInstances",
        {"ecsUuids": [uuid], "stopType": "SOFT", "stoppedMode": "STOP_CHARGING",
         "releaseEip": False, "zoneCode": "cn-zhongwei-b"},
    )  # fmt: skip
    assert server.state.instances[uuid]["status"] == "Stopped"
    client.stop_instances([uuid], stop_type="hard", stopped_mode="KEEP_CHARGING", release_eip=True)
    assert server.state.calls[-1][1] == {
        "ecsUuids": [uuid], "stopType": "HARD", "stoppedMode": "KEEP_CHARGING", "releaseEip": True,
    }  # fmt: skip
    client.start_instances([uuid], zone_code="cn-zhongwei-b")
    assert server.state.calls[-1] == (
        "StartInstances", {"ecsUuids": [uuid], "zoneCode": "cn-zhongwei-b"}
    )  # fmt: skip
    assert server.state.instances[uuid]["status"] == "Running"
    client.reboot_instances([uuid])
    assert server.state.calls[-1] == ("RebootInstances", {"ecsUuids": [uuid], "stopType": "HARD"})
    client.reboot_instances([uuid], stop_type="SOFT", zone_code="cn-zhongwei-b")
    assert server.state.calls[-1][1]["stopType"] == "SOFT"


def test_lifecycle_actions_are_never_retried_and_validate_inputs(server, client) -> None:
    uuid = _running(client)
    before = len(server.state.calls)
    assert client.start_instances([]) == [] and len(server.state.calls) == before
    with pytest.raises(ValueError, match="stop_type"):
        client.stop_instances([uuid], stop_type="NUKE")
    with pytest.raises(ValueError, match="stop_type"):
        client.reboot_instances([uuid], stop_type="gentle")
    assert len(server.state.calls) == before  # refused before any HTTP call
    server.state.http_fail["StopInstances"] = 502
    with pytest.raises(BlscApiError):
        client.stop_instances([uuid])
    assert server.state.count("StopInstances") == 1  # a mutation: no blind retry


def test_cloud_blsc_start_stop_reboot_cli(server, tmp_path) -> None:
    from typer.testing import CliRunner

    from chamber.cli.main import app

    creds = tmp_path / "blsc.env"
    creds.write_text(f"BLSC_ACCESS_KEY={AK}\nBLSC_SECRET_KEY={SK}\n")
    client = BlscClient(BlscCredentials(AK, SK), endpoint=server.endpoint, sleep=lambda s: None)
    uuid = _running(client)
    runner = CliRunner()
    env = {"BLSC_ENDPOINT": server.endpoint}
    common = ["--credentials-file", str(creds), "--zone", "cn-zhongwei-b", uuid]

    out = runner.invoke(app, ["cloud", "blsc", "stop", *common], env=env)
    assert out.exit_code == 0, out.output
    assert f"stop\t{uuid}" in out.output
    body = server.state.calls[-1][1]
    assert (body["stopType"], body["stoppedMode"], body["releaseEip"]) == (
        "SOFT", "STOP_CHARGING", False,
    )  # fmt: skip
    out = runner.invoke(
        app,
        ["cloud", "blsc", "stop", "--stop-type", "HARD", "--keep-charging", "--release-eip",
         *common],
        env=env,
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    body = server.state.calls[-1][1]
    assert (body["stopType"], body["stoppedMode"], body["releaseEip"]) == (
        "HARD", "KEEP_CHARGING", True,
    )  # fmt: skip
    out = runner.invoke(app, ["cloud", "blsc", "start", *common], env=env)
    assert out.exit_code == 0 and server.state.calls[-1][0] == "StartInstances"
    out = runner.invoke(app, ["cloud", "blsc", "reboot", "--stop-type", "SOFT", *common], env=env)
    assert out.exit_code == 0 and server.state.calls[-1] == (
        "RebootInstances", {"ecsUuids": [uuid], "stopType": "SOFT", "zoneCode": "cn-zhongwei-b"}
    )  # fmt: skip
    before = len(server.state.calls)
    bad = runner.invoke(app, ["cloud", "blsc", "stop", "--stop-type", "NUKE", *common], env=env)
    assert bad.exit_code != 0 and len(server.state.calls) == before
    assert SK not in out.output + bad.output
