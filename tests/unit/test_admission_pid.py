"""Synthetic procfs and NVML. No GPU, namespaces or privileges required."""

import asyncio
from functools import partial

import pytest

from chamber.gpu.pool import GpuRequest
from chamber.rollout import admission, remote
from chamber.rollout.v1 import Trace
from tests.unit.test_rollout_remote import TASK
from tests.unit.test_rollout_stage3 import make_pool

HOST = "pid:[4026531836]"
POD = "pid:[4026540000]"


def process(proc, pid, namespace, *, parent=0, ids=None):
    entry = proc / str(pid)
    (entry / "ns").mkdir(parents=True)
    (entry / "ns/pid").symlink_to(namespace)
    if pid == "self":
        return
    (entry / "stat").write_text(f"{pid} (worker) S {parent} " + "0 " * 19 + "1024")
    if ids:
        (entry / "status").write_text("NSpid:\t" + "\t".join(map(str, ids)) + "\n")


class Driver:
    def __init__(self):
        self.graphics = {}
        self.compute = {}
        self.used = 0.125

    def nvmlInit_v2(self):
        return 0

    def nvmlShutdown(self):
        pass

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
        handle._obj.value = index + 1
        return 0

    def nvmlDeviceGetMemoryInfo(self, handle, mem):
        total = 16 if handle.value == 1 else 12
        mem._obj[0] = total * 2**30
        mem._obj[1] = int((total - self.used) * 2**30)
        return 0

    def _query(self, allocations, handle, count, records):
        entries = allocations if handle.value == 1 else {}
        count._obj.value = len(entries)
        for row, (pid, size) in zip(records, entries.items(), strict=False):
            row.pid = pid
            row.used = int(size * 2**30) if size is not None else 2**64 - 1
        return 0

    def nvmlDeviceGetGraphicsRunningProcesses_v3(self, *args):
        return self._query(self.graphics, *args)

    def nvmlDeviceGetComputeRunningProcesses_v3(self, *args):
        return self._query(self.compute, *args)


@pytest.fixture
def driver(monkeypatch):
    gpu = Driver()
    monkeypatch.setattr(admission.c, "CDLL", lambda _: gpu)
    monkeypatch.setattr(admission, "available_ram_gb", lambda: 80)
    return gpu


def test_host_proc_maps_only_own_namespace_and_counts_descendants_once(tmp_path, driver):
    process(tmp_path, "self", POD)
    process(tmp_path, 1, HOST)
    process(tmp_path, 700, POD, ids=[700, 7])
    process(tmp_path, 800, "pid:[800]", ids=[800, 7])
    process(tmp_path, 701, "pid:[701]", parent=700, ids=[701, 8, 1])
    driver.graphics = {700: 0.5, 701: 0.25, 800: 4}
    driver.compute = {701: 0.375}
    sample = admission.snapshot([0], {7}, proc=tmp_path)
    assert sample.usage[7][1] == {0: 0.875}
    assert not sample.unmapped


@pytest.mark.parametrize("ids", [None, [7], [500, 7]])
def test_host_proc_rejects_missing_or_inconsistent_mapping(tmp_path, driver, ids):
    process(tmp_path, "self", POD)
    process(tmp_path, 1, HOST)
    process(tmp_path, 700, POD, ids=ids)
    driver.graphics = {700: 0.5}
    assert admission.snapshot([0], {7}, proc=tmp_path).usage[7] == (0, {0: 0})


@pytest.mark.parametrize("ids", [None, [7], [7, 1]])
def test_local_proc_never_credits_numeric_collision(tmp_path, driver, ids):
    process(tmp_path, "self", POD)
    process(tmp_path, 1, POD)
    process(tmp_path, 7, POD, ids=ids)
    driver.graphics = {7: 0.5}
    sample = admission.snapshot([0], {7}, proc=tmp_path)
    assert sample.usage[7][0] > 0 and not sample.usage[7][1]
    assert sample.unmapped[0].allocations == {7: 0.5}


def test_host_direct_pid_without_status(tmp_path, driver):
    process(tmp_path, "self", HOST)
    process(tmp_path, 7, HOST)
    driver.graphics = {7: 0.5}
    assert admission.snapshot([0], {7}, proc=tmp_path).usage[7][1] == {0: 0.5}


@pytest.mark.parametrize(
    "noise", ["clean", "preexisting", "second_pid", "unknown_size", "drift", "lease", "churn"]
)
def test_unmapped_probe_and_stats(tmp_path, driver, noise):
    process(tmp_path, "self", POD)
    process(tmp_path, 1, POD, ids=[1])
    if noise == "preexisting":
        driver.compute = {80: 0.125}

    async def main():
        reader = partial(admission.snapshot, proc=tmp_path)
        async with make_pool(reader, 3, True) as pool:
            slot = await pool.acquire(TASK)
            assert slot.gpu_index == 0
            live, gpus = pool.live, pool.gpu_pool
            driver.graphics = {700: 0.5}
            driver.used += 0.5
            other = None
            if noise == "second_pid":
                driver.compute = {80: 0.125}
                driver.used += 0.125
            elif noise == "unknown_size":
                driver.compute = {80: None}
            elif noise == "drift":
                driver.used -= 0.125
            elif noise == "lease":
                other = gpus.try_acquire("other", GpuRequest("agent", 1, 1))
                assert other.gpu_indices == (0,)
            await live.sample(gpus)
            assert slot.lease.vram_gb == 2
            if noise == "churn":
                driver.graphics = {701: 0.5}
            slot.worker.worker.reset_completed = True
            _, free = await live.sample(gpus)
            app = remote.RolloutServer(pool, {("demo", "task"): TASK})
            stream = asyncio.StreamReader()
            stream.feed_data(b"GET /v1/stats HTTP/1.1\r\n\r\n")
            status, data = await app.dispatch(stream, Trace())
            budget = data["worker_budgets"]["world"]
            assert status == 200
            if noise == "clean":
                # Charge the whole card incl. its baseline, never credit a guessed PID.
                assert budget["calibration_status"] == "isolated_device_bound"
                assert budget["calibrated_gb"] == slot.lease.vram_gb == 0.875
                assert free[0] == 16 - driver.used - 1 - 2
                assert budget["boot_vram_gb"] == live.boot_vram(pool.pool_for(TASK)) == 2
                driver.compute = {80: 0.125}
                driver.used += 0.125
                await live.sample(gpus)
                assert slot.lease.vram_gb == 2
            else:
                assert budget["calibration_status"].startswith("unmapped_")
                assert budget["calibrated_gb"] is None and slot.lease.vram_gb == 2
            if other:
                await gpus.release(other)
            await pool.release(slot)

    asyncio.run(asyncio.wait_for(main(), 3))
