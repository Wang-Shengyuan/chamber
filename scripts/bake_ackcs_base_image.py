#!/usr/bin/env python3
"""Bake a Chamber base custom image on BLSC Container Cloud (ACKCS).

    .venv/bin/python scripts/bake_ackcs_base_image.py --dry-run
    .venv/bin/python scripts/bake_ackcs_base_image.py --credentials-file ~/.chamber/blsc.env

Provisions one cheap 0.1-GPU builder container, runs `BlscAckcsHost.bootstrap()` (bubblewrap,
setpriv, uv, Python 3.12, the Chamber `.venv`), snapshots it with `ackci/CreateImages` and
waits for the image, then deletes the builder container in a `finally` (the host ledger keeps
the container listed until deletion is confirmed). Use the printed uuid with
`chamber run ... --ackcs-image <imageUuid>` to skip the slow bootstrap.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from chamber.cloud.blsc import BlscApiError, BlscClient, BlscCredentials
from chamber.cloud.blsc_ackcs import BlscAckcsConfig, BlscAckcsHost


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--credentials-file", type=Path, default=None)
    p.add_argument("--zone", default="cn-zhongwei-ec")
    p.add_argument("--model", default="5090")
    p.add_argument("--gpus", type=float, default=0.1)
    p.add_argument("--alias", default="chamber-base-v1", help="custom image name")
    p.add_argument("--description", default="Chamber bwrap+uv+py3.12 base image")
    p.add_argument("--max-hourly-cny", type=float, default=1.0)
    p.add_argument("--max-minutes", type=int, default=15)
    p.add_argument("--image-timeout-s", type=float, default=1500.0)
    p.add_argument("--jobs-dir", type=Path, default=Path("/tmp/ackcs_bake_jobs"))
    p.add_argument(
        "--keep-charging",
        type=lambda v: bool(int(v)),
        default=False,
        help="StopServices stoppedMode: 0 = STOP_CHARGING (default), 1 = KEEP_CHARGING",
    )
    p.add_argument("--dry-run", action="store_true", help="plan and price only; create nothing")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    client = BlscClient(BlscCredentials.load(args.credentials_file))
    config = BlscAckcsConfig(
        zone=args.zone,
        model=args.model,
        gpus=args.gpus,
        max_hourly_cny=args.max_hourly_cny,
        max_minutes=args.max_minutes,
        dry_run=args.dry_run,
    )
    host = BlscAckcsHost(client, config, job_name="bake-chamber-base", jobs_dir=args.jobs_dir)
    existing = host.api.describe_custom_images(args.zone, alias_name=args.alias)
    if existing:
        print(f"bake: image {args.alias!r} already exists: {existing[0].image_uuid}")
        return 1
    plan = host.plan()
    print(f"bake: plan {plan.spec.service_model} @ {plan.hourly_price_cny:.4f} CNY/h", flush=True)
    if args.dry_run:
        return 0

    started = time.monotonic()
    image_uuid: str | None = None
    snapshot_s: float | None = None
    try:
        host.provision(plan)
        ssh = host.connect()
        host.bootstrap(ssh)
        assert host.service_uuid is not None
        t0 = time.monotonic()
        # BLSC: "只有已关机的容器实例支持创建自定义镜像" - only a stopped container can be imaged.
        stop_jobs = []
        for attempt in range(4):  # StopServices is idempotent; BLSC's gateway 503s sometimes
            try:
                stop_jobs = host.api.stop_services(
                    [host.service_uuid], args.zone, keep_charging=args.keep_charging
                )
                break
            except BlscApiError as exc:
                if attempt == 3 or exc.http_status != 503:
                    raise
                print(f"bake: StopServices 503, retrying ({attempt + 1})", flush=True)
                time.sleep(10.0)
        print(f"bake: StopServices -> {[j.job_uuid for j in stop_jobs]}", flush=True)
        for j in stop_jobs:
            if j.job_uuid:
                host.api.wait_job(j.job_uuid, zone=args.zone, timeout_s=300.0, poll_s=5.0)
        stopped = host.api.wait_service_stopped(host.service_uuid, args.zone)
        print(f"bake: service status {stopped.status}", flush=True)
        jobs = host.api.create_image(args.zone, host.service_uuid, args.alias, args.description)
        print(f"bake: CreateImages -> {[j.job_uuid for j in jobs]}", flush=True)
        if jobs and jobs[0].job_uuid:
            host.api.wait_job(
                jobs[0].job_uuid, zone=args.zone, timeout_s=args.image_timeout_s, poll_s=5.0
            )
        deadline = time.monotonic() + args.image_timeout_s
        while True:
            found = host.api.describe_custom_images(args.zone, alias_name=args.alias)
            if found:
                image_uuid = found[0].image_uuid
                print(f"bake: image {found[0].as_dict()}", flush=True)
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"image {args.alias!r} not listed after job completion")
            time.sleep(5.0)
        snapshot_s = time.monotonic() - t0
    finally:
        host.teardown()
    leaked = host.api.list_all_services(args.zone)
    print(f"bake: imageUuid={image_uuid}")
    print(f"bake: snapshot_s={snapshot_s} total_s={time.monotonic() - started:.1f}")
    print(f"bake: builder deleted={host.deleted}; {len(leaked)} service(s) left in {args.zone}")
    return 0 if image_uuid and host.deleted and not leaked else 1


if __name__ == "__main__":
    sys.exit(main())
