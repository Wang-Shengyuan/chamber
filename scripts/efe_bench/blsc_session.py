"""A BLSC GPU ECS VM for an interactive benchmark session, with Chamber's own `BlscEcsHost`
lifecycle.

    python blsc_session.py up   --state DIR [--zone cn-zhongwei-e --model
    ecs.sl-gpu.rtx5090.28c240g.2c64g]
    python blsc_session.py down --state DIR

`up`: plan + price cap (`BlscEcsHost.plan`), a ledger entry in `~/.chamber/blsc_active.json` BEFORE
`RunInstances`
(exactly as `chamber run --env blsc`), provision, SSH (password via SSH_ASKPASS, never argv),
Chamber's bootstrap
(Docker, Compose, NVIDIA Container Toolkit, uv, Chamber from this checkout) and a dead-man `shutdown
-h`. It then
authorizes a fresh session key (`DIR/id_ed25519`, never `~/.ssh`) so later commands need no
password, and writes
`DIR/session.json` (host, port, alias, ecs uuid, zone, price; no secrets). Any failure inside `up`
deletes the VM.

`down`: deletes this session's VM through the same `BlscEcsHost` delete path (DeleteInstances, wait
until gone,
ledger entry dropped) and writes `DIR/chamber-blsc-host.json` (duration, estimated cost). `chamber
cloud blsc cleanup
--yes` finds the VM through the ledger too.
"""

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

from chamber.cloud.blsc import BlscClient, BlscCredentials, Instance
from chamber.cloud.blsc_host import BlscEcsHost, BlscHostConfig

CREDS = Path("~/.chamber/blsc.env").expanduser()
# A fresh Ubuntu image runs apt (unattended-upgrades / cloud-init) right after boot: stop it and
# wait for the dpkg
# locks before Chamber's bootstrap calls apt-get (otherwise: "Could not get lock
# /var/lib/apt/lists/lock").
APT_PRELUDE = r"""
echo 'DPkg::Lock::Timeout "900";' | $SUDO tee /etc/apt/apt.conf.d/99chamber-lock-timeout >/dev/null
$SUDO systemctl stop unattended-upgrades apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1 ||
true
timeout 600 cloud-init status --wait >/dev/null 2>&1 || true
for _ in $(seq 1 200); do
  pgrep -x apt-get >/dev/null || pgrep -x apt >/dev/null || pgrep -x dpkg >/dev/null \
    || pgrep -f unattended-upgrade >/dev/null || break
  sleep 3
done
"""


def _host(args: argparse.Namespace, job_name: str) -> BlscEcsHost:
    client = BlscClient(BlscCredentials.load(CREDS))
    config = BlscHostConfig(
        zone=args.zone,
        model=args.model,
        image=args.image,
        disk_gb=args.disk_gb,
        max_hourly_cny=args.max_hourly_cny,
        max_minutes=args.max_minutes,
        network_type=args.network_type,
        network_size=args.network_size,
        boot_timeout_s=1200.0,
        bootstrap_prelude=APT_PRELUDE,
    )
    return BlscEcsHost(client, config, job_name=job_name, jobs_dir=args.state)


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def up(args: argparse.Namespace) -> int:
    # Background jobs start with SIGINT ignored: SIGINT / SIGTERM must reach the teardown below.
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)
    state: Path = args.state
    state.mkdir(parents=True, exist_ok=True)
    key = state / "id_ed25519"
    if not key.exists():
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "efe-bench", "-f", str(key)],
            check=True,
        )
    job = f"efe-bench-{time.strftime('%m%d%H%M')}"
    host = _host(args, job)
    plan = host.plan()
    print("plan " + json.dumps(plan.as_dict()), flush=True)
    t0 = time.time()
    try:
        inst = host.provision(plan)
        (state / "session.json").write_text(
            json.dumps(_session(host, inst, plan, t0, ready=False), indent=2) + "\n"
        )
        ssh = host.connect()
        host.bootstrap(ssh)
        pub = (key.with_suffix(".pub")).read_text().strip()
        r = ssh.run(
            "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys "
            "&& chmod 600 ~/.ssh/authorized_keys",
            input=(pub + "\n").encode(),
            timeout=60,
        )
        if r.returncode:
            raise RuntimeError(f"authorizing the session key failed: {r.stderr[-300:]}")
        (state / "session.json").write_text(
            json.dumps(_session(host, inst, plan, t0, ready=True), indent=2) + "\n"
        )
        print(f"ready: {inst.login_name or 'root'}@{inst.eip}:{inst.login_port or 22}", flush=True)
        return 0
    except BaseException as exc:
        host.error = f"{type(exc).__name__}: {exc}"
        print(f"up failed ({host.error}); deleting the VM", flush=True)
        host.teardown()
        raise


def _session(host: BlscEcsHost, inst: Instance, plan, t0: float, ready: bool) -> dict:
    return {
        "job_name": host.job_name,
        "alias": host.alias,
        "ecs_uuid": host.ecs_uuid,
        "zone_code": plan.spec.zone_code,
        "ecs_model": plan.spec.ecs_model,
        "image_name": plan.image.name,
        "root_disk_gb": plan.spec.root_disk_size,
        "hourly_price_cny": plan.hourly_price_cny,
        "host": inst.eip,
        "port": inst.login_port or 22,
        "user": inst.login_name or "root",
        "created_at_unix": t0,
        "created_at": host.created_at,
        "ready": ready,
    }


def down(args: argparse.Namespace) -> int:
    s = json.loads((args.state / "session.json").read_text())
    host = _host(argparse.Namespace(**{**vars(args), "zone": s["zone_code"]}), s["job_name"])
    host.alias = s["alias"]
    host.ecs_uuid = s["ecs_uuid"]
    host.created_at = s.get("created_at")
    host._run_requested = True  # this session's VM exists: delete it
    host._created_mono = time.monotonic() - (time.time() - s["created_at_unix"])
    host.plan_ = host.plan(enforce_cap=False)
    host.teardown()
    rec = host.record()
    print(json.dumps(rec, indent=2))
    return 0 if host.deleted else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("up", "down"))
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--zone", default="cn-zhongwei-e")
    ap.add_argument("--model", default="ecs.sl-gpu.rtx5090.28c240g.2c64g")
    ap.add_argument("--image", default="Ubuntu-22.04-CMD")
    ap.add_argument("--disk-gb", type=int, default=200)
    ap.add_argument("--max-hourly-cny", type=float, default=20.0)
    ap.add_argument("--max-minutes", type=int, default=90)
    ap.add_argument(
        "--network-type", default="Flow", help="EIP billing: Flow (per GB) or BandWidth"
    )
    ap.add_argument("--network-size", type=int, default=100, help="EIP Mbps")
    args = ap.parse_args()
    return up(args) if args.cmd == "up" else down(args)


if __name__ == "__main__":
    sys.exit(main())
