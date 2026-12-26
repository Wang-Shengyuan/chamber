"""`chamber cloud blsc|ackcs ...`: inspect and clean up BLSC cloud GPU hosts.

The standalone BLSC / ACKCS subcommands (zones, GPUs, images, prices, live hosts, custom
images, cleanup). `chamber run --env blsc|blsc-ackcs` itself lives in `chamber.cli.main`;
it shares `blsc_client` from here.
"""

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from chamber.cli.common import fail

cloud_app = typer.Typer(help="Cloud GPU hosts for `chamber run --env ...`.", no_args_is_help=True)
blsc_app = typer.Typer(
    help="BLSC (Beijing Supercomputing Center AI Cloud) PostPaid GPU ECS VMs.",
    no_args_is_help=True,
)
ackcs_app = typer.Typer(
    help="BLSC Container Cloud (ACKCS) PostPaid vGPU containers that run jobs with bwrap.",
    no_args_is_help=True,
)
cloud_app.add_typer(blsc_app, name="blsc")
cloud_app.add_typer(ackcs_app, name="ackcs")


def blsc_client(credentials_file: Path | None):
    """A `BlscClient` from `credentials_file` (default: the BLSC_* env vars)."""
    from chamber.cloud.blsc import BlscClient, BlscCredentials, BlscCredentialsError

    try:
        return BlscClient(BlscCredentials.load(credentials_file))
    except (BlscCredentialsError, ValueError) as exc:
        fail(f"blsc: {exc}")


# --------------------------------------------------------------------------- cloud blsc

BlscCredentialsOpt = Annotated[
    Path | None,
    typer.Option(
        "--credentials-file",
        help="File with BLSC_ACCESS_KEY / BLSC_SECRET_KEY (default: those env vars).",
    ),
]


def _blsc_call(fn):
    """Run a BLSC call; API / credential errors become a clean CLI failure."""
    from chamber.cloud.blsc import BlscError

    try:
        return fn()
    except BlscError as exc:
        fail(f"blsc: {exc}")


@blsc_app.command("zones")
def blsc_zones(credentials_file: BlscCredentialsOpt = None) -> None:
    """List BLSC zones."""
    client = blsc_client(credentials_file)
    for zone in _blsc_call(client.describe_zones):
        typer.echo(f"{zone.zone_code}\t{zone.zone_name or ''}\t{zone.region_name or ''}")


@blsc_app.command("gpus")
def blsc_gpus(
    zone: Annotated[str | None, typer.Option(help="Zone code (default: every zone).")] = None,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """List GPU instance types (ecsModel) per zone."""
    client = blsc_client(credentials_file)
    zones = [zone] if zone else [z.zone_code for z in _blsc_call(client.describe_zones)]
    for code in zones:
        for t in _blsc_call(lambda c=code: client.describe_instance_types(c)):
            if t.gpus > 0:
                typer.echo(
                    f"{code}\t{t.model}\tgpus={t.gpus:g}\tgpu_mem={t.gpu_memory_gb}GB\t"
                    f"cpus={t.cpus}\tmem={t.memory_gb}GB\t{t.vhost_type or ''}"
                )


@blsc_app.command("images")
def blsc_images(
    zone: Annotated[str, typer.Option(help="Zone code.")],
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """List images of one zone."""
    client = blsc_client(credentials_file)
    for image in _blsc_call(lambda: client.describe_images(zone)):
        typer.echo(
            f"{image.image_id}\t{image.name}\t{image.os or ''}\t{image.vhost_type or ''}\t"
            f"min_disk={image.min_disk_gb}GB"
        )


@blsc_app.command("price")
def blsc_price(
    zone: Annotated[str | None, typer.Option(help="Zone code (default: per-GPU zones).")] = None,
    model: Annotated[str, typer.Option(help="4090 | 5090 | an exact ecsModel.")] = "4090",
    image: Annotated[str | None, typer.Option(help="Image id or name.")] = None,
    disk_gb: Annotated[int, typer.Option(min=20, help="Root disk GB.")] = 100,
    max_hourly_cny: Annotated[float, typer.Option(min=0.01, help="Cap to compare against.")] = 10.0,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """Resolve the VM spec `--env blsc` would create and quote it (read-only; creates nothing)."""
    from chamber.cloud.blsc_host import BlscEcsHost, BlscHostConfig

    client = blsc_client(credentials_file)
    config = BlscHostConfig(
        zone=zone, model=model, image=image, disk_gb=disk_gb, max_hourly_cny=max_hourly_cny
    )
    host = BlscEcsHost(client, config, job_name="price", log=lambda m: typer.echo(m, err=True))
    plan = _blsc_call(lambda: host.plan(enforce_cap=False))
    typer.echo(json.dumps(plan.as_dict(), indent=2))
    verdict = "within" if plan.hourly_price_cny <= max_hourly_cny else "ABOVE"
    typer.echo(f"{plan.hourly_price_cny:.4f} CNY/hour: {verdict} the {max_hourly_cny:.2f} cap")


@blsc_app.command("list")
def blsc_list(
    show_all: Annotated[
        bool, typer.Option("--all", help="Also list instances Chamber did not create.")
    ] = False,
    zone: Annotated[str | None, typer.Option(help="Zone code (default: every zone).")] = None,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """List live ECS instances, marking the Chamber-created (`chamber-*`) ones."""
    from chamber.cloud.blsc_host import ALIAS_PREFIX, ActiveLedger

    client = blsc_client(credentials_file)
    ledger_aliases = {e["alias"] for e in ActiveLedger().entries()}
    shown = 0
    for inst in _blsc_call(lambda: client.list_instances(zone_code=zone)):
        mine = (inst.alias or "").startswith(ALIAS_PREFIX)
        if not (mine or show_all):
            continue
        mark = "[chamber]" if mine else "[other]"
        if inst.alias in ledger_aliases:
            mark += "[ledger]"
        typer.echo(
            f"{mark}\t{inst.ecs_uuid}\t{inst.alias or ''}\t{inst.status or ''}\t"
            f"{inst.zone_code or ''}\t{inst.model or ''}\t{inst.billing_type or ''}\t"
            f"{inst.eip or ''}\t{inst.created_time or ''}"
        )
        shown += 1
    typer.echo(f"{shown} instance(s)", err=True)


@blsc_app.command("cleanup")
def blsc_cleanup(
    yes: Annotated[
        bool, typer.Option("--yes", help="Actually delete (default: dry-run preview).")
    ] = False,
    ledger_only: Annotated[
        bool,
        typer.Option(help="Only this machine's ledger, not every live chamber-* instance."),
    ] = False,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """Delete orphaned Chamber VMs (ledger + live `chamber-*`); a preview unless `--yes`."""
    from chamber.cloud.blsc_host import ActiveLedger, cleanup, cleanup_candidates

    client = blsc_client(credentials_file)
    ledger = ActiveLedger()
    items = _blsc_call(lambda: cleanup_candidates(client, ledger, ledger_only=ledger_only))
    if not items:
        typer.echo("nothing to clean up")
        return
    for item in items:
        typer.echo(
            f"{'DELETE' if item.action == 'delete' else 'forget'}\t{item.ecs_uuid or '-'}\t"
            f"{item.alias or ''}\t{item.status or ''}\t{item.zone_code or ''}\t({item.source})"
        )
    if not yes:
        typer.echo("dry run: pass --yes to delete the instances above and update the ledger")
        return
    failed = 0
    for item in cleanup(client, ledger, items):
        if item.error:
            failed += 1
            typer.secho(f"failed: {item.ecs_uuid or item.alias}: {item.error}", err=True, fg="red")
        else:
            typer.echo(f"{'deleted' if item.action == 'delete' else 'forgot'} {item.alias}")
    if failed:
        raise typer.Exit(1)


InstanceUuidsArg = Annotated[list[str], typer.Argument(help="ECS instance UUID(s) (ecsUuid).")]
ZoneOpt = Annotated[str | None, typer.Option("--zone", help="Zone code of the instance(s).")]


def _echo_jobs(action: str, jobs: list[Any]) -> None:
    for job in jobs:
        typer.echo(f"{action}\t{job.resource_uuid or '-'}\tjob={job.job_uuid or '-'}")


@blsc_app.command("start")
def blsc_start(
    ecs_uuids: InstanceUuidsArg,
    zone: ZoneOpt = None,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """Start stopped ECS instances (`ecs/StartInstances`; PostPaid billing resumes)."""
    client = blsc_client(credentials_file)
    jobs = _blsc_call(lambda: client.start_instances(ecs_uuids, zone_code=zone))
    _echo_jobs("start", jobs)


@blsc_app.command("stop")
def blsc_stop(
    ecs_uuids: InstanceUuidsArg,
    zone: ZoneOpt = None,
    stop_type: Annotated[
        str, typer.Option("--stop-type", help="SOFT (graceful, default) | HARD (power off).")
    ] = "SOFT",
    stop_charging: Annotated[
        bool,
        typer.Option(
            "--stop-charging/--keep-charging",
            help="stoppedMode STOP_CHARGING (default: no GPU billing while stopped) or "
            "KEEP_CHARGING (keeps the resources reserved, still billed).",
        ),
    ] = True,
    release_eip: Annotated[
        bool, typer.Option("--release-eip", help="Also release the instance's EIP.")
    ] = False,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """Stop ECS instances (`ecs/StopInstances`; default SOFT + STOP_CHARGING)."""
    client = blsc_client(credentials_file)
    mode = "STOP_CHARGING" if stop_charging else "KEEP_CHARGING"
    try:
        jobs = _blsc_call(
            lambda: client.stop_instances(
                ecs_uuids,
                zone_code=zone,
                stop_type=stop_type,
                stopped_mode=mode,
                release_eip=release_eip,
            )
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--stop-type") from exc
    _echo_jobs("stop", jobs)


@blsc_app.command("reboot")
def blsc_reboot(
    ecs_uuids: InstanceUuidsArg,
    zone: ZoneOpt = None,
    stop_type: Annotated[str, typer.Option("--stop-type", help="HARD (default) | SOFT.")] = "HARD",
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """Reboot ECS instances (`ecs/RebootInstances`)."""
    client = blsc_client(credentials_file)
    try:
        jobs = _blsc_call(
            lambda: client.reboot_instances(ecs_uuids, zone_code=zone, stop_type=stop_type)
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--stop-type") from exc
    _echo_jobs("reboot", jobs)


# --------------------------------------------------------------------------- cloud ackcs


def _ackcs_api(credentials_file: Path | None):
    from chamber.cloud.blsc_ackcs import AckcsClient

    return AckcsClient(blsc_client(credentials_file), log=lambda m: typer.echo(m, err=True))


@ackcs_app.command("zones")
def ackcs_zones(credentials_file: BlscCredentialsOpt = None) -> None:
    """List ACKCS zones (container zone codes, distinct from the ECS ones)."""
    api = _ackcs_api(credentials_file)
    types = _blsc_call(api.list_service_types)
    counts: dict[str, list[int]] = {}
    for t in types:
        row = counts.setdefault(t.zone_code, [0, 0])
        row[0] += 1
        row[1] += t.gpus > 0
    for zone, (total, gpu) in counts.items():
        typer.echo(f"{zone}\tservice_types={total}\tgpu_types={gpu}")


@ackcs_app.command("gpus")
def ackcs_gpus(
    zone: Annotated[str | None, typer.Option(help="ACKCS zone code (default: every zone).")] = None,
    model: Annotated[str | None, typer.Option(help="serviceModel substring, e.g. 5090.")] = None,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """List GPU service types (serviceModel) per ACKCS zone."""
    from chamber.cloud.blsc_ackcs import model_matches

    api = _ackcs_api(credentials_file)
    for t in _blsc_call(lambda: api.list_service_types(zone)):
        if t.gpus > 0 and model_matches(t, model):
            typer.echo(
                f"{t.zone_code}\t{t.model}\tgpus={t.gpus:g}\tgpu_mem={t.gpu_memory_gb}GB\t"
                f"cpus={t.cpus}\tmem={t.memory_gb}GB\t{t.service_type or ''}"
            )


@ackcs_app.command("images")
def ackcs_images(
    zone: Annotated[str, typer.Option(help="ACKCS zone code.")],
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """List public container images of one ACKCS zone."""
    api = _ackcs_api(credentials_file)
    for image in _blsc_call(lambda: api.list_public_images(zone)):
        typer.echo(
            f"{image.image_uuid}\t{image.name}\t{image.os or ''}\t{image.vhost_type or ''}\t"
            f"{image.platform or ''}"
        )


@ackcs_app.command("price")
def ackcs_price(
    paths: Annotated[
        list[Path] | None,
        typer.Argument(help="Task dirs whose declared VRAM drives the auto GPU tier."),
    ] = None,
    zone: Annotated[str | None, typer.Option(help="ACKCS zone code (default: every zone).")] = None,
    model: Annotated[str | None, typer.Option(help="serviceModel substring or exact.")] = None,
    gpus: Annotated[
        float | None,
        typer.Option(min=0.01, help="GPU fraction (default: auto from the tasks' VRAM)."),
    ] = None,
    image: Annotated[str | None, typer.Option(help="Image uuid or name substring.")] = None,
    max_hourly_cny: Annotated[float, typer.Option(min=0.01, help="Cap to compare against.")] = 5.0,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """Resolve the container `--env blsc-ackcs` would create and quote it (creates nothing)."""
    from chamber.cloud.blsc_ackcs import BlscAckcsConfig, BlscAckcsHost

    client = blsc_client(credentials_file)
    config = BlscAckcsConfig(
        zone=zone, model=model, gpus=gpus, image=image, max_hourly_cny=max_hourly_cny
    )
    host = BlscAckcsHost(client, config, job_name="price", log=lambda m: typer.echo(m, err=True))
    plan = _blsc_call(lambda: host.plan(enforce_cap=False, task_dirs=paths or None))
    typer.echo(json.dumps(plan.as_dict(), indent=2, ensure_ascii=False))
    verdict = "within" if plan.hourly_price_cny <= max_hourly_cny else "ABOVE"
    typer.echo(f"{plan.hourly_price_cny:.4f} CNY/hour: {verdict} the {max_hourly_cny:.2f} cap")


@ackcs_app.command("custom-images")
def ackcs_custom_images(
    zone: Annotated[str, typer.Option(help="ACKCS zone code.")],
    name: Annotated[str | None, typer.Option(help="Only images with this alias.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON instead of a table.")] = False,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """List your saved (`ackci`) container images of one ACKCS zone."""
    api = _ackcs_api(credentials_file)
    images = _blsc_call(lambda: api.describe_custom_images(zone, alias_name=name))
    if as_json:
        typer.echo(json.dumps([i.as_dict() for i in images], indent=2, ensure_ascii=False))
        return
    for image in images:
        typer.echo(
            f"{image.image_uuid}\t{image.name}\t{image.status or ''}\t{image.os or ''}\t"
            f"{image.vhost_type or ''}\t{image.created_time or ''}\t{image.description or ''}"
        )
    typer.echo(f"{len(images)} custom image(s)", err=True)


@ackcs_app.command("snapshot")
def ackcs_snapshot(
    service_uuid: Annotated[str, typer.Argument(help="Running ACKCS service to snapshot.")],
    zone: Annotated[str, typer.Option(help="ACKCS zone code of the service.")],
    name: Annotated[str, typer.Option(help="Alias of the new custom image.")],
    desc: Annotated[str, typer.Option(help="Image description.")] = "",
    wait: Annotated[bool, typer.Option(help="Wait for the ack_job to finish.")] = True,
    timeout: Annotated[float, typer.Option(min=1, help="--wait limit in seconds.")] = 600.0,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """Save a service's container as a custom image (`ackci/CreateImages`)."""
    api = _ackcs_api(credentials_file)
    try:
        jobs = _blsc_call(lambda: api.create_image(zone, service_uuid, name, desc))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    job = jobs[0] if jobs else None
    result: dict[str, Any] = {
        "service_uuid": service_uuid,
        "zone_code": zone,
        "alias_name": name,
        "job_uuid": job.job_uuid if job else None,
        "image_uuid": job.resource_uuid if job else None,
        "done": job.done if job else None,
        "success": job.success if job else None,
    }
    if wait and job and job.job_uuid:
        done = _blsc_call(lambda: api.wait_job(job.job_uuid, zone=zone, timeout_s=timeout))
        if done is not None:
            result.update(
                done=done.done,
                success=done.success,
                image_uuid=done.resource_uuid or result["image_uuid"],
            )
    if wait and not result["image_uuid"]:
        found = _blsc_call(lambda: api.describe_custom_images(zone, alias_name=name))
        result["image_uuid"] = found[0].image_uuid if found else None
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
    if not wait:
        typer.echo("not waiting: see `chamber cloud ackcs custom-images --zone ...`", err=True)


@ackcs_app.command("delete-image")
def ackcs_delete_image(
    image_uuid: Annotated[str, typer.Argument(help="Custom image uuid (see custom-images).")],
    zone: Annotated[str, typer.Option(help="ACKCS zone code of the image.")],
    yes: Annotated[
        bool, typer.Option("--yes", help="Actually delete (default: dry-run preview).")
    ] = False,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """Delete one of your custom images (`ackci/DeleteImages`); a preview unless `--yes`."""
    api = _ackcs_api(credentials_file)
    found = _blsc_call(lambda: api.describe_custom_images(zone, image_uuid=image_uuid))
    if not found:
        fail(
            f"ackcs: no custom image {image_uuid} in {zone}; see `chamber cloud ackcs "
            "custom-images`"
        )
    image = found[0]
    typer.echo(f"DELETE\t{image.image_uuid}\t{image.name}\t{image.status or ''}\t{zone}")
    if not yes:
        typer.echo("dry run: pass --yes to delete the custom image above")
        return
    _blsc_call(lambda: api.delete_images(zone, [image.image_uuid]))
    typer.echo(f"deleted {image.image_uuid}")


@ackcs_app.command("list")
def ackcs_list(
    show_all: Annotated[
        bool, typer.Option("--all", help="Also list services Chamber did not create.")
    ] = False,
    zone: Annotated[str | None, typer.Option(help="ACKCS zone code (default: every zone).")] = None,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """List live ACKCS services, marking the Chamber-created (`chamber-*`) ones."""
    from chamber.cloud.blsc_ackcs import AckcsLedger
    from chamber.cloud.blsc_host import ALIAS_PREFIX

    api = _ackcs_api(credentials_file)
    ledger_aliases = {e["alias"] for e in AckcsLedger().entries()}
    shown = 0
    for svc in _blsc_call(lambda: api.list_all_services(zone)):
        mine = (svc.alias or "").startswith(ALIAS_PREFIX)
        if not (mine or show_all):
            continue
        mark = "[chamber]" if mine else "[other]"
        if svc.alias in ledger_aliases:
            mark += "[ledger]"
        typer.echo(
            f"{mark}\t{svc.uuid}\t{svc.alias or ''}\t{svc.status or ''}\t{svc.zone_code or ''}\t"
            f"{svc.model or ''}\t{svc.billing_type or ''}\t{svc.created_time or ''}"
        )
        shown += 1
    typer.echo(f"{shown} service(s)", err=True)


@ackcs_app.command("cleanup")
def ackcs_cleanup_cmd(
    yes: Annotated[
        bool, typer.Option("--yes", help="Actually delete (default: dry-run preview).")
    ] = False,
    ledger_only: Annotated[
        bool,
        typer.Option(help="Only this machine's ledger, not every live chamber-* service."),
    ] = False,
    credentials_file: BlscCredentialsOpt = None,
) -> None:
    """Delete orphaned Chamber containers (ledger + live `chamber-*`); a preview unless `--yes`."""
    from chamber.cloud.blsc_ackcs import AckcsLedger, ackcs_cleanup, ackcs_cleanup_candidates

    api = _ackcs_api(credentials_file)
    ledger = AckcsLedger()
    items = _blsc_call(lambda: ackcs_cleanup_candidates(api, ledger, ledger_only=ledger_only))
    if not items:
        typer.echo("nothing to clean up")
        return
    for item in items:
        typer.echo(
            f"{'DELETE' if item.action == 'delete' else 'forget'}\t{item.service_uuid or '-'}\t"
            f"{item.alias or ''}\t{item.status or ''}\t{item.zone_code or ''}\t({item.source})"
        )
    if not yes:
        typer.echo("dry run: pass --yes to delete the services above and update the ledger")
        return
    failed = 0
    for item in ackcs_cleanup(api, ledger, items):
        if item.error:
            failed += 1
            typer.secho(
                f"failed: {item.service_uuid or item.alias}: {item.error}", err=True, fg="red"
            )
        else:
            typer.echo(f"{'deleted' if item.action == 'delete' else 'forgot'} {item.alias}")
    if failed:
        raise typer.Exit(1)


__all__ = ["ackcs_app", "blsc_app", "blsc_client", "cloud_app"]
