"""`chamber cloud blsc|ackcs|autodl ...`: inspect and manage cloud GPU hosts.

AutoDL manages standalone Container Instance Pro hosts. The BLSC and ACKCS
commands share `blsc_client` with `chamber run --env blsc|blsc-ackcs` in `chamber.cli.main`.
"""

import json
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from chamber.cli.common import fail

if TYPE_CHECKING:
    from chamber.cloud.autodl import AutodlClient

cloud_app = typer.Typer(help="Inspect and manage cloud GPU hosts.", no_args_is_help=True)
blsc_app = typer.Typer(
    help="BLSC (Beijing Supercomputing Center AI Cloud) PostPaid GPU ECS VMs.",
    no_args_is_help=True,
)
ackcs_app = typer.Typer(
    help="BLSC Container Cloud (ACKCS) PostPaid vGPU containers that run jobs with bwrap.",
    no_args_is_help=True,
)
autodl_app = typer.Typer(help="AutoDL Container Instance Pro GPU hosts.", no_args_is_help=True)
cloud_app.add_typer(blsc_app, name="blsc")
cloud_app.add_typer(ackcs_app, name="ackcs")
cloud_app.add_typer(autodl_app, name="autodl")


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


# --------------------------------------------------------------------------- cloud autodl

AutodlCredentialsOpt = Annotated[
    Path | None,
    typer.Option(
        "--credentials-file",
        help="Token file (default: AUTODL_TOKEN, then ~/.chamber/autodl.env).",
    ),
]
AutodlUuidArg = Annotated[str, typer.Argument(help="AutoDL Pro instance UUID (pro-...).")]
AutodlStopTimeout = Annotated[
    float, typer.Option("--timeout", min=1, help="Seconds to wait for shutdown per instance.")
]


@contextmanager
def _autodl_client(credentials_file: Path | None) -> Iterator["AutodlClient"]:
    """Turn credential, API, ledger and input errors into one clean CLI failure."""
    from chamber.cloud.autodl import AutodlClient, AutodlCredentials, AutodlError

    try:
        yield AutodlClient(AutodlCredentials.load(credentials_file))
    except (AutodlError, ValueError) as exc:
        fail(f"autodl: {exc}")


@autodl_app.command("balance")
def autodl_balance(credentials_file: AutodlCredentialsOpt = None) -> None:
    """Show AutoDL wallet balances in CNY."""
    with _autodl_client(credentials_file) as client:
        balance = client.balance()
        typer.echo(
            f"assets={balance.assets_cny:.3f} CNY\taccumulate={balance.accumulate_cny:.3f} CNY\t"
            f"voucher_balance={balance.voucher_balance_cny:.3f} CNY"
        )


@autodl_app.command("stock")
def autodl_stock(
    region: Annotated[str, typer.Option(help="AutoDL region sign.")],
    credentials_file: AutodlCredentialsOpt = None,
) -> None:
    """List idle and total GPU counts for one region."""
    with _autodl_client(credentials_file) as client:
        for gpu in client.gpu_stock(region):
            typer.echo(f"{gpu.gpu_name}\tidle={gpu.idle_gpu_num}\ttotal={gpu.total_gpu_num}")


@autodl_app.command("specs")
def autodl_specs() -> None:
    """Show local GPU model aliases and the default base image (no token required)."""
    from chamber.cloud.autodl import DEFAULT_BASE_IMAGE, GPU_SPEC_ALIASES

    for model, spec in GPU_SPEC_ALIASES.items():
        typer.echo(f"{model}\t{spec}")
    typer.echo(f"default image\t{DEFAULT_BASE_IMAGE}")


@autodl_app.command("images")
def autodl_images(credentials_file: AutodlCredentialsOpt = None) -> None:
    """List all your private AutoDL images."""
    with _autodl_client(credentials_file) as client:
        images = client.list_private_images()
        for image in images:
            typer.echo(
                f"{image.image_uuid}\t{image.name}\t{image.status}\t"
                f"{image.image_size if image.image_size is not None else ''}\t"
                f"{image.create_at or ''}"
            )
        typer.echo(f"{len(images)} image(s)", err=True)


@autodl_app.command("list")
def autodl_list(
    show_all: Annotated[
        bool, typer.Option("--all", help="Also list instances Chamber did not create.")
    ] = False,
    credentials_file: AutodlCredentialsOpt = None,
) -> None:
    """List AutoDL Pro instances, marking those recorded in this machine's ledger."""
    from chamber.cloud.autodl import ALIAS_PREFIX, AutodlLedger

    with _autodl_client(credentials_file) as client:
        tracked = {e["instance_uuid"] for e in AutodlLedger().entries()}
        shown = 0
        for inst in client.list_instances():
            mine = inst.instance_name.startswith(ALIAS_PREFIX)
            if not (mine or show_all):
                continue
            mark = "[chamber]" if mine else "[other]"
            if inst.instance_uuid in tracked:
                mark += "[ledger]"
            typer.echo(
                f"{mark}\t{inst.instance_uuid}\t{inst.instance_name}\t{inst.status}\t"
                f"{inst.region_sign}\t{inst.gpu_name}"
            )
            shown += 1
        typer.echo(f"{shown} instance(s)", err=True)


def _autodl_start_command(
    pubkey_file: Path | None, no_pubkey: bool, start_command: str | None
) -> str | None:
    from chamber.cloud.autodl import build_pubkey_start_command

    if no_pubkey and pubkey_file is not None:
        raise ValueError("--pubkey-file and --no-pubkey are mutually exclusive")
    if no_pubkey:
        return start_command
    path = (pubkey_file or Path("~/.ssh/id_ed25519.pub")).expanduser()
    if pubkey_file is None and not path.exists():
        return start_command
    try:
        key = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeError):
        raise ValueError(f"cannot read SSH public key {path}") from None
    # Strip just the file's terminating newline, never embedded lines or extra keys.
    key = key.removesuffix("\r\n") if key.endswith("\r\n") else key.removesuffix("\n")
    return build_pubkey_start_command(key, start_command)


@autodl_app.command("create")
def autodl_create(
    model: Annotated[
        str,
        typer.Option("--model", "--gpu", "--gpu-spec", help="GPU alias or exact gpu_spec_uuid."),
    ] = "5090",
    gpus: Annotated[int, typer.Option(min=1, help="GPU count.")] = 1,
    disk_gb: Annotated[
        int, typer.Option("--disk-gb", min=0, help="Extra system disk space in GB.")
    ] = 0,
    image: Annotated[
        str | None, typer.Option("--image", "--image-uuid", help="Image UUID (default: see specs).")
    ] = None,
    cuda_v_from: Annotated[int, typer.Option(min=0, help="Minimum CUDA version code.")] = 120,
    region: Annotated[
        list[str] | None,
        typer.Option("--region", "--data-center", help="Allowed data center (repeatable)."),
    ] = None,
    name: Annotated[str | None, typer.Option(help="Instance name, prefixed with chamber-.")] = None,
    pubkey_file: Annotated[
        Path | None, typer.Option(help="Public key (default: ~/.ssh/id_ed25519.pub if present).")
    ] = None,
    no_pubkey: Annotated[bool, typer.Option("--no-pubkey", help="Skip SSH key setup.")] = False,
    start_command: Annotated[str | None, typer.Option(help="Run after SSH key setup.")] = None,
    wait: Annotated[
        bool, typer.Option("--wait", help="Wait for running and show SSH access.")
    ] = False,
    timeout: Annotated[float, typer.Option(min=1, help="Seconds to wait for running.")] = 600,
    credentials_file: AutodlCredentialsOpt = None,
) -> None:
    """Create one billable AutoDL Pro instance and immediately record its UUID."""
    from chamber.cloud.autodl import ALIAS_PREFIX, DEFAULT_BASE_IMAGE, AutodlError, AutodlLedger

    with _autodl_client(credentials_file) as client:
        alias = name.strip() if name is not None else secrets.token_hex(4)
        if not alias or not alias.isprintable():
            raise ValueError("expected a non-empty, single-line instance name")
        if not alias.startswith(ALIAS_PREFIX):
            alias = ALIAS_PREFIX + alias
        command = _autodl_start_command(pubkey_file, no_pubkey, start_command)
        ledger = AutodlLedger()
        ledger.entries()  # Fail before billing if the ledger cannot be opened or parsed.
        try:
            uuid = client.create(
                model,
                req_gpu_amount=gpus,
                expand_system_disk_by_gb=disk_gb,
                image_uuid=image if image is not None else DEFAULT_BASE_IMAGE,
                cuda_v_from=cuda_v_from,
                data_center_list=region,
                instance_name=alias,
                start_command=command,
            )
        except AutodlError as exc:
            fail(f"autodl: {exc}. Check 'chamber cloud autodl list' for {alias} before retrying.")
        try:
            ledger.upsert(alias, instance_uuid=uuid)
        except AutodlError as exc:
            fail(
                f"autodl: created {uuid} but {exc}. To release: chamber cloud autodl release {uuid}"
            )
        typer.echo(f"created\t{uuid}\t{alias}")
        if wait:
            client.wait_running(uuid, timeout_s=timeout)
            snapshot = client.snapshot(uuid)
            typer.echo(json.dumps(snapshot.as_dict(), indent=2, ensure_ascii=False))
            if snapshot.proxy_host and snapshot.ssh_port:
                typer.echo(f"ssh\t{snapshot.proxy_host}:{snapshot.ssh_port}")


@autodl_app.command("snapshot")
def autodl_snapshot(
    instance_uuid: AutodlUuidArg, credentials_file: AutodlCredentialsOpt = None
) -> None:
    """Show instance details and SSH endpoint without login secrets."""
    with _autodl_client(credentials_file) as client:
        typer.echo(
            json.dumps(client.snapshot(instance_uuid).as_dict(), indent=2, ensure_ascii=False)
        )


@autodl_app.command("power-on")
def autodl_power_on(
    instance_uuid: AutodlUuidArg,
    start_command: Annotated[str | None, typer.Option(help="Command to run on startup.")] = None,
    credentials_file: AutodlCredentialsOpt = None,
) -> None:
    """Start a stopped instance with GPU billing."""
    with _autodl_client(credentials_file) as client:
        client.power_on(instance_uuid, start_command=start_command)
        typer.echo(f"power-on\t{instance_uuid}")


@autodl_app.command("power-off")
def autodl_power_off(
    instance_uuid: AutodlUuidArg, credentials_file: AutodlCredentialsOpt = None
) -> None:
    """Power off an instance without releasing it."""
    with _autodl_client(credentials_file) as client:
        client.power_off(instance_uuid)
        typer.echo(f"power-off\t{instance_uuid}")


@autodl_app.command("save-image")
def autodl_save_image(
    instance_uuid: AutodlUuidArg,
    name: Annotated[str, typer.Option(help="Name for the new private image.")],
    stop_first: Annotated[
        bool,
        typer.Option("--stop-first", help="Power off and wait for shutdown before saving."),
    ] = False,
    timeout: AutodlStopTimeout = 120,
    credentials_file: AutodlCredentialsOpt = None,
) -> None:
    """Save a stopped instance as a private image and print its UUID."""
    with _autodl_client(credentials_file) as client:
        typer.echo(client.save_image(instance_uuid, name, stop_first=stop_first, timeout_s=timeout))


@autodl_app.command("release")
def autodl_release(
    instance_uuid: AutodlUuidArg,
    timeout: AutodlStopTimeout = 120,
    credentials_file: AutodlCredentialsOpt = None,
) -> None:
    """Stop and permanently release one instance by its exact UUID."""
    from chamber.cloud.autodl import AutodlError, AutodlLedger

    with _autodl_client(credentials_file) as client:
        client.stop_and_release(instance_uuid, timeout_s=timeout)
        try:
            AutodlLedger().remove(instance_uuid)
        except AutodlError as exc:
            fail(f"autodl: released {instance_uuid}, but the ledger could not be updated: {exc}")
        typer.echo(f"released\t{instance_uuid}")


@autodl_app.command("cleanup")
def autodl_cleanup(
    yes: Annotated[
        bool, typer.Option("--yes", help="Apply the preview (default: dry run).")
    ] = False,
    ledger_only: Annotated[
        bool, typer.Option("--ledger-only", help="Only instances tracked on this machine.")
    ] = False,
    timeout: AutodlStopTimeout = 120,
    credentials_file: AutodlCredentialsOpt = None,
) -> None:
    """Preview release of all live chamber-* instances and removal of stale ledger entries."""
    from chamber.cloud.autodl import AutodlLedger, cleanup, cleanup_candidates

    with _autodl_client(credentials_file) as client:
        ledger = AutodlLedger()
        items = cleanup_candidates(client, ledger, ledger_only=ledger_only)
        if not items:
            typer.echo("nothing to clean up")
            return
        for item in items:
            action = "RELEASE" if item.action == "release" else "forget"
            typer.echo(
                f"{action}\t{item.instance_uuid}\t{item.alias}\t{item.status}\t({item.source})"
            )
        if not yes:
            typer.echo("dry run: pass --yes to release the instances above and update the ledger")
            return
        failed = False
        for item in cleanup(client, ledger, items, timeout_s=timeout):
            if item.error:
                failed = True
                typer.secho(f"failed: {item.instance_uuid}: {item.error}", err=True, fg="red")
            else:
                verb = "released" if item.action == "release" else "forgot"
                typer.echo(f"{verb}\t{item.instance_uuid}")
        if failed:
            raise typer.Exit(1)


__all__ = ["ackcs_app", "autodl_app", "blsc_app", "blsc_client", "cloud_app"]
