"""`chamber generate` (mutate / from-assets / validate) and `chamber validate-scene`.

Mounted by `chamber.cli.main` as `app.add_typer(generate_app, name="generate")`, plus
`app.command("validate-scene")(validate_scene_command)` as a top-level alias.
"""

import json
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from chamber.generate.mutate import GenerateError

generate_app = typer.Typer(
    name="generate",
    help="Generate perturbed or Real2Sim Chamber task packs.",
    no_args_is_help=True,
)


def _fail(message: str, code: int = 2) -> None:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code)


def _invalid(what: str, exc: ValidationError) -> None:
    lines = [
        f"  {'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in exc.errors()
    ]
    _fail(f"invalid {what}:\n" + "\n".join(lines))


@generate_app.command("mutate")
def mutate_cmd(
    base_task: Annotated[Path, typer.Argument(help="The Chamber task directory to perturb.")],
    spec: Annotated[
        Path, typer.Option("--spec", "-s", help="chamber.mutation/0.1 spec (YAML / JSON).")
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="Directory for the variants.")],
    count: Annotated[int | None, typer.Option(help="Override the spec's `count`.", min=1)] = None,
    seed: Annotated[int | None, typer.Option(help="Override the spec's `seed`.")] = None,
    build: Annotated[bool, typer.Option("--build/--no-build", help="Run `chamber build`.")] = True,
    lint: Annotated[bool, typer.Option("--lint/--no-lint", help="Run `chamber lint`.")] = True,
    force: Annotated[
        bool, typer.Option("--force", help="Replace variant dirs a previous run wrote.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the batch result as JSON.")
    ] = False,
) -> None:
    """Write `count` seeded, perturbed variants of BASE_TASK (scene params, seeds, faults)."""
    from chamber.generate.mutate import load_mutation_spec, mutate_task

    try:
        mutation = load_mutation_spec(spec)
        result = mutate_task(
            base_task, mutation, out, count=count, seed=seed, build=build, lint=lint, force=force
        )
    except ValidationError as exc:
        _invalid("mutation spec", exc)
    except GenerateError as exc:
        _fail(str(exc), 1)
    if as_json:
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2))
        return
    typer.echo(
        f"{result.count} variant(s) of {result.base_task_name} -> {result.out_dir} "
        f"(seed {result.seed}, spec sha256 {result.mutation_spec_sha256[:12]})"
    )
    for v in result.variants:
        lint_state = {True: "lint ok", False: "LINT FAILED", None: "not linted"}[v.lint_ok]
        typer.echo(f"  {v.task_name}: {v.engine_lock or 'unbuilt'}; {lint_state}")
        for path, value in v.applied_overrides.items():
            typer.echo(f"    {path} = {json.dumps(value)}")
    typer.echo(f"manifest: {result.manifest_path}")


@generate_app.command("from-assets")
def from_assets_cmd(
    manifest: Annotated[
        Path, typer.Argument(help="chamber.scene_bundle/0.1 manifest (YAML / JSON).")
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="The task directory to write.")],
    build: Annotated[bool, typer.Option("--build/--no-build", help="Run `chamber build`.")] = True,
    lint: Annotated[bool, typer.Option("--lint/--no-lint", help="Run `chamber lint`.")] = True,
    force: Annotated[
        bool, typer.Option("--force", help="Replace a task a previous run wrote.")
    ] = False,
    engine: Annotated[
        str | None,
        typer.Option(
            "--engine",
            help="Override the manifest's engine (one bundle -> mujoco@3.2 and isaacsim@5.1).",
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the result as JSON.")] = False,
) -> None:
    """Compile a Real2Sim / Blender / USD scene bundle into a Chamber v0.3 task.

    With engine `mujoco@3.2` or `isaacsim@5.1` and mesh assets (.obj / .stl / .glb / .usda),
    a real 3D world is scaffolded: convex-hull collision meshes, MJCF or OpenUSD, cameras,
    a gantry gripper and a scripted oracle.
    """
    from chamber.generate.real2sim import compile_scene_bundle

    try:
        result = compile_scene_bundle(
            manifest, out, build=build, lint=lint, force=force, engine=engine
        )
    except ValidationError as exc:
        _invalid("scene bundle manifest", exc)
    except GenerateError as exc:
        _fail(str(exc), 1)
    if as_json:
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2))
        return
    world = f"{result.world_entry}{' (scaffolded)' if result.scaffolded_world else ''}"
    typer.echo(f"{result.task_name} -> {result.task_dir}")
    typer.echo(f"  engine {result.engine}; world {world}; engine_lock {result.engine_lock}")
    for a in result.assets:
        where = a.task_path or f"host store ({a.mount_path})"
        typer.echo(f"  asset {a.name}@{a.version} [{a.format}] sha256 {a.sha256[:12]} -> {where}")
    lint_state = {True: "ok", False: "FAILED", None: "skipped"}[result.lint_ok]
    typer.echo(f"  lint: {lint_state}")


def _print_report(report: object) -> None:
    from chamber.generate.validate import SceneValidationReport

    assert isinstance(report, SceneValidationReport)
    marks = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}
    typer.echo(f"{report.task_name or report.task_dir}: {'PASSED' if report.passed else 'FAILED'}")
    for c in report.checks:
        typer.echo(f"  [{marks[c.status]}] {c.name}: {c.message}")
    s = report.summary
    typer.echo(f"{s['pass']} pass / {s['warn']} warn / {s['fail']} fail")


def validate_scene_command(
    task_dir: Annotated[Path, typer.Argument(help="The Chamber task directory to check.")],
    steps: Annotated[int, typer.Option(help="Neutral-action probe steps.", min=0)] = 10,
    seed: Annotated[int | None, typer.Option(help="Reset seed (default: seeds.default).")] = None,
    probe: Annotated[
        bool, typer.Option("--probe/--no-probe", help="Instantiate and step the world locally.")
    ] = True,
    max_state_delta: Annotated[
        float, typer.Option(help="Explosion bound on |state| and per-step |delta|.")
    ] = 1e4,
    repair: Annotated[
        bool,
        typer.Option(
            "--repair",
            help="On failure, re-ground sunk / floating objects in the scene, rebuild, re-check.",
        ),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON.")] = False,
) -> None:
    """Physical / visual sanity gate: lint, verifier, interpenetration, NaN / explosion, cameras.

    Real 3D worlds (MuJoCo / Isaac Sim) also report contact penetration at spawn and settle
    drift at rest. Exits 1 when any check fails (warnings pass).
    """
    from chamber.generate.validate import repair_scene, validate_scene

    if not task_dir.is_dir():
        _fail(f"{task_dir} is not a directory")

    def run() -> object:
        return validate_scene(
            task_dir,
            steps=steps,
            seed=seed,
            run_world_probe=probe,
            max_state_delta=max_state_delta,
        )

    report = run()
    before, fix = None, None
    if repair and not report.passed:
        try:
            fix = repair_scene(task_dir)
        except GenerateError as exc:
            _fail(str(exc), 1)
        if fix.changed:
            before, report = report, run()
    if as_json:
        if repair:
            payload = {
                "before": before.model_dump(mode="json") if before else None,
                "repair": fix.model_dump(mode="json") if fix else None,
                "after": report.model_dump(mode="json"),
            }
        else:
            payload = report.model_dump(mode="json")
        typer.echo(json.dumps(payload, indent=2))
    else:
        if before is not None and fix is not None:
            _print_report(before)
            typer.echo(f"repair: {len(fix.fixes)} fix(es), rebuilt={fix.built}, lint={fix.lint_ok}")
            for f in fix.fixes:
                typer.echo(
                    f"  {f['object']}: {f['issue']} {f['support']} (z {f['old_z']} -> {f['new_z']})"
                )
        elif fix is not None:
            typer.echo("repair: nothing to fix (no sunk / floating object)")
        _print_report(report)
    if not report.passed:
        raise typer.Exit(1)


generate_app.command("validate")(validate_scene_command)


__all__ = ["generate_app", "validate_scene_command"]
