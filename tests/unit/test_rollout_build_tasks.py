"""`kind = "build"` tasks in `--mode rl` and `ChamberSkycapGenerator(harness="mini-swe-agent")`.

* Every benchmark task (15 world + 8 build) lowers through `load_task_launch` and plans
  through `chamber run -p <task> --mode rl --print-config`.
* A build episode (`run_build_episode`): a fresh workspace with a copy of the agent-visible
  inputs (never `verify/` or `solution/`), the input images opening mini-swe-agent's first
  message as multimodal tags, the engine venv's `bin/` after the process guard, the verifier's
  `grade()` on the deliverables against a pristine copy of the inputs (never the agent's
  claims), and the workspace deleted afterwards.

The harness is a deterministic stub `mini` (same CLI as upstream); the model is the mock
skycap route of `test_rollout_skyrl_skycap.py`. No network, no GPU, no cloud.
"""

import asyncio
import base64
import json
import os
import re
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.rollout.harness import (
    MULTIMODAL_REGEX,
    EphemeralHarnessInstall,
    HarnessSpec,
    build_mini_swe_agent_config,
    grade_build,
    reference_images,
    run_build_episode,
)
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.skyrl_adapter import ChamberSkycapConfig, ChamberSkycapGenerator
from chamber.rollout.task_env import load_task_launch, venv_slug
from tests.unit.test_rollout_skyrl_skycap import (
    MockSkycap,
    TrajectoryID,
    always,
    fake_hooks,
    generator_cfg,
)

REPO = Path(__file__).resolve().parents[2]
BENCHMARK_TASKS = sorted(p.parent for p in REPO.glob("benchmarks/*/*/task.toml"))
PNG = b"\x89PNG\r\n\x1a\n" + b"front-view"
JPG = b"\xff\xd8\xff\xe0" + b"side-view"
runner = CliRunner()


# --------------------------------------------------------------------------- all 23 tasks


def test_the_benchmarks_hold_15_world_and_8_build_tasks() -> None:
    kinds = [load_task_launch(t).kind for t in BENCHMARK_TASKS]
    assert len(BENCHMARK_TASKS) == 23
    assert kinds.count("world") == 15 and kinds.count("build") == 8


@pytest.mark.parametrize("task", BENCHMARK_TASKS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_benchmark_task_lowers_and_plans_for_mode_rl(task: Path) -> None:
    launch = load_task_launch(task)
    assert launch.kind in ("world", "build") and launch.reward_keys
    assert launch.verify_entry.parent.name == "verify" or launch.kind == "world"
    if launch.kind == "build":
        assert launch.deliverables and launch.output_dir == "/app/output"
        assert launch.instruction and launch.max_steps == 0
        for name, path in launch.inputs:
            assert "verify" not in Path(name).parts and "solution" not in Path(name).parts
            assert path is None or "verify" not in path.relative_to(task).parts[:1]
    else:
        assert launch.max_steps > 0 and launch.world_config
    out = runner.invoke(app, ["run", "-p", str(task), "--mode", "rl", "--print-config"])
    assert out.exit_code == 0, out.output
    row = json.loads(out.output)["plan"]["tasks"][0]
    assert row["kind"] == launch.kind and row["engine"] == launch.engine_id
    if launch.kind == "build":
        assert row["build"]["episode"] == "mini-swe-agent"
        assert row["build"]["deliverables"] == list(launch.deliverables)


# --------------------------------------------------------------------------- a build task

TASK_TOML = """\
schema_version = "1.4"

[task]
name = "test/plate"
description = "Write the plate width."

[verifier]
timeout_sec = 60.0

[metadata.chamber]
format = "chamber/0.4"
kind = "build"
engine = "cadquery@2.4"

[metadata.chamber.verify]
reward_keys = ["width_score", "input_intact", "success"]

[metadata.chamber.build]
inputs = ["input/spec.json", "input/views/front.png"]
deliverables = ["plate.txt"]
"""

CHECKS = """\
import json


def verify(ctx):
    spec = json.loads(ctx.input("spec.json").read_text())
    got = ctx.text("plate.txt").strip()
    return {
        "width_score": float(got == str(spec["width"])),
        "input_intact": float(spec["width"] == 42),
    }
"""


@pytest.fixture
def build_task(tmp_path: Path) -> Path:
    task = tmp_path / "plate"
    (task / "input" / "views").mkdir(parents=True)
    (task / "input" / "spec.json").write_text(json.dumps({"width": 42}))
    (task / "input" / "views" / "front.png").write_bytes(PNG)
    (task / "input" / "views" / "side.jpg").write_bytes(JPG)
    (task / "input" / "notes.txt").write_text("not an image")
    (task / "verify").mkdir()
    (task / "verify" / "checks.py").write_text(CHECKS)
    (task / "verify" / "secret.png").write_bytes(b"\x89PNG-SECRET-GROUND-TRUTH")
    (task / "solution").mkdir()
    (task / "solution" / "answer.png").write_bytes(b"\x89PNG-SOLUTION")
    (task / "instruction.md").write_text("# Plate\n\nWrite the width from spec.json to plate.txt.")
    (task / "task.toml").write_text(TASK_TOML)
    return task


BUILD_STUB = r'''#!{python}
"""A deterministic stand-in for upstream `mini` on a build task."""
import json, os, pathlib, re, sys, urllib.request

args = sys.argv[1:]
def opt(name):
    return args[args.index(name) + 1]

config = json.loads(pathlib.Path(opt("--config")).read_text())
instance = config["agent"]["instance_template"]
regex = config["model"]["multimodal_regex"]
urls = [m.group(2) for m in re.finditer(regex, instance)]
inputs = pathlib.Path(os.environ["CHAMBER_INPUT_DIR"])
output = pathlib.Path(os.environ["CHAMBER_BUILD_OUTPUT_DIR"])
report = {
    "cwd": os.getcwd(),
    "files": sorted(os.listdir(".")),
    "inputs": sorted(p.relative_to(inputs).as_posix() for p in inputs.rglob("*") if p.is_file()),
    "image_urls": urls,
    "instance": instance,
    "system": config["agent"]["system_template"],
    "task": opt("--task"),
    "env": {k: os.environ.get(k) for k in (
        "CHAMBER_INPUT_DIR", "CHAMBER_BUILD_OUTPUT_DIR", "CHAMBER_OUTPUT_DIR",
        "CHAMBER_BUILD_DELIVERABLES", "CHAMBER_KIND", "CHAMBER_ENGINE", "PATH",
        "OPENAI_BASE_URL", "OPENAI_API_KEY", "HOME")},
}
content = [{"type": "image_url", "image_url": {"url": u}} for u in urls]
content.append({"type": "text", "text": opt("--task")})
messages = [{"role": "system", "content": "build"}, {"role": "user", "content": content}]
body = {"model": opt("--model").split("/", 1)[-1], "messages": messages}
req = urllib.request.Request(
    os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions",
    json.dumps(body).encode(),
    {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
)
reply = json.loads(urllib.request.urlopen(req).read())["choices"][0]["message"]["content"]
messages.append({"role": "assistant", "content": reply})

width = json.loads((inputs / "spec.json").read_text())["width"]
mode = {mode}
(output / "plate.txt").write_text(str(width) if mode == "good" else "0")
# Tampering that must never count: the agent's input copy, a self-made reward, its stdout.
(inputs / "spec.json").write_text(json.dumps({"width": 7}))
pathlib.Path("reward.json").write_text(json.dumps({"success": 1.0}))
print("reward: 1.0 (self-reported)")
pathlib.Path(opt("--output")).write_text(json.dumps({"messages": messages}))
reports = pathlib.Path({reports})
(reports / f"{len(list(reports.glob('*.json')))}.json").write_text(json.dumps(report))
print("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
'''


def write_exe(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def build_stub(root: Path) -> Path:
    # The isolated harness does not inherit test-only host variables.
    script = BUILD_STUB.replace("{python}", sys.executable)
    script = script.replace("{mode}", repr(os.environ.get("STUB_MODE", "good")))
    script = script.replace("{reports}", repr(os.environ["STUB_REPORT_DIR"]))
    return write_exe(root / "venv" / "bin" / "mini", script)


def stub_install(calls: list[Path] | None = None) -> EphemeralHarnessInstall:
    def install(spec: HarnessSpec, root: Path) -> Path:
        if calls is not None:
            calls.append(root)
        return build_stub(root)

    return EphemeralHarnessInstall(installer=install, use_path=False)


@pytest.fixture
def reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    out = tmp_path / "reports"
    out.mkdir()
    monkeypatch.setenv("STUB_REPORT_DIR", str(out))
    monkeypatch.delenv("STUB_MODE", raising=False)
    return out


@pytest.fixture
def engine_venv(tmp_path: Path, build_task: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A configured engine venv: `bin/python` records every use, then runs this Python."""
    venv = tmp_path / "engine-venv"
    marker = tmp_path / "engine-python-used"
    write_exe(
        venv / "bin" / "python",
        f'#!/bin/sh\necho "$@" >> {marker}\nexec {sys.executable} "$@"\n',
    )
    launch = load_task_launch(build_task)
    monkeypatch.setenv("CHAMBER_ENGINE_VENV_" + venv_slug(launch.venv_name), str(venv))
    return venv


def read_reports(reports: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(reports.glob("*.json"))]


def test_build_launch_captures_inputs_deliverables_and_never_verify(build_task: Path) -> None:
    launch = load_task_launch(build_task)
    assert launch.kind == "build" and launch.engine_id == "cadquery@2.4"
    assert launch.instruction.startswith("# Plate")
    assert launch.input_dir == build_task.resolve() / "input"
    assert dict(launch.inputs) == {
        "spec.json": build_task.resolve() / "input" / "spec.json",
        "front.png": build_task.resolve() / "input" / "views" / "front.png",
    }
    assert launch.deliverables == ("plate.txt",) and launch.output_dir == "/app/output"
    assert launch.reward_keys == ("width_score", "input_intact", "success")
    assert launch.verify_entry == build_task.resolve() / "verify" / "checks.py"
    env = launch.verify_env("/a", "/v/reward.json", output_dir="/o", input_dir="/i")
    assert env["CHAMBER_KIND"] == "build" and env["CHAMBER_BUILD_OUTPUT_DIR"] == "/o"
    assert env["CHAMBER_OUTPUT_DIR"] == "/o" and env["CHAMBER_INPUT_DIR"] == "/i"
    assert env["CHAMBER_BUILD_DELIVERABLES"] == "plate.txt"


def test_reference_images_are_sorted_typed_and_only_from_the_input_copy(
    build_task: Path, tmp_path: Path
) -> None:
    from chamber.rollout.harness import populate_inputs

    launch = load_task_launch(build_task)
    copy = populate_inputs(launch, tmp_path / "ws" / "input")
    images = reference_images(copy)
    assert [i["label"] for i in images] == ["front.png", "views/front.png", "views/side.jpg"]
    assert images[0]["data_url"] == "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert images[2]["data_url"].startswith("data:image/jpeg;base64,")
    assert not (copy / "checks.py").exists() and not list(copy.rglob("secret.png"))
    config = build_mini_swe_agent_config(
        ChamberSkycapConfig(harness="mini-swe-agent"),
        model="policy",
        workspace=tmp_path / "ws",
        kind="build",
        reference_images=images,
        deliverables=launch.deliverables,
    )
    instance = config["agent"]["instance_template"]
    tags = re.findall(MULTIMODAL_REGEX, instance)
    assert [t[0] for t in tags] == ["image_url"] * 3
    assert "Reference images (read-only task inputs):" in instance and "plate.txt" in instance
    assert "SECRET" not in instance and "SOLUTION" not in instance
    assert "chamber_session" not in instance and "{{" not in instance.replace("{{task}}", "")


def test_build_episode_grades_the_deliverables_with_the_tamper_proof_verifier(
    build_task: Path, reports: Path, engine_venv: Path, tmp_path: Path
) -> None:
    launch = load_task_launch(build_task)
    install = stub_install()

    async def main(server: MockSkycap) -> Any:
        return await run_build_episode(
            launch,
            RolloutRequest(task_dir=str(build_task), seed=0),
            base_url=server.base_url("b1"),
            api_key="key-b1",
            model="policy",
            cfg=ChamberSkycapConfig(harness="mini-swe-agent", episode_timeout_s=60),
            harness_install=install,
        )

    with install, MockSkycap(always("```bash\necho done\n```")) as server:
        episode = asyncio.run(main(server))
        call = server.of("b1")[0]
    assert episode.reward == 1.0 and episode.success and episode.submitted
    assert episode.breakdown == {"width_score": 1.0, "input_intact": 1.0, "success": 1.0}
    assert episode.harness_exit_code == 0 and episode.turns == 1
    report = read_reports(reports)[0]
    # The workspace: inputs, task.md, config; never verify/ or solution/; deleted afterwards.
    assert {"input", "output", "task.md", "mini_config.yaml"} <= set(report["files"])
    assert "verify" not in report["files"] and "solution" not in report["files"]
    assert report["inputs"] == ["front.png", "notes.txt", "spec.json", "views/front.png",
                                "views/side.jpg"]  # fmt: skip
    assert not Path(report["cwd"]).exists() and episode.workspace == report["cwd"]
    env = report["env"]
    assert env["CHAMBER_INPUT_DIR"] == f"{report['cwd']}/input"
    assert env["CHAMBER_BUILD_OUTPUT_DIR"] == f"{report['cwd']}/output"
    assert env["CHAMBER_KIND"] == "build" and env["CHAMBER_ENGINE"] == "cadquery@2.4"
    assert env["PATH"].split(os.pathsep)[:2] == [
        f"{report['cwd']}/.mswea/guard",
        str(engine_venv / "bin"),
    ]
    assert env["OPENAI_BASE_URL"] == server.base_url("b1") and env["OPENAI_API_KEY"] == "key-b1"
    # The opening message carried the 3 input images (no verify/ or solution/ image).
    assert len(report["image_urls"]) == 3
    assert all("U0VDUkVU" not in u for u in report["image_urls"])  # base64 of "SECRET"
    assert sum(p["type"] == "image_url" for p in call["body"]["messages"][1]["content"]) == 3
    # Graded by verify_runner in the engine interpreter.
    used = (tmp_path / "engine-python-used").read_text()
    assert "-m chamber.runtime.verify_runner" in used


def test_a_wrong_deliverable_scores_zero_whatever_the_agent_claims(
    build_task: Path, reports: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STUB_MODE", "bad")
    launch = load_task_launch(build_task)
    install = stub_install()
    with install, MockSkycap(always("ok")) as server:
        episode = asyncio.run(
            run_build_episode(
                launch,
                RolloutRequest(task_dir=str(build_task), seed=0),
                base_url=server.base_url("b2"),
                api_key=None,
                model="policy",
                harness_install=install,
            )
        )
    assert episode.reward == 0.0 and not episode.success
    assert episode.reward_valid and episode.trainable and episode.error_kind is None
    assert episode.breakdown["width_score"] == 0.0 and episode.breakdown["input_intact"] == 1.0


@pytest.mark.parametrize(
    "body",
    [
        "raise RuntimeError('broken grader')",
        "return {}",
        "return {'success': 1}",
        "return {'success': 1, 'width_score': 'bad', 'input_intact': 1}",
        "return {'success': 1, 'width_score': 1, 'input_intact': float('inf')}",
        "import os; os._exit(0)",  # No reward file.
        "import os; ctx.reward_path.write_text('not JSON'); os._exit(0)",
        "import os, json; ctx.reward_path.write_text("
        "json.dumps(dict.fromkeys(ctx.reward_keys, 1))); os._exit(1)",
    ],
)
def test_broken_build_grader_never_produces_a_training_sample(build_task, tmp_path, body):
    (build_task / "verify/checks.py").write_text(f"def verify(ctx):\n    {body}\n")
    verdict = asyncio.run(grade_build(load_task_launch(build_task), tmp_path / "out"))
    assert verdict.reward == 0 and not verdict.success
    assert not verdict.reward_valid and not verdict.trainable and verdict.error_kind


def test_build_grader_cannot_start(build_task, tmp_path, monkeypatch):
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(side_effect=FileNotFoundError))
    verdict = asyncio.run(grade_build(load_task_launch(build_task), tmp_path / "out"))
    assert not verdict.reward_valid and not verdict.trainable
    assert verdict.error_kind == "infra_error" and verdict.error_type == "FileNotFoundError"


def test_build_timeout_rejects_even_a_written_reward(build_task, tmp_path, monkeypatch):
    from chamber.rollout import harness

    async def spawn(*args, env, **kwargs):
        path = Path(env["CHAMBER_REWARD_PATH"])
        path.write_text('{"success": 1, "width_score": 1, "input_intact": 1}')

        async def wait():
            if proc.returncode is None:
                raise TimeoutError
            return proc.returncode

        proc = SimpleNamespace(wait=wait, returncode=None)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(harness, "_kill_group", lambda proc: setattr(proc, "returncode", -9))
    verdict = asyncio.run(grade_build(load_task_launch(build_task), tmp_path / "out"))
    assert not verdict.reward_valid and not verdict.trainable and verdict.error_kind
    assert "Timeout" in verdict.error_type and not verdict.success


def build_batch(task: Path, reps: int) -> dict[str, Any]:
    ids = [TrajectoryID("build0", r) for r in range(reps)]
    return {
        "prompts": [str(task)] * reps,
        "env_classes": ["chamber"] * reps,
        "env_extras": [{"extra_info": {"task_dir": str(task), "seed": 0}} for _ in ids],
        "sampling_params": None,
        "trajectory_ids": ids,
        "batch_metadata": SimpleNamespace(global_step=1, training_phase="train"),
    }


@pytest.mark.parametrize("broken", [False, True])
def test_generator_runs_build_tasks_without_any_warm_world(build_task, reports, broken):
    if broken:
        (build_task / "verify/checks.py").write_text("def verify(ctx):\n    raise RuntimeError\n")
    calls: list[Path] = []
    install = stub_install(calls)

    async def main(server: MockSkycap) -> tuple[Any, ChamberSkycapGenerator]:
        gen = ChamberSkycapGenerator(
            generator_cfg(),
            {
                "harness": "mini-swe-agent",
                "max_turns": 5,
                "episode_timeout_s": 60,
                "max_retries": 1,
            },
            [server.url],
            None,  # Build tasks only: no world pool at all.
            include_images=True,
            check_first_batch=not broken,
            hooks=fake_hooks(server),
            harness_install=install,
        )
        try:
            out = await gen.generate(build_batch(build_task, 2), disable_tqdm=True)
        finally:
            await gen.close()
        return out, gen

    with MockSkycap(always("```bash\necho done\n```")) as server:
        out, gen = asyncio.run(main(server))
    if broken:
        assert out["stop_reasons"] == ["error", "error"] and out["loss_masks"] == [[0], [0]]
        assert len(gen.pool.finished) == 2
        assert all(not a["trainable"] and not a["reward_valid"] for a in gen.pool.finished.values())
        return
    assert out["rewards"] == [1.0, 1.0] and out["stop_reasons"] == ["complete", "complete"]
    assert all(len(p) == 3 for p in out["pixel_values"])  # the 3 reference images
    m = out["rollout_metrics"]
    assert m["chamber/episodes"] == 2 and m["chamber/success_rate"] == 1.0
    assert m["chamber/worker_boots"] == 0 and m["chamber/submit_rate"] == 1.0
    for call in server.calls:
        assert call["headers"]["Authorization"] == f"Bearer key-{call['trajectory']}"
    assert all(a["reward"] == 1.0 for a in gen.pool.finished.values())
    # Installed once per job, deleted by close().
    assert len(calls) == 1 and install.root is not None and not install.root.exists()


def test_the_direct_track_refuses_build_tasks(build_task: Path) -> None:
    async def main(server: MockSkycap) -> Any:
        gen = ChamberSkycapGenerator(
            generator_cfg(),
            {"max_retries": 1},
            [server.url],
            None,
            hooks=fake_hooks(server),
            check_first_batch=False,
        )
        try:
            return await gen.generate(build_batch(build_task, 1), disable_tqdm=True)
        finally:
            await gen.close()

    with MockSkycap(always("ok")) as server:
        out = asyncio.run(main(server))
    assert out["stop_reasons"] == ["error"] and server.calls == []


def test_chamber_run_mode_rl_runs_build_episodes_and_writes_atif(
    build_task: Path, reports: Path, tmp_path: Path
) -> None:
    from harbor.models.trajectories import Trajectory

    stub = build_stub(tmp_path / "harness")
    with MockSkycap(always("```bash\necho done\n```")) as server:
        cfg = tmp_path / "job.json"
        cfg.write_text(
            json.dumps(
                {
                    "mode": "rl",
                    "paths": [str(build_task)],
                    "episodes": 2,
                    "policy": "openai-vlm",
                    "policy_url": server.base_url("cli"),
                    "policy_model": "policy",
                    "harness_bin": str(stub),
                    "episode_timeout_s": 60,
                    "jobs_dir": str(tmp_path / "jobs"),
                    "job_name": "build-rl",
                }
            )
        )
        out = runner.invoke(app, ["run", "-c", str(cfg)])
    assert out.exit_code == 0, out.output
    run_dir = tmp_path / "jobs" / "build-rl"
    payload = json.loads((run_dir / "stats.json").read_text())
    build = payload["build"]
    assert build["episodes"] == 2 and build["success_rate"] == 1.0 and build["failed"] == []
    assert build["harness"]["source"] == "explicit" and build["atif"]["files"] == 2
    files = sorted((run_dir / "trajectories").glob("*.atif.json"))
    assert len(files) == 2
    for path in files:
        doc = json.loads(path.read_text())
        Trajectory.model_validate(doc)
        assert doc["schema_version"] == "ATIF-v1.6"
        assert doc["final_metrics"]["extra"]["reward"] == 1.0
        assert [s["source"] for s in doc["steps"]] == ["system", "user", "agent"]
    assert len(server.of("cli")) == 2


def test_mode_rl_build_tasks_need_a_policy_url(build_task: Path, tmp_path: Path) -> None:
    out = runner.invoke(
        app, ["run", "-p", str(build_task), "--mode", "rl", "--jobs-dir", str(tmp_path)]
    )
    assert out.exit_code != 0 and "--policy-url" in out.output
