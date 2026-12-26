"""`chamber.format.lint`: Chamber rules running inside Harbor's `lint_task`."""

import tomllib
from pathlib import Path

import pytest
from harbor.lint.builtin import DEFAULT_RULES as HARBOR_DEFAULT_RULES
from harbor.lint.models import LintRule

from chamber.format.lint import (
    CHAMBER_RULE_NAMES,
    DEFAULT_RULES,
    ENGINE_LOCK_FRESH,
    META_VALID,
    NO_NON_MAIN_SERVICE_ARTIFACTS,
    SCENE_PATHS_EXIST,
    VERIFIER_SEPARATE,
    lint_chamber_task,
)
from chamber.format.runtime_spec import EngineProfile, lower_task_dir


def _locked(make_task, data, files=None) -> Path:
    task = make_task(data, files)
    lower_task_dir(task)
    return task


def _rules(findings) -> set[str]:
    return {str(f.rule) for f in findings}


def _only(findings, name):
    return [f for f in findings if str(f.rule) == name]


def test_rule_names_are_namespaced():
    assert {
        "chamber/meta-valid",
        "chamber/verifier-separate",
        "chamber/no-non-main-service-artifacts",
        "chamber/engine-lock-fresh",
        "chamber/scene-paths-exist",
        "chamber/action-space-valid",
        "chamber/entry-valid",
        "chamber/packs-valid",
        "chamber/assets-valid",
        "chamber/no-host-paths",
        "chamber/v04-source",
    } == CHAMBER_RULE_NAMES
    assert {str(r) for r in HARBOR_DEFAULT_RULES} <= DEFAULT_RULES


def test_valid_world_task_is_clean(make_task, world_data):
    task = _locked(make_task, world_data)
    assert lint_chamber_task(task) == []


def test_valid_world_task_is_clean_under_every_harbor_default_rule(make_task, world_data):
    task = _locked(make_task, world_data)
    # Explicitly select all Harbor default rules + Chamber rules: still zero findings.
    selection = {str(r) for r in HARBOR_DEFAULT_RULES} | set(CHAMBER_RULE_NAMES)
    assert lint_chamber_task(task, selected_rules=selection) == []


def test_valid_build_task_is_clean(make_task, build_data):
    task = _locked(make_task, build_data)
    assert lint_chamber_task(task) == []


def test_harbor_builtin_rules_still_run(make_task, world_data):
    task = _locked(make_task, world_data)
    (task / "instruction.md").write_text("   \n")
    findings = lint_chamber_task(task)
    assert _rules(findings) == {LintRule.INVALID_TASK_FILES.value}


def test_harbor_unknown_field_is_reported(make_task, world_data):
    world_data["verifier"]["envronment_mode"] = "separate"
    task = _locked(make_task, world_data)
    assert LintRule.UNKNOWN_CONFIG_FIELD.value in _rules(lint_chamber_task(task))


# --- chamber/meta-valid ------------------------------------------------------------


def test_meta_missing(make_task, world_data):
    del world_data["metadata"]["chamber"]
    task = make_task(world_data)
    findings = _only(lint_chamber_task(task), META_VALID)
    assert len(findings) == 1 and "no [metadata.chamber]" in findings[0].message
    assert findings[0].path.endswith("task.toml")


def test_meta_invalid_kind_table_coherence(make_task, world_data):
    world_data["metadata"]["chamber"]["build"] = {"deliverables": ["x"]}
    task = make_task(world_data)
    findings = lint_chamber_task(task)
    assert _rules(findings) == {META_VALID}
    assert "must not define [metadata.chamber.build]" in findings[0].message


def test_meta_invalid_unknown_field(make_task, world_data):
    world_data["metadata"]["chamber"]["world"]["max_step"] = 10
    task = make_task(world_data)
    findings = _only(lint_chamber_task(task), META_VALID)
    assert any("world.max_step" in f.message for f in findings)


def test_meta_rule_silent_when_task_toml_malformed(make_task, world_data):
    task = make_task(world_data)
    (task / "task.toml").write_text("this is = = not toml")
    findings = lint_chamber_task(task)
    assert LintRule.INVALID_TASK_CONFIG.value in _rules(findings)
    assert not _rules(findings) & CHAMBER_RULE_NAMES


# --- chamber/verifier-separate -----------------------------------------------------


@pytest.mark.parametrize("mode", [None, "shared"])
def test_verifier_not_separate(make_task, world_data, mode):
    if mode is None:
        del world_data["verifier"]["environment_mode"]
    else:
        world_data["verifier"]["environment_mode"] = mode
    task = _locked(make_task, world_data)
    findings = lint_chamber_task(task)
    assert VERIFIER_SEPARATE in _rules(findings)
    # Harbor's own shared-verifier rule agrees.
    assert LintRule.SHARED_VERIFIER.value in _rules(findings)


def test_verifier_implicitly_separate_still_requires_explicit_mode(make_task, world_data):
    del world_data["verifier"]["environment_mode"]
    world_data["verifier"]["environment"] = {"network_mode": "no-network"}
    task = _locked(make_task, world_data)
    assert _rules(lint_chamber_task(task)) == {VERIFIER_SEPARATE}


def test_step_verifier_shared(make_task, world_data):
    world_data["steps"] = [{"name": "one", "verifier": {"environment_mode": "shared"}}]
    files = {
        "instruction.md": "x\n",
        "environment/Dockerfile": "FROM python:3.12-slim\n",
        "steps/one/instruction.md": "Do step one.\n",
        "tests/test.sh": "#!/bin/bash\ntrue\n",
        "verify/grade.py": "",
        "world/scene.xml": "",
        "world/scene.yaml": "",
        "world/adapter.yaml": "",
        "world/assets/cube.obj": "",
    }
    task = _locked(make_task, world_data, files)
    findings = _only(lint_chamber_task(task), VERIFIER_SEPARATE)
    assert [f.message for f in findings] == [
        'steps[0].verifier.environment_mode must resolve to "separate".'
    ]


# --- chamber/no-non-main-service-artifacts -----------------------------------------


def test_artifact_from_world_service(make_task, world_data):
    world_data["artifacts"] = [{"source": "/logs/episode", "service": "world"}]
    task = _locked(make_task, world_data)
    findings = _only(lint_chamber_task(task), NO_NON_MAIN_SERVICE_ARTIFACTS)
    assert len(findings) == 1 and "artifacts[0].service = 'world'" in findings[0].message


def test_artifact_explicit_main_service_ok(make_task, world_data):
    world_data["artifacts"] = [{"source": "/app/output", "service": "main"}]
    task = _locked(make_task, world_data)
    assert lint_chamber_task(task) == []


def test_collect_hook_on_world_service(make_task, world_data):
    world_data["verifier"]["collect"] = [
        {"command": "true", "service": "main"},
        {"command": "dump", "service": "world"},
    ]
    task = _locked(make_task, world_data)
    findings = _only(lint_chamber_task(task), NO_NON_MAIN_SERVICE_ARTIFACTS)
    assert [f.message.split(":")[0] for f in findings] == ["verifier.collect[1].service = 'world'"]


# --- chamber/engine-lock-fresh -----------------------------------------------------


def test_engine_lock_missing(make_task, world_data):
    task = make_task(world_data)
    findings = lint_chamber_task(task)
    assert _rules(findings) == {ENGINE_LOCK_FRESH}
    assert "missing" in findings[0].message


def test_engine_lock_stale_after_edit(make_task, world_data):
    task = _locked(make_task, world_data)
    path = task / "task.toml"
    path.write_text(path.read_text().replace("max_steps = 200", "max_steps = 50"))
    findings = lint_chamber_task(task)
    assert _rules(findings) == {ENGINE_LOCK_FRESH}
    assert "stale" in findings[0].message
    lower_task_dir(task)
    assert lint_chamber_task(task) == []


def test_engine_lock_bogus_value(make_task, world_data):
    world_data["metadata"]["chamber"]["engine_lock"] = "sha256:" + "0" * 64
    task = make_task(world_data)
    assert _rules(lint_chamber_task(task)) == {ENGINE_LOCK_FRESH}


def test_engine_lock_unknown_engine(make_task, world_data):
    world_data["metadata"]["chamber"]["engine"] = "sapien@9.9"
    task = make_task(world_data)
    findings = lint_chamber_task(task)
    assert _rules(findings) == {ENGINE_LOCK_FRESH}
    assert "Unknown engine 'sapien@9.9'" in findings[0].message


def test_engine_lock_custom_registry(make_task, world_data):
    world_data["metadata"]["chamber"]["engine"] = "sapien@9.9"
    registry = {
        "sapien@9.9": EngineProfile(engine_id="sapien@9.9", image_digest="sha256:" + "e" * 64)
    }
    task = make_task(world_data)
    lower_task_dir(task, registry=registry)
    assert lint_chamber_task(task, registry=registry) == []
    # Without the registry the same lock cannot be verified.
    assert _rules(lint_chamber_task(task)) == {ENGINE_LOCK_FRESH}


def test_engine_lock_skipped_when_meta_invalid(make_task, world_data):
    world_data["metadata"]["chamber"]["kind"] = "nope"
    task = make_task(world_data)
    assert _rules(lint_chamber_task(task)) == {META_VALID}


# --- chamber/scene-paths-exist -----------------------------------------------------


@pytest.mark.parametrize(
    ("missing", "field"),
    [
        ("world/scene.xml", "world.scene.entry"),
        ("world/scene.yaml", "world.scene.config"),
        ("verify/grade.py", "verify.entry"),
        ("world/assets/cube.obj", "world.scene.assets[0].path"),
    ],
)
def test_scene_path_missing(make_task, world_data, missing, field):
    task = _locked(make_task, world_data)
    (task / missing).unlink()
    findings = lint_chamber_task(task)
    assert _rules(findings) == {SCENE_PATHS_EXIST}
    assert f"metadata.chamber.{field}" in findings[0].message
    assert findings[0].path == str(task.resolve() / missing)


def test_scene_path_escaping_task(make_task, world_data):
    world_data["metadata"]["chamber"]["world"]["scene"]["entry"] = "../outside.xml"
    task = _locked(make_task, world_data)
    findings = _only(lint_chamber_task(task), SCENE_PATHS_EXIST)
    assert len(findings) == 1 and "inside the task directory" in findings[0].message


def test_absolute_scene_paths_are_container_paths(make_task, world_data):
    world_data["metadata"]["chamber"]["world"]["scene"]["entry"] = "/opt/engine/scenes/a.xml"
    task = _locked(make_task, world_data)
    assert lint_chamber_task(task) == []


def test_build_scene_path_missing(make_task, build_data):
    task = _locked(make_task, build_data)
    (task / "world/scene.yaml").unlink()
    findings = lint_chamber_task(task)
    assert _rules(findings) == {SCENE_PATHS_EXIST}
    assert "metadata.chamber.build.scene.config" in findings[0].message


def test_lint_does_not_modify_task(make_task, world_data):
    task = make_task(world_data)
    before = (task / "task.toml").read_text()
    lint_chamber_task(task)
    assert (task / "task.toml").read_text() == before
    assert "engine_lock" not in tomllib.loads(before)["metadata"]["chamber"]
