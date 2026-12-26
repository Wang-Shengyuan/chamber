"""`JudgePlugin`: run a task's `[metadata.chamber.verify.judge]` on the host (chamber/0.3).

The judge core (evidence manifest, rubric, clients, `run_judge`) is the Harbor-free
`chamber.runtime.judge`; this module wires it to a task's lowered `RuntimeSpec` and to
Harbor's job hooks:

* `judge_trial(task_dir, trial_dir)`: score a finished trial's `<trial>/verifier/` evidence
  and merge the judge's keys into its `reward.json`.
* `JudgePlugin`: a Harbor job plugin (`harbor run --plugin judge`, entry point
  `harbor.plugins`); `chamber run` attaches it when a task declares `verify.judge`
  (`chamber.cli.main.judge_plugin_configs`). It runs on `TrialEvent.END`, after the
  `no-network` verifier sandbox has exited.
* `python -m chamber.plugins.judge --task DIR --trial DIR [--mock SCORE]`.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from harbor.models.job.plugin import BaseJobPlugin

from chamber.format.build import load_runtime_spec
from chamber.runtime.judge import (
    JUDGE_FILE,
    JudgeClient,
    JudgeResult,
    MockJudgeClient,
    OpenAICompatibleJudgeClient,
    run_judge,
)

IMPORT_PATH = "chamber.plugins.judge:JudgePlugin"


def judge_trial(
    task_dir: Path, trial_dir: Path, client: JudgeClient | None = None
) -> JudgeResult | None:
    """Run a task's `verify.judge` on a finished Harbor trial (`<trial>/verifier/`).

    Returns None when the task declares no judge. Without `client`, an
    `OpenAICompatibleJudgeClient` is built from the host's environment.
    """
    spec, _lock = load_runtime_spec(Path(task_dir))
    judge = spec.verify.judge
    if judge is None:
        return None
    client = client or OpenAICompatibleJudgeClient.from_env(judge.model, judge.timeout_sec)
    return run_judge(
        Path(trial_dir) / "verifier",
        Path(task_dir) / judge.rubric,
        judge.reward_keys,
        client,
        evidence_manifest=judge.evidence,
        model=judge.model,
    )


def task_declares_judge(task_dir: Path) -> bool:
    """True when the task at `task_dir` lowers to a `RuntimeSpec` with `verify.judge`."""
    try:
        spec, _lock = load_runtime_spec(Path(task_dir))
    except Exception:  # noqa: BLE001 - non-Chamber / invalid tasks have no judge
        return False
    return spec.verify.judge is not None


class JudgePlugin(BaseJobPlugin):
    """Harbor job plugin: run `verify.judge` on the host when each trial ends.

    The verifier sandbox has already exited (no-network throughout); the plugin scores its
    evidence and merges the judge keys into the trial's reward.json and `result.json`.
    `mock` (a float) uses `MockJudgeClient(default=mock)` instead of a real endpoint.
    """

    def __init__(self, mock: float | str | None = None, **kwargs: Any) -> None:
        self.mock = None if mock is None else float(mock)

    async def on_job_start(self, job: Any) -> None:
        job.on_trial_ended(self.on_trial_end)

    async def on_job_end(self, job_result: Any = None) -> None:
        return None

    async def on_trial_end(self, event: Any) -> None:
        try:
            task_dir = Path(event.config.task.get_local_path()).resolve()
        except Exception:  # noqa: BLE001 - non-local tasks have no rubric here
            return
        trial_dir = Path(event.config.trials_dir) / event.trial_name
        client = MockJudgeClient(default=self.mock) if self.mock is not None else None
        try:
            result = judge_trial(task_dir, trial_dir, client)
        except Exception as exc:  # noqa: BLE001 - never fail a trial on the judge
            (trial_dir / "verifier" / JUDGE_FILE).write_text(json.dumps({"error": str(exc)}))
            return
        verifier_result = getattr(event.result, "verifier_result", None)
        if result is None or verifier_result is None:
            return
        verifier_result.rewards = {**(verifier_result.rewards or {}), **result.scores}
        result_path = trial_dir / "result.json"
        if result_path.is_file():
            result_path.write_text(event.result.model_dump_json(indent=4))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m chamber.plugins.judge",
        description="Run a task's verify.judge on a finished trial (host side).",
    )
    parser.add_argument("--task", type=Path, required=True, help="the task dir")
    parser.add_argument("--trial", type=Path, required=True, help="the Harbor trial dir")
    parser.add_argument("--mock", type=float, help="deterministic score instead of a VLM")
    args = parser.parse_args(argv)
    client = MockJudgeClient(default=args.mock) if args.mock is not None else None
    result = judge_trial(args.task, args.trial, client)
    if result is None:
        print("task declares no verify.judge", file=sys.stderr)
        return 0
    print(json.dumps({"scores": result.scores, "details": result.details}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["IMPORT_PATH", "JudgePlugin", "judge_trial", "main", "task_declares_judge"]
