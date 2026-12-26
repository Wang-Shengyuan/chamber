"""`chamber.rollout`: one rollout kernel for leaderboard eval and VLM/VLA RL post-training.

Layers (bottom-up, no cycles): `protocol` (pure data + Protocols) -> `wire` (worker pipe,
stdlib-only, importable inside engine venvs) -> `task_env` / `task_worker` (any world task
as a worker process, on `chamber.spec` / `chamber.sdk` / `chamber.runtime` only) ->
`launch` (engine Python, `bwrap` sandbox) -> `packing` (`auto_pack_plan`) -> `warm_pool`
(`WarmWorldPool`, `MultiTaskWorldPool`, `WorkerSpec.from_task`) -> `scheduler`
(`AsyncRolloutPool`, `MicroBatcher`, `RolloutBenchmarkStats`, bounded staleness, sleep /
wake) -> `verl_adapter` (veRL `AgentLoopOutput`, GRPO advantages, `AsyncGrpoPipeline`,
exports) and `skyrl_adapter` (SkyRL + skycap: `ChamberSkycapGenerator`, SkyRL imported
lazily) with its two tracks: `harness="direct"` (VLA / direct visuomotor) and
`harness="mini-swe-agent"` (VLM physical coding: `harness` runs upstream mini-swe-agent
per episode over a `session_bridge.WarmWorldBridge`; `kind="build"` tasks run it in a
fresh workspace per episode, `harness.run_build_episode`, graded by the task's verifier).
`external_efe` lowers upstream EFE task dirs to world launches served by
`workers.efe` in the task's own image. `policies` holds ready-made `PolicyClient`s
(optional dependencies imported lazily).

Names are imported lazily (PEP 562) so a simulator worker that only needs
`chamber.rollout.wire` never imports the GPU pool, pydantic or asyncio machinery it
does not use.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "WorldSession": "chamber.rollout.lease",
    **dict.fromkeys(
        ["ActionField", "ActionSpec", "ObservationSpec"], "chamber.rollout.action_spec"
    ),
    **dict.fromkeys(
        [
            "BatchedWorldWorker",
            "GrpoGroupRequest",
            "ModeViolationError",
            "PolicyClient",
            "PolicyError",
            "PolicyRequest",
            "PolicyResponse",
            "RolloutError",
            "RolloutMode",
            "RolloutRequest",
            "RolloutTiming",
            "RolloutTrajectory",
            "SleepablePolicy",
            "StepResult",
            "TopologyMode",
            "TrajectoryError",
            "TurnRecord",
            "VerifyResult",
            "WorkerCapabilities",
            "WorldWorker",
        ],
        "chamber.rollout.protocol",
    ),
    **dict.fromkeys(
        ["SubprocessWorldWorker", "WorkerCallError", "WorkerCrashedError", "serve_worker"],
        "chamber.rollout.wire",
    ),
    **dict.fromkeys(
        [
            "MultiTaskWorldPool",
            "WarmWorldPool",
            "WorkerSpec",
            "packing_plan",
            "subprocess_worker_factory",
        ],
        "chamber.rollout.warm_pool",
    ),
    **dict.fromkeys(["PackingDecision", "auto_pack_plan"], "chamber.rollout.packing"),
    **dict.fromkeys(
        [
            "CallablePolicy",
            "LocalTorchVlmPolicy",
            "OpenAICompatVlmPolicy",
            "RandomActionPolicy",
            "VlaPolicyClient",
        ],
        "chamber.rollout.policies",
    ),
    **dict.fromkeys(
        ["AsyncRolloutPool", "MicroBatcher", "RolloutBenchmarkStats"], "chamber.rollout.scheduler"
    ),
    **dict.fromkeys(
        [
            "AgentLoopOutput",
            "AsyncGrpoPipeline",
            "ChamberRemoteVerlAgentLoop",
            "ChamberVerlAgentLoop",
            "GrpoStepRunner",
            "compute_grpo_advantages",
            "export_verl_parquet",
            "export_verl_records",
            "to_agent_loop_output",
        ],
        "chamber.rollout.verl_adapter",
    ),
    **dict.fromkeys(["export_rollout_atif", "to_atif_dict"], "chamber.rollout.atif"),
    **dict.fromkeys(
        ["EpisodeConfig", "RemoteRolloutConfig", "EpisodeResult", "run_episode"],
        "chamber.rollout.episode",
    ),
    **dict.fromkeys(
        ["ChamberSkycapConfig", "ChamberSkycapGenerator", "ChamberTaskDataset"],
        "chamber.rollout.skyrl_adapter",
    ),
    **dict.fromkeys(
        [
            "EphemeralHarnessInstall",
            "HarnessError",
            "HarnessSpec",
            "build_mini_swe_agent_config",
            "run_build_episode",
            "run_mini_swe_agent_episode",
        ],
        "chamber.rollout.harness",
    ),
    **dict.fromkeys(["TaskLaunch", "load_task_launch"], "chamber.rollout.task_env"),
    **dict.fromkeys(
        ["is_external_efe_task", "load_efe_task_launch"], "chamber.rollout.external_efe"
    ),
    **dict.fromkeys(["WarmWorldBridge"], "chamber.rollout.session_bridge"),
}


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


def __dir__() -> list[str]:
    return sorted([*globals(), *_EXPORTS])


__all__ = sorted(_EXPORTS)
