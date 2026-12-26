"""Harbor ATIF-v1.6 export of rollout episodes (`chamber.rollout.atif`), validated with
Harbor's own `harbor.models.trajectories.Trajectory` model."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from harbor.models.trajectories import Trajectory

from chamber.rollout.atif import ATIF_SCHEMA_VERSION, export_rollout_atif, to_atif_dict
from chamber.rollout.protocol import RolloutRequest, RolloutTrajectory, TurnRecord

REPO = Path(__file__).resolve().parents[2]


def _trajectory(*, frames: bool = True, turns: int = 2) -> RolloutTrajectory:
    req = RolloutRequest(task_dir="benchmarks/maniskill3/push-cube", seed=7, group_id="grp-x",
                         session_id="grp-x/0")  # fmt: skip
    traj = RolloutTrajectory(request=req, worker_id="push-cube-w1")
    for i in range(turns):
        image = np.full((4, 6, 3), 40 * i, dtype=np.uint8)
        traj.append_turn(
            TurnRecord(
                turn=i,
                prompt_ids=[1, 2, 3],
                response_ids=[10 + i, 11 + i],
                logprobs=[-0.1, -0.2],
                action=np.array([0.1, -0.2, 0.3]) if i else [[0.0, 0.0, 0.0]] * 2,
                reward=0.5 * i,
                sim_steps=2,
                policy_version="v3",
                policy_version_id=3,
                multi_modal={"base_camera": image} if frames else {"base_camera": [4, 6, 3]},
                info={"reasoning": f"think {i}", "policy_text": f"move {i}", "contact": i == 1},
            )
        )
    traj.episode_reward, traj.success = 1.0, True
    traj.reward_breakdown = {"success": 1.0, "distance": 0.25}
    traj.staleness = 1
    return traj


def test_atif_document_validates_against_harbors_model(tmp_path: Path) -> None:
    doc = to_atif_dict(_trajectory(), media_dir=tmp_path / "media")
    model = Trajectory.model_validate(doc)
    assert model.schema_version == ATIF_SCHEMA_VERSION == "ATIF-v1.6"
    assert doc["session_id"] == "grp-x/0" and model.agent.name == "chamber-rollout"
    assert model.agent.model_name == "v3"
    assert [s.source for s in model.steps] == ["user", "agent", "user", "agent"]
    obs, act = model.steps[2], model.steps[3]
    assert obs.message[0].type == "text" and obs.message[1].type == "image"
    image = obs.message[1].source
    assert image.media_type == "image/png" and (tmp_path / image.path).is_file()
    assert act.message == "move 1" and act.reasoning_content == "think 1"
    (call,) = act.tool_calls
    assert call.function_name == "act" and call.arguments == {"action": [0.1, -0.2, 0.3]}
    assert act.observation.results[0].source_call_id == call.tool_call_id
    assert json.loads(act.observation.results[0].content)["contact"] is True
    assert act.metrics.prompt_token_ids == [1, 2, 3]
    assert act.metrics.completion_token_ids == [11, 12] and act.metrics.logprobs == [-0.1, -0.2]
    assert model.steps[1].tool_calls[0].arguments == {"action": [[0.0, 0.0, 0.0]] * 2}
    final = model.final_metrics
    assert final.total_steps == 4 and final.total_completion_tokens == 4
    assert final.extra["reward"] == 1.0 and final.extra["success"] is True
    assert final.extra["reward_breakdown"] == {"success": 1.0, "distance": 0.25}
    assert final.extra["policy_versions"] == ["v3"] and final.extra["group_id"] == "grp-x"
    assert final.extra["staleness"] == 1


def test_export_writes_one_file_per_episode_with_relative_media(tmp_path: Path) -> None:
    trajs = [_trajectory(), _trajectory(frames=False), _trajectory(turns=0)]
    trajs[1].request = RolloutRequest(task_dir="t", seed=1, session_id="sess-b")
    trajs[2].request = RolloutRequest(task_dir="t", seed=2, session_id="sess-c")
    paths = export_rollout_atif(trajs, tmp_path)
    assert [p.name for p in paths] == ["grp-x_0.atif.json", "sess-b.atif.json",
                                       "sess-c.atif.json"]  # fmt: skip
    for path in paths:
        model = Trajectory.model_validate(json.loads(path.read_text()))
        for step in model.steps:
            for part in step.message if isinstance(step.message, list) else []:
                if part.type == "image":
                    assert (path.parent / part.source.path).is_file()
    no_frames = json.loads(paths[1].read_text())
    assert isinstance(no_frames["steps"][0]["message"], str)  # Shapes only: text, no images.
    assert no_frames["steps"][0]["extra"]["cameras"] == {"base_camera": [4, 6, 3]}
    empty = json.loads(paths[2].read_text())
    assert len(empty["steps"]) == 1 and empty["final_metrics"]["total_steps"] == 1
    assert sorted(p.name for p in (tmp_path / "trajectories" / "media").iterdir()) == [
        "grp-x_0_t0000_base_camera.png",
        "grp-x_0_t0001_base_camera.png",
    ]


def test_atif_module_imports_no_harbor() -> None:
    code = (
        "import sys, chamber.rollout.atif\n"
        "print([m for m in sys.modules if m == 'harbor' or m.startswith('harbor.')])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"
