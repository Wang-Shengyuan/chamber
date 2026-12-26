"""Structured flat controls, episode identity and finite dataset splits."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from chamber.rollout.action_spec import ActionSpec
from chamber.rollout.adapters.gymnasium import space_info
from chamber.rollout.adapters.worker import AdapterHandler, capabilities
from chamber.rollout.atif import harness_episode_atif_dict, to_atif_dict
from chamber.rollout.episode import _action_request, _action_spec
from chamber.rollout.policies import RandomActionPolicy, default_prompt
from chamber.rollout.protocol import PolicyRequest, RolloutRequest, RolloutTrajectory
from chamber.rollout.session_bridge import WarmWorldBridge
from chamber.rollout.skyrl_adapter import (
    SkycapEpisode,
    parse_skycap_action,
)
from chamber.spec.schema import EpisodeSpace
from examples.rl_skyrl.prepare_chamber_dataset import prepare


def test_mixed_box_bounds() -> None:
    box = SimpleNamespace(shape=(1, 2), low=np.array([[-2, 0]]), high=np.array([[2, 0.08]]))
    info = space_info(box)
    assert info == {"dim": 2, "low": [-2, 0], "high": [2, 0.08]}
    spec = ActionSpec.from_info(info)
    assert spec.clip([-3, 1]) == [-2, 0.08]
    spec.validate([2, 0])
    for row in ([1], [1, 1], [1, float("nan")], [True, 0]):
        with pytest.raises(ValueError):
            spec.validate(row)
    with pytest.raises(ValueError, match="bounds"):
        ActionSpec(2, [0, 3], [1, 2])
    with pytest.raises(ValueError, match="sum"):
        ActionSpec.from_info({"dim": 2, "fields": [{"name": "a", "size": 1}]})


class ChangingAdapter:
    ready = False

    def action_space_info(self):
        if not self.ready:
            return {"dim": 1}
        return {
            "dim": 3,
            "description": "right then left",
            "control_mode": "joint_abs",
            "fields": [
                dict(name="right", size=2, mode="absolute", unit="rad", low=[-2, 2], high=3),
                dict(name="left", size=1, mode="width", unit="m", low=0, high=0.08),
            ],
            "observation_spec": {"description": "measured", "proprio_fields": ["position"]},
        }

    def reset(self, seed, options):
        self.ready = True
        return {"proprio": [1]}, {"scene_seed": seed + 1, "layout": 0, "mode": "clean"}


def test_reset_specs_reach_policy_bridge_and_records(tmp_path: Path) -> None:
    handler = AdapterHandler(ChangingAdapter(), max_steps=10)
    config = {"adapter": "test"}
    assert capabilities(handler, config)["action_dim"] == 1
    obs = handler.reset(5)
    caps = capabilities(handler, config)
    assert caps["action_spec"] == obs["action_spec"]
    assert caps["observation_spec"]["proprio_fields"] == ["position"]
    assert obs["action_dim"] == 3 and (obs["action_low"], obs["action_high"]) == (-2, 3)
    spec = _action_spec(None, obs)
    req = PolicyRequest("s", 0, obs)
    for prompt in (default_prompt(req, obs), _action_request(spec, 1)):
        assert "right then left" in prompt and "joint_abs" in prompt
        assert prompt.index("right absolute rad") < prompt.index("left width m [0.0, 0.08]")
    assert parse_skycap_action("[0,0,1]", spec, 1) == [0, 2, 0.08]
    policy = RandomActionPolicy(chunk=32)
    for request in (req, PolicyRequest("s", 1, {})):
        actions = asyncio.run(policy.infer_batch([request]))[0].action
        assert actions.shape == (32, 3)
        for row in actions:
            spec.validate(row)
    bridge = WarmWorldBridge(None, seed=5, observation=obs, workspace=tmp_path)
    assert bridge.summary()["observation_spec"]["description"] == "measured"
    assert bridge.summary()["action_spec"] == obs["action_spec"]
    assert bridge._rows([[0, 0, -1]]) == [[0, 2, 0]]
    info = {"requested_seed": 5, "scene_seed": 6, "layout": 0, "mode": "clean"}
    assert obs["info"] == info
    traj = RolloutTrajectory(RolloutRequest("t", 5), reset_info=obs["info"])
    assert to_atif_dict(traj)["extra"]["reset_info"] == info
    episode = SkycapEpisode(reset_info=obs["info"])
    doc = harness_episode_atif_dict(episode, session_id="s", task_dir="t", seed=5)
    assert doc["extra"]["reset_info"] == info


def test_disjoint_modulo_filter_and_overflow(tmp_path: Path, capsys) -> None:
    for name, meta in {
        "a": 'alias_of = "c"',
        "b": "evaluatable = false",
        "c": 'episode_space = { kind = "finite", count = 30 }',
    }.items():
        task = tmp_path / name
        task.mkdir()
        (task / "task.toml").write_text("[metadata.chamber]\n" + meta)

    def split(**kwargs):
        return prepare([str(tmp_path)], str(tmp_path / "out"), fmt="jsonl", val_seeds=8, **kwargs)

    with pytest.raises(ValueError, match="30 distinct layouts"):
        split(train_seeds=23)
    assert not (tmp_path / "out").exists()
    paths = split(train_seeds=22, seed_offset=25, max_tasks=1)
    assert "Excluded 1 alias(es) and 1 non-evaluatable" in capsys.readouterr().out

    def residues(key):
        lines = Path(paths[key]).read_text().splitlines()
        return {json.loads(line)["extra_info"]["seed"] % 30 for line in lines}

    assert len(residues("train")) == 22 and len(residues("val")) == 8
    assert residues("train").isdisjoint(residues("val"))
    paths = split(train_seeds=1, include_aliases=True, include_unevaluatable=True)
    assert len(Path(paths["train"]).read_text().splitlines()) == 3
    with pytest.raises(ValueError):
        EpisodeSpace(kind="finite")
    with pytest.raises(ValueError):
        EpisodeSpace(kind="finite", count=0)
