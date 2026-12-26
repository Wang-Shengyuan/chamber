"""Extract a Meta-World oracle demo for a Chamber task (run in the `mujoco` engine venv).

Runs Meta-World's official scripted Sawyer policy (`metaworld.policies`) closed-loop
on the task's own world (same `MetaWorldAdapter`, scene and seed), records the
clipped 4-d actions until `info["success"]` plus `--extra` steps, then replays them
open-loop in a fresh world and requires `success == 1.0` at finish.

    MUJOCO_GL=egl python scripts/extract_metaworld_demo.py examples/metaworld-reach
"""

import argparse
import importlib.metadata
import json
import tempfile
import tomllib
from pathlib import Path

import numpy as np
from chamber_metaworld.adapter import MetaWorldAdapter
from metaworld import policies

from chamber.sdk.config import WorldConfig
from chamber.sdk.world import Action


def policy_for(env_name: str):
    base = env_name.removesuffix("-v3")
    name = "Sawyer" + "".join(p.capitalize() for p in base.split("-")) + "V3Policy"
    return name, getattr(policies, name)()


def world(task: Path, seed: int, artifacts: str) -> MetaWorldAdapter:
    chamber = tomllib.loads((task / "task.toml").read_text())["metadata"]["chamber"]
    w = chamber["world"]
    config = WorldConfig.from_mapping(
        {
            "adapter": w["adapter"],
            "scene_config": str(task / w["scene"]["config"]),
            "observe": w.get("observe", {}),
            "capture": {"keyframes": 0},
        }
    )
    return MetaWorldAdapter(
        config, seed=seed, max_steps=int(w["max_steps"]), artifacts_dir=artifacts
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extra", type=int, default=10, help="steps kept after success")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        live = world(args.task, args.seed, tmp)
        env_name = live.scene.env_name
        policy_name, policy = policy_for(env_name)
        live.handle.env._partially_observable = False  # The scripted policy reads the goal.
        live.reset(args.seed)
        actions: list[list[float]] = []
        while live.step < live.max_steps:
            a = np.clip(policy.get_action(live._obs), -1.0, 1.0)
            actions.append([round(float(v), 6) for v in a])
            live.act(Action(tool="step", args={"action": actions[-1]}))
            first = live.first_success_step
            if first is not None and live.step >= first + args.extra:
                break
        live.close()
        if live.first_success_step is None:
            raise SystemExit(f"{policy_name} never succeeded in {live.max_steps} steps")
        replay = world(args.task, args.seed, tmp)
        for i in range(0, len(actions), 500):
            replay.act(Action(tool="step_chunk", args={"actions": actions[i : i + 500]}))
        metrics = replay.finish().metrics
        replay.close()
    if metrics["success"] != 1.0:
        raise SystemExit(f"open-loop replay failed: {metrics}")
    out = args.task / "solution" / "demo_actions.json"
    source = {
        "metaworld": importlib.metadata.version("metaworld"),
        "env_name": env_name,
        "benchmark_seed": live.scene.benchmark_seed,
        "task_index": args.seed,
        "policy": f"metaworld.policies.{policy_name}",
        "first_success_step": live.first_success_step,
    }
    out.write_text(json.dumps({"source": source, "actions": actions}) + "\n")
    print(f"{out}: {len(actions)} actions, first_success_step={live.first_success_step}")


if __name__ == "__main__":
    main()
