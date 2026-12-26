"""Extract a ManiSkill3 oracle demo for a Chamber task (run in the `maniskill3` engine venv).

ManiSkill3's official motion-planning solutions (`mani_skill.examples.motionplanning`)
emit `pd_joint_pos` targets; the Chamber tasks expose the agent-friendly normalized
`pd_ee_delta_pos` controller instead. So this runs a closed-loop scripted expert in
`pd_ee_delta_pos` on the task's own world (same `ManiSkill3WorldAdapter`, scene and
seed, CPU PhysX), reading the privileged cube / goal poses from the env (the agent
never sees them), records the 4-d actions until `info["success"]` has held for
`--extra` steps, then replays them open-loop in a fresh world and requires
`success == 1.0` at finish.

    CUDA_VISIBLE_DEVICES=0 python scripts/extract_maniskill3_demo.py examples/maniskill3-pick-cube
"""

import argparse
import importlib.metadata
import json
import tempfile
import tomllib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from chamber_maniskill3.adapter import ManiSkill3WorldAdapter, to_numpy

from chamber.sdk.config import WorldConfig
from chamber.sdk.world import Action

OPEN, CLOSE = 1.0, -1.0
POS_SCALE = 0.1  # pd_ee_delta_pos: action 1.0 == 0.1 m target offset.


def world(task: Path, seed: int, artifacts: str, keyframes: int = 0) -> ManiSkill3WorldAdapter:
    chamber = tomllib.loads((task / "task.toml").read_text())["metadata"]["chamber"]
    w = chamber["world"]
    config = WorldConfig.from_mapping(
        {
            "adapter": w["adapter"],
            "scene_config": str(task / w["scene"]["config"]),
            "observe": w.get("observe", {}),
            "capture": {"keyframes": keyframes},
        }
    )
    return ManiSkill3WorldAdapter(
        config, seed=seed, max_steps=int(w["max_steps"]), artifacts_dir=artifacts
    )


def tcp(w: ManiSkill3WorldAdapter) -> np.ndarray:
    return to_numpy(w._obs["extra"]["tcp_pose"])[:3].astype(float)


def move(
    w: ManiSkill3WorldAdapter, target: np.ndarray, grip: float, gain: float = 1.0
) -> list[float]:
    delta = np.clip(gain * (np.asarray(target) - tcp(w)) / POS_SCALE, -1.0, 1.0)
    return [round(float(v), 6) for v in delta] + [grip]


def pick_cube(w: ManiSkill3WorldAdapter) -> Iterator[list[float]]:
    env = w.handle.env.unwrapped
    cube = lambda: to_numpy(env.cube.pose.p).astype(float)  # noqa: E731
    goal = to_numpy(env.goal_site.pose.p).astype(float)
    above = cube() + [0, 0, 0.06]
    for _ in range(60):  # Over the cube, gripper open.
        if np.linalg.norm(above - tcp(w)) < 0.005:
            break
        yield move(w, above, OPEN)
    grasp = cube()
    for _ in range(40):  # Straight down onto it.
        if np.linalg.norm(grasp - tcp(w)) < 0.004:
            break
        yield move(w, grasp, OPEN)
    for _ in range(12):  # Close the fingers in place.
        yield move(w, grasp, CLOSE)
    while True:  # Carry it to the goal, then settle there.
        yield move(w, goal + (tcp(w) - cube()), CLOSE, gain=0.8)


def push_cube(w: ManiSkill3WorldAdapter) -> Iterator[list[float]]:
    env = w.handle.env.unwrapped
    half = float(env.cube_half_size)
    cube = lambda: to_numpy(env.obj.pose.p).astype(float)  # noqa: E731
    goal = to_numpy(env.goal_region.pose.p).astype(float)
    behind = cube() + [-(half + 0.03), 0, 0]
    behind[2] = 0.08
    for _ in range(60):  # Above the cube's back face, fingers closed.
        if np.linalg.norm(behind - tcp(w)) < 0.005:
            break
        yield move(w, behind, CLOSE)
    behind[2] = half
    for _ in range(40):  # Down to the table behind it.
        if np.linalg.norm(behind - tcp(w)) < 0.004:
            break
        yield move(w, behind, CLOSE)
    while True:  # Push until the cube's centre is on the target's centre.
        offset = np.array([-(half + 0.012), 0.0, 0.0])
        target = np.array([goal[0], goal[1], half]) + offset
        if np.linalg.norm((cube() - goal)[:2]) < 0.01:
            target = tcp(w)
        yield move(w, target, CLOSE, gain=0.5)


EXPERTS = {"PickCube-v1": pick_cube, "PushCube-v1": push_cube}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extra", type=int, default=10, help="steps kept after success")
    parser.add_argument("--frames", type=Path, default=None, help="save replay keyframes here")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        live = world(args.task, args.seed, tmp)
        env_id = live.scene.env_id
        expert = EXPERTS[env_id](live)
        actions: list[list[float]] = []
        streak = 0
        while live.step < live.max_steps:
            actions.append(next(expert))
            live.act(Action(tool="step", args={"action": actions[-1]}))
            streak = streak + 1 if live._success() else 0
            if streak >= args.extra:
                break
        first = live.first_success_step
        live.close()
        if streak < args.extra:
            raise SystemExit(f"{env_id} expert did not hold success in {live.max_steps} steps")
        out_dir = str(args.frames) if args.frames else tmp
        replay = world(args.task, args.seed, out_dir, keyframes=8 if args.frames else 0)
        for i in range(0, len(actions), 500):
            replay.act(Action(tool="step_chunk", args={"actions": actions[i : i + 500]}))
        metrics = replay.finish().metrics
        replay.close()
    if metrics["success"] != 1.0:
        raise SystemExit(f"open-loop replay failed: {metrics}")
    out = args.task / "solution" / "demo_actions.json"
    source = {
        "mani_skill": importlib.metadata.version("mani-skill"),
        "sapien": importlib.metadata.version("sapien"),
        "env_id": env_id,
        "control_mode": live.scene.control_mode,
        "sim_backend": live.scene.sim_backend,
        "seed": args.seed,
        "expert": f"scripts/extract_maniskill3_demo.py:{EXPERTS[env_id].__name__}",
        "first_success_step": first,
    }
    out.write_text(json.dumps({"source": source, "actions": actions}) + "\n")
    print(f"{out}: {len(actions)} actions, first success at step {first}; replay {metrics}")


if __name__ == "__main__":
    main()
