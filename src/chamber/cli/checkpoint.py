"""Write-ahead rollout plan and append-only journal, owned by the scheduler event loop."""

import json
from pathlib import Path
from typing import Any

from chamber import __version__
from chamber.cli.task_sources import task_sources, unique_tasks
from chamber.registry import public_metadata
from chamber.scoring import episode_key, read_records


def _matches_manifest(original: dict, plan: dict) -> bool:
    if "task_sources" in original:
        return original == plan
    # Pre-provenance runs have no snapshot. v0.1.3 followed the suite symlink
    # before matching the marker name, so a verified subset lost its commit.
    candidate = plan.copy()
    sources = candidate.pop("task_sources")
    if not any("task_variant" in item for item in original.get("episodes", [])):
        if original.get("chamber_version") in {"0.1.0", "0.1.3"}:
            candidate["chamber_version"] = original["chamber_version"]
        if original.get("dataset_commit") is None and all(
            s["kind"] == "hub" and s["checkout"] != s["dataset"] for s in sources.values()
        ):
            candidate["dataset_commit"] = None
    return original == candidate


class Checkpoint:
    def __init__(self, opts: dict, requests: list[Any]):
        out = opts["out"]
        self.path = out / "episodes.jsonl"
        manifest = out / "manifest.json"
        original = (
            json.loads(manifest.read_text()) if opts.get("resume") and manifest.is_file() else None
        )
        selection = opts.get("selection")
        if selection is None:
            selection = unique_tasks(
                (Path(r.task_dir) for r in requests), registry=opts.get("registry")
            )
        self.task_sources = task_sources(selection)
        self.tasks = {}
        datasets = {}
        commits = set()
        for task in selection.items:
            path, data = task.source.path, task.source.data
            ref = task.dataset.ref if task.dataset else task.info.get("dataset")
            if ref not in datasets or task.info.get("checkout") == ref:
                datasets[ref] = task.dataset
            commits.add(task.info["commit"])
            meta = data.get("metadata", {}).get("chamber", {})
            self.tasks[path] = {
                "task_id": data.get("task", {}).get("name") or path.name,
                "task_path": str(path),
                "tags": meta.get("tags", []),
                "dataset": ref,
                "dataset_commit": task.info["commit"],
                "task_variant": task.info.get("task_variant", str(path)),
            }
            if meta.get("kind") == "build":
                from chamber.cli.run_config import HARNESS_POLICY

                self.tasks[path]["harness"] = HARNESS_POLICY
        if original is not None and not any(
            "task_variant" in item for item in original.get("episodes", [])
        ):
            # Keep appending to a legacy journal using its original keys.
            if len({task["task_id"] for task in self.tasks.values()}) != len(self.tasks):
                raise ValueError("--resume: original manifest has ambiguous task IDs")
            for task in self.tasks.values():
                task.pop("task_variant")
        self.dataset = next(iter(datasets.values())) if len(datasets) == 1 else None
        self.dataset_commit = next(iter(commits)) if len(commits) == 1 else None
        self.context = {
            "schema_version": 1,
            "protocol_version": "1.0",
            "dataset": next(iter(datasets)) if len(datasets) == 1 else None,
            "model": opts.get("policy_model") or "default",
            "harness": opts.get("policy", "random"),
        }
        items = [self.item(req) for req in requests]
        if len(commits) == 1:
            for item in items:
                item.pop("dataset_commit")
        harnesses = {item.get("harness", self.context["harness"]) for item in items}
        if len(harnesses) == 1:
            self.context["harness"] = harnesses.pop()
        plan = public_metadata(
            {
                **self.context,
                "chamber_version": __version__,
                "dataset_commit": self.dataset_commit,
                "task_sources": self.task_sources,
                "harness_runtime": opts.get("harness_runtime"),
                "reasoning_effort": opts.get("reasoning_effort"),
                "episodes": items,
            }
        )
        self.done = set()
        if opts.get("resume"):
            if original is not None and not _matches_manifest(original, plan):
                raise ValueError("--resume does not match the original manifest")
            if self.path.exists():
                latest = {episode_key(r): r for r in read_records(self.path)}
                if latest.keys() - {episode_key(r) for r in items}:
                    raise ValueError("checkpoint contains episodes outside the requested plan")
                self.done = {key for key, r in latest.items() if r.get("status") == "ok"}
                # An externally produced JSONL may end with a valid unterminated record.
                if self.path.stat().st_size:
                    with self.path.open("ab+") as stream:
                        stream.seek(-1, 2)
                        if stream.read(1) != b"\n":
                            stream.write(b"\n")
        if not opts.get("resume") or not manifest.exists():
            temporary = out / "manifest.json.tmp"
            temporary.write_text(json.dumps(plan, indent=2) + "\n")
            temporary.replace(manifest)
        if not opts.get("resume"):
            self.path.write_bytes(b"")
        self.path.touch()

    def item(self, req):
        item = {**self.tasks[Path(req.task_dir).resolve()], "seed": req.seed}
        if req.group_id:
            item["group_index"] = req.metadata["group_index"]
        return item

    def pending(self, req):
        return episode_key(self.item(req)) not in self.done

    def trajectory(self, traj):
        self.record(traj.request, traj, traj.error, traj.timing.total_sec)

    def record(self, req, episode, error, wall):
        info = getattr(episode, "reset_info", {})
        ok = episode is not None and error is None
        breakdown = getattr(episode, "breakdown", getattr(episode, "reward_breakdown", {}))
        reward = getattr(episode, "reward", getattr(episode, "episode_reward", 0.0))
        row = {
            **self.context,
            **self.item(req),
            "requested_seed": req.seed,
            "actual_seed": info.get("actual_seed", info.get("scene_seed", info.get("seed"))),
            "scene_seed": info.get("scene_seed"),
            "layout": info.get("layout", info.get("layout_id", info.get("init_state_idx"))),
            **{k: info[k] for k in ("config_name", "mode", "split") if k in info},
            "status": "ok" if ok else "error",
            "error": error,
            "success": bool(ok and episode.success),
            "reward": float(reward) if ok else 0.0,
            "raw_score": breakdown.get("raw_score") if ok else None,
            "native_scores": getattr(episode, "native_scores", {}) if ok else {},
            "turns": getattr(episode, "num_turns", getattr(episode, "turns", 0)),
            "sim_steps": getattr(episode, "sim_steps", 0),
            "wall_sec": wall,
        }
        # One unbuffered O_APPEND write per line, with no await between encoding and write.
        data = (json.dumps(public_metadata(row), allow_nan=False) + "\n").encode()
        with self.path.open("ab", buffering=0) as stream:
            if stream.write(data) != len(data):
                raise OSError(f"short write to {self.path}")
