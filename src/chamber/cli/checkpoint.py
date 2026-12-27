"""Write-ahead rollout plan and append-only journal, owned by the scheduler event loop."""

import json
import subprocess
from contextlib import suppress
from pathlib import Path
from typing import Any

from chamber import __version__
from chamber.registry import MARKER_FILE, HubClient, HubError
from chamber.scoring import episode_key, read_records
from chamber.spec.dataset import load_dataset, read_source


def _dataset_commit(root, dataset, registry):
    """Prefer the materialized Hub revision. Never fetch a registry for provenance."""
    if dataset:
        for parent in (root, *root.parents):
            marker = parent / MARKER_FILE
            if marker.is_file():
                with suppress(OSError, ValueError):
                    entry = json.loads(marker.read_text())
                    if (
                        isinstance(entry, dict)
                        and entry.get("name") == dataset.name
                        and entry.get("version") == dataset.version
                    ):
                        return entry.get("commit") or entry.get("git_commit_id")
                break
        with suppress(HubError):
            hub = HubClient.from_env(registry, offline=True)
            if hub:
                entry = hub.entry(dataset.ref)
                path = hub.local_path(entry)
                if entry.git_commit_id and path and path.resolve() == root:
                    return entry.git_commit_id
    with suppress(OSError, subprocess.SubprocessError):
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    return None


class Checkpoint:
    def __init__(self, opts: dict, requests: list[Any]):
        out = opts["out"]
        self.path = out / "episodes.jsonl"
        manifest = out / "manifest.json"
        self.tasks = {}
        datasets = {}
        commits = {}
        task_commits = {}
        for request in requests:
            path = Path(request.task_dir).resolve()
            if path in self.tasks:
                continue
            source = read_source(path)
            config = source.root / "dataset.toml"
            if config not in datasets:
                datasets[config] = load_dataset(config) if config.is_file() else None
                commits[config] = _dataset_commit(
                    source.root, datasets[config], opts.get("registry")
                )
            ds = datasets[config]
            task_commits[str(path)] = commits[config]
            meta = source.data.get("metadata", {}).get("chamber", {})
            self.tasks[path] = {
                "task_id": source.data.get("task", {}).get("name") or path.name,
                "task_path": str(path),
                "tags": meta.get("tags", []),
                "dataset": ds.ref if ds else None,
            }
            if meta.get("kind") == "build":
                from chamber.cli.run_config import HARNESS_POLICY

                self.tasks[path]["harness"] = HARNESS_POLICY
        self.dataset = next(iter(datasets.values())) if len(datasets) == 1 else None
        self.context = {
            "schema_version": 1,
            "protocol_version": "1.0",
            "dataset": self.dataset.ref if self.dataset else None,
            "model": opts.get("policy_model") or "default",
            "harness": opts.get("policy", "random"),
        }
        items = [self.item(req) for req in requests]
        if len(commits) > 1:
            for item in items:
                item["dataset_commit"] = task_commits[item["task_path"]]
        harnesses = {item.get("harness", self.context["harness"]) for item in items}
        if len(harnesses) == 1:
            self.context["harness"] = harnesses.pop()
        plan = {
            **self.context,
            "chamber_version": __version__,
            "dataset_commit": next(iter(commits.values())) if len(commits) == 1 else None,
            "harness_runtime": opts.get("harness_runtime"),
            "reasoning_effort": opts.get("reasoning_effort"),
            "episodes": items,
        }
        self.done = set()
        if opts.get("resume"):
            if manifest.exists() and json.loads(manifest.read_text()) != plan:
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
        data = (json.dumps(row, allow_nan=False) + "\n").encode()
        with self.path.open("ab", buffering=0) as stream:
            if stream.write(data) != len(data):
                raise OSError(f"short write to {self.path}")
