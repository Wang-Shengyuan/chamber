"""Write-ahead rollout plan and append-only journal, owned by the scheduler event loop."""

import json
import math
import shutil
from pathlib import Path
from typing import Any

from chamber import __version__
from chamber.cli.task_sources import task_sources, unique_tasks
from chamber.registry import public_metadata
from chamber.scoring import episode_key

# The plan already records the model, harness, runtime, reasoning effort and episode keys.
# Leave endpoint addresses, credentials, scheduling, logging and export choices out.
SETTINGS = (
    "mode", "eval_lifecycle", "seed", "max_turns", "chunk", "policy_max_chunks", "max_staleness",
    "physics", "num_envs", "bridge", "sandbox", "world_python", "world_python_map",
    "stop_on_success", "codex_multi_agent", "guard_host_processes", "harness_bin",
    "temperature", "max_tokens", "max_history_images", "episode_timeout_s", "harness_version",
)  # fmt: skip
_VERL = ("verl.jsonl", "verl.parquet")
_LEROBOT = ("lerobot", "lerobot-frames")
_RUN_FILES = (
    "manifest.json", "manifest.json.tmp", "episodes.jsonl", "summary.json",
    "stats.json", "metric.json", *_VERL,
)  # fmt: skip
_RUN_DIRS = ("trajectories", "workers", *_LEROBOT)


def _settings(opts: dict) -> dict:
    settings = {key: opts.get(key) for key in SETTINGS}
    if binary := settings["harness_bin"]:
        # Match the harness installer's PATH lookup. The same command can resolve differently.
        found = Path(shutil.which(binary) or binary)
        settings["harness_bin"] = str(found.resolve()) if found.is_file() else str(binary)
    return settings


def _existing_artifact(out: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        path = out / name
        if path.is_symlink():
            return path
        if name in _RUN_DIRS and path.is_dir() and not any(path.iterdir()):
            continue
        if path.exists():
            return path
    return None


def _original_manifest(out: Path, resume: bool) -> dict | None:
    manifest = out / "manifest.json"
    if resume and manifest.is_file():
        try:
            original = json.loads(manifest.read_text())
        except ValueError as exc:
            raise ValueError(f"--resume: invalid original manifest at {manifest}") from exc
        if (
            not isinstance(original, dict)
            or not isinstance(original.get("episodes"), list)
            or not original["episodes"]
            or not all(isinstance(item, dict) for item in original["episodes"])
        ):
            raise ValueError("--resume: original manifest must contain a non-empty episode plan")
        return original
    if artifact := _existing_artifact(out, _RUN_FILES + _RUN_DIRS):
        if resume:
            raise ValueError(f"--resume: found {artifact} but no manifest.json")
        raise ValueError(
            f"{out} already has results ({artifact.name}). "
            "Use --resume to continue or choose another --out"
        )
    return None


def _check_exports(out: Path, opts: dict) -> None:
    # Both serializers replace whole datasets, including LeRobot's intermediate frames.
    for option, paths in (("export_lerobot", _LEROBOT), ("export_verl", _VERL)):
        if opts.get(option) and (artifact := _existing_artifact(out, paths)):
            raise ValueError(
                f"--resume would overwrite {artifact}. "
                f"Disable {option} to retry episodes or choose a new --out."
            )


def _changed(old: dict, new: dict, prefix: str = "") -> list[str]:
    """Compare full JSON values, including types (Python otherwise equates True and 1)."""
    names = []
    for key in old.keys() | new.keys():
        if key not in old or key not in new:
            names.append(prefix + key)
        elif key == "settings" and isinstance(old[key], dict) and isinstance(new[key], dict):
            names += _changed(old[key], new[key], f"{prefix}{key}.")
        elif json.dumps(old[key], sort_keys=True) != json.dumps(new[key], sort_keys=True):
            names.append(prefix + key)
    return sorted(names)


def _validate_manifest(original: dict, plan: dict) -> None:
    candidate = plan.copy()
    if original.get("chamber_version") in ("0.1.0", "0.1.3"):
        # v0.1.3 reported 0.1.0. Some runs predate settings or per-task provenance.
        candidate["chamber_version"] = original["chamber_version"]
        if "settings" not in original:
            candidate.pop("settings")
        if "task_sources" not in original:
            sources = candidate.pop("task_sources")
            # Resolving a suite symlink before matching the old marker lost its commit.
            if (
                original.get("dataset_commit") is None
                and not any("task_variant" in item for item in original["episodes"])
                and all(
                    s["kind"] == "hub" and s["checkout"] != s["dataset"] for s in sources.values()
                )
            ):
                candidate["dataset_commit"] = None
    if changed := _changed(original, candidate):
        raise ValueError(f"--resume does not match the original manifest: {', '.join(changed)}")


def _incomplete(exc: json.JSONDecodeError | UnicodeDecodeError) -> bool:
    """Distinguish a short final write from malformed syntax inside a record."""
    if isinstance(exc, UnicodeDecodeError):
        return exc.reason == "unexpected end of data"
    tail = exc.doc[exc.pos :]
    if not tail or exc.msg.startswith("Unterminated string"):
        return True
    if exc.msg == "Expecting value":
        return tail == "-" or any(word.startswith(tail) for word in ("true", "false", "null"))
    if exc.msg == "Invalid \\uXXXX escape":
        return len(tail) <= 5 and all(c in "0123456789abcdefABCDEF" for c in tail[1:])
    return exc.msg == "Expecting ',' delimiter" and tail.lower() in (".", "e", "e+", "e-")


def _record_key(row: Any, planned: dict, plan: dict) -> tuple:
    if (
        not isinstance(row, dict)
        or not isinstance(row.get("task_id"), str)
        or type(row.get("seed")) is not int
        or ("group_index" in row and type(row["group_index"]) is not int)
        or ("task_variant" in row and not isinstance(row["task_variant"], str))
    ):
        raise ValueError("invalid episode key")
    key = episode_key(row)
    if key not in planned:
        raise ValueError("checkpoint contains episodes outside the requested plan")
    if row.get("status") not in ("ok", "error"):
        raise ValueError("invalid status")
    if "success" in row and not isinstance(row["success"], bool):
        raise ValueError("invalid success flag")
    reward = row.get("reward", 0)
    if type(reward) not in (int, float) or not math.isfinite(reward):
        raise ValueError("invalid reward")
    seed = row.get("requested_seed", row["seed"])
    if type(seed) is not int or seed != row["seed"]:
        raise ValueError("requested_seed does not match seed")
    # Legacy rows omit some metadata. A recorded value must still match this episode.
    item = planned[key]
    for field in (
        "schema_version", "protocol_version", "model", "harness", "task_path", "tags",
        "dataset", "dataset_commit",
    ):  # fmt: skip
        expected = item.get(field, plan.get(field))
        if field in row and (type(row[field]) is not type(expected) or row[field] != expected):
            raise ValueError(f"episode {field} does not match the requested plan")
    return key


def _scan_journal(path: Path, plan: dict) -> tuple[set, tuple[int, int | None] | None]:
    """Read only. Keep latest status per key and a possible (EOF, truncate offset) repair."""
    planned = {episode_key(item): item for item in plan["episodes"]}
    done = set()
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            terminated = line.endswith(b"\n")
            try:
                row = json.loads(line.decode("utf-8"))
                key = _record_key(row, planned, plan)
            except ValueError as exc:
                if (
                    not terminated
                    and isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError))
                    and _incomplete(exc)
                ):
                    return done, (stream.tell(), stream.tell() - len(line))
                raise ValueError(f"{path}:{number}: invalid episode: {exc}") from exc
            if row["status"] == "ok":
                done.add(key)
            else:
                done.discard(key)
            if not terminated:
                return done, (stream.tell(), None)
    return done, None


def _end_last_line(path: Path, size: int, truncate_to: int | None) -> None:
    """Commit a validated repair only after all resume checks have passed."""
    with path.open("r+b") as stream:
        if stream.seek(0, 2) != size:
            raise ValueError(f"{path} changed during --resume")
        if truncate_to is None:
            stream.write(b"\n")
        else:
            stream.truncate(truncate_to)


class Checkpoint:
    def __init__(self, opts: dict, requests: list[Any]):
        if not requests:
            raise ValueError("cannot checkpoint an empty episode plan")
        out = opts["out"]
        self.path = out / "episodes.jsonl"
        manifest = out / "manifest.json"
        original = _original_manifest(out, opts.get("resume", False))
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
        if (
            original is not None
            and "task_sources" not in original
            and not any("task_variant" in item for item in original["episodes"])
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
                "settings": _settings(opts),
                "episodes": items,
            }
        )
        self.done = set()
        if original is not None:
            _validate_manifest(original, plan)
            repair = None
            if self.path.exists():
                self.done, repair = _scan_journal(self.path, plan)
            if any(episode_key(item) not in self.done for item in items):
                _check_exports(out, opts)
            if repair is not None:
                _end_last_line(self.path, *repair)
        else:
            temporary = out / "manifest.json.tmp"
            # Another launch may have published its plan while we resolved the tasks.
            # Only one launcher can hold this temporary name at a time.
            with temporary.open("x") as stream:
                if manifest.exists() or manifest.is_symlink():
                    temporary.unlink()
                    raise ValueError(f"{out} already has results. Choose another --out")
                json.dump(plan, stream, indent=2, allow_nan=False)
                stream.write("\n")
            temporary.replace(manifest)
        if original is None or not self.path.exists():
            self.path.touch(exist_ok=False)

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
