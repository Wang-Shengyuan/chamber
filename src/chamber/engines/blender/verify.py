"""Helpers for `kind = "build"` verifiers (`verify/checks.py`) on `blender@4.2`.

A 3D verifier runs in the separate verifier sandbox with the agent's deliverables
uploaded back to `$CHAMBER_BUILD_OUTPUT_DIR` (Harbor `artifacts`). It never trusts
anything the agent wrote besides the deliverable files themselves: it re-reads the
meshes, re-inspects the `.blend` in its own headless Blender (`dump_blend`),
re-renders the views (`render_multiview`) and writes `/logs/verifier/reward.json`
(Harbor empties `/logs/verifier` first, so a pre-written reward never survives).

    from chamber.engines.blender.verify import BuildVerifier

    with BuildVerifier() as v:
        spec = v.spec()
        mesh = v.mesh("bracket.stl")
        v.score("volume_score", tol_score(rel_err, 0.05))
        ...
    # -> reward.json with every $CHAMBER_REWARD_KEYS key; `success` = all sub-scores 1.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import traceback
from pathlib import Path
from typing import Any

from chamber.engines.blender import geometry
from chamber.engines.blender.render import RenderError, render_multiview, run_blender

SCENE_DUMP = Path(__file__).with_name("scene_dump.py")
DEFAULT_OUTPUT_DIR = "/app/output"
DEFAULT_REWARD_PATH = "/logs/verifier/reward.json"


class DeliverableError(ValueError):
    """A required deliverable is missing or unreadable."""


def tol_score(error: float, tolerance: float, falloff: float = 3.0) -> float:
    """1.0 within `tolerance`, then linearly down to 0 at `(1 + falloff) * tolerance`."""
    error = abs(float(error))
    if not math.isfinite(error):
        return 0.0
    if error <= tolerance:
        return 1.0
    return max(0.0, 1.0 - (error - tolerance) / (falloff * tolerance))


def task_world_dir() -> Path:
    """The task's read-only world/ inputs: the bwrap mount, else the `tests/world` mirror."""
    for raw in (os.environ.get("CHAMBER_TASK_WORLD_DIR"), "/tests/world"):
        if raw and Path(raw).is_dir():
            return Path(raw)
    return Path(os.environ.get("CHAMBER_TASK_WORLD_DIR") or "/tests/world")


def load_spec(path: str | Path | None = None) -> dict[str, Any]:
    import yaml

    if path is None:
        cfg = os.environ.get("CHAMBER_BUILD_SCENE_CONFIG")
        path = task_world_dir() / (Path(cfg).name if cfg else "spec.yaml")
    return yaml.safe_load(Path(path).read_text())


def dump_blend(path: str | Path, *, blender: str | None = None, timeout: float = 300) -> dict:
    """Objects of a `.blend` (world-space triangles, base colours) via headless Blender."""
    path = Path(path)
    if not path.is_file():
        raise DeliverableError(f"{path.name} is missing")
    with tempfile.TemporaryDirectory(prefix="chamber-dump-") as tmp:
        out = Path(tmp) / "dump.json"
        proc = run_blender(SCENE_DUMP, [str(path), str(out)], blender=blender, timeout=timeout)
        if proc.returncode != 0 or not out.is_file():
            tail = (proc.stderr or proc.stdout)[-1500:]
            raise DeliverableError(
                f"Blender could not read {path.name} (rc={proc.returncode}): {tail}"
            )
        return json.loads(out.read_text())


def dumped_meshes(dump: dict, *, renderable_only: bool = True) -> dict[str, geometry.Mesh]:
    meshes = {}
    for obj in dump.get("objects", []):
        if obj.get("type") != "MESH" or (renderable_only and obj.get("hide_render")):
            continue
        meshes[obj["name"]] = geometry.mesh_from_arrays(
            obj.get("vertices", []), obj.get("triangles", []), obj["name"]
        )
    return meshes


def render_score(manifest: dict | None, *, min_coverage: float = 0.005) -> float:
    """Fraction of rendered views that are lit, non-black and actually show the object."""
    if not manifest or not manifest.get("views"):
        return 0.0
    ok = [
        v["nonblack"] and v["std"] > 0.01 and min_coverage <= v["coverage"] <= 0.98
        for v in manifest["views"].values()
    ]
    return sum(ok) / len(ok)


class BuildVerifier:
    """Collects sub-scores and notes; always writes a complete reward.json on exit.

    `success` is 1.0 only when every recorded sub-score is 1.0 (>= 0.9999). An
    exception inside the `with` block (missing deliverable, Blender failure) scores
    every key 0 and records the reason in `details.json`.
    """

    def __init__(
        self,
        *,
        output_dir: str | Path | None = None,
        reward_path: str | Path | None = None,
        reward_keys: list[str] | None = None,
    ) -> None:
        self.output_dir = Path(
            output_dir
            or os.environ.get("CHAMBER_BUILD_OUTPUT_DIR")
            or os.environ.get("CHAMBER_OUTPUT_DIR")
            or DEFAULT_OUTPUT_DIR
        )
        self.reward_path = Path(
            reward_path or os.environ.get("CHAMBER_REWARD_PATH") or DEFAULT_REWARD_PATH
        )
        keys = reward_keys or [
            k for k in os.environ.get("CHAMBER_REWARD_KEYS", "success").split(",") if k
        ]
        self.reward_keys = keys
        self.scores: dict[str, float] = {}
        self.details: dict[str, Any] = {"output_dir": str(self.output_dir)}
        self.error: str | None = None

    # ------------------------------------------------------------------ inputs

    @property
    def verifier_dir(self) -> Path:
        return self.reward_path.parent

    def spec(self) -> dict[str, Any]:
        spec = load_spec()
        self.details["spec"] = spec
        return spec

    def deliverable(self, name: str) -> Path:
        path = self.output_dir / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise DeliverableError(f"deliverable {name} is missing or empty in {self.output_dir}")
        return path

    def mesh(self, name: str) -> geometry.Mesh:
        return geometry.load_mesh(self.deliverable(name))

    def blend(self, name: str) -> dict:
        return dump_blend(self.deliverable(name))

    def render(self, input_path: str | Path, **kwargs: Any) -> dict | None:
        """Render 6 views (+ turntable) into `/logs/verifier/renders`; record `render_score`."""
        out = self.verifier_dir / "renders"
        # Grading renders default to Cycles CPU: deterministic and needs no GPU lease.
        kwargs.setdefault("device", os.environ.get("CHAMBER_BLENDER_DEVICE", "cpu"))
        try:
            manifest = render_multiview(input_path, out, **kwargs)
        except (RenderError, OSError, ValueError) as exc:
            self.details["render_error"] = str(exc)[-2000:]
            self.score("render_score", 0.0)
            return None
        self.details["render"] = {
            "device": manifest.get("device"),
            "device_fallback": manifest.get("device_fallback"),
            "views": {
                k: {m: v[m] for m in ("mean", "std", "coverage", "nonblack")}
                for k, v in manifest["views"].items()
            },
            "turntable": manifest.get("turntable"),
        }
        self.score("render_score", render_score(manifest))
        return manifest

    # ------------------------------------------------------------------ scoring

    def score(self, key: str, value: float) -> float:
        value = float(value)
        self.scores[key] = 0.0 if not math.isfinite(value) else max(0.0, min(1.0, value))
        return self.scores[key]

    def note(self, key: str, value: Any) -> None:
        self.details[key] = value

    def rewards(self) -> dict[str, float]:
        keys = [k for k in self.reward_keys if k != "success"]
        out = {k: (0.0 if self.error else self.scores.get(k, 0.0)) for k in keys}
        extra = {k: v for k, v in self.scores.items() if k not in out and k != "success"}
        subs = list(out.values()) + list(extra.values())
        success = bool(subs) and self.error is None and all(v >= 0.9999 for v in subs)
        out["success"] = 1.0 if success else 0.0
        return {k: round(v, 6) for k, v in out.items()}

    def write(self) -> dict[str, float]:
        rewards = self.rewards()
        self.reward_path.parent.mkdir(parents=True, exist_ok=True)
        self.reward_path.write_text(json.dumps(rewards) + "\n")
        details = {**self.details, "scores": self.scores, "rewards": rewards, "error": self.error}
        (self.verifier_dir / "details.json").write_text(
            json.dumps(details, indent=2, default=_json_default) + "\n"
        )
        return rewards

    def __enter__(self) -> BuildVerifier:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            self.error = f"{type(exc).__name__}: {exc}"
            self.details["traceback"] = traceback.format_exception(exc_type, exc, tb)[-5:]
        rewards = self.write()
        status = "ok" if self.error is None else self.error
        print(f"chamber-verify: {json.dumps(rewards)} ({status})")
        return True  # The reward is written; never crash the verifier.


def _json_default(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    except ImportError:  # pragma: no cover
        pass
    return str(value)


__all__ = [
    "BuildVerifier",
    "DeliverableError",
    "dump_blend",
    "dumped_meshes",
    "load_spec",
    "render_score",
    "task_world_dir",
    "tol_score",
]
