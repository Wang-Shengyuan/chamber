"""`WorldConfig`: the lowered world config a world process starts from (stdlib only).

The host lowers `[metadata.chamber.world]` into `$CHAMBER_WORLD_CONFIG` (JSON; see
`chamber.spec.runtime_spec.task_world_env`). Every world entrypoint and adapter reads it
through `WorldConfig.from_env()`; scene files are YAML or JSON (`load_scene_file`).
"""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chamber.spec.wire import WORLD_CONFIG_ENV


@dataclass(frozen=True)
class WorldConfig:
    """`CHAMBER_WORLD_CONFIG` (lowered from `[metadata.chamber]`) plus the scene file.

    `adapter` is the world entry: chamber/0.3 `entry` (`pack:`, `kit:`, `world/...py:`) or a
    chamber/0.2 `adapter` (`module:Class`). `assets` maps each declared read-only asset name
    to its in-sandbox mount path (`/opt/chamber/assets/<name>/<version>`; chamber/0.3).
    `camera_hw` holds per-camera `(height, width)` overrides of `image_hw` (`hw(camera)`).
    chamber/0.4 adds the task's `robot`, `controller`, `task_name` and `instruction` (what a
    native world, `chamber.engines.native_world`, starts from when `scene.yaml` omits them).
    """

    adapter: str | None = None
    scene_entry: str | None = None
    scene_config: str | None = None
    clock: str = "step"
    cameras: tuple[str, ...] = ("agentview",)
    image_hw: tuple[int, int] = (128, 128)
    depth: bool = False
    keyframes: int = 8
    rollout_mp4: bool = False
    assets: Mapping[str, str] = field(default_factory=dict)
    camera_hw: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    # chamber/0.4: the task's standard robot / controller and its name and instruction.
    robot: str | None = None
    controller: str | None = None
    task_name: str | None = None
    instruction: str | None = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "WorldConfig":
        observe = data.get("observe") or {}
        capture = data.get("capture") or {}
        hw = observe.get("image_hw") or (128, 128)
        return cls(
            adapter=data.get("entry") or data.get("adapter"),
            scene_entry=data.get("scene_entry"),
            scene_config=data.get("scene_config"),
            clock=data.get("clock", "step"),
            cameras=tuple(observe.get("cameras") or ("agentview",)),
            image_hw=(int(hw[0]), int(hw[1])),
            depth=bool(observe.get("depth", False)),
            keyframes=int(capture.get("keyframes", 8)),
            rollout_mp4=bool(capture.get("rollout_mp4", False)),
            assets={str(k): str(v) for k, v in (data.get("assets") or {}).items()},
            camera_hw={
                str(k): (int(v[0]), int(v[1])) for k, v in (observe.get("camera_hw") or {}).items()
            },
            robot=data.get("robot"),
            controller=data.get("controller"),
            task_name=data.get("task_name"),
            instruction=data.get("instruction"),
        )

    def hw(self, camera: str) -> tuple[int, int]:
        """`(height, width)` of `camera`: its `camera_hw` override, else `image_hw`."""
        return self.camera_hw.get(camera, self.image_hw)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "WorldConfig":
        env = os.environ if environ is None else environ
        raw = env.get(WORLD_CONFIG_ENV)
        return cls.from_mapping(json.loads(raw) if raw else {})

    @property
    def scene_dir(self) -> Path | None:
        return Path(self.scene_config).parent if self.scene_config else None

    def asset(self, name: str) -> str:
        """In-sandbox mount path of declared asset `name` (`[[...scene.assets]]`)."""
        try:
            return self.assets[name]
        except KeyError:
            known = ", ".join(sorted(self.assets)) or "none"
            raise KeyError(f"the task declares no asset {name!r} (declared: {known})") from None

    def scene(self) -> dict[str, Any]:
        """The parsed scene config (YAML or JSON); `{}` when there is none."""
        if not self.scene_config:
            return {}
        return load_scene_file(Path(self.scene_config))


def load_scene_file(path: Path) -> dict[str, Any]:
    text = path.read_text()
    if path.suffix in {".yaml", ".yml"}:
        import yaml  # Engine venvs ship PyYAML.

        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping, got {type(data).__name__}")
    return data


__all__ = ["WorldConfig", "load_scene_file"]
