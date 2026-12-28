"""A native adapter world as a rollout worker: `python -m chamber.rollout.adapters.worker`.

    python -m chamber.rollout.adapters.worker --config '<json>'

`--config` is what `chamber.rollout.adapters.task.native_world_config` lowers from the
task's `task.toml` on the host (`adapter`, `task_dir`, `root`, `adapter_kwargs`, `env_id`,
`env_kwargs`, `max_steps`, `cameras`, `instruction`, `stop_on_success`), so the worker
needs neither `tomllib` nor pydantic: stdlib + `chamber.rollout.wire` (+ numpy when the
benchmark has it) in the benchmark's own interpreter or image.

`AdapterHandler` speaks the standard `serve_worker` ops (`reset`, `step`, `step_chunk`,
`verify`, `close`, plus batch or lane dispatch) and turns whatever the adapter returns into Chamber
observations: one `H x W x 3` uint8 frame per camera (arrays, nested lists or PNG bytes;
`CHW` / batched / float / gray frames are normalized), `proprio` (float32 when numpy is
present, else a list), `state`, `step`, `done`, plus `instruction` / `action_dim` /
`action_low` / `action_high` on reset. A step's `info` carries `success`; `verify()` is the
adapter's `grade()`, else derived from the last `info` (see `chamber.rollout.adapters`).
The handler owns the step budget (`max_steps`). An adapter with `fast_exit = True`
must finish all cleanup in `close()` because the worker skips interpreter finalization.
"""

import argparse
import inspect
import json
import math
import operator
import struct
import sys
import time
import zlib
from collections.abc import Mapping, Sequence
from typing import Any

from chamber.rollout.action_spec import ActionSpec, ObservationSpec
from chamber.rollout.protocol import (
    VerifyResult,
    check_batch_verdicts,
    reward_flags,
    validate_reset_seeds,
)
from chamber.rollout.wire import InvalidActionError, WorkerCallError

MODULE = "chamber.rollout.adapters.worker"
DEFAULT_CAMERA = "agentview"
SUCCESS_KEYS = ("success", "is_success")
_SENSORS = ("depths", "cameras_meta", "robot_state", "public_info")
_STRUCTURED = ("images", "proprio", "state", "info", "instruction", "observation", "obs", *_SENSORS)


# --------------------------------------------------------------------------- frames


class RawFrame:
    """An `H x W x 3` uint8 frame without numpy (the wire ships it as an array blob)."""

    dtype = "uint8"
    ndim = 3

    def __init__(self, height: int, width: int, data: bytes) -> None:
        if len(data) != height * width * 3:
            raise ValueError(f"frame of {height}x{width}x3 needs {height * width * 3} bytes")
        self.shape = (int(height), int(width), 3)
        self._data = bytes(data)

    def tobytes(self) -> bytes:
        return self._data


def _numpy() -> Any:
    try:
        import numpy

        return numpy
    except ImportError:
        return None


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else b if pb <= pc else c


def png_rgb(data: bytes) -> tuple[int, int, bytes]:
    """Decode an 8-bit, non-interlaced gray / RGB / RGBA / gray+alpha PNG to RGB bytes."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, header = 8, bytearray(), None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
    if header is None:
        raise ValueError("PNG without IHDR")
    width, height, depth, color, _, _, interlace = header
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color)
    if depth != 8 or channels is None or interlace:
        raise ValueError(
            f"unsupported PNG (depth {depth}, color type {color}, interlace {interlace})"
        )
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    out = bytearray()
    prev = bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        kind, line = raw[start], bytearray(raw[start + 1 : start + 1 + stride])
        for i in range(stride):
            a = line[i - channels] if i >= channels else 0
            b, c = prev[i], prev[i - channels] if i >= channels else 0
            if kind == 1:
                line[i] = (line[i] + a) & 0xFF
            elif kind == 2:
                line[i] = (line[i] + b) & 0xFF
            elif kind == 3:
                line[i] = (line[i] + ((a + b) >> 1)) & 0xFF
            elif kind == 4:
                line[i] = (line[i] + _paeth(a, b, c)) & 0xFF
        prev = line
        if channels == 3:
            out += line
        else:
            for x in range(width):
                px = line[x * channels : (x + 1) * channels]
                out += bytes((px[0], px[0], px[0])) if channels <= 2 else bytes(px[:3])
    return height, width, bytes(out)


def _from_rgb_bytes(height: int, width: int, data: bytes) -> Any:
    np = _numpy()
    if np is None:
        return RawFrame(height, width, data)
    return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3).copy()


def to_frame(image: Any) -> Any:
    """An `H x W x 3` uint8 frame (ndarray, or `RawFrame` without numpy); None if not one."""
    if image is None:
        return None
    if isinstance(image, bytes | bytearray):
        return _from_rgb_bytes(*png_rgb(bytes(image)))
    if hasattr(image, "detach") and hasattr(image, "cpu"):  # A tensor.
        image = image.detach().cpu().numpy()
    np = _numpy()
    if np is None:
        return _list_frame(image)
    array = np.asarray(image)
    while array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.ndim != 3:
        return None
    if array.shape[-1] not in (1, 3, 4) and array.shape[0] in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] == 4:
        array = array[..., :3]
    if array.shape[-1] != 3:
        return None
    if array.dtype.kind == "f":
        scale = 255.0 if array.size and float(np.nanmax(array)) <= 1.0 else 1.0
        array = np.clip(np.nan_to_num(array) * scale, 0, 255)
    return np.ascontiguousarray(array.astype(np.uint8))


def _list_frame(image: Any) -> Any:
    if isinstance(image, RawFrame):
        return image
    rows = image.tolist() if hasattr(image, "tolist") else image
    if not (isinstance(rows, list) and rows and isinstance(rows[0], list) and rows[0]):
        return None
    height, width = len(rows), len(rows[0])
    data = bytearray()
    for row in rows:
        for px in row:
            vals = px if isinstance(px, list | tuple) else [px, px, px]
            data += bytes(max(0, min(255, int(v))) for v in list(vals)[:3])
    return RawFrame(height, width, bytes(data))


def _looks_like_image(value: Any) -> bool:
    if isinstance(value, bytes | bytearray):
        return value[:8] == b"\x89PNG\r\n\x1a\n"
    shape = getattr(value, "shape", None)
    if shape is None:
        return False
    dims = [int(d) for d in shape if int(d) != 1] if len(shape) == 4 else [int(d) for d in shape]
    return len(dims) == 3 and min(dims) in (1, 3, 4) and max(dims) >= 8


def frames(rendered: Any, cameras: Sequence[str]) -> dict[str, Any]:
    """A `render()` result as `{camera: frame}` (a single image is the first camera)."""
    if rendered is None:
        return {}
    if isinstance(rendered, Mapping):
        out = {str(k): to_frame(v) for k, v in rendered.items()}
        return {k: v for k, v in out.items() if v is not None}
    if isinstance(rendered, list | tuple) and rendered and _looks_like_image(rendered[0]):
        names = [*cameras, *(f"camera{i}" for i in range(len(cameras), len(rendered)))]
        out = {names[i]: to_frame(img) for i, img in enumerate(rendered)}
        return {k: v for k, v in out.items() if v is not None}
    frame = to_frame(rendered)
    return {cameras[0] if cameras else DEFAULT_CAMERA: frame} if frame is not None else {}


# --------------------------------------------------------------------------- values


def _numbers(value: Any) -> list[float] | None:
    """A numeric scalar / vector / array as a flat float list (None when not numeric)."""
    if isinstance(value, bool | int | float):
        return [float(value)]
    if hasattr(value, "dtype") and hasattr(value, "ravel"):
        if getattr(value.dtype, "kind", "") not in "biuf":
            return None
        return [float(v) for v in value.ravel().tolist()]
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return _numbers(value.detach().cpu().numpy())
    if isinstance(value, list | tuple):
        out: list[float] = []
        for v in value:
            got = _numbers(v)
            if got is None:
                return None
            out += got
        return out
    return None


def jsonable(value: Any, depth: int = 0) -> Any:
    """`value` reduced to JSON scalars / lists / dicts (arrays: lists up to 64 values)."""
    if depth > 4:
        return None
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item") and getattr(value, "ndim", 1) == 0:
        return jsonable(value.item(), depth + 1)
    if isinstance(value, Mapping):
        return {str(k): jsonable(v, depth + 1) for k, v in value.items()}
    nums = _numbers(value)
    if nums is not None:
        return nums if len(nums) <= 64 else None
    if isinstance(value, list | tuple):
        return [jsonable(v, depth + 1) for v in value][:64]
    return None


def _proprio(values: list[float]) -> Any:
    np = _numpy()
    return np.asarray(values, dtype=np.float32) if np is not None else list(values)


def _flag(info: Mapping[str, Any]) -> bool | None:
    for key in SUCCESS_KEYS:
        if key in info:
            value = info[key]
            nums = _numbers(value)
            if nums is not None:
                return bool(nums) and all(v > 0 for v in nums)
            return bool(value)
    return None


def split_step(result: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
    """A 5-tuple, a 4-tuple (old Gym) or a step dict -> `(obs, reward, terminated,
    truncated, info)`."""
    if isinstance(result, Mapping) and any(
        key in result for key in ("reward", "terminated", "truncated", "done")
    ):
        obs = result.get("obs", result.get("observation"))
        info = dict(result.get("info") or {})
        terminated = bool(
            result.get("terminated", result.get("done") and not result.get("truncated"))
        )
        return (
            obs,
            float(_scalar(result.get("reward", 0.0))),
            terminated,
            bool(result.get("truncated", False)),
            info,
        )
    if isinstance(result, tuple | list) and len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return (
            obs,
            float(_scalar(reward)),
            bool(_scalar(terminated)),
            bool(_scalar(truncated)),
            dict(info or {}),
        )
    if isinstance(result, tuple | list) and len(result) == 4:
        obs, reward, done, info = result
        info = dict(info or {})
        truncated = bool(info.get("TimeLimit.truncated"))
        return obs, float(_scalar(reward)), bool(_scalar(done)) and not truncated, truncated, info
    raise ValueError(
        f"adapter step returned {type(result).__name__}; expected a (obs, reward, terminated, "
        "truncated, info) tuple or a dict with reward / terminated"
    )


def _scalar(value: Any) -> Any:
    nums = _numbers(value)
    if nums is None or not nums:
        return value
    return nums[0] if len(nums) == 1 else sum(nums) / len(nums)


# --------------------------------------------------------------------------- handler


class AdapterHandler:
    """One adapter per process, with separate episode accounting for every row."""

    def __init__(
        self,
        adapter: Any,
        *,
        max_steps: int,
        cameras: Sequence[str] = (DEFAULT_CAMERA,),
        instruction: str = "",
        stop_on_success: bool = False,
        num_envs: int = 1,
        lane: int | None = None,
    ) -> None:
        self.adapter = adapter
        self.commands = (
            getattr(adapter, "commands", None) if num_envs == 1 and lane is None else None
        )
        self.native_chunk = getattr(adapter, "step_chunk", None) if lane is None else None
        if callable(self.native_chunk):
            try:
                inspect.signature(self.native_chunk).bind([], stop_on_success=False)
            except (ValueError, TypeError):
                self.native_chunk = None
        self.render_flag = False
        if lane is None and num_envs == 1:
            try:
                param = inspect.signature(adapter.step).parameters.get("render")
                self.render_flag = (
                    param is not None
                    and param.kind != param.POSITIONAL_ONLY
                    and callable(getattr(adapter, "render", None))
                )
            except (AttributeError, TypeError, ValueError):
                pass
        self.batch_render = False
        if num_envs > 1:
            try:
                inspect.signature(adapter.step_batch).bind([], render=False)
                self.batch_render = callable(getattr(adapter, "render_batch", None))
            except (ValueError, TypeError, AttributeError):
                pass
        self.pace = lambda: None
        self.num_envs = num_envs
        self.lane = lane
        self.independent = all(
            callable(getattr(adapter, f"{op}_lane", None)) for op in ("reset", "step", "grade")
        )
        self.rows = []
        if num_envs > 1:
            if not self.independent and not all(
                callable(getattr(adapter, f"{op}_batch", None))
                for op in ("reset", "step", "verify")
            ):
                raise ValueError(
                    "multi-env adapters require reset/step/grade_lane or reset/step/verify_batch"
                )
            self.rows = [
                AdapterHandler(
                    adapter,
                    max_steps=max_steps,
                    cameras=cameras,
                    instruction=instruction,
                    stop_on_success=stop_on_success,
                    lane=i,
                )
                for i in range(num_envs)
            ]
        self.max_steps = int(max_steps)
        self.cameras = tuple(cameras) or (DEFAULT_CAMERA,)
        self.instruction = instruction
        self.stop_on_success = self.default_stop = bool(stop_on_success)
        self.agent_session = False
        self.controller = None
        self.snapshot_id = 0
        self._refresh_specs()
        self.seed = 0
        self.steps = 0
        self._sealed = False
        self._frozen_obs = None
        self._virtual_steps = 0
        self.episode_return = 0.0
        self.last_info: dict[str, Any] = {}
        self.reward_valid = self.trainable = True
        self.success: bool | None = None
        self.success_latched = False
        self.terminal = False
        self.terminated = self.truncated = False
        self.end_reason: str | None = None

    def _refresh_specs(self) -> None:
        info: dict[str, Any] = {}
        if callable(getattr(self.adapter, "action_space_info", None)):
            info = dict(self.adapter.action_space_info() or {})
        elif getattr(self.adapter, "action_space", None) is not None:
            from chamber.rollout.adapters.gymnasium import space_info

            info = space_info(self.adapter.action_space)
        self.action = ActionSpec.from_info(info)
        observation = dict(info.get("observation_spec") or {})
        observation.setdefault("cameras", list(self.cameras))
        self.observation = ObservationSpec(**observation)
        self.robot_spec = info.get("robot_spec")

    def specs(self) -> dict[str, Any]:
        specs = {**self.action.metadata(), "observation_spec": self.observation.to_dict()}
        if self.robot_spec is not None:
            specs["robot_spec"] = self.robot_spec
        return specs

    # ------------------------------------------------------------------ observations

    def _obs(
        self, raw: Any, *, reset: bool = False, refresh: bool = False, spans=None
    ) -> dict[str, Any]:
        if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], Mapping):
            inner, info = raw
            raw = (
                dict(inner)
                if isinstance(inner, Mapping) and any(k in inner for k in _STRUCTURED)
                else {"observation": inner}
            )
            raw["info"] = info
        if refresh and callable(getattr(self.adapter, "render_snapshot", None)):
            if spans is not None:
                started = time.monotonic()
            # A fresh capture supersedes every sensor it supplies, including robot
            # feedback. Camera-only adapters retain the step's other fields.
            snapshot = self.adapter.render_snapshot()
            if not isinstance(raw, Mapping):
                raw = {"observation": raw}
            raw = {**raw, **snapshot}
            if spans is not None:
                spans["adapter_render_ms"] += (time.monotonic() - started) * 1000
            refresh = False
        structured = isinstance(raw, Mapping) and any(k in raw for k in _STRUCTURED)
        images: dict[str, Any] = {}
        proprio: list[float] = []
        state: dict[str, Any] = {}
        instruction = None
        if structured:
            assert isinstance(raw, Mapping)
            images = (
                frames(raw.get("images"), self.cameras) if raw.get("images") is not None else {}
            )
            if raw.get("proprio") is not None:
                proprio = _numbers(raw["proprio"]) or []
            if isinstance(raw.get("state"), Mapping):
                state = {str(k): jsonable(v) for k, v in raw["state"].items()}
            instruction = raw.get("instruction")
            inner = raw.get("observation", raw.get("obs"))
            if inner is not None:
                more_images, more_proprio, more_state = self._split(inner)
                images = {**more_images, **images}
                proprio = proprio or more_proprio
                state = {**more_state, **state}
            if isinstance(raw.get("info"), Mapping):
                if reset:
                    validate_reset_seeds(raw["info"], self.seed)
                self._note_info(raw["info"])
        else:
            images, proprio, state = self._split(raw)
        if refresh or not images:
            if spans is not None:
                started = time.monotonic()
            if self.lane is None and callable(getattr(self.adapter, "render", None)):
                images = frames(self.adapter.render(), self.cameras)
            elif self.lane is not None and callable(getattr(self.adapter, "render_lane", None)):
                images = frames(self.adapter.render_lane(self.lane), self.cameras)
            if spans is not None and images:
                spans["adapter_render_ms"] += (time.monotonic() - started) * 1000
        obs: dict[str, Any] = dict(images)
        # wire.encode handles nested arrays directly. Never flatten calibration
        # matrices or run sensor data through the bounded diagnostic serializer.
        self.snapshot_id += 1
        obs["snapshot_id"] = self.snapshot_id
        if structured:
            for key in _SENSORS:
                if raw.get(key) is not None:
                    obs[key] = raw[key]
        for name, depth in obs.get("depths", {}).items():
            if getattr(depth, "ndim", 0) != 2 or str(depth.dtype) != "float32":
                raise ValueError(f"expected HxW float32 depth in meters for {name}")
            if name in images and depth.shape != images[name].shape[:2]:
                raise ValueError(f"depth and RGB dimensions differ for {name}")
        obs["proprio"] = _proprio(proprio)
        obs["state"] = self.controller.state(self.adapter) if self.controller else state
        obs["step"] = self.steps
        obs["done"] = self.terminal or self.steps >= self.max_steps
        if reset:
            if instruction:
                self.instruction = str(instruction)
            if images:
                self.observation.cameras = list(images)
                self.observation.resolution = {
                    k: [v.shape[1], v.shape[0]] for k, v in images.items()
                }
            if obs.get("depths"):
                self.observation.has_depth = True
            obs |= {
                "instruction": self.instruction,
                **self.specs(),
                "info": {**self.last_info, "requested_seed": self.seed},
            }
            capabilities = getattr(self.adapter, "tool_capabilities", None)
            if self.agent_session and self.lane is None and callable(capabilities):
                obs["tool_capabilities"] = capabilities()
                obs["max_steps"] = self.max_steps
        return obs

    def _split(self, raw: Any) -> tuple[dict[str, Any], list[float], dict[str, Any]]:
        """A raw observation: image-shaped entries -> cameras, numeric ones -> proprio."""
        images: dict[str, Any] = {}
        proprio: list[float] = []
        state: dict[str, Any] = {}
        if isinstance(raw, Mapping):
            for key, value in _flatten(raw):
                if self.agent_session and any(
                    part
                    in {
                        "info",
                        "success",
                        "is_success",
                        "done",
                        "terminated",
                        "truncated",
                        "reward",
                        "layout",
                        "layout_index",
                        "layout_id",
                        "seed",
                        "actual_seed",
                        "scene_seed",
                        "object_model",
                    }
                    for part in key.split("/")
                ):
                    continue
                if _looks_like_image(value):
                    frame = to_frame(value)
                    if frame is not None:
                        images[key] = frame
                        continue
                nums = _numbers(value)
                if nums is not None:
                    proprio += nums
                    state[key] = nums[0] if len(nums) == 1 else nums[:64]
            return images, proprio, state
        if _looks_like_image(raw):
            return frames(raw, self.cameras), [], {}
        return {}, _numbers(raw) or [], {}

    def _note_info(self, info: Mapping[str, Any]) -> bool | None:
        self.last_info = {
            str(k): v if k == "receipt" and isinstance(v, Mapping) else jsonable(v)
            for k, v in info.items()
        }
        # A later render or step must not erase an SDK validity veto.
        valid, trainable = reward_flags(self.last_info)
        self.reward_valid &= valid
        self.trainable &= trainable
        flag = _flag(info)
        if flag is not None and not self.success_latched:
            self.success = flag
        return flag

    # ------------------------------------------------------------------ ops

    def reset(self, seed: int, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if self.rows:
            raise ValueError("use a lane handle or reset_batch for a multi-env worker")
        self.pace()
        opts = dict(options or {})
        self._session_options(opts)
        configure = getattr(self.adapter, "set_agent_session", None)
        if callable(configure) and self.lane is None:
            # Some adapters suppress native intra-command success checks in replay mode.
            configure(self.suppress_success)
        opts = opts or None
        raw = (
            self.adapter.reset_lane(self.lane, seed, opts)
            if self.lane is not None
            else self.adapter.reset(seed=int(seed or 0), options=opts)
        )
        return self._begin(seed, raw)

    def _session_options(self, opts):
        if "adapter" in opts or "adapter_kwargs" in opts:
            raise ValueError("adapter overrides are local launch options only")
        self.controller = None
        if name := opts.pop("_chamber_controller", None):
            from importlib import import_module

            from chamber.rollout.harnesses import CONTROLLERS

            if name not in CONTROLLERS or not self.render_flag:
                raise ValueError("controller requires a supported scalar world with render control")
            self.controller = import_module(CONTROLLERS[name])
        self.agent_session = bool(opts.pop("_chamber_agent_session", False))
        default = False if self.agent_session else self.default_stop
        self.stop_on_success = bool(opts.pop("_chamber_stop_on_success", default))

    @property
    def suppress_success(self) -> bool:
        """A coding agent may replay and inspect a trajectory before submitting it."""
        return self.agent_session and not self.stop_on_success

    @property
    def _stopped(self) -> bool:
        """Physics can end before the public session is done."""
        return self.terminal or self._sealed

    def _begin(self, seed, raw):
        self.seed, self.steps, self.episode_return = int(seed or 0), 0, 0.0
        self._sealed = False
        self._frozen_obs = None
        self._virtual_steps = 0
        self.last_info, self.success, self.terminal = {}, None, False
        self.reward_valid = self.trainable = True
        self.success_latched = False
        self.terminated = self.truncated = False
        self.end_reason = None
        self._refresh_specs()
        return self._obs(raw, reset=True)

    def step(self, action: Any) -> dict[str, Any]:
        return self.step_chunk([action])

    def profile_step(self, actions, spans):
        return self.step_chunk(actions, spans=spans)

    def _tool(self, command):
        """Consume feedback ticks or one native aggregate, bounded by the world horizon."""
        name = command["_chamber_tool"]
        args = command.get("arguments")
        if (
            not self.agent_session
            or self.lane is not None
            or self.terminal
            or not isinstance(args, dict)
            or not isinstance(name, str)
            or name not in getattr(self.adapter, "tool_capabilities", lambda: ())()
        ):
            raise InvalidActionError("unsupported tool command")
        requested = args.get("steps", 1) if name == "wait_steps" else 1
        if type(requested) is not int or requested < 1:
            raise InvalidActionError("invalid requested step count")
        if self._sealed:
            return self._result(self._frozen_obs, 0.0, 0, requested)
        applied, reward = 0, 0.0
        ik_rejection = None
        try:
            self.pace()
            execute = self.adapter.execute_command
            params = (name, args, self.max_steps - self.steps)
            try:
                inspect.signature(execute).bind(*params, stop_on_success=self.stop_on_success)
            except (TypeError, ValueError):
                results = execute(*params)
            else:
                results = execute(*params, stop_on_success=self.stop_on_success)
            for result in results:
                raw, r, count = self._apply(result, limit=self.max_steps - self.steps)
                applied += count
                reward += r
                if self.last_info.get("ik_rejected"):
                    ik_rejection = self.last_info
                    break
                if self._stopped:
                    break
            if not applied and not self._stopped and ik_rejection is None:
                raise InvalidActionError("command produced no motion")
            obs = self._obs(raw, refresh=not isinstance(raw, Mapping) or "images" not in raw)
            if ik_rejection is not None:
                # A fresh snapshot can supply its own info, replacing the step diagnostics.
                self.last_info = {**ik_rejection, "ik_rejected": True}
        except Exception as exc:
            if not applied and isinstance(exc, InvalidActionError):
                raise
            raise WorkerCallError(
                str(exc), error_kind="env_unstable", applied_steps=applied
            ) from exc
        return self._result(obs, reward, applied, requested)

    def step_chunk(self, actions: Sequence[Any], *, spans=None) -> dict[str, Any]:
        if (
            isinstance(actions, (list, tuple))
            and len(actions) == 1
            and isinstance(actions[0], Mapping)
            and "_chamber_tool" in actions[0]
        ):
            return self._tool(actions[0])
        try:
            chunk = list(actions.tolist() if hasattr(actions, "tolist") else actions)
            if len(chunk) == 1 and _is_chunk(chunk[0]):
                chunk = list(chunk[0])
            for action in chunk:
                self._check(action)
        except (ValueError, TypeError) as exc:
            raise InvalidActionError(str(exc)) from exc

        reward, applied, raw = 0.0, 0, None
        refresh = False
        chunk = [] if self.terminal else chunk[: max(0, self.max_steps - self.steps)]
        if self._sealed:
            return self._result(self._frozen_obs, 0.0, 0, len(chunk))
        use_commands = bool(chunk) and (self.controller is not None or callable(self.commands))
        if spans is not None:
            started = time.monotonic()
        try:
            if use_commands:
                # A closed-loop controller needs current proprioception after every
                # native step. Keep that feedback on the worker and render once.
                for action in chunk:
                    self.last_info.pop("receipt", None)
                    before = applied
                    ticks = (
                        self.controller.commands(self.adapter, action)
                        if self.controller
                        else self.commands(action)
                    )
                    for command in ticks:
                        if self.controller:
                            self._check(command)
                        if self.render_flag:
                            result = self.adapter.step(command, render=False)
                        else:
                            self.pace()
                            result = self.adapter.step(command)
                        raw, r, count = self._apply(result)
                        applied += count
                        reward += r
                        if self._stopped:
                            break
                    if self._stopped:
                        break
                if applied == before and not self._stopped:
                    # Keep the last sensors but never replay a previous tick's info.
                    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], Mapping):
                        raw = raw[0]
                    if isinstance(raw, Mapping):
                        raw = {k: v for k, v in raw.items() if k != "info"}
                    refresh = callable(getattr(self.adapter, "render_snapshot", None))
                if self.render_flag or refresh:
                    self.pace()
                    refresh = True
            elif chunk and callable(self.native_chunk):
                # Native aggregate follows step's contract plus applied_steps for early exits.
                self.pace()
                result = self.native_chunk(chunk, stop_on_success=self.stop_on_success)
                raw, reward, applied = self._apply(result, limit=len(chunk), default=len(chunk))
            else:
                for index, action in enumerate(chunk):
                    render = not self.render_flag or index == len(chunk) - 1
                    if render:
                        self.pace()
                    if self.lane is not None:
                        result = self.adapter.step_lane(self.lane, action)
                    elif self.render_flag:
                        result = self.adapter.step(action, render=render)
                    else:
                        result = self.adapter.step(action)
                    raw, r, count = self._apply(result)
                    applied += count
                    reward += r
                    if self._stopped:
                        if not render:
                            self.pace()
                            refresh = True
                        break
            if spans is not None:
                # Includes controller work and any rendering internal to step().
                observed = time.monotonic()
                spans["adapter_step_ms"] = (observed - started) * 1000
                spans["adapter_render_ms"] = 0.0
            obs = self._obs(raw if raw is not None else {}, refresh=refresh, spans=spans)
            if spans is not None:
                elapsed = (time.monotonic() - observed) * 1000
                spans["adapter_observe_ms"] = elapsed - spans["adapter_render_ms"]
        except Exception as exc:
            if use_commands and not applied and isinstance(exc, InvalidActionError):
                raise
            raise WorkerCallError(
                f"{type(exc).__name__}: {exc}", error_kind="env_unstable", applied_steps=applied
            ) from exc
        return self._result(obs, reward, applied, len(chunk))

    def _apply(self, result, *, limit=1, default=1):
        raw, r, terminated, truncated, info = split_step(result)
        meta = result if isinstance(result, Mapping) else {}
        count = meta.get("applied_steps", info.get("applied_steps", default))
        count = meta.get("executed_actions", info.get("executed_actions", count))
        minimum = 0 if terminated or truncated or bool(info.get("ik_rejected")) else 1
        if isinstance(count, bool) or not minimum <= operator.index(count) <= limit:
            raise ValueError("invalid applied_steps")
        count = operator.index(count)
        self.steps += count
        self.episode_return += r
        flag = self._note_info(info)
        reason = info.get("end_reason")
        if isinstance(result, Mapping):
            reason = result.get("end_reason", reason)
        # Only a step can latch success. Reset and render annotations are not verdicts.
        succeeded = flag or (reason == "success" and (terminated or truncated))
        if self.agent_session and self.stop_on_success and succeeded:
            self.success_latched = self.success = True
        # A hidden SDK terminal freezes physics. Later blind requests only spend
        # public budget, without invoking another step or changing the verdict.
        if self.suppress_success and succeeded:
            self._sealed = terminated or truncated
            terminated = truncated = False
        if self.agent_session:
            self.terminated = terminated or self.success_latched
        else:
            self.terminated = terminated or bool(self.stop_on_success and self.success)
        self.truncated = truncated or (self.steps >= self.max_steps and not self.terminated)
        self.terminal = self.terminated or self.truncated
        if self.terminated:
            self.end_reason = "success" if self.success else "terminated"
        elif self.truncated:
            self.end_reason = "max_steps"
        if self.terminal and reason in (
            "success",
            "terminated",
            "max_steps",
            "policy_budget",
            "env_unstable",
            "error",
        ):
            self.end_reason = reason
        return raw, r, count

    def _result(self, obs, reward, applied, requested):
        public = applied
        if self._sealed:
            self._frozen_obs = obs
            remaining = self.max_steps - self.steps - self._virtual_steps
            extra = min(remaining, max(0, requested - applied))
            self._virtual_steps += extra
            public += extra
            if extra == remaining:
                self.truncated = self.terminal = True
                self.end_reason = "max_steps"
            obs = {**obs, "step": self.steps + self._virtual_steps, "done": self.terminal}
        return {
            "observation": obs,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "end_reason": self.end_reason,
            "applied_steps": applied,
            "reward": reward,
            "done": self.terminal,
            "steps": public,
            "info": {"success": bool(self.success), **_small(self.last_info)},
        }

    def _check(self, action: Any) -> None:
        dim = self.action.dim
        nums = _numbers(action)
        if dim and (nums is None or not all(map(math.isfinite, nums))):
            raise ValueError("action must contain finite numbers")
        if dim and nums is not None and len(nums) != dim:
            raise ValueError(f"action must have {dim} values, got {len(nums)}")

    def verify(self) -> dict[str, Any]:
        if self.lane is not None and self.independent:
            graded = self.adapter.grade_lane(self.lane)
        elif callable(getattr(self.adapter, "grade", None)):
            graded = self.adapter.grade()
        else:
            return self._grade(None)
        if graded is None:
            return vars(VerifyResult.invalid("MissingRewardError"))
        return self._grade(graded)

    def _grade(self, graded):
        result = self._scores(graded)
        metadata = graded if isinstance(graded, Mapping) else {}
        valid, trainable = reward_flags(
            metadata, metadata.get("info") or {}, result.get("native_scores", {})
        )
        if not (self.reward_valid and valid):
            result.update(
                reward=0.0,
                success=False,
                reward_valid=False,
                error_kind=metadata.get("error_kind") or "env_unstable",
            )
        if not (self.trainable and trainable):
            result["trainable"] = False
        return result

    def _scores(self, graded):
        if graded is not None:
            if not isinstance(graded, Mapping):
                graded = {"success": graded}

            def scalar(key, default=None):
                values = _numbers(graded.get(key, default))
                if not values or len(values) != 1 or not math.isfinite(values[0]):
                    raise ValueError(f"grade.{key} must be a finite scalar")
                return values[0]

            # The latch stops motion. Only the final grade can award a terminal hold.
            flag = scalar("success")
            if flag not in (0, 1):
                raise ValueError("grade.success must be binary")
            success = bool(flag)
            reward = scalar("reward", flag)
            if not 0 <= reward <= 1:
                raise ValueError("grade.reward must be normalized to [0, 1]")
            if success:
                reward = 1.0
            if graded.get("raw_score") is not None:
                scalar("raw_score")
            breakdown = {}
            for k, v in graded.items():
                if k in ("reward", "reward_valid", "trainable", "valid", "lane"):
                    continue
                if _numbers(v) is None:
                    continue
                value = float(_scalar(v))
                if not math.isfinite(value):
                    raise ValueError(f"grade.{k} must be finite")
                breakdown[str(k)] = value
            breakdown["success"] = flag
            result = {"reward": reward, "success": success, "breakdown": breakdown}
            if graded.get("native_scores") is not None:
                # The wire codec preserves nested scores. Diagnostic jsonable() truncates them.
                result["native_scores"] = dict(graded["native_scores"])
            return result
        if not math.isfinite(self.episode_return):
            raise ValueError("grade.return must be finite")
        breakdown = {"return": float(self.episode_return)}
        if self.success is None:
            return {"reward": 0.0, "success": False, "breakdown": breakdown}
        breakdown["success"] = 1.0 if self.success else 0.0
        return {"reward": breakdown["success"], "success": self.success, "breakdown": breakdown}

    def for_lane(self, lane):
        if not self.independent or type(lane) is not int or not 0 <= lane < len(self.rows):
            raise ValueError("invalid independent lane")
        return self.rows[lane]

    def reset_batch(self, seeds, options=None):
        if not self.rows or self.independent or not 0 < len(seeds) <= self.num_envs:
            raise ValueError("invalid reset batch")
        padded = list(seeds) + [0] * (self.num_envs - len(seeds))
        self.pace()
        opts = dict(options or {})
        self._session_options(opts)
        for row in self.rows:
            row.stop_on_success = self.stop_on_success
            row.agent_session = self.agent_session
        raw = self.adapter.reset_batch(padded, opts or None)
        self.finished = {}
        self.active = set(range(len(seeds)))
        if len(raw) != self.num_envs:
            raise ValueError("reset_batch must return one observation per lane")
        return [self.rows[i]._begin(seed, raw[i]) for i, seed in enumerate(seeds)]

    def _freeze(self, indices):
        # A completed lane may keep moving in shared physics. Snapshot its grade
        # before advancing any sibling, including after a policy budget expires.
        if indices:
            selected = getattr(self.adapter, "verify_lanes", None)
            grades = selected(indices) if callable(selected) else self.adapter.verify_batch()
            if not callable(selected):
                check_batch_verdicts(grades, self.num_envs)
            for i in indices:
                try:
                    self.finished[i] = self.rows[i]._grade(grades[i])
                except (KeyError, IndexError, ValueError, TypeError, OverflowError):
                    self.finished[i] = vars(VerifyResult.invalid("InvalidRewardError"))
            self.active.difference_update(indices)

    def step_batch(self, actions):
        if len(actions) != len(self.rows):
            raise InvalidActionError("expected one action or None per lane")
        chunks = [[] if a is None else list(a) if _is_chunk(a) else [a] for a in actions]
        try:
            for i, chunk in enumerate(chunks):
                row = self.rows[i]
                if chunk and i not in self.active and (row.terminal or not row._sealed):
                    raise ValueError("cannot resume an inactive lane")
                for a in chunk:
                    self.rows[i]._check(a)
            if len({len(c) for c in chunks if c}) > 1:
                raise ValueError("lockstep chunks must have equal lengths")
        except (TypeError, ValueError) as exc:
            raise InvalidActionError(str(exc)) from exc
        self._freeze({i for i in self.active if not chunks[i]})
        applied = [0] * len(chunks)
        rewards = [0.0] * len(chunks)
        raw = [{} for _ in chunks]
        try:
            for t in range(max(map(len, chunks))):
                if not self.active:
                    break
                render = (
                    not self.batch_render
                    or t == max(map(len, chunks)) - 1
                    or any(self.rows[i].steps + 1 >= self.rows[i].max_steps for i in self.active)
                )
                if render:
                    self.pace()
                batch = [c[t] if i in self.active else None for i, c in enumerate(chunks)]
                results = (
                    self.adapter.step_batch(batch, render=render)
                    if self.batch_render
                    else self.adapter.step_batch(batch)
                )
                for i in self.active:
                    raw[i], r, count = self.rows[i]._apply(results[i])
                    applied[i] += count
                    rewards[i] += r
                finished = {i for i in self.active if self.rows[i]._stopped}
                if finished and not render:
                    self.pace()
                    images = self.adapter.render_batch()
                    for i in finished:
                        raw[i] = dict(raw[i] or {}, images=images[i])
                self._freeze(finished)
            replies = []
            for i, row in enumerate(self.rows):
                obs = row._frozen_obs
                if obs is None:
                    obs = row._obs(raw[i]) if chunks[i] else {}
                replies.append(row._result(obs, rewards[i], applied[i], len(chunks[i])))
            return replies
        except Exception as exc:
            raise WorkerCallError(
                str(exc),
                error_kind="env_unstable",
                applied_steps=max(applied),
                applied_steps_by_env=applied,
            ) from exc

    def verify_batch(self):
        self._freeze(self.active.copy())
        # Only lanes requested at reset have verdicts. Never fabricate padding rewards.
        return [dict(self.finished[i], lane=i) for i in sorted(self.finished)]

    def close(self) -> None:
        if callable(getattr(self.adapter, "close", None)):
            self.adapter.close()


def _is_chunk(value: Any) -> bool:
    return isinstance(value, list | tuple) and bool(value) and isinstance(value[0], list | tuple)


def _small(info: Mapping[str, Any]) -> dict[str, Any]:
    """Keep scalar diagnostics and the adapter's structured action receipt."""
    return {
        k: v
        for k, v in info.items()
        if (k == "receipt" and isinstance(v, Mapping))
        or (isinstance(v, bool | int | float | str) and k != "success")
    }


def _flatten(raw: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for key, value in raw.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out += _flatten(value, f"{name}/")
        else:
            out.append((name, value))
    return out


# --------------------------------------------------------------------------- main


def build_handler(config: Mapping[str, Any]) -> AdapterHandler:
    """The adapter of a lowered native world config, wrapped in `AdapterHandler`."""
    from chamber.rollout.adapters import load_adapter

    n = config.get("num_envs", 1)
    if type(n) is not int or not 1 <= n <= config.get("max_envs", n):
        raise ValueError("invalid num_envs")
    kwargs = dict(config.get("adapter_kwargs") or {})
    if config.get("isolation") is not None:
        from chamber.rollout.isolation import Isolation

        kwargs["isolation"] = Isolation.from_config(config["isolation"])
    adapter = load_adapter(
        str(config["adapter"]),
        num_envs=n,
        vector_kwargs=config.get("vector_kwargs"),
        task_dir=config["task_dir"],
        kwargs=kwargs,
        env_id=config.get("env_id"),
        env_kwargs=config.get("env_kwargs") or {},
        root=config.get("root"),
        allow_module=config.get("allow_module", False),
    )
    from chamber.rollout.pacing import RenderPacer

    handler = AdapterHandler(
        adapter,
        num_envs=n,
        max_steps=int(config.get("max_steps") or 300),
        cameras=tuple(config.get("cameras") or (DEFAULT_CAMERA,)),
        instruction=str(config.get("instruction") or ""),
        stop_on_success=bool(config.get("stop_on_success")),
    )
    if config.get("render_pace_ms"):
        pace = RenderPacer(config["render_pace_ms"])
        if hasattr(adapter, "set_render_pacer"):
            adapter.set_render_pacer(pace)
        else:
            for target in (handler, *handler.rows):
                target.pace = pace
    return handler


def capabilities(handler: AdapterHandler, config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "warm_reset": config.get("warm_reset", True),
        "replayable": bool(getattr(handler.adapter, "replayable", True)),
        "vectorized": handler.num_envs > 1 and not handler.independent,
        "independent_lanes": handler.num_envs > 1 and handler.independent,
        "num_envs": handler.num_envs,
        "step_chunk": True,
        "vram_gb": float(config.get("vram_gb") or 0.0)
        + (handler.num_envs - 1) * config.get("vram_per_env_gb", 0),
        "engine": str(config.get("engine") or "native"),
        **handler.specs(),
        "cameras": list(handler.cameras),
        "max_steps": handler.max_steps,
        "adapter": str(config["adapter"]),
    }


def serve(argv: Sequence[str] | None = None) -> int:
    boot_started = time.monotonic()
    parser = argparse.ArgumentParser(prog=f"python -m {MODULE}")
    parser.add_argument("--config", required=True, help="the lowered native world config (JSON)")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--stop-on-success", action="store_true")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    config = json.loads(args.config)
    if args.num_envs is not None:
        config["num_envs"] = args.num_envs
    if args.stop_on_success:
        config["stop_on_success"] = True
    import os

    from chamber.rollout.wire import serve_worker

    # The hello needs the action space, so the adapter is built before `serve_worker`
    # starts; the benchmark's boot chatter goes to stderr, never into the frame pipe.
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        handler = build_handler(config)
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)
    print(
        f"chamber: native adapter worker adapter={config['adapter']} "
        f"action_dim={handler.action.dim} cameras={list(handler.cameras)}",
        file=sys.stderr,
        flush=True,
    )
    return serve_worker(
        handler,
        capabilities=capabilities(handler, config),
        boot_started=boot_started,
        fast_exit=getattr(handler.adapter, "fast_exit", False) is True,
    )


def main(argv: Sequence[str] | None = None) -> None:
    sys.exit(serve(argv))


__all__ = [
    "AdapterHandler",
    "RawFrame",
    "build_handler",
    "capabilities",
    "frames",
    "main",
    "png_rgb",
    "serve",
    "split_step",
    "to_frame",
]


if __name__ == "__main__":
    main()
