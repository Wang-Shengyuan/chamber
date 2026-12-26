"""Host-side `PolicyIO`: translate between Chamber observations/actions and a policy family.

A `PolicyIO` is registered per `(action_space_id, policy_family)`. The `raw` family of
every `step_chunk` action space (core or pack-defined, `chamber.spec.conventions`) is
derived on demand, so a new pack convention needs no PolicyIO code:

* `encode(obs, prompt)` turns a Chamber `Observation` into the policy's input
  dict. Images are `PolicyImage` values; the policy client serializes them
  (base64 PNG over HTTP, msgpack ndarrays over the OpenPI WebSocket).
* `decode(actions, spec)` turns the policy's action chunk back into canonical
  action vectors for the world's action space (checked against
  `WorldSpec.action_schema`, clipped to its bounds).
* `world_actions(chunk, cameras)` lowers one chunk into world `Action`s: one
  `step_chunk` for control-vector worlds, one `move` per step for DummyWorld.

Stdlib only: images are handled as raw RGB bytes (Chamber's PNGs are 8-bit,
filter 0), so the host needs no numpy or Pillow.
"""

import base64
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from chamber.sdk.png import decode_png, encode_png
from chamber.sdk.world import Action, Observation, WorldSpec


class PolicyIOError(ValueError):
    """The observation or the policy's actions do not fit the convention."""


# --------------------------------------------------------------------------- images


@dataclass(frozen=True)
class PolicyImage:
    """An `height x width x channels` uint8 image, row-major."""

    width: int
    height: int
    channels: int
    pixels: bytes

    @classmethod
    def from_png_b64(cls, data: str) -> "PolicyImage":
        width, height, channels, pixels = decode_png(base64.b64decode(data))
        return cls(width, height, channels, pixels)

    def to_png_bytes(self) -> bytes:
        return encode_png(self.width, self.height, self.pixels, self.channels)

    def to_png_b64(self) -> str:
        return base64.b64encode(self.to_png_bytes()).decode()

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.height, self.width, self.channels)

    def pixel(self, row: int, col: int) -> tuple[int, ...]:
        i = (row * self.width + col) * self.channels
        return tuple(self.pixels[i : i + self.channels])

    def flip_vertical(self) -> "PolicyImage":
        """`img[::-1]`: reverse the row order."""
        stride = self.width * self.channels
        rows = [self.pixels[y * stride : (y + 1) * stride] for y in range(self.height)]
        return PolicyImage(self.width, self.height, self.channels, b"".join(reversed(rows)))

    def flip_horizontal(self) -> "PolicyImage":
        """`img[:, ::-1]`: reverse the pixel order within each row (channels kept)."""
        stride = self.width * self.channels
        c = self.channels
        # Reversing a row's bytes reverses its pixels *and* each pixel's channel order;
        # the strided swap below restores the channel order of every pixel at once.
        rev = bytearray(
            b"".join(self.pixels[y * stride : (y + 1) * stride][::-1] for y in range(self.height))
        )
        if c > 1:
            out = bytearray(rev)
            for k in range(c):
                out[k::c] = rev[c - 1 - k :: c]
            rev = out
        return PolicyImage(self.width, self.height, c, bytes(rev))

    def rotate180(self) -> "PolicyImage":
        """`img[::-1, ::-1]`."""
        return self.flip_vertical().flip_horizontal()


# --------------------------------------------------------------------------- math


def quat_to_axis_angle(quat_xyzw: Sequence[float]) -> list[float]:
    """robosuite `quat2axisangle` (as in OpenPI's OSC client): xyzw quat -> axis * angle."""
    x, y, z, w = (float(v) for v in quat_xyzw)
    w = max(-1.0, min(1.0, w))
    den = math.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return [0.0, 0.0, 0.0]
    angle = 2.0 * math.acos(w)
    return [x * angle / den, y * angle / den, z * angle / den]


def _finite(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise PolicyIOError(f"policy action values must be numbers, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise PolicyIOError(f"policy action values must be finite, got {value!r}")
    return out


# --------------------------------------------------------------------------- base


class PolicyIO:
    """Identity (`raw`) IO: Chamber's canonical observation and action vectors."""

    action_space: ClassVar[str] = ""
    family: ClassVar[str] = "raw"
    tool: ClassVar[str] = "step_chunk"

    def __init__(self, cameras: Sequence[str] | None = None, **options: Any) -> None:
        if options:
            raise TypeError(f"{type(self).__name__} got unknown option(s) {sorted(options)}")
        self.cameras = None if cameras is None else list(cameras)

    # ------------------------------------------------------------------ observation

    def observe_cameras(self) -> list[str] | None:
        """Cameras to request from the world (None = all)."""
        return self.cameras

    def encode(self, obs: Observation, prompt: str) -> dict[str, Any]:
        return {
            "images": {
                name: PolicyImage.from_png_b64(data) for name, data in obs.images_png_b64.items()
            },
            "proprio": obs.proprio,
            "prompt": prompt,
        }

    # ------------------------------------------------------------------ actions

    def bounds(
        self, spec: WorldSpec
    ) -> tuple[int | None, float | list[float], float | list[float]]:
        """`(dim, low, high)`; `low` / `high` are scalars or per-dimension lists."""
        schema = spec.action_schema or {}
        dim = schema.get("dim")

        def bound(key: str, default: float) -> float | list[float]:
            value = schema.get(key, default)
            if isinstance(value, list | tuple):
                return [float(v) for v in value]
            return float(value)

        return None if dim is None else int(dim), bound("low", -math.inf), bound("high", math.inf)

    def convert(self, action: list[float]) -> list[float]:
        """Policy-family action -> canonical action (before bounds clipping)."""
        return action

    def decode(self, actions: Any, spec: WorldSpec) -> list[list[float]]:
        if not isinstance(actions, list | tuple):
            raise PolicyIOError(f"policy actions must be a list of vectors, got {type(actions)}")
        dim, low, high = self.bounds(spec)
        out = []
        for i, raw in enumerate(actions):
            if not isinstance(raw, list | tuple):
                raise PolicyIOError(f"policy action {i} is not a vector: {raw!r}")
            vec = self.convert([_finite(v) for v in raw])
            if dim is not None and len(vec) != dim:
                raise PolicyIOError(
                    f"policy action {i} has {len(vec)} dims; {self.action_space} needs {dim}"
                )
            lows = low if isinstance(low, list) else [low] * len(vec)
            highs = high if isinstance(high, list) else [high] * len(vec)
            if len(lows) != len(vec) or len(highs) != len(vec):
                raise PolicyIOError(f"action bounds have {len(lows)} dims, action {len(vec)}")
            out.append([min(max(v, lo), hi) for v, lo, hi in zip(vec, lows, highs, strict=True)])
        return out

    def world_actions(
        self, chunk: list[list[float]], cameras: list[str] | None = None
    ) -> list[Action]:
        """One `step_chunk` per policy chunk (one world round trip)."""
        return [Action(tool=self.tool, args={"actions": chunk}, cameras=cameras)]


# --------------------------------------------------------------------------- registry

_REGISTRY: dict[tuple[str, str], type[PolicyIO]] = {}


def register_policy_io(cls: type[PolicyIO]) -> type[PolicyIO]:
    key = (cls.action_space, cls.family)
    if not cls.action_space:
        raise ValueError(f"{cls.__name__} must set action_space")
    existing = _REGISTRY.get(key)
    if existing is not None and existing is not cls:
        raise ValueError(f"PolicyIO {key} is already registered by {existing.__name__}")
    _REGISTRY[key] = cls
    return cls


def _raw(action_space: str, tool: str = "step_chunk") -> type[PolicyIO]:
    cls = type(
        f"Raw_{action_space.split('/')[0].replace('.', '_')}",
        (PolicyIO,),
        {"action_space": action_space, "family": "raw", "tool": tool},
    )
    return register_policy_io(cls)


def _derived_raw_spaces() -> list[str]:
    """Action spaces whose `raw` PolicyIO is the generic `step_chunk` passthrough."""
    from chamber.spec.conventions import ACTION_SPACES

    return [cid for cid, c in ACTION_SPACES.items() if c.tool == "step_chunk"]


def registered_policy_io() -> list[tuple[str, str]]:
    """Every `(action_space, family)` with a PolicyIO, including derived `raw` ones."""
    keys = set(_REGISTRY) | {(space, "raw") for space in _derived_raw_spaces()}
    return sorted(keys)


def get_policy_io(action_space: str, family: str = "raw", **options: Any) -> PolicyIO:
    cls = _REGISTRY.get((action_space, family))
    if cls is None and family == "raw" and action_space in _derived_raw_spaces():
        cls = _raw(action_space)
    if cls is None:
        known = ", ".join(f"{a}:{f}" for a, f in registered_policy_io()) or "none"
        raise PolicyIOError(f"No PolicyIO for ({action_space!r}, {family!r}); known: {known}")
    return cls(**options)


@register_policy_io
class DummyGridRawIO(PolicyIO):
    """`dummy.grid.delta/1`: `[dx, dy]` per step, lowered to one `move` per step."""

    action_space = "dummy.grid.delta/1"
    tool = "move"

    def decode(self, actions: Any, spec: WorldSpec) -> list[list[float]]:
        if not isinstance(actions, list | tuple):
            raise PolicyIOError("policy actions must be a list of [dx, dy] vectors")
        out = []
        for i, raw in enumerate(actions):
            if not isinstance(raw, list | tuple) or len(raw) != 2:
                raise PolicyIOError(f"policy action {i} must be [dx, dy], got {raw!r}")
            out.append([float(max(-1, min(1, round(_finite(v))))) for v in raw])
        return out

    def world_actions(
        self, chunk: list[list[float]], cameras: list[str] | None = None
    ) -> list[Action]:
        # Only the chunk's last step renders images; the others skip encoding.
        last = len(chunk) - 1
        return [
            Action(
                tool="move",
                args={"dx": int(dx), "dy": int(dy)},
                cameras=cameras if i == last else [],
            )
            for i, (dx, dy) in enumerate(chunk)
        ]


@register_policy_io
class OpenPIOscIO(PolicyIO):
    """OpenPI Cartesian control with two horizontally flipped cameras.

    * state (8-d): `eef_pos(3) + quat2axisangle(eef_quat xyzw)(3) + gripper_qpos(2)`.
    * actions: the first 7 dims are the controller's native action; the gripper is
      normalized to [-1, 1] (+1 closes). `gripper="unit"` maps a [0, 1] gripper
      (1 = open, OpenVLA style) to `1 - 2 g`; `binarize_gripper` snaps to the sign.

    Images keep the world's resolution; OpenPI's model transforms resize to 224.
    """

    action_space = "robosuite.osc_pose.delta/1"
    family = "openpi_osc"

    def __init__(
        self,
        cameras: Sequence[str] | None = None,
        *,
        image_camera: str = "agentview",
        wrist_camera: str = "robot0_eye_in_hand",
        gripper: str = "signed",
        binarize_gripper: bool = False,
        **options: Any,
    ) -> None:
        if gripper not in {"signed", "unit"}:
            raise ValueError("gripper must be 'signed' ([-1, 1]) or 'unit' ([0, 1], 1 = open)")
        super().__init__(cameras or [image_camera, wrist_camera], **options)
        self.image_camera = image_camera
        self.wrist_camera = wrist_camera
        self.gripper = gripper
        self.binarize_gripper = bool(binarize_gripper)

    @staticmethod
    def chamber_to_openpi(image: PolicyImage) -> PolicyImage:
        """Chamber OSC frame (`raw[::-1]`) -> OpenPI frame (`raw[::-1, ::-1]`)."""
        return image.flip_horizontal()

    @staticmethod
    def state(proprio: dict[str, Any]) -> list[float]:
        try:
            pos, quat, grip = proprio["eef_pos"], proprio["eef_quat"], proprio["gripper_qpos"]
        except KeyError as exc:
            raise PolicyIOError(f"OSC proprio lacks {exc.args[0]!r}") from None
        if len(pos) != 3 or len(quat) != 4 or len(grip) != 2:
            raise PolicyIOError("OSC proprio must have eef_pos[3], eef_quat[4], gripper_qpos[2]")
        return [float(v) for v in pos] + quat_to_axis_angle(quat) + [float(v) for v in grip]

    def encode(self, obs: Observation, prompt: str) -> dict[str, Any]:
        images = obs.images_png_b64
        missing = [c for c in (self.image_camera, self.wrist_camera) if c not in images]
        if missing:
            raise PolicyIOError(f"observation lacks camera(s) {missing}")
        return {
            "observation/image": self.chamber_to_openpi(
                PolicyImage.from_png_b64(images[self.image_camera])
            ),
            "observation/wrist_image": self.chamber_to_openpi(
                PolicyImage.from_png_b64(images[self.wrist_camera])
            ),
            "observation/state": self.state(obs.proprio),
            "prompt": prompt,
        }

    def convert(self, action: list[float]) -> list[float]:
        if len(action) < 7:
            raise PolicyIOError(f"OpenPI OSC actions need >= 7 dims, got {len(action)}")
        vec = action[:7]  # OpenPI pads action dims; OSC uses the first 7.
        g = vec[6]
        if self.gripper == "unit":
            g = 1.0 - 2.0 * g
        g = max(-1.0, min(1.0, g))
        if self.binarize_gripper:
            g = 1.0 if g > 0 else -1.0
        return [*vec[:6], g]


from chamber.spec.compat.aliases import aliases  # noqa: E402

for _name, _symbol in aliases("policy", __name__).items():
    _io = globals()[_symbol]
    _REGISTRY[_io.action_space, _name] = _io
for _name, _symbol in aliases("symbol", __name__).items():
    globals()[_name] = globals()[_symbol]

__all__ = [
    "DummyGridRawIO",
    "OpenPIOscIO",
    "PolicyIO",
    "PolicyIOError",
    "PolicyImage",
    "get_policy_io",
    "quat_to_axis_angle",
    "register_policy_io",
    "registered_policy_io",
]
