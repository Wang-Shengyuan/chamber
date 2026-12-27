"""Pydantic v2 models for the `[metadata.chamber]` table of a Harbor `task.toml`.

Harbor's `TaskConfig.metadata` is a free-form `dict[str, Any]`; Chamber claims
the `chamber` key and validates it strictly here. Every model forbids unknown
fields, and `kind` selects exactly one kind-specific table (`world` or `build`).

Format versions (a table without `format` is v0.1):

* `chamber/0.1`: `world.adapter = "module:Class"`, scene, observe, seeds.
* `chamber/0.2`: + `world.action_space` / `proprio_layout` convention IDs, per-track
  `world.tracks.<track>.{tools, max_steps}`.
* `chamber/0.3`: one `world.entry` (`pack:` / `kit:` / `world/...py:`) instead of
  `adapter`, content-hashed `world.packs`, asset `format`, `[metadata.chamber.embodiment]`,
  named `[metadata.chamber.world.controls.<name>]` selected by `tracks.<track>.controls`,
  and `[metadata.chamber.source]` provenance. `action_space` stays as a transition alias
  that must agree with the controls.

chamber/0.3 multimodal build/verify primitives (optional and additive: a task that does
not use them lowers to byte-identical JSON, so every existing lock stays valid):

* `[[metadata.chamber.build.inputs]]` (`InputRef`): content-hashed reference media or
  scenes mounted read-only at `/app/input/<name>` for the agent AND the verifier.
* `[metadata.chamber.build.media.<deliverable>]` (`MediaSpec`): what a rendered image or
  video deliverable must be (frames, fps, resolution), checked by
  `chamber.runtime.visual_check`.
* `[[metadata.chamber.verify.assets]]`: offline verifier-only weights (e.g. DINOv3, RAFT),
  mounted read-only at `/opt/chamber/verify-assets/<name>/<version>` in the `no-network`
  separate verifier.
* `[metadata.chamber.verify.judge]` (`JudgeSpec`): an optional host-side judge (e.g. a
  VLM) that scores the evidence the verifier lists, outside every sandbox.

Any format may also declare per-role build-time dependencies (`DepsSpec`):
`[metadata.chamber.agent.deps]`, `[metadata.chamber.world.deps]` and
`[metadata.chamber.verify.deps]`, each with `pip`, `apt` and a prebuilt `docker_image`.
They are installed when the images are built; the sandboxes stay sealed at run time.

chamber/0.3 additive refinements (`_Additive`: omitted from every dump while unset, so
tasks that do not use them keep byte-identical canonical JSON and `engine_lock`s):

* `[metadata.chamber.embodiment]` `base` (`fixed`, `mobile_omni`, `biped`, ...), `torso`
  and `dof`: mobile manipulators and humanoids.
* `[metadata.chamber.world.observe]` `camera_hw = { <camera> = [h, w] }`: per-camera
  resolution overrides of `image_hw`.
* `[metadata.chamber.verify]` `stages = [...]`: ordered subgoal reward keys (each must be
  one of `reward_keys`), e.g. a long-horizon task's open / place / close / start.

chamber/0.4 (native, zero-pack tasks; `docs/chamber-v04-spec.md`) is convention over
configuration. `normalize_v04` expands a concise table before strict validation:

* Concise top-level keys of `kind = "world"`: `robot` (-> `embodiment.robot`),
  `controller`, `max_steps`, `observe` (-> `world.*`) and `world = "<scene config>"`.
* Implicit defaults: `world.scene.config = "world/scene.yaml"`, `verify.entry =
  "verify/checks.py"` (graded by `chamber.runtime.verify_runner`, which falls back to the
  scene's declarative `success` / `stages` when the file is absent) and, for build tasks,
  `capture = {rollout_mp4 = false, keyframes = 0}`. `clock = "step"` / `blind = true` are
  the world defaults already; network / verifier isolation defaults live in
  `chamber.format.runtime_spec.task_settings`, resources in the engine manifest.
* `build.inputs` entries may be plain task paths (`"input/front.png"`); name, media type
  and format are inferred, and `sha256` is computed from the file when the task is lowered.
* `engine_lock` is optional (computed when the task is staged, never hand-committed).
* `packs` / `world.packs` and `entry = "pack:..."` are forbidden: engines are built in.

Native adapter worlds (any format; `chamber.rollout.adapters`): an upstream benchmark's own
environment, with no `world/scene.yaml` and no engine manifest. `world.adapter` names it:
`"gymnasium"` (`gymnasium.make(world.env_id, **world.env_kwargs)`)
or `"<path>.py:factory"` (relative to the task dir, e.g. one `"../adapter.py:make_world"`
at a dataset's root shared by all its tasks), called with `world.adapter_kwargs`. Such a
world omits `world.scene` (and `engine`, which then stays None; `world.deps.docker_image`
names its image). A chamber/0.4 world table gets no implicit `world/scene.yaml` when it is
native (`is_native_world_table`).
"""

import re
from pathlib import PurePosixPath
from typing import Any, ClassVar, Literal, Self, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from chamber.spec.compat.legacy import (
    FORMAT_V01,
    FORMAT_V02,
    FORMAT_V03,
    normalize_legacy,
    validate_legacy,
)
from chamber.spec.conventions import (
    CONVENTION_PATTERN,
    DEFAULT_CONTINUOUS_TOOLS,
    ControlInterface,
)
from chamber.spec.engines import ENGINE_PATTERN
from chamber.spec.entry import ENTRY_PATTERN
from chamber.spec.packs import PACK_NAME_PATTERN

FORMAT_V04 = "chamber/0.4"
FORMAT_VERSION = FORMAT_V04  # The newest format this release writes (`chamber init`).
SUPPORTED_FORMATS = (FORMAT_V01, FORMAT_V02, FORMAT_V03, FORMAT_V04)
METADATA_KEY = "chamber"
FormatName: TypeAlias = Literal[  # noqa: UP040
    "chamber/0.1", "chamber/0.2", "chamber/0.3", "chamber/0.4"
]
# chamber/0.4 implicit defaults (`normalize_v04`).
V04_SCENE_CONFIG = "world/scene.yaml"
V04_VERIFY_ENTRY = "verify/checks.py"

ENGINE_LOCK_PATTERN = r"^sha256:[0-9a-f]{64}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"
# Where a store asset can be fetched from (`chamber.assets`): a Hugging Face repo or a URL.
ASSET_SOURCE_PATTERN = r"^(hf://[A-Za-z0-9][^\s@]*(@[^\s/]+)?(/\S*)?|https://\S+)$"
# Read-only task inputs (`build.inputs`) mount here, for the agent and the verifier.
INPUT_DIR = "/app/input"
# Task-local inputs ship under this task-dir directory.
INPUT_TASK_DIR = "input"
# Offline verifier weights (`verify.assets`) mount at `<root>/<name>/<version>`.
VERIFY_ASSET_MOUNT_ROOT = "/opt/chamber/verify-assets"
# A single path component: no separators, no `.`/`..`, no leading dot or dash.
FILE_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
MEDIA_TYPE_PATTERN = r"^[a-z]+/[a-z0-9][a-z0-9.+-]*$"
REWARD_KEY_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"
#: `world.adapter` of the built-in zero-glue Gymnasium adapter.
GYMNASIUM_ADAPTER = "gymnasium"
#: The fields only a native adapter world uses.
NATIVE_WORLD_FIELDS = ("env_id", "env_kwargs", "adapter_kwargs")


def is_native_adapter_ref(adapter: str | None) -> bool:
    """`gymnasium` or a `<path>.py:<factory>` file reference (never a legacy `module:Class`)."""
    if not isinstance(adapter, str) or not adapter:
        return False
    return adapter == GYMNASIUM_ADAPTER or adapter.partition(":")[0].endswith(".py")


def is_native_world_table(world: Any, *, engine: Any = None) -> bool:
    """Whether a raw `[metadata.chamber.world]` table is a native adapter world.

    It names an `adapter` and no `scene` / `entry`, and either has no `engine`, a native
    adapter reference (`is_native_adapter_ref`) or a native-only field (`env_id`, ...).
    A legacy `adapter = "module:Class"` world of an engine keeps its scene."""
    if not isinstance(world, dict) or not world.get("adapter"):
        return False
    if world.get("scene") is not None or world.get("entry") is not None:
        return False
    adapter = world.get("adapter")
    native_fields = any(world.get(k) for k in NATIVE_WORLD_FIELDS)
    return engine is None or native_fields or is_native_adapter_ref(adapter)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Additive(_Strict):
    """A model with fields added after its format shipped (`additive_fields`).

    Those fields are dropped from every dump while they hold their default, so a task that
    does not use them serializes exactly as before: its canonical `RuntimeSpec` JSON, its
    world config and so its `engine_lock` are unchanged.
    """

    additive_fields: ClassVar[tuple[str, ...]] = ()

    @model_serializer(mode="wrap")
    def _omit_unset_additive(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for name in self.additive_fields:
                field = type(self).model_fields[name]
                if getattr(self, name) == field.get_default(call_default_factory=True):
                    data.pop(name, None)
        return data

    def used_additive_fields(self) -> list[str]:
        """The additive fields set to a non-default value."""
        fields = type(self).model_fields
        return [
            n
            for n in self.additive_fields
            if getattr(self, n) != fields[n].get_default(call_default_factory=True)
        ]


# Characters that would let a dependency spec escape its (quoted) RUN argument or chain
# another command. Rendered specs are also shell-quoted; this keeps task.toml obviously safe.
_SHELL_META = (";", "&", "|", "`", "$", "\n", "\r", "\\", "'", '"', "\x00")
_APT_PATTERN = re.compile(r"^[a-z0-9][a-z0-9+.:~-]*(=[A-Za-z0-9+.:~_-]+)?$")
# `[registry[:port]/]path[:tag][@sha256:<hex>]`, lowercase repository path (Docker rules).
_IMAGE_PATTERN = re.compile(
    r"^(?:[a-zA-Z0-9.-]+(?::[0-9]+)?/)?[a-z0-9]+(?:[._-][a-z0-9]+)*"
    r"(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)*(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?"
    r"(?:@sha256:[0-9a-f]{64})?$"
)


def _check_dep_specs(values: list[str], where: str) -> list[str]:
    for value in values:
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError(f"{where} entries must be non-empty, without surrounding spaces")
        # `&` and `|` also cover `&&` / `||`.
        if any(c in value for c in _SHELL_META) or any(c.isspace() for c in value):
            raise ValueError(
                f"{where} entry {value!r} contains shell metacharacters or whitespace; "
                "list one requirement per entry"
            )
        if value.startswith("-"):
            raise ValueError(f"{where} entry {value!r} must not be an option")
    if len(set(values)) != len(values):
        raise ValueError(f"{where} has duplicates: {values}")
    return values


class DepsSpec(_Strict):
    """Build-time dependencies of one role's image (agent, world or verifier).

    `docker_image` replaces the role's default base image with a prebuilt one;
    `apt` packages and `pip` requirements become cached image layers. Nothing is
    installed at run time (the sandboxes keep `no-network`).
    """

    pip: list[str] = Field(default_factory=list)
    apt: list[str] = Field(default_factory=list)
    docker_image: str | None = None

    @field_validator("pip")
    @classmethod
    def _pip_specs(cls, values: list[str]) -> list[str]:
        return _check_dep_specs(values, "deps.pip")

    @field_validator("apt")
    @classmethod
    def _apt_specs(cls, values: list[str]) -> list[str]:
        _check_dep_specs(values, "deps.apt")
        bad = [v for v in values if not _APT_PATTERN.match(v)]
        if bad:
            raise ValueError(f"deps.apt entries must be Debian package names; got {bad}")
        return values

    @field_validator("docker_image")
    @classmethod
    def _image_ref(cls, value: str | None) -> str | None:
        if value is None:
            return None
        _check_dep_specs([value], "deps.docker_image")
        if not _IMAGE_PATTERN.match(value):
            raise ValueError(f"deps.docker_image {value!r} is not a valid image reference")
        return value

    @property
    def is_empty(self) -> bool:
        return not (self.pip or self.apt or self.docker_image)


class AgentSpec(_Strict):
    """`[metadata.chamber.agent]`: the agent (`main`) image."""

    deps: DepsSpec | None = None


class ResourcesSpec(_Strict):
    """Compute the agent sandbox and the separate verifier need."""

    gpus: int = Field(default=0, ge=0)
    vram_gb: float = Field(default=0.0, ge=0)
    cpus: int = Field(default=2, ge=1)
    memory_mb: int = Field(default=4096, ge=1)
    verifier_gpus: int = Field(default=0, ge=0)
    verifier_vram_gb: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _vram_needs_gpu(self) -> Self:
        if self.vram_gb > 0 and self.gpus == 0:
            raise ValueError("resources.vram_gb > 0 requires resources.gpus >= 1")
        if self.verifier_vram_gb > 0 and self.verifier_gpus == 0:
            raise ValueError("resources.verifier_vram_gb > 0 requires resources.verifier_gpus >= 1")
        return self


class AssetRef(_Strict):
    """A read-only asset, mounted at `/opt/chamber/assets/<name>/<version>`.

    With a relative `path` it ships in the task dir; without one it comes from the host's
    asset store (`$CHAMBER_ASSET_<NAME>`, else `$CHAMBER_ASSETS_DIR/<name>/<version>`).
    `sha256` (optional) pins its content (`chamber.spec.digest.content_sha256` for a dir);
    `format` (v0.3) says what it is: `mjcf`, `urdf`, `usd`, `blend`, `repo`, `python`,
    `data`, ...

    A store asset may name where to fetch it from (`chamber assets pull`): `source =
    "hf://<org>/<repo>@<rev>"` (a Hugging Face repo, `hf://datasets/...` for a dataset
    repo) or an `https://` URL, with an optional `subpath` inside it. `optional = true`
    assets are mounted when the host has them and skipped (not an error) when it does not.
    """

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    path: str | None = None
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    format: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    source: str | None = Field(default=None, pattern=ASSET_SOURCE_PATTERN)
    subpath: str | None = None
    optional: bool = False

    @model_validator(mode="after")
    def _fetchable(self) -> Self:
        if self.source is not None and self.path is not None and not self.path.startswith("/"):
            raise ValueError(
                f"asset {self.name!r}: `source` is for store assets; drop the task-local "
                f"path {self.path!r}"
            )
        if self.subpath is not None:
            if self.source is None:
                raise ValueError(f"asset {self.name!r}: `subpath` needs a `source`")
            _task_relative(self.subpath, f"asset {self.name!r} subpath")
        return self


def _task_relative(path: str, where: str) -> str:
    parts = PurePosixPath(path).parts
    if path.startswith("/") or not parts or ".." in parts or "\\" in path:
        raise ValueError(f"{where} = {path!r} must be a relative path inside the task dir")
    return path


class InputRef(_Strict):
    """`[[metadata.chamber.build.inputs]]` (v0.3): a read-only task input.

    Reference images (`.png`/`.jpg`), videos (`.mp4`) or initial scenes (`.blend`, `.glb`,
    `.usd`) the agent works from and the verifier compares against. Each mounts read-only
    at `/app/input/<name>` in the agent sandbox AND the separate verifier; the verifier
    gets its own mount, so nothing the agent does reaches the grader's copy.

    A task-local input ships at `path` (under the task's `input/` dir). Without `path` it
    comes from the host's asset store, like a store asset (`$CHAMBER_ASSET_<NAME>`, else
    `$CHAMBER_ASSETS_DIR/<name>/<version>`), and then needs a `version`. `sha256` (file
    SHA-256, or `chamber.spec.digest.content_sha256` for a dir) is required: inputs define the
    task, so their content is part of it. chamber/0.4 may omit `sha256` for a task-local
    input: it is computed from the file when the task is lowered (`fill_task_digests`).

    A store-backed input may name where to fetch it from, exactly like a store asset
    (`chamber assets list / pull`): `source = "hf://<org>/<repo>@<rev>"` (`hf://datasets/...`
    for a dataset repo) or an `https://` URL, with an optional `subpath` inside it. The
    source never changes the mount; the pinned `sha256` checks the fetched bytes.
    """

    name: str = Field(pattern=FILE_NAME_PATTERN)
    path: str | None = None
    version: str | None = Field(default=None, min_length=1)
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    media_type: str | None = Field(default=None, pattern=MEDIA_TYPE_PATTERN)
    format: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    source: str | None = Field(default=None, pattern=ASSET_SOURCE_PATTERN)
    subpath: str | None = None

    @model_validator(mode="after")
    def _source(self) -> Self:
        if self.subpath is not None:
            if self.source is None:
                raise ValueError(f"build.inputs {self.name!r}: `subpath` needs a `source`")
            _task_relative(self.subpath, f"build.inputs {self.name!r} subpath")
        if self.path is None:
            if self.version is None:
                raise ValueError(
                    f"build.inputs {self.name!r}: a store-backed input (no `path`) needs a "
                    "`version` (the host resolves <name>/<version>)"
                )
            return self
        if self.source is not None:
            raise ValueError(
                f"build.inputs {self.name!r}: `source` is for store-backed inputs; drop the "
                f"task-local path {self.path!r}"
            )
        _task_relative(self.path, f"build.inputs {self.name!r} path")
        if PurePosixPath(self.path).parts[0] != INPUT_TASK_DIR:
            raise ValueError(
                f"build.inputs {self.name!r} path = {self.path!r} must be under the task's "
                f"{INPUT_TASK_DIR}/ dir"
            )
        return self

    @property
    def mount_path(self) -> str:
        return f"{INPUT_DIR}/{self.name}"


MediaType: TypeAlias = Literal["image", "video", "image_sequence"]  # noqa: UP040


class MediaSpec(_Strict):
    """`[metadata.chamber.build.media.<deliverable>]` (v0.3): a temporal / visual deliverable.

    `video`: an `.mp4`-like file; `image`: one picture; `image_sequence`: a dir of
    frames. Every bound is optional; `chamber.runtime.visual_check` checks the declared
    ones (the agent can self-check in the sandbox, the verifier re-checks).
    """

    type: MediaType
    frames: int | None = Field(default=None, ge=1)  # exact frame count
    min_frames: int | None = Field(default=None, ge=1)
    fps: float | None = Field(default=None, gt=0)
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        if self.type == "image" and (self.frames or self.min_frames or self.fps):
            raise ValueError("build.media: an `image` has no frames / fps")
        if self.frames is not None and self.min_frames is not None:
            raise ValueError("build.media: give `frames` (exact) or `min_frames`, not both")
        return self


class PackRef(_Strict):
    """`world.packs` (v0.3): a runtime pack the task needs, pinned by version (+ content)."""

    name: str = Field(pattern=PACK_NAME_PATTERN)
    version: str = Field(min_length=1)
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)


class EmbodimentSpec(_Additive):
    """`[metadata.chamber.embodiment]` (v0.3): the robot the task is for.

    `base` is how the robot stands or moves (`fixed`, `mobile_omni`, `mobile_diff`,
    `biped`, `quadruped`, ...), `torso` its torso joint (e.g. `lift`), `dof` its actuated
    degrees of freedom; all optional and absent from the lock while unset.
    """

    additive_fields: ClassVar[tuple[str, ...]] = ("base", "torso", "dof")

    robot: str = Field(min_length=1)
    gripper: str | None = None
    arms: int | None = Field(default=None, ge=1)
    base: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]*$")
    torso: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]*$")
    dof: int | None = Field(default=None, ge=1)


class SourceSpec(_Strict):
    """`[metadata.chamber.source]` (v0.3): where the task comes from (provenance)."""

    benchmark: str = Field(min_length=1)
    upstream_ref: str | None = None
    task: str | None = None
    converter: str | None = None


def _check_tool_names(tools: list[str] | None, where: str) -> None:
    if tools is None:
        return
    if any(not t or t != t.strip() for t in tools):
        raise ValueError(f"{where} entries must be non-empty tool names")
    if len(set(tools)) != len(tools):
        raise ValueError(f"{where} has duplicates: {tools}")


class ControlSpec(_Strict):
    """`[metadata.chamber.world.controls.<name>]` (v0.3): one selectable control surface.

    Continuous interfaces need a `convention` (an action-space ID) and default to the
    `step` / `step_chunk` tools; `primitive` controls list their tools explicitly.
    `parity = "extension"` marks a surface the upstream benchmark does not have.
    """

    interface: ControlInterface
    convention: str | None = Field(default=None, pattern=CONVENTION_PATTERN)
    tools: list[str] | None = None
    parity: Literal["upstream", "extension"] = "upstream"

    @model_validator(mode="after")
    def _interface_rules(self) -> Self:
        _check_tool_names(self.tools, "controls.*.tools")
        if self.interface == "primitive":
            if not self.tools:
                raise ValueError("a primitive control must list its `tools`")
        elif self.convention is None:
            raise ValueError(f"a {self.interface!r} control needs a `convention`")
        return self

    @property
    def effective_tools(self) -> list[str]:
        return list(self.tools) if self.tools is not None else list(DEFAULT_CONTINUOUS_TOOLS)


class SceneSpec(_Strict):
    entry: str | None = None
    config: str | None = None
    assets: list[AssetRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_assets(self) -> Self:
        names = [asset.name for asset in self.assets]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"scene.assets names must be unique; duplicated: {duplicates}")
        return self


class CaptureSpec(_Strict):
    rollout_mp4: bool = True
    keyframes: int = Field(default=8, ge=0)
    depth: bool = False
    # Opt-in full-step trajectory recording (`chamber.runtime.recording`); omitted from
    # the lowered RuntimeSpec while False, so existing locks are unchanged.
    record_steps: bool = False


def _unique_names(refs: list[Any], where: str) -> None:
    names = [r.name for r in refs]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"{where} names must be unique; duplicated: {duplicates}")


class JudgeSpec(_Strict):
    """`[metadata.chamber.verify.judge]` (v0.3): an optional out-of-sandbox judge.

    It runs on the host (or a proxy) after the separate verifier, never inside a sandbox,
    so a VLM judge never needs network access in the agent or the verifier. It reads only
    the evidence the verifier lists in `/logs/verifier/<evidence>` (rendered images /
    frames), asks each question of the task-local `rubric` (TOML), and merges one score
    in [0, 1] per `reward_keys` entry into the verifier's `reward.json`
    (`chamber.runtime.judge`). Its keys are disjoint from `verify.reward_keys`; the
    verifier's own reward never depends on the judge.
    """

    rubric: str = Field(min_length=1)
    reward_keys: list[str] = Field(min_length=1)
    evidence: str = Field(default="evidence.json", pattern=FILE_NAME_PATTERN)
    model: str | None = Field(default=None, min_length=1)  # e.g. a pinned VLM id.
    timeout_sec: float = Field(default=300.0, gt=0)

    @field_validator("rubric")
    @classmethod
    def _rubric_path(cls, value: str) -> str:
        return _task_relative(value, "verify.judge.rubric")

    @field_validator("reward_keys")
    @classmethod
    def _keys(cls, values: list[str]) -> list[str]:
        bad = [v for v in values if not re.match(REWARD_KEY_PATTERN, v)]
        if bad or len(set(values)) != len(values):
            raise ValueError(f"verify.judge.reward_keys must be unique identifiers; got {values}")
        return values


class VerifySpec(_Additive):
    additive_fields: ClassVar[tuple[str, ...]] = ("stages",)

    entry: str = Field(min_length=1)
    reward_keys: list[str] = Field(default_factory=lambda: ["success"], min_length=1)
    deps: DepsSpec | None = None  # `[metadata.chamber.verify.deps]`: the verifier image.
    # v0.3: offline weights of the verifier's neural metrics (verifier-only, read-only).
    assets: list[AssetRef] = Field(default_factory=list)
    judge: JudgeSpec | None = None  # v0.3: optional host-side judge.
    # v0.3: the ordered subgoals of a multi-stage task, each one of `reward_keys` (the
    # verifier writes every stage key; `test.sh` zero-fills them like any reward key).
    stages: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        _unique_names(self.assets, "verify.assets")
        if len(set(self.stages)) != len(self.stages):
            raise ValueError(f"verify.stages must be unique; got {self.stages}")
        missing = [s for s in self.stages if s not in self.reward_keys]
        if missing:
            raise ValueError(
                f"verify.stages {missing} are not in verify.reward_keys {self.reward_keys}; "
                "every stage is a reward key the verifier writes"
            )
        if self.judge is not None:
            overlap = sorted(set(self.judge.reward_keys) & set(self.reward_keys))
            if overlap:
                raise ValueError(
                    f"verify.judge.reward_keys {overlap} also appear in verify.reward_keys; "
                    "the judge's keys must be its own"
                )
        return self

    def uses_v03_fields(self) -> list[str]:
        used = [f"verify.{n}" for n in ("assets",) if getattr(self, n)]
        used += [f"verify.{n}" for n in self.used_additive_fields()]
        return used + (["verify.judge"] if self.judge is not None else [])


class SeedsSpec(_Strict):
    allowed: list[int] = Field(default_factory=lambda: [0], min_length=1)
    default: int = 0

    @model_validator(mode="after")
    def _default_in_allowed(self) -> Self:
        if self.default not in self.allowed:
            raise ValueError(
                f"seeds.default={self.default} must be one of seeds.allowed={self.allowed}"
            )
        return self


class ObserveSpec(_Additive):
    """`[metadata.chamber.world.observe]`: cameras, their resolution, depth.

    `image_hw` is every camera's `[height, width]`; v0.3 `camera_hw` overrides it per
    camera (e.g. a low-resolution wrist camera next to a wide head camera).
    """

    additive_fields: ClassVar[tuple[str, ...]] = ("camera_hw",)

    cameras: list[str] = Field(default_factory=lambda: ["front"], min_length=1)
    image_hw: tuple[int, int] = (224, 224)
    depth: bool = False
    camera_hw: dict[str, tuple[int, int]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _positive_hw(self) -> Self:
        if min(self.image_hw) <= 0:
            raise ValueError(f"observe.image_hw must be positive; got {self.image_hw}")
        unknown = sorted(set(self.camera_hw) - set(self.cameras))
        if unknown:
            raise ValueError(f"observe.camera_hw names unknown camera(s) {unknown}")
        bad = sorted(c for c, hw in self.camera_hw.items() if min(hw) <= 0)
        if bad:
            raise ValueError(f"observe.camera_hw must be positive; got {bad}")
        return self

    def hw(self, camera: str) -> tuple[int, int]:
        """`[height, width]` of `camera`: its `camera_hw` override, else `image_hw`."""
        return self.camera_hw.get(camera, self.image_hw)


class AgentTracksSpec(_Strict):
    coding: Literal["mcp", "none"] = "mcp"
    vlm: Literal["mcp_proxy", "none"] = "mcp_proxy"


# `X: TypeAlias` (not the 3.12 `type` statement): world-side code imports this under 3.11.
TrackName: TypeAlias = Literal["coding", "vlm", "policy", "oracle"]  # noqa: UP040


class TrackSpec(_Strict):
    """`[metadata.chamber.world.tracks.<track>]` (v0.2): limits for one agent track.

    `tools` is the allowlist of world tools (`WorldSpec.tools` names, plus `hold`)
    the track may call; `None` allows every tool. `max_steps` overrides the
    world's control-step budget for that track. The world enforces both.
    v0.3 `controls` names `world.controls` entries; lowering expands their tools plus
    `tools` into the one allowlist the world enforces.
    """

    tools: list[str] | None = None
    max_steps: int | None = Field(default=None, ge=1)
    controls: list[str] | None = None

    @model_validator(mode="after")
    def _clean_tools(self) -> Self:
        _check_tool_names(self.tools, "tracks.*.tools")
        _check_tool_names(self.controls, "tracks.*.controls")
        if self.controls is not None and not self.controls:
            raise ValueError("tracks.*.controls must name at least one control")
        return self


class WorldSpec(_Strict):
    """`[metadata.chamber.world]`: an interactive simulated world (v0.1-v0.3 fields).

    `adapter` is a v0.1 / v0.2 `module:Class`, or a native adapter world's adapter
    (`gymnasium`, `<path>.py:factory`; see the module docstring) with
    `env_id` / `env_kwargs` (Gymnasium) or `adapter_kwargs` (a factory). `scene` may be
    omitted only by a native adapter world; at least one of `scene`, `adapter` and
    `entry` is required."""

    adapter: str | None = None
    entry: str | None = Field(default=None, pattern=ENTRY_PATTERN)  # v0.3.
    packs: list[PackRef] = Field(default_factory=list)  # v0.3.
    scene: SceneSpec | None = None
    env_id: str | None = Field(default=None, min_length=1)
    env_kwargs: dict[str, Any] = Field(default_factory=dict)
    adapter_kwargs: dict[str, Any] = Field(default_factory=dict)
    max_envs: int | None = Field(default=None, ge=1, strict=True)
    vram_per_env_gb: float | None = Field(default=None, ge=0, strict=True, allow_inf_nan=False)
    clock: Literal["step", "realtime"] = "step"
    max_steps: int = Field(default=300, ge=1)
    seeds: SeedsSpec = Field(default_factory=SeedsSpec)
    blind: bool = True
    observe: ObserveSpec = Field(default_factory=ObserveSpec)
    world_port: int = Field(default=8765, ge=1024, le=65535)
    agent_tracks: AgentTracksSpec = Field(default_factory=AgentTracksSpec)
    # v0.2: convention IDs only (`chamber.spec.conventions`); the action dimension and
    # bounds stay in the world's `WorldSpec.action_schema`.
    action_space: str | None = Field(default=None, pattern=CONVENTION_PATTERN)
    proprio_layout: str | None = Field(default=None, pattern=CONVENTION_PATTERN)
    tracks: dict[TrackName, TrackSpec] = Field(default_factory=dict)
    controls: dict[str, ControlSpec] = Field(default_factory=dict)  # v0.3.
    deps: DepsSpec | None = None  # `[metadata.chamber.world.deps]`: the world image.
    # v0.4: the standard controller the native world drives the robot with (`osc_pose`, ...).
    controller: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]*$")

    @model_validator(mode="after")
    def _world_source(self) -> Self:
        if self.scene is None and self.adapter is None and self.entry is None:
            raise ValueError(
                "world needs a scene ([metadata.chamber.world.scene]), an adapter or an entry"
            )
        if self.scene is None and self.adapter is None:
            raise ValueError("world.scene is required unless world.adapter names a native adapter")
        gym = self.adapter == GYMNASIUM_ADAPTER
        if gym and not self.env_id:
            raise ValueError('world.adapter = "gymnasium" needs world.env_id (e.g. "CartPole-v1")')
        if (self.env_id or self.env_kwargs) and not gym:
            raise ValueError('world.env_id / env_kwargs need world.adapter = "gymnasium"')
        if self.adapter_kwargs and (self.adapter is None or gym):
            raise ValueError("world.adapter_kwargs need a factory adapter (`<path>.py:factory`)")
        return self

    @property
    def is_native(self) -> bool:
        """A native adapter world (no scene: the adapter is the whole world)."""
        return self.scene is None and self.adapter is not None and self.entry is None

    @model_validator(mode="after")
    def _controls_coherent(self) -> Self:
        bad = [n for n in self.controls if not n or not n.replace("_", "").isalnum()]
        if bad:
            raise ValueError(f"world.controls names must be [A-Za-z0-9_]+; got {bad}")
        for track, spec in sorted(self.tracks.items()):
            missing = [c for c in spec.controls or [] if c not in self.controls]
            if missing:
                raise ValueError(
                    f"world.tracks.{track}.controls names undeclared control(s) {missing}; "
                    f"declared: {sorted(self.controls)}"
                )
        conventions = {c.convention for c in self.controls.values() if c.convention}
        if self.action_space is not None and self.controls and self.action_space not in conventions:
            raise ValueError(
                f"world.action_space {self.action_space!r} disagrees with world.controls "
                f"(conventions: {sorted(conventions)}); drop it or match a control"
            )
        names = [p.name for p in self.packs]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"world.packs names must be unique; duplicated: {duplicates}")
        return self

    def uses_v02_fields(self) -> list[str]:
        used = [
            name for name in ("action_space", "proprio_layout") if getattr(self, name) is not None
        ]
        return used + (["tracks"] if self.tracks else [])

    def uses_v03_fields(self) -> list[str]:
        used = [name for name in ("entry",) if getattr(self, name) is not None]
        used += [name for name in ("packs", "controls") if getattr(self, name)]
        if any(spec.controls is not None for spec in self.tracks.values()):
            used.append("tracks.*.controls")
        if self.scene is not None and any(a.format is not None for a in self.scene.assets):
            used.append("scene.assets.format")
        used += [f"observe.{n}" for n in self.observe.used_additive_fields()]
        return used

    def control_tools(self, track: str) -> list[str] | None:
        """The tool allowlist of `track`: its controls' tools plus its own `tools`.

        `None` (every tool) when the track is undeclared or names neither.
        """
        spec = self.tracks.get(track)  # type: ignore[call-overload]
        if spec is None or (spec.controls is None and spec.tools is None):
            return None
        tools: list[str] = []
        for name in spec.controls or []:
            tools += [t for t in self.controls[name].effective_tools if t not in tools]
        tools += [t for t in spec.tools or [] if t not in tools]
        return tools

    def effective_action_space(self) -> str | None:
        """The policy action space: `action_space`, else the policy track's (or the only)
        continuous control's convention."""
        if self.action_space is not None:
            return self.action_space
        policy = self.tracks.get("policy")
        names = list(policy.controls) if policy and policy.controls else list(self.controls)
        conventions = [self.controls[n].convention for n in names if self.controls[n].convention]
        return conventions[0] if conventions else None


class BuildSpec(_Strict):
    """`[metadata.chamber.build]`: an artifact-producing task.

    v0.3 adds read-only multimodal `inputs` (at `/app/input/<name>`) and `media`
    expectations for rendered image / video deliverables (keyed by deliverable).
    """

    output_dir: str = "/app/output"
    deliverables: list[str] = Field(min_length=1)
    scene: SceneSpec | None = None
    inputs: list[InputRef] = Field(default_factory=list)  # v0.3.
    media: dict[str, MediaSpec] = Field(default_factory=dict)  # v0.3.

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        _unique_names(self.inputs, "build.inputs")
        out, inp = PurePosixPath(self.output_dir), PurePosixPath(INPUT_DIR)
        if self.inputs and (out == inp or out.is_relative_to(inp) or inp.is_relative_to(out)):
            raise ValueError(
                f"build.output_dir {self.output_dir!r} overlaps the read-only {INPUT_DIR}"
            )
        if self.inputs or self.media:
            # v0.3 multimodal tasks: deliverables stay inside output_dir (never /app/input).
            bad = [
                d for d in self.deliverables if d.startswith("/") or ".." in PurePosixPath(d).parts
            ]
            if bad:
                raise ValueError(f"build.deliverables must be relative to output_dir; got {bad}")
        unknown = sorted(set(self.media) - set(self.deliverables))
        if unknown:
            raise ValueError(f"build.media names undeclared deliverable(s) {unknown}")
        return self

    def uses_v03_fields(self) -> list[str]:
        used = [f"build.{n}" for n in ("inputs", "media") if getattr(self, n)]
        if self.scene is not None and any(a.format is not None for a in self.scene.assets):
            used.append("build.scene.assets.format")
        return used


class EpisodeSpace(_Additive):
    """State slots and protocol conditions for official evaluation."""

    additive_fields = (
        "state_field",
        "official_fields",
        "allow_diagnostic_out_of_range",
        "wrap_seed",
    )

    kind: Literal["finite", "unbounded"]
    count: int | None = Field(default=None, gt=0, strict=True)
    groups: dict[str, Any] | list[Any] | None = None
    state_field: (
        Literal["init_state_idx", "layout_index", "trial_index", "layout", "seed"] | None
    ) = None
    official_fields: dict[str, Any] = Field(default_factory=dict)
    allow_diagnostic_out_of_range: bool = Field(default=False, strict=True)
    wrap_seed: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def _check_count(self) -> Self:
        if (self.kind == "finite") != (self.count is not None):
            raise ValueError("only finite episode spaces require a positive count")
        return self


class RewardSpec(_Strict):
    """Raw score range and whether the final reward is normalized or binary."""

    raw_min: float | None = None
    raw_max: float | None = None
    normalized: bool | None = None
    binary_success: bool | None = None

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if self.raw_min is not None and self.raw_max is not None and self.raw_min > self.raw_max:
            raise ValueError("reward_spec raw_min must not exceed raw_max")
        return self


class ChamberMeta(_Additive):
    """The full `[metadata.chamber]` table."""

    additive_fields = (
        "canonical_id",
        "alias_of",
        "evaluatable",
        "episode_space",
        "reward_spec",
        "tags",
    )
    tags: tuple[str, ...] = ()
    canonical_id: str | None = Field(default=None, min_length=1)
    alias_of: str | None = Field(default=None, min_length=1)
    evaluatable: bool = True
    episode_space: EpisodeSpace | None = None
    reward_spec: RewardSpec | None = None

    # A table without `format` is read as v0.1, so pre-v0.2 tasks keep their meaning.
    format: FormatName = FORMAT_V01
    kind: Literal["world", "build"]
    # None only for a native adapter world (`WorldSpec.is_native`).
    engine: str | None = Field(default=None, pattern=ENGINE_PATTERN)
    engine_lock: str | None = Field(default=None, pattern=ENGINE_LOCK_PATTERN)
    resources: ResourcesSpec = Field(default_factory=ResourcesSpec)
    capture: CaptureSpec = Field(default_factory=CaptureSpec)
    verify: VerifySpec
    world: WorldSpec | None = None
    build: BuildSpec | None = None
    embodiment: EmbodimentSpec | None = None  # v0.3.
    source: SourceSpec | None = None  # v0.3.
    agent: AgentSpec | None = None  # `[metadata.chamber.agent]` (deps of the agent image).

    @model_validator(mode="before")
    @classmethod
    def _expand_format(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return normalize_v04(data) if data.get("format") == FORMAT_V04 else normalize_legacy(data)

    @property
    def is_v03(self) -> bool:
        """chamber/0.3 features are available (formats 0.3 and 0.4)."""
        return self.format in (FORMAT_V03, FORMAT_V04)

    @property
    def is_v04(self) -> bool:
        return self.format == FORMAT_V04

    @property
    def is_native(self) -> bool:
        """A native adapter world task (`chamber.rollout.adapters`)."""
        return self.world is not None and self.world.is_native

    @model_validator(mode="after")
    def _engine_or_native(self) -> Self:
        w = self.world
        if (
            w is not None
            and w.is_native
            and self.engine is not None
            and not is_native_world_table(vars(w), engine=self.engine)
        ):
            raise ValueError(
                f"world.scene is required for an engine world (engine = {self.engine!r}, "
                f"adapter = {w.adapter!r}); a native adapter world omits engine or uses "
                "`gymnasium` / `<path>.py:factory`"
            )
        if self.engine is None and not self.is_native:
            raise ValueError(
                "engine is required (`name@version`); only a native adapter world "
                "(world.adapter without world.scene) may omit it"
            )
        return self

    @model_validator(mode="after")
    def _entry_rules(self) -> Self:
        if not self.is_v04:
            validate_legacy(self)
        w = self.world
        if w is None:
            return self
        if w.entry is not None and w.adapter is not None:
            raise ValueError("world.entry and world.adapter are ambiguous together; keep `entry`")
        if w.entry is not None and w.entry.startswith("kit:"):
            kit = w.entry.removeprefix("kit:").partition("/")[0]
            if kit != (self.engine or "").partition("@")[0]:
                raise ValueError(f"world.entry {w.entry!r} is not a kit of engine {self.engine!r}")
        return self

    @model_validator(mode="after")
    def _kind_table_coherence(self) -> Self:
        if self.kind == "world":
            if self.world is None:
                raise ValueError('kind = "world" requires a [metadata.chamber.world] table')
            if self.build is not None:
                raise ValueError('kind = "world" must not define [metadata.chamber.build]')
        else:
            if self.build is None:
                raise ValueError('kind = "build" requires a [metadata.chamber.build] table')
            if self.world is not None:
                raise ValueError('kind = "build" must not define [metadata.chamber.world]')
        return self

    @property
    def scene(self) -> SceneSpec | None:
        """The scene of whichever kind-specific table is active."""
        if self.world is not None:
            return self.world.scene
        return self.build.scene if self.build is not None else None


# --------------------------------------------------------------------------- chamber/0.4

# Concise top-level keys of a chamber/0.4 world task and where they land.
_V04_WORLD_KEYS = ("controller", "max_steps", "observe")
_V04_ONLY_WORLD = ("robot", *_V04_WORLD_KEYS)
# Media type and format inferred from a `build.inputs` path's suffix.
_INPUT_SUFFIXES: dict[str, tuple[str, str]] = {
    ".png": ("image/png", "image"),
    ".jpg": ("image/jpeg", "image"),
    ".jpeg": ("image/jpeg", "image"),
    ".mp4": ("video/mp4", "video"),
    ".json": ("application/json", "data"),
    ".yaml": ("application/yaml", "data"),
    ".yml": ("application/yaml", "data"),
    ".py": ("text/x-python", "python"),
    ".blend": ("application/x-blender", "blend"),
    ".glb": ("model/gltf-binary", "glb"),
    ".stl": ("model/stl", "stl"),
    ".obj": ("model/obj", "obj"),
    ".usd": ("model/vnd.usd", "usd"),
}


class FormatV04Error(ValueError):
    """A chamber/0.4 table uses something the native format forbids (e.g. packs)."""


def input_ref_from_path(path: str) -> dict[str, Any]:
    """A `build.inputs` table for a plain task path (`"input/front.png"`): name = file name,
    media type / format from the suffix; `sha256` is filled in when the task is lowered."""
    name = PurePosixPath(path).name
    ref: dict[str, Any] = {"name": name, "path": path}
    media = _INPUT_SUFFIXES.get(PurePosixPath(path).suffix.lower())
    if media is not None:
        ref["media_type"], ref["format"] = media
    return ref


def _forbid_packs(data: dict[str, Any]) -> None:
    where = []
    if "packs" in data:
        where.append("packs")
    world = data.get("world")
    if isinstance(world, dict) and "packs" in world:
        where.append("world.packs")
    entries = [("entry", data.get("entry"))]
    if isinstance(world, dict):
        entries.append(("world.entry", world.get("entry")))
    for field, value in entries:
        if isinstance(value, str) and value.startswith("pack:"):
            where.append(f"{field} = {value!r}")
    if where:
        raise FormatV04Error(
            f'format = "chamber/0.4" forbids {", ".join(where)}: engines and their worlds are '
            "built into Chamber (chamber/engines/); drop the pack reference and use the "
            "native scene (world/scene.yaml) or a `kit:` / `world/<path>.py:` entry"
        )


def normalize_v04(data: dict[str, Any]) -> dict[str, Any]:
    """Expand a concise chamber/0.4 `[metadata.chamber]` table into the strict model's shape.

    Pure (the input is not modified); raises `FormatV04Error` for forbidden fields.
    """
    _forbid_packs(data)
    out = {k: v for k, v in data.items()}
    kind = out.get("kind")
    if "entry" in out:
        world = dict(out.get("world") or {}) if isinstance(out.get("world"), dict) else {}
        world.setdefault("entry", out.pop("entry"))
        out["world"] = world
    if kind == "world":
        raw_world = out.get("world")
        if isinstance(raw_world, str):
            world: dict[str, Any] = {"scene": {"config": raw_world}}
        else:
            world = dict(raw_world or {})
        for key in _V04_WORLD_KEYS:
            if key in out:
                if key in world:
                    raise FormatV04Error(f"{key} is given both at the top level and in world")
                world[key] = out.pop(key)
        if not is_native_world_table(world, engine=out.get("engine")):
            scene = dict(world.get("scene") or {})
            if scene.get("config") is None and scene.get("entry") is None:
                scene["config"] = V04_SCENE_CONFIG
            world["scene"] = scene
        out["world"] = world
        if "robot" in out:
            robot = out.pop("robot")
            embodiment = dict(out.get("embodiment") or {})
            if embodiment.get("robot", robot) != robot:
                raise FormatV04Error(
                    f"robot = {robot!r} disagrees with embodiment.robot = {embodiment['robot']!r}"
                )
            embodiment["robot"] = robot
            out["embodiment"] = embodiment
    else:
        used = [k for k in _V04_ONLY_WORLD if k in out]
        if used:
            raise FormatV04Error(f'{", ".join(used)} only apply to kind = "world" tasks')
        if kind == "build":
            out.setdefault("capture", {"rollout_mp4": False, "keyframes": 0})
            build = out.get("build")
            if isinstance(build, dict) and isinstance(build.get("inputs"), list):
                inputs = [
                    input_ref_from_path(i) if isinstance(i, str) else i for i in build["inputs"]
                ]
                out["build"] = {**build, "inputs": inputs}
    verify = out.get("verify")
    if verify is None:
        out["verify"] = {"entry": V04_VERIFY_ENTRY}
    elif isinstance(verify, dict) and "entry" not in verify:
        out["verify"] = {"entry": V04_VERIFY_ENTRY, **verify}
    return out


class ChamberMetaMissingError(ValueError):
    """The task metadata has no `[metadata.chamber]` table."""


def chamber_table(metadata: dict[str, Any]) -> dict[str, Any]:
    """Return the raw `[metadata.chamber]` table or raise `ChamberMetaMissingError`."""
    table = metadata.get(METADATA_KEY)
    if table is None:
        raise ChamberMetaMissingError("task.toml has no [metadata.chamber] table")
    if not isinstance(table, dict):
        raise ChamberMetaMissingError("[metadata.chamber] must be a table")
    return table


def parse_chamber_meta(metadata: dict[str, Any]) -> ChamberMeta:
    """Strictly validate `TaskConfig.metadata["chamber"]`.

    Raises `ChamberMetaMissingError` when absent and `pydantic.ValidationError`
    when invalid.
    """
    return ChamberMeta.model_validate(chamber_table(metadata))


__all__ = [
    "FORMAT_V01",
    "FORMAT_V02",
    "FORMAT_V03",
    "FORMAT_V04",
    "FORMAT_VERSION",
    "GYMNASIUM_ADAPTER",
    "INPUT_DIR",
    "INPUT_TASK_DIR",
    "SUPPORTED_FORMATS",
    "METADATA_KEY",
    "VERIFY_ASSET_MOUNT_ROOT",
    "V04_SCENE_CONFIG",
    "V04_VERIFY_ENTRY",
    "AgentSpec",
    "AgentTracksSpec",
    "AssetRef",
    "BuildSpec",
    "CaptureSpec",
    "ChamberMeta",
    "ChamberMetaMissingError",
    "ControlSpec",
    "DepsSpec",
    "EmbodimentSpec",
    "FormatV04Error",
    "InputRef",
    "JudgeSpec",
    "MediaSpec",
    "ObserveSpec",
    "PackRef",
    "ResourcesSpec",
    "SceneSpec",
    "SeedsSpec",
    "SourceSpec",
    "TrackSpec",
    "ValidationError",
    "VerifySpec",
    "WorldSpec",
    "chamber_table",
    "input_ref_from_path",
    "is_native_adapter_ref",
    "is_native_world_table",
    "normalize_v04",
    "parse_chamber_meta",
]
