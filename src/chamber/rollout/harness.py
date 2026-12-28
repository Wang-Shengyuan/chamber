"""Track 1 of Chamber's VLM RL rollouts: an upstream coding harness on a warm world.

`harness="mini-swe-agent"` (physical coding / code-as-policy): the VLM is the policy of
an *unmodified, upstream* `mini-swe-agent` (declared by version, never vendored), which
writes and runs Python against the warm simulator the episode checked out, through the
episode's `WarmWorldBridge` and its `chamber_session` client. Every model call goes to the
episode's skycap trajectory route (`trajectory.base_url`), so the exact tokens, loss masks
and images of the whole agent loop are captured as in Track 2 (`harness="direct"`,
`run_skycap_episode`).

* `HarnessSpec` / `EphemeralHarnessInstall`: which harness (`mini-swe-agent==<version>`, or
  an explicit `harness_bin`) and where it lives. Nothing assumes a persistent shared disk:
  an explicit binary or a `mini` on `PATH` of the declared version is used as is;
  otherwise the harness is installed *once per job* (`uv venv` + `uv pip install`, `pip`
  fallback) into a job-scoped `tempfile.mkdtemp(prefix="chamber-harness-")` that `close()`
  deletes (or into `$CHAMBER_HARNESS_CACHE_DIR`, kept, only when the user sets it).
  Episodes 2..N reuse the installed binary: no per-episode install.
* `build_mini_swe_agent_config(...)`: the per-episode mini-swe-agent config, aligned with
  SkyRL's `mini_swe_agent_textbased.yaml` (`litellm_textbased`, a `</think>`-aware
  `action_regex`, `multimodal_regex`, `cost_limit: 0`), with physical-coding instructions
  introducing `chamber_session`. Written as JSON (valid YAML), so no YAML dependency.
* `run_mini_swe_agent_episode(...)`: one episode with strict isolation: the warm worker
  `reset(seed)`; a fresh empty workspace (also the agent's `HOME`, `TMPDIR` and `pip`
  target; deleted in `finally`); a fresh bridge with a fresh
  token (stopped in `finally`); a fresh harness process group (killed in `finally`, so no
  background script outlives its episode); the skycap route of the episode's own
  trajectory; then the tamper-proof `worker.verify()` once the harness exited (never the
  agent's stdout). A harness failure (non-zero exit, format errors, timeout) never breaks
  the warm world; only a world failure behind the bridge does.
* `run_build_episode(launch, request, ...)`: one episode of a `kind = "build"` task (3D /
  4D / CAD artifact building: no warm world). A fresh ephemeral workspace (deleted in
  `finally`) holds a fresh copy of the agent-visible inputs (`input/` plus the resolved
  store inputs; never `verify/` or `solution/`), the task's `world/` (if any), `task.md`
  and `mini_config.yaml`; the engine venv's `bin/` (`$CHAMBER_ENGINE_VENV_<SLUG>`, as in
  `chamber.rollout.launch`) goes first on `PATH` when configured. The same upstream
  mini-swe-agent (the same `EphemeralHarnessInstall`) runs against the same skycap /
  policy route; the input images open its first message with the same multimodal tags as
  a world's camera views. Once it exited, the deliverables are graded by
  `chamber.runtime.verify_runner` (the same `grade()` as every Harbor trial) in the engine
  interpreter, against a pristine copy of the inputs made after the agent is gone (never
  the agent's stdout).

Import-light: stdlib + `chamber.rollout` (no numpy, no torch, no Harbor, no SkyRL).
"""

import asyncio
import base64
import contextlib
import datetime as _dt
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chamber.rollout.action_spec import ActionSpec
from chamber.rollout.chamber_session import MULTIMODAL_TAG
from chamber.rollout.episode import (
    PLACEHOLDER_API_KEY,
    EpisodeConfig,
    EpisodeResult,
    apply_verdict,
)
from chamber.rollout.protocol import PolicyError, RolloutRequest, VerifyResult
from chamber.rollout.session_bridge import WarmWorldBridge, agent_options, install_client
from chamber.rollout.task_worker import verdict_from_rewards
from chamber.rollout.wire import WorkerCallError, WorkerCrashedError

HARNESS_NAME = "mini-swe-agent"
DEFAULT_HARNESS_VERSION = "2.4.6"
HARNESS_EXECUTABLE = "mini"
#: Set it to keep the installed harness across jobs (otherwise: a job-scoped temp dir).
CACHE_ENV = "CHAMBER_HARNESS_CACHE_DIR"
#: litellm's provider prefix for an OpenAI-compatible server (`HOSTED_VLLM_API_BASE`).
MODEL_PREFIX = "hosted_vllm/"
#: Model names that already carry a litellm route to an OpenAI-compatible server.
ROUTED_PREFIXES = (MODEL_PREFIX, "openai/", "litellm_proxy/")
SUBMIT_COMMAND = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
#: What older observations keep once their images are dropped from `EpisodeResult.messages`.
OMITTED_IMAGE_TEXT = "[image omitted]"
# Only locale, terminal, certificate and offline cache settings cross the boundary.
SAFE_HOST_ENV = frozenset(
    {
        "PATH",
        "LANG",
        "TERM",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "LC_ALL",
        "LC_CTYPE",
        "LC_TIME",
        "LC_MESSAGES",
        "LC_COLLATE",
        "LC_NUMERIC",
        "LC_MONETARY",
        "UV_CACHE_DIR",
        "UV_OFFLINE",
        "UV_LINK_MODE",
        "UV_NO_CACHE",
        "UV_PYTHON_DOWNLOADS",
    }
)


def _safe_host_env() -> dict[str, str]:
    return {k: os.environ[k] for k in SAFE_HOST_ENV if k in os.environ}


#: The tail of the harness log kept on the episode (for debugging).
LOG_TAIL_BYTES = 4000
#: Agent-visible input images that open a build episode (by suffix), at most this many.
IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
MAX_REFERENCE_IMAGES = 8
MAX_REFERENCE_IMAGE_BYTES = 8 << 20

# SkyRL's `mini_swe_agent_textbased.yaml`: the command counts only after the thinking
# closes, exactly one fenced command, and a bare closing fence. One deviation: litellm
# (mini-swe-agent's client) moves a reply's leading, closed `<think>...</think>` into
# `reasoning_content`, so the content mini-swe-agent parses then has no `</think>` at all;
# SkyRL's regex would make every such reply a format error. So a reply with no `<think>`
# left counts too, while an unclosed `<think>` (and a command inside the thinking, which
# litellm strips with it) stays a format error.
THINK_ACTION_REGEX = (
    r"^(?:(?:(?!</think>).)*</think>|(?!.*<think>))"
    r"(?:(?!```(?:mswea_bash_command|bash|sh)\b).)*"
    r"```(?:mswea_bash_command|bash|sh)\b[^\n]*\n((?:(?!```).)*?)\n```[ \t]*(?=\n|$)"
    r"(?!.*```(?:mswea_bash_command|bash|sh)\b)"
)
#: The same without the thinking requirement (non-thinking models).
PLAIN_ACTION_REGEX = (
    r"```(?:mswea_bash_command|bash|sh)\b[^\n]*\n((?:(?!```).)*?)\n```[ \t]*(?=\n|$)"
)
MULTIMODAL_REGEX = (
    r"(?s)<MSWEA_MULTIMODAL_CONTENT><CONTENT_TYPE>(.+?)</CONTENT_TYPE>"
    r"(.+?)</MSWEA_MULTIMODAL_CONTENT>"
)


class HarnessError(PolicyError):
    """The coding harness failed during installation, launch or execution."""


class HarnessFailure(Exception):
    """Public process diagnostics, without the agent log, messages or credentials."""

    error_kind = "infra_error"

    def __init__(self, message: str, episode: EpisodeResult, *, verified: bool = False):
        super().__init__(message)
        self.exit_code = episode.harness_exit_code
        self.stop_reason = episode.stop_reason
        self.verifier = None
        if verified:
            self.verifier = {
                "success": episode.success,
                "reward": episode.reward,
                "breakdown": episode.breakdown,
                "native_scores": episode.native_scores,
            }

    def diagnostics(self) -> dict[str, Any]:
        return {
            "error_kind": self.error_kind,
            "stop_reason": self.stop_reason,
            "exit_code": self.exit_code,
            **({"verifier": self.verifier} if self.verifier is not None else {}),
        }


class HarnessExitError(HarnessFailure, HarnessError):
    """The child exited unexpectedly, possibly after a verified submission."""


class HarnessModelError(HarnessFailure, PolicyError):
    """The host rejected or failed a model request."""


class HarnessCallbackTimeoutError(HarnessFailure, TimeoutError):
    """The model callback timed out before grading."""


# --------------------------------------------------------------------------- install


@dataclass(frozen=True)
class HarnessSpec:
    """The upstream harness by name and version (`harness_bin` pins a binary instead)."""

    name: str = HARNESS_NAME
    version: str = DEFAULT_HARNESS_VERSION
    bin: str | None = None
    executable: str = HARNESS_EXECUTABLE

    @property
    def requirement(self) -> str:
        return f"{self.name}=={self.version}"

    @classmethod
    def from_config(cls, cfg: EpisodeConfig) -> "HarnessSpec":
        return cls(version=cfg.harness_version, bin=cfg.harness_bin)


#: `installer(spec, root) -> harness binary`: installs `spec` under `root`.
Installer = Callable[[HarnessSpec, Path], Path]


def _run(argv: Sequence[str]) -> None:
    out = subprocess.run(list(argv), capture_output=True, text=True, timeout=900)
    if out.returncode != 0:
        raise HarnessError(f"{' '.join(argv)} failed ({out.returncode}): {out.stderr[-2000:]}")


def uv_installer(spec: HarnessSpec, root: Path) -> Path:
    """`uv venv` + `uv pip install <spec>` under `root` (`venv` + `pip` without uv)."""
    venv = root / "venv"
    python = venv / "bin" / "python"
    uv = shutil.which("uv")
    if uv is not None:
        try:
            _run([uv, "venv", "--quiet", "--python", sys.executable, str(venv)])
            _run([uv, "pip", "install", "--quiet", "--python", str(python), spec.requirement])
            return venv / "bin" / spec.executable
        except HarnessError:
            shutil.rmtree(venv, ignore_errors=True)
    try:
        _run([sys.executable, "-m", "venv", str(venv)])
        _run([str(python), "-m", "pip", "install", "--quiet", spec.requirement])
    except HarnessError:
        shutil.rmtree(venv, ignore_errors=True)  # No half-installed (cached) harness.
        raise
    return venv / "bin" / spec.executable


def installed_version(binary: str | Path, package: str = HARNESS_NAME) -> str | None:
    """The `package` version of a console script's interpreter (its shebang), if readable."""
    try:
        with open(binary, "rb") as fh:
            first = fh.readline().decode(errors="replace").strip()
    except OSError:
        return None
    if not first.startswith("#!"):
        return None
    interpreter = first[2:].strip().split()
    code = f"import importlib.metadata as m; print(m.version({package!r}))"
    try:
        out = subprocess.run([*interpreter, "-c", code], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


class EphemeralHarnessInstall:
    """The job's harness binary, resolved once (see the module docstring).

    `resolve()` / `await ensure()` return the binary; `close()` deletes a job-scoped
    install dir (never an explicit binary, a `PATH` one, nor `$CHAMBER_HARNESS_CACHE_DIR`).
    """

    def __init__(
        self,
        spec: HarnessSpec | None = None,
        *,
        cache_dir: str | Path | None = None,
        installer: Installer | None = None,
        use_path: bool = True,
    ) -> None:
        self.spec = spec or HarnessSpec()
        self.cache_dir = cache_dir if cache_dir is not None else os.environ.get(CACHE_ENV) or None
        self.installer = installer or uv_installer
        self.use_path = use_path
        self.root: Path | None = None
        self.owned = False
        self.bin: Path | None = None
        self.source: str | None = None
        self.install_sec = 0.0
        self.error: HarnessError | None = None
        self._lock = asyncio.Lock()

    def resolve(self) -> Path:
        """The harness binary: explicit, on `PATH` (declared version), cached or installed.

        A failure is final for the job (re-raised, never retried per episode)."""
        if self.bin is not None:
            return self.bin
        if self.error is not None:
            raise self.error
        try:
            return self._resolve()
        except HarnessError as exc:
            self.error = exc
            raise
        except Exception as exc:
            self.error = HarnessError(f"resolving {self.spec.requirement}: {exc}")
            raise self.error from exc

    def _resolve(self) -> Path:
        spec = self.spec
        if spec.bin:
            found = shutil.which(spec.bin) or (spec.bin if Path(spec.bin).is_file() else None)
            if found is None:
                raise HarnessError(f"harness_bin {spec.bin!r} not found")
            self.bin, self.source = Path(found).resolve(), "explicit"
            return self.bin
        found = shutil.which(spec.executable) if self.use_path else None
        if found and installed_version(found, spec.name) == spec.version:
            self.bin, self.source = Path(found), "path"
            return self.bin
        t = time.monotonic()
        if self.cache_dir:
            self.root = Path(self.cache_dir).expanduser() / f"{spec.name}-{spec.version}"
            self.root.mkdir(parents=True, exist_ok=True)
            cached = self.root / "venv" / "bin" / spec.executable
            if cached.is_file():
                self.bin, self.source = cached, "cached"
                return self.bin
        else:
            self.root = Path(tempfile.mkdtemp(prefix="chamber-harness-"))
            self.owned = True
        try:
            binary = Path(self.installer(spec, self.root))
        except BaseException:
            self.close()
            raise
        if not binary.is_file():
            self.close()
            raise HarnessError(f"installing {spec.requirement} produced no {binary}")
        self.install_sec = time.monotonic() - t
        self.bin, self.source = binary, "installed"
        return self.bin

    async def ensure(self) -> Path:
        """`resolve()` off the event loop, once even under concurrent episodes."""
        if self.bin is not None:
            return self.bin
        async with self._lock:
            if self.bin is None:
                await asyncio.to_thread(self.resolve)  # Raises the job's install error.
        assert self.bin is not None
        return self.bin

    def close(self) -> None:
        """Delete the job-scoped install dir (idempotent)."""
        if self.owned and self.root is not None:
            shutil.rmtree(self.root, ignore_errors=True)
        if self.owned:
            self.bin = None
        self.owned = False

    def __enter__(self) -> "EphemeralHarnessInstall":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------- config

SYSTEM_TEMPLATE = """\
You are a robot-programming agent. You control a robot in a physics simulator by writing \
and running Python code in a shell; the Python module `chamber_session` connects your code \
to the live simulator.

Your response must contain exactly ONE bash code block with ONE command (or commands \
connected with && or ||). Think first, then give your command after your thinking, as in:

THOUGHT: what you want to do and why.

```bash
your_command_here
```

Failure to follow these rules will cause your response to be rejected."""

INSTANCE_TEMPLATE = (
    """\
Robot task: {{task}}

{{initial_views}}The simulator is already running this task (see task.md). Drive it from Python:

```python
import chamber_session
s = chamber_session.connect()
s.state()          # dict: instruction, proprio, action_dim, action_low, action_high,
                   #       action_spec, observation_spec, step, max_steps, cameras, done
s.snapshot()       # state plus optional depth maps in meters, calibration and robot pose
s.render()         # prints the camera images: you see them in your next observation
                   # (PNGs are also saved under renders/)
s.step(action)     # one action: action_dim numbers in action_spec field order and bounds,
                   # or an action chunk: a list of such lists; returns the new state
s.reset()          # back to the initial state (same seed); clears the executed actions
s.save_trajectory(actions=None)   # SUBMIT: actions replayed from the initial state
                   # (default: the actions executed since the last reset); final
```

Recommended workflow:
1. Inspect the state and render the cameras.
2. Write a controller script (e.g. policy.py) that computes actions from the state and steps.
3. Run it, render, read the state; reset and refine until the task succeeds.
4. Submit with `python -c "import chamber_session as c; print(c.connect().save_trajectory())"`.
5. Finish with `"""
    + SUBMIT_COMMAND
    + """` alone. You cannot continue after it.

Rules:
1. Every response contains exactly one command in a ```bash block, after your thinking.
2. Every command runs in a new subshell; only files and the simulator keep state.
3. Your score comes only from the simulator's own check of your submitted trajectory;
   nothing you print changes it. The step budget is {{max_steps}} simulator steps.
"""
)

OBSERVATION_TEMPLATE = """\
{% if output.exception_info -%}
<exception>{{output.exception_info}}</exception>
{% endif -%}
<returncode>{{output.returncode}}</returncode>
{% if output.output | length < 10000 -%}
<output>
{{ output.output -}}
</output>
{%- elif '<MSWEA_MULTIMODAL_CONTENT>' in output.output -%}
<output>
{%- set start = '<MSWEA_MULTIMODAL_CONTENT><CONTENT_TYPE>image_url</CONTENT_TYPE>' -%}
{%- set end = '</MSWEA_MULTIMODAL_CONTENT>' -%}
{%- set budget = namespace(left=10000, truncated=false) -%}
{%- for part in output.output.split(start) -%}
  {%- if not loop.first and end in part -%}
    {%- set image, part = part.split(end, 1) -%}
    {{ start }}{{ image }}{{ end }}
  {%- endif -%}
  {{ part[:budget.left] }}
  {%- if part | length > budget.left -%}
    {%- set budget.truncated = true -%}
  {%- endif -%}
  {%- set budget.left = [0, budget.left - (part | length)] | max -%}
{%- endfor -%}
</output>
{% if budget.truncated %}<warning>Command text truncated. Print less.</warning>{% endif %}
{%- else -%}
<warning>
The output of your last command was too long. Print less (head, tail, grep, a file).
</warning>
<output_head>
{{ output.output[:5000] }}
</output_head>
<output_tail>
{{ output.output[-5000:] }}
</output_tail>
{%- endif -%}"""

FORMAT_ERROR_TEMPLATE = """\
{% if finish_reason is defined and finish_reason in ["length", "tool_calls"] -%}
Your previous response reached the output token limit before a complete action. Respond \
more concisely with exactly one action.
{%- else -%}
Format error:

<error>
{{error}}
</error>

Please always provide EXACTLY ONE action in triple backticks, found {{actions|length}} actions.
Finish your thinking first: the action must come after your thinking.

```bash
<action>
```
{%- endif %}"""

BUILD_SYSTEM_TEMPLATE = """\
You are a 3D / CAD programming agent. You build the requested artifacts by writing and \
running code in a shell; a separate verifier grades the files you leave in the output \
directory.

Your response must contain exactly ONE bash code block with ONE command (or commands \
connected with && or ||). Think first, then give your command after your thinking, as in:

THOUGHT: what you want to do and why.

```bash
your_command_here
```

Failure to follow these rules will cause your response to be rejected."""

BUILD_INSTANCE_TEMPLATE = (
    """\
Build task:

{{task}}

{{reference_images}}Paths in this episode (see task.md): the read-only inputs are in \
$CHAMBER_INPUT_DIR (./input, written /app/input above) and every deliverable goes into \
$CHAMBER_BUILD_OUTPUT_DIR (./output, written /app/output above). Deliverables: \
{{deliverables}}.

Recommended workflow:
1. Read the inputs and plan the artifacts.
2. Write the program(s), run them, inspect the outputs; refine until they are right.
3. Finish with `"""
    + SUBMIT_COMMAND
    + """` alone. You cannot continue after it.

Rules:
1. Every response contains exactly one command in a ```bash block, after your thinking.
2. Every command runs in a new subshell; only files keep state.
3. Your score comes only from the verifier's own checks of the deliverables in
   $CHAMBER_BUILD_OUTPUT_DIR; nothing you print changes it.
"""
)


def build_mini_swe_agent_config(
    cfg: EpisodeConfig,
    *,
    model: str,
    workspace: Path,
    max_steps: int | None = None,
    cache_salt: str | None = None,
    action_regex: str = THINK_ACTION_REGEX,
    initial_views: Sequence[Mapping[str, Any]] = (),
    kind: str = "world",
    reference_images: Sequence[Mapping[str, Any]] = (),
    deliverables: Sequence[str] = (),
) -> dict[str, Any]:
    """One episode's mini-swe-agent config (a complete config: mini runs it alone).

    `kind="build"` uses the build templates: `reference_images` (`reference_images()`)
    open the first message exactly like a world's `initial_views`, and `deliverables` are
    listed.

    `initial_views` (the bridge's `render()` images at reset) go into the first user
    message as multimodal tags, so the VLM sees the scene from its first call on and every
    captured model call carries images (a VLM GRPO batch can't train an image-less sample
    of a VLM: SkyRL's FSDP forward fails on an empty `image_grid_thw`). They are in the
    config file, not in `--task` (argv), whose single-argument limit a PNG would exceed.

    The model route and key are not in it: they come from the episode's environment
    (`HOSTED_VLLM_API_BASE` / `HOSTED_VLLM_API_KEY`, ...)."""
    model_kwargs: dict[str, Any] = {
        "drop_params": True,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "timeout": cfg.request_timeout_s,
    }
    if cache_salt is not None:
        model_kwargs["extra_body"] = {"cache_salt": cache_salt}
    if kind == "build":
        system = BUILD_SYSTEM_TEMPLATE
        instance = BUILD_INSTANCE_TEMPLATE.replace(
            "{{reference_images}}", reference_images_text(reference_images)
        ).replace("{{deliverables}}", ", ".join(deliverables) or "see the task")
    else:
        system = SYSTEM_TEMPLATE
        instance = INSTANCE_TEMPLATE.replace("{{max_steps}}", str(max_steps or "limited")).replace(
            "{{initial_views}}", initial_views_text(initial_views)
        )
    return {
        "agent": {
            "system_template": system,
            "instance_template": instance,
            "step_limit": cfg.max_turns,
            "cost_limit": 0,
            "mode": "yolo",
            "confirm_exit": False,
        },
        "environment": {
            "environment_class": "local",
            "cwd": str(workspace),
            "timeout": int(cfg.harness_command_timeout_s),
            "env": {
                "PAGER": "cat",
                "MANPAGER": "cat",
                "LESS": "-R",
                "PIP_PROGRESS_BAR": "off",
                "TQDM_DISABLE": "1",
            },
        },
        "model": {
            "model_class": "litellm_textbased",
            "model_name": litellm_model(model),
            "cost_tracking": "ignore_errors",
            "action_regex": action_regex,
            "multimodal_regex": MULTIMODAL_REGEX,
            "observation_template": OBSERVATION_TEMPLATE,
            "format_error_template": FORMAT_ERROR_TEMPLATE,
            "model_kwargs": model_kwargs,
        },
    }


def opening_images_text(heading: str, images: Sequence[Mapping[str, Any]]) -> str:
    """An opening-message image block: `heading`, then a label line and a multimodal tag
    (`chamber_session.MULTIMODAL_TAG`, what mini-swe-agent's `multimodal_regex` expands)
    per image (`{"label", "path", "data_url"}`). Empty without images."""
    if not images:
        return ""
    lines = [heading]
    for image in images:
        lines.append(f"[{image['label']}] {image['path']}")
        lines.append(MULTIMODAL_TAG.format(url=image["data_url"]))
    return "\n".join(lines) + "\n\n"


def initial_views_text(images: Sequence[Mapping[str, Any]]) -> str:
    """The world instance message's camera block (the bridge's `render()` images)."""
    return opening_images_text(
        "The cameras now (step 0; saved under renders/):",
        [
            {
                "label": f"{image['camera']} @ step 0",
                "path": image["path"],
                "data_url": "data:image/png;base64," + image["png_base64"],
            }
            for image in images
        ],
    )


def reference_images(
    input_dir: Path, *, limit: int = MAX_REFERENCE_IMAGES, rel_root: str = "input"
) -> list[dict[str, str]]:
    """The agent-visible images under a build episode's `input_dir`, sorted by path.

    Only `IMAGE_MEDIA_TYPES` suffixes, regular files (no symlinks) of at most
    `MAX_REFERENCE_IMAGE_BYTES`, at most `limit`. `input_dir` is the episode's own copy
    of the task inputs, so nothing under `verify/` or `solution/` can be among them."""
    if not input_dir.is_dir():
        return []
    found = sorted(
        (p for p in input_dir.rglob("*") if p.suffix.lower() in IMAGE_MEDIA_TYPES),
        key=lambda p: p.relative_to(input_dir).as_posix(),
    )
    out: list[dict[str, str]] = []
    for path in found:
        if len(out) >= limit:
            break
        if path.is_symlink() or not path.is_file():
            continue
        if path.stat().st_size > MAX_REFERENCE_IMAGE_BYTES:
            continue
        rel = path.relative_to(input_dir).as_posix()
        mime = IMAGE_MEDIA_TYPES[path.suffix.lower()]
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        out.append(
            {"label": rel, "path": f"{rel_root}/{rel}", "data_url": f"data:{mime};base64,{data}"}
        )
    return out


def reference_images_text(images: Sequence[Mapping[str, Any]]) -> str:
    """The build instance message's reference-image block (`reference_images()`)."""
    return opening_images_text("Reference images (read-only task inputs):", images)


def task_text(summary: Mapping[str, Any]) -> str:
    """The task statement (`-t`) and `task.md` of an episode, from the bridge's state."""
    return (
        f"{summary['instruction']}\n\n"
        f"Action space: {ActionSpec.from_info(summary).prompt()}. "
        f"Cameras: {', '.join(summary.get('cameras') or []) or 'none'}. "
        f"Step budget: {summary.get('max_steps') or 'limited'} simulator steps."
    )


# --------------------------------------------------------------------------- episode


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.UTC)


def harness_env(
    *, base_url: str, api_key: str, workspace: Path, bridge_env: Mapping[str, str]
) -> dict[str, str]:
    """Allowlisted settings and this episode's own model and world routes.

    Home, temp dir and `pip install` target are the episode's workspace, so what the agent
    writes there dies with the episode, and its installs never touch the trainer's env."""
    env = _safe_host_env()
    python_dir = str(Path(sys.executable).parent)
    pylib = workspace / ".pylib"
    env.update(
        {
            "OPENAI_BASE_URL": base_url,
            "OPENAI_API_BASE": base_url,
            "OPENAI_API_KEY": api_key,
            "MSWEA_API_KEY": api_key,
            "HOSTED_VLLM_API_BASE": base_url,
            "HOSTED_VLLM_API_KEY": api_key,
            "PYTHONPATH": str(workspace) + os.pathsep + str(pylib),
            "PYTHONNOUSERSITE": "1",
            "PIP_TARGET": str(pylib),
            "HOME": str(workspace),
            "TMPDIR": str(workspace / ".tmp"),
            # The agent's `python` is the trainer's interpreter (chamber_session is stdlib).
            "PATH": python_dir + os.pathsep + env.get("PATH", os.defpath),
            # mini-swe-agent: no wizard, no user-level config or .env, no cost lookups.
            "MSWEA_CONFIGURED": "true",
            "MSWEA_SILENT_STARTUP": "1",
            "MSWEA_GLOBAL_CONFIG_DIR": str(workspace / ".mswea"),
            "MSWEA_COST_TRACKING": "ignore_errors",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            **{
                k: bridge_env[k]
                for k in ("CHAMBER_SESSION_URL", "CHAMBER_SESSION_TOKEN")
                if k in bridge_env
            },
        }
    )
    return env


def litellm_model(model: str) -> str:
    """The harness' litellm model: `hosted_vllm/<served name>` (`HOSTED_VLLM_API_BASE`).

    A served name with an org (`Qwen/Qwen3.5-2B`) is not a litellm route ("Qwen" is no
    provider), so only an explicit OpenAI-compatible route is kept as is."""
    return model if model.startswith(ROUTED_PREFIXES) else MODEL_PREFIX + model


def mini_argv(binary: Path, *, workspace: Path, model: str, task: str) -> list[str]:
    return [
        str(binary),
        "--yolo",
        "--exit-immediately",
        "--cost-limit",
        "0",
        "--config",
        str(workspace / "mini_config.yaml"),
        "--model",
        litellm_model(model),
        "--task",
        task,
        "--output",
        str(workspace / ".mswea" / "trajectory.json"),
    ]


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)


def _strip_images(content: Any) -> Any:
    if not isinstance(content, list):
        return content
    return [
        {"type": "text", "text": OMITTED_IMAGE_TEXT}
        if isinstance(p, Mapping) and p.get("type") == "image_url"
        else p
        for p in content
    ]


def read_trajectory(path: Path, episode: EpisodeResult) -> None:
    """Model calls (`turns`), replies and format errors from mini-swe-agent's trajectory."""
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return
    messages = data.get("messages") if isinstance(data, Mapping) else None
    if not isinstance(messages, list):
        return
    for m in messages:
        if not isinstance(m, Mapping):
            continue
        extra = m.get("extra") if isinstance(m.get("extra"), Mapping) else {}
        if m.get("role") == "assistant":
            episode.turns += 1
            if isinstance(m.get("content"), str):
                episode.texts.append(m["content"])
        if extra.get("interrupt_type") == "FormatError":
            # A malformed reply is no assistant message, only this user message carrying
            # it (`model_response`): still a model call.
            episode.turns += 1
            episode.format_errors += 1
            if isinstance(extra.get("model_response"), str):
                episode.texts.append(extra["model_response"])
        if episode.stop_reason == "complete" and (
            extra.get("interrupt_type") == "RepeatedFormatError"
            or (m.get("role") != "assistant" and m.get("content") == "RepeatedFormatError")
        ):
            episode.stop_reason = "repeated_format_error"
        episode.messages.append({"role": m.get("role"), "content": _strip_images(m.get("content"))})


class HarnessStart:
    """One launch permit. The gateway releases it before awaiting inference."""

    def __init__(self, semaphore=None):
        self.semaphore = semaphore
        self.started = None

    async def spawn(self, episode, *argv, direct=False, **kwargs):
        begin = time.monotonic()
        if self.semaphore is not None:
            await self.semaphore.acquire()
        self.started = time.monotonic()
        try:
            if episode.timings_ms is None:
                episode.timings_ms = {}
            self.timings = episode.timings_ms
            launched = self.started
            self.timings["harness_start_wait_ms"] = (launched - begin) * 1000
            process = await asyncio.create_subprocess_exec(*argv, **kwargs)
            self.timings["harness_launch_ms"] = (time.monotonic() - launched) * 1000
            if direct:  # Direct-to-provider binaries have no observable HTTP boundary.
                self.release()
            return process
        except BaseException:
            self.release()
            raise

    def release(self, *, first_request=False):
        if self.started is not None:
            if first_request:
                self.timings["harness_first_req_ms"] = (time.monotonic() - self.started) * 1000
            self.started = None
            if self.semaphore is not None:
                self.semaphore.release()


async def _run_harness(
    binary: Path,
    *,
    workspace: Path,
    env: Mapping[str, str],
    model: str,
    task: str,
    cfg: EpisodeConfig,
    episode: EpisodeResult,
    start_limiter=None,
) -> float:
    """Run mini in its own process group until it exits (or `episode_timeout_s`).

    Reads its trajectory and log tail into `episode`; whatever it left running is killed
    (also on cancellation). Returns the harness wall time."""
    # The harness is a local process even when its world is containerized.
    # Guard common accidental host-wide commands. PATH is not a sandbox.
    if cfg.guard_host_processes:
        guard = workspace / ".mswea" / "guard"
        guard.mkdir()
        blocker = shutil.which("false", path=os.defpath)
        if blocker is None:
            raise HarnessError("host process guard requires the false executable")
        for tool in ("pkill", "killall", "pgrep"):
            (guard / tool).symlink_to(blocker)
        env = {**env, "PATH": f"{guard}{os.pathsep}{env['PATH']}"}
    log_path = workspace / ".mswea" / "harness.log"
    proc: asyncio.subprocess.Process | None = None
    t = time.monotonic()
    try:
        with open(log_path, "wb") as log:
            try:
                proc = await HarnessStart(start_limiter).spawn(
                    episode,
                    *mini_argv(binary, workspace=workspace, model=model, task=task),
                    direct=True,
                    cwd=workspace,
                    env=dict(env),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=log,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                )
            except OSError as exc:
                raise HarnessError(f"could not start {binary}: {exc}") from exc
            try:
                episode.harness_exit_code = await asyncio.wait_for(
                    proc.wait(), cfg.episode_timeout_s
                )
            except TimeoutError:
                episode.stop_reason = "agent_timeout"
                _kill_group(proc)
                await proc.wait()
        harness_sec = time.monotonic() - t
        _kill_group(proc)  # Whatever the agent left running dies with its episode.
        episode.harness_log = log_path.read_bytes()[-LOG_TAIL_BYTES:].decode(errors="replace")
        read_trajectory(workspace / ".mswea" / "trajectory.json", episode)
        return harness_sec
    finally:
        if proc is not None and proc.returncode is None:
            _kill_group(proc)
            with contextlib.suppress(BaseException):
                await asyncio.shield(proc.wait())


async def run_mini_swe_agent_episode(
    worker: Any,
    request: RolloutRequest,
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    cfg: EpisodeConfig | None = None,
    harness_install: EphemeralHarnessInstall,
    cache_salt: str | None = None,
    start_limiter=None,
) -> EpisodeResult:
    """One physical-coding episode on a checked-out warm `worker` (module docstring).

    Raises `WorkerCrashedError` when the world failed (a failed `reset`, a crash behind the
    bridge), `HarnessError` when the harness can't run (the world is intact), and lets
    cancellation through (after killing the harness and deleting the workspace)."""
    cfg = cfg or EpisodeConfig(harness="mini-swe-agent")
    binary = await harness_install.ensure()
    episode = EpisodeResult(started_at=_now())
    api_key = api_key or PLACEHOLDER_API_KEY

    t = time.monotonic()
    try:
        obs = await worker.reset(request.seed, agent_options(request.physical_options))
    except WorkerCallError as exc:
        raise WorkerCrashedError(f"reset failed: {exc}") from exc
    episode.reset_sec = time.monotonic() - t
    episode.reset_done_at = _now()

    try:
        workspace = Path(tempfile.mkdtemp(prefix="chamber-episode-")).resolve()
    except OSError as exc:
        raise HarnessError(f"no episode workspace: {exc}") from exc
    episode.workspace = str(workspace)
    bridge = WarmWorldBridge(
        worker,
        seed=request.seed,
        observation=obs,
        workspace=workspace,
        options=agent_options(request.physical_options),
        call_timeout_s=max(cfg.request_timeout_s, 600.0),
    )
    harness_sec = 0.0
    try:
        summary = bridge.summary()
        task = task_text(summary)
        try:
            (workspace / ".mswea").mkdir()
            (workspace / ".tmp").mkdir()
            install_client(workspace)
            (workspace / "task.md").write_text(f"# Task\n\n{task}\n")
            views = await asyncio.to_thread(bridge.render)
            config = build_mini_swe_agent_config(
                cfg,
                model=model,
                workspace=workspace,
                max_steps=summary.get("max_steps"),
                cache_salt=cache_salt,
                initial_views=views.get("images", []),
            )
            (workspace / "mini_config.yaml").write_text(json.dumps(config, indent=2))
        except OSError as exc:
            raise HarnessError(f"could not prepare the episode workspace: {exc}") from exc
        bridge.start()
        env = harness_env(
            base_url=base_url, api_key=api_key, workspace=workspace, bridge_env=bridge.env()
        )
        harness_sec = await _run_harness(
            binary,
            workspace=workspace,
            env=env,
            model=model,
            task=task,
            cfg=cfg,
            episode=episode,
            start_limiter=start_limiter,
        )
    finally:
        await bridge.stop()
        shutil.rmtree(workspace, ignore_errors=True)
    episode.agent_done_at = _now()

    if isinstance(bridge.crash, WorkerCallError):
        raise bridge.crash
    if bridge.crash is not None:
        raise WorkerCrashedError(f"the world crashed behind the bridge: {bridge.crash}")
    stats = bridge.stats
    episode.sim_steps = stats.sim_steps
    episode.sim_step_sec = stats.sim_step_sec
    episode.rejected_actions = stats.rejected_actions
    episode.policy_sec = max(0.0, harness_sec - stats.sim_step_sec)
    episode.submitted = bridge.submitted is not None
    t = time.monotonic()
    await bridge.ensure_submitted_state()
    episode.reset_info = bridge.reset_info
    verdict = await worker.verify()
    episode.verify_sec = time.monotonic() - t
    episode.finished_at = _now()
    apply_verdict(episode, verdict, cfg)
    return episode


# --------------------------------------------------------------------------- build episode

VERIFY_MODULE = "chamber.runtime.verify_runner"


def populate_inputs(launch: Any, dest: Path) -> Path:
    """A fresh copy of a build task's agent-visible inputs at `dest` (`/app/input`'s layout).

    The task's `input/` dir, then every `build.inputs` entry at its mount name (store
    inputs this host lacks are skipped). Never `verify/` or `solution/`."""
    dest.mkdir(parents=True, exist_ok=True)
    if launch.input_dir is not None and Path(launch.input_dir).is_dir():
        shutil.copytree(launch.input_dir, dest, dirs_exist_ok=True)
    for name, src in launch.inputs:
        if src is None or not Path(src).exists():
            continue
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if Path(src).is_dir():
            shutil.copytree(src, target, dirs_exist_ok=True)
        else:
            shutil.copy2(src, target)
    return dest


def build_task_text(launch: Any) -> str:
    """A build episode's task statement (`-t` and `task.md`): the task's instruction."""
    text = launch.instruction or f"Build the deliverables: {', '.join(launch.deliverables)}."
    missing = [name for name, path in launch.inputs if path is None]
    if missing:
        text += f"\n\n(Inputs not available on this host: {', '.join(missing)}.)"
    return text


def build_agent_env(launch: Any, workspace: Path) -> dict[str, str]:
    """The lowered build env, at the episode's own `input/`, `output/` and `world/` dirs."""
    env = {
        "CHAMBER_ENGINE": launch.engine_id,
        "CHAMBER_KIND": "build",
        **launch.build_env(output_dir=workspace / "output", input_dir=workspace / "input"),
    }
    if (workspace / "world").is_dir():
        env["CHAMBER_TASK_WORLD_DIR"] = str(workspace / "world")
    return env


async def grade_build(
    launch: Any, output_dir: Path, *, timeout_s: float | None = None
) -> VerifyResult:
    """Grade a finished build episode's deliverables with `chamber.runtime.verify_runner`.

    Runs `python -m chamber.runtime.verify_runner` (the same `grade()` as every Harbor
    trial) in the engine interpreter (`chamber.rollout.launch.engine_python`), in a fresh
    grading dir made only now that the agent is gone: a copy of the deliverables, a
    pristine copy of the inputs and the verifier dir. Require a clean exit, a valid
    verifier status and complete, finite rewards."""
    from chamber.rollout.launch import chamber_pythonpath, engine_python

    root = Path(tempfile.mkdtemp(prefix="chamber-grade-")).resolve()
    try:
        output = root / "output"
        if output_dir.is_dir():
            shutil.copytree(output_dir, output, symlinks=True)
        else:
            output.mkdir()
        inputs = populate_inputs(launch, root / "input")
        reward_path = root / "verifier" / "reward.json"
        reward_path.parent.mkdir()
        (root / "artifacts").mkdir()
        env = _safe_host_env()
        artifacts = root / "artifacts"
        env |= launch.verify_env(artifacts, reward_path, output_dir=output, input_dir=inputs)
        env |= {
            "PYTHONPATH": chamber_pythonpath(),
            "PYTHONSAFEPATH": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
        }
        python = engine_python(launch.venv_name) if launch.profile is not None else sys.executable
        proc = await asyncio.create_subprocess_exec(
            python,
            "-m",
            VERIFY_MODULE,
            cwd=root / "verifier",
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            timeout = launch.verify_timeout_s if timeout_s is None else timeout_s
            code = await asyncio.wait_for(proc.wait(), timeout)
        except TimeoutError:
            return VerifyResult.invalid("VerifierTimeoutError", launch.reward_keys)
        finally:
            if proc.returncode is None:
                _kill_group(proc)
                with contextlib.suppress(BaseException):
                    await asyncio.shield(proc.wait())
        if code != 0:
            return VerifyResult.invalid("VerifierExitError", launch.reward_keys)
        try:
            raw = json.loads(reward_path.read_text())
            details = json.loads((reward_path.parent / "details.json").read_text())
        except ValueError as exc:
            return VerifyResult.invalid(type(exc).__name__, launch.reward_keys)
        if (
            not isinstance(details, dict)
            or details.get("status") != "ok"
            or details.get("reward_valid") is not True
        ):
            error = details.get("error_type") if isinstance(details, dict) else None
            return VerifyResult.invalid(error or "InvalidRewardError", launch.reward_keys)
        verdict = verdict_from_rewards(raw, launch.reward_keys)
        verdict.trainable &= details.get("trainable") is True
        return verdict
    except OSError as exc:
        return VerifyResult.invalid(type(exc).__name__, launch.reward_keys)
    finally:
        shutil.rmtree(root, ignore_errors=True)


async def run_build_episode(
    launch: Any,
    request: RolloutRequest,
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    cfg: EpisodeConfig | None = None,
    harness_install: EphemeralHarnessInstall,
    cache_salt: str | None = None,
) -> EpisodeResult:
    """One build-task episode: mini-swe-agent in a fresh workspace, then `grade_build`.

    `launch` is the task's `load_task_launch(...)` (`kind == "build"`). Raises
    `HarnessError` when the harness can't run; cancellation kills the harness and deletes
    the workspace."""
    if launch.kind != "build":
        raise ValueError(f"{launch.task_dir}: run_build_episode needs a build task")
    cfg = cfg or EpisodeConfig(harness="mini-swe-agent")
    binary = await harness_install.ensure()
    episode = EpisodeResult(started_at=_now())
    api_key = api_key or PLACEHOLDER_API_KEY
    try:
        workspace = Path(tempfile.mkdtemp(prefix="chamber-episode-")).resolve()
    except OSError as exc:
        raise HarnessError(f"no episode workspace: {exc}") from exc
    episode.workspace = str(workspace)
    harness_sec = 0.0
    try:
        t = time.monotonic()
        task = build_task_text(launch)
        try:
            (workspace / ".mswea").mkdir()
            (workspace / ".tmp").mkdir()
            (workspace / "output").mkdir()
            populate_inputs(launch, workspace / "input")
            if Path(launch.world_dir).is_dir():
                shutil.copytree(launch.world_dir, workspace / "world")
            (workspace / "task.md").write_text(f"# Task\n\n{task}\n")
            images = reference_images(workspace / "input")
            config = build_mini_swe_agent_config(
                cfg,
                model=model,
                workspace=workspace,
                cache_salt=cache_salt,
                kind="build",
                reference_images=images,
                deliverables=launch.deliverables,
            )
            (workspace / "mini_config.yaml").write_text(json.dumps(config, indent=2))
        except OSError as exc:
            raise HarnessError(f"could not prepare the episode workspace: {exc}") from exc
        episode.reset_sec = time.monotonic() - t
        episode.reset_done_at = _now()
        env = harness_env(
            base_url=base_url,
            api_key=api_key,
            workspace=workspace,
            bridge_env={},
        )
        env.update(build_agent_env(launch, workspace))
        from chamber.rollout.launch import engine_bin_dir

        engine_bin = engine_bin_dir(launch.venv_name) if launch.profile is not None else None
        if engine_bin is not None:
            env["PATH"] = str(engine_bin) + os.pathsep + env["PATH"]
        harness_sec = await _run_harness(
            binary, workspace=workspace, env=env, model=model, task=task, cfg=cfg, episode=episode
        )
        episode.agent_done_at = _now()
        episode.policy_sec = harness_sec
        output = workspace / "output"
        episode.submitted = bool(launch.deliverables) and all(
            (output / name).is_file() for name in launch.deliverables
        )
        t = time.monotonic()
        verdict = await grade_build(launch, output)
        episode.verify_sec = time.monotonic() - t
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    episode.finished_at = _now()
    apply_verdict(episode, verdict, cfg)
    return episode


__all__ = [
    "BUILD_INSTANCE_TEMPLATE",
    "BUILD_SYSTEM_TEMPLATE",
    "CACHE_ENV",
    "EphemeralHarnessInstall",
    "HarnessError",
    "HarnessSpec",
    "build_agent_env",
    "build_mini_swe_agent_config",
    "build_task_text",
    "grade_build",
    "harness_env",
    "initial_views_text",
    "installed_version",
    "mini_argv",
    "opening_images_text",
    "populate_inputs",
    "reference_images",
    "reference_images_text",
    "run_build_episode",
    "run_mini_swe_agent_episode",
    "task_text",
    "uv_installer",
    "verdict_from_rewards",
]
