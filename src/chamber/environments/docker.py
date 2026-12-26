"""`ChamberDockerEnvironment`: Harbor's `DockerEnvironment` plus Chamber wiring.

The production track. The task's rendered `environment/docker-compose.yaml`
already defines the `world` sidecar (see `chamber.format.build`), so this
subclass only:

* injects the task's Chamber runtime env (`CHAMBER_WORLD_PORT`,
  `CHAMBER_WORLD_URL`, `CHAMBER_ENGINE`, ...) into `main` and every exec,
* accepts `pinned_gpu_ids` (an `--ek` kwarg) and turns Harbor's "reserve N
  GPUs" compose override into a device-id reservation for exactly those GPUs.
  Without explicit ids, `start()` takes the trial's lease from
  `chamber.gpu`'s broker (published by `GpuSlotPlugin`) or acquires one from
  the active pool (released in `stop()`), and exports `CHAMBER_HOST_GPU`.
* delivers the per-trial record secret (`chamber.sdk.record`): the agent
  environment gives `CHAMBER_RECORD_SECRET` to the `world` service only (never `main`,
  never `docker compose exec -e` argv); the separate verifier gives the same secret to its
  `main`.
* injects the host-decided agent track (`track` `--ek`, set by `chamber run`)
  as `CHAMBER_TRACK` into the `world` service's env only.
* starts the `world` service in `/` with `PYTHONSAFEPATH=1` / `PYTHONNOUSERSITE=1`
  (`harden_world_service`), so files the agent plants (e.g. `/app/json.py`) are never
  importable by the world, and shares `/logs/artifacts` between `main` and `world`.
* checks every chamber/0.3 `build.inputs` entry against its `sha256` before the agent
  environment or the separate verifier starts (`check_task_inputs`). The read-only binds
  themselves (`/app/input/<name>` in both, `verify.assets` in the verifier only) are in the
  committed `environment/docker-compose.yaml` / `tests/docker-compose.yaml`.

All per-trial wiring (secret, track, world hardening, artifacts volume, GPU `device_ids`)
goes into ONE compose overlay per environment (`compose_overlay`), written mode 0600 by
`start()` and appended to Harbor's public `extra_docker_compose_paths`. Harbor passes it
to every `docker compose -f ...` after the task's compose file and before its own
startup-env / mounts overrides, which only touch `services.main`
(`harbor/environments/docker/docker.py::_docker_compose_paths`). Compose merges
`environment` by key and `volumes` by target, so nothing Harbor writes later can drop a
`world` setting; and an explicit `device_ids` reservation on `main` makes Harbor's
resources override skip its own `count` reservation ("explicit Compose GPU selection takes
precedence"). With Harbor's `auto_mounting`, `main`'s `/logs/artifacts` is Harbor's
bind (its mounts override wins by target), so the `world` service gets that same bind
instead of the shared named volume. `tests/unit/test_harbor_contract.py` pins all of this
against the installed Harbor. The committed compose files and every `engine_lock` stay
unchanged.

Usable through Harbor's import-path mechanism:
`chamber.environments.docker:ChamberDockerEnvironment`.
"""

import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

from harbor.environments.docker.docker import DockerEnvironment, DockerOptions

from chamber.environments.assets import verify_inputs
from chamber.environments.roles import Role, resolve_role
from chamber.format.build import (
    ARTIFACTS_DIR,
    WORLD_CWD,
    WORLD_PYTHON_ENV,
    load_runtime_spec,
    main_env,
)
from chamber.gpu.broker import EnvironmentGpuSlot, acquire_environment_slot
from chamber.gpu.demand import role_request
from chamber.gpu.pool import GpuRequest
from chamber.sdk.record import ensure_trial_secret, read_trial_secret
from chamber.spec.runtime_spec import RuntimeSpec
from chamber.spec.schema import ChamberMetaMissingError
from chamber.spec.wire import DEFAULT_TRACK, SECRET_ENV, TRACK_ENV

CHAMBER_ENV_TYPE = "chamber-docker"
MAIN_SERVICE = "main"
WORLD_SERVICE = "world"
ARTIFACTS_VOLUME = "chamber_artifacts"
OVERLAY_NAME = "docker-compose-chamber.json"
# Never set by a task's `[environment.env]`: Harbor would put them on `main`.
HOST_ONLY_ENV = (SECRET_ENV, TRACK_ENV)


class ChamberDockerOptions(DockerOptions):
    pinned_gpu_ids: list[int] | None = None
    gpu_admission_timeout_sec: float | None = None
    track: Literal["coding", "vlm", "policy", "oracle"] = DEFAULT_TRACK


def _task_spec(task_dir: Path) -> RuntimeSpec | None:
    try:
        spec, _lock = load_runtime_spec(task_dir)
    except ChamberMetaMissingError:
        return None
    return spec


def chamber_task_spec(environment_dir: Path) -> RuntimeSpec | None:
    """The `RuntimeSpec` when `environment_dir` is a Chamber task's agent environment."""
    resolved = resolve_role(environment_dir)
    if resolved.role != "agent" or not resolved.has_task_config:
        return None  # e.g. the separate verifier's tests/ image.
    return _task_spec(resolved.task_dir)


def check_task_inputs(environment_dir: Path) -> list[str]:
    """Verify the task's `build.inputs` bytes (agent env or separate verifier) before start.

    Returns the checked names; raises `InputIntegrityError` on a mismatch.
    """
    resolved = resolve_role(environment_dir)
    if resolved.role is None or not resolved.has_task_config:
        return []
    spec = _task_spec(resolved.task_dir)
    if spec is None or not spec.readonly_inputs:
        return []
    return verify_inputs(spec, resolved.task_dir)


def chamber_role(environment_dir: Path) -> Role | None:
    """`"agent"` / `"verifier"` for a Chamber world task's environment / tests dir, else None."""
    resolved = resolve_role(environment_dir)
    if resolved.role is None or not resolved.has_task_config:
        return None
    spec = _task_spec(resolved.task_dir)
    return resolved.role if spec is not None and spec.world is not None else None


def add_record_secret(compose: dict[str, Any], role: str | None, secret: str | None) -> dict:
    """Put `CHAMBER_RECORD_SECRET` on the service that must hold it, and nowhere else."""
    services = compose.setdefault("services", {})
    for service in services.values():
        env = service.get("environment")
        if isinstance(env, dict):
            env.pop(SECRET_ENV, None)
    if not secret or role is None:
        return compose
    target = "world" if role == "agent" else MAIN_SERVICE
    services.setdefault(target, {}).setdefault("environment", {})[SECRET_ENV] = secret
    return compose


def add_world_track(compose: dict[str, Any], role: str | None, track: str) -> dict[str, Any]:
    """`CHAMBER_TRACK` on the `world` service of an agent environment, never on `main`."""
    services = compose.setdefault("services", {})
    for service in services.values():
        env = service.get("environment")
        if isinstance(env, dict):
            env.pop(TRACK_ENV, None)
    if role == "agent":
        services.setdefault("world", {}).setdefault("environment", {})[TRACK_ENV] = track
    return compose


def _artifacts_bind(host_mounts: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    for mount in host_mounts:
        if str(mount.get("target", "")).rstrip("/") == ARTIFACTS_DIR:
            return dict(mount)
    return None


def share_artifacts_volume(
    compose: dict[str, Any],
    role: str | None,
    host_mounts: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Share `/logs/artifacts` between `main` and `world` via a compose-scoped volume.

    Docker's `volumes_from: [main]` only shares declared volumes, not plain directories in
    `main`'s rootfs; without a shared volume, `world` writes `episode_record.json` into its
    own layer and Harbor collects an empty `/logs/artifacts` from `main`.

    `host_mounts` are the mounts Harbor's own (later) override puts on `main`. When one
    targets `/logs/artifacts` (`auto_mounting`, or an explicit `mounts` entry), it wins on
    `main` by target, so `world` gets that same mount instead of the named volume.
    """
    if role != "agent":
        return compose
    services = compose.setdefault("services", {})
    bind = _artifacts_bind(host_mounts)
    if bind is not None:
        world = services.setdefault(WORLD_SERVICE, {})
        world["volumes"] = [*(world.get("volumes") or []), bind]
        return compose
    mount = f"{ARTIFACTS_VOLUME}:{ARTIFACTS_DIR}"
    for name in (MAIN_SERVICE, "world"):
        vols = list(services.setdefault(name, {}).get("volumes") or [])
        if not any(isinstance(v, str) and v.split(":")[1:2] == [ARTIFACTS_DIR] for v in vols):
            vols.append(mount)
        services[name]["volumes"] = vols
    compose.setdefault("volumes", {}).setdefault(ARTIFACTS_VOLUME, {})
    return compose


def harden_world_service(compose: dict[str, Any], role: str | None) -> dict[str, Any]:
    """The agent environment's `world` service starts in `/` with `PYTHONSAFEPATH=1`.

    Runtime override only (like the secret and the track): the committed, generated
    `environment/docker-compose.yaml` and every `engine_lock` stay unchanged.
    """
    if role != "agent":
        return compose
    world = compose.setdefault("services", {}).setdefault("world", {})
    world["working_dir"] = WORLD_CWD
    env = world.setdefault("environment", {})
    env |= WORLD_PYTHON_ENV
    if not env.get("PYTHONPATH"):
        env.pop("PYTHONPATH", None)
    return compose


def pin_gpu_devices(compose: dict[str, Any], gpu_ids: list[int]) -> dict[str, Any]:
    """Replace `count`-based NVIDIA reservations on `main` with explicit device ids."""
    main = compose.setdefault("services", {}).setdefault("main", {})
    reservations = (
        main.setdefault("deploy", {}).setdefault("resources", {}).setdefault("reservations", {})
    )
    devices = [d for d in reservations.get("devices", []) if d.get("driver") != "nvidia"]
    devices.append(
        {"driver": "nvidia", "device_ids": [str(i) for i in gpu_ids], "capabilities": ["gpu"]}
    )
    reservations["devices"] = devices
    return compose


class ChamberDockerEnvironment(DockerEnvironment):
    options_model = ChamberDockerOptions
    options: ChamberDockerOptions

    def __init__(self, environment_dir: Path, *args: Any, **kwargs: Any) -> None:
        self.runtime_spec = chamber_task_spec(environment_dir)
        persistent = dict(kwargs.get("persistent_env") or {})
        if self.runtime_spec is not None:
            # User-provided env wins over Chamber's defaults.
            persistent = {**main_env(self.runtime_spec), **persistent}
        persistent.setdefault("CHAMBER_SANDBOX", "docker")
        kwargs["persistent_env"] = persistent
        super().__init__(environment_dir, *args, **kwargs)
        self.pinned_gpu_ids: list[int] | None = self.options.pinned_gpu_ids
        self.gpu_slot: EnvironmentGpuSlot | None = None
        self.chamber_role = chamber_role(environment_dir)
        # Never in persistent env: that becomes `docker compose exec -e` argv for every exec.
        self._persistent_env.pop(SECRET_ENV, None)
        self._persistent_env.pop(TRACK_ENV, None)
        task_env = set(self.task_env_config.env or {})
        if self.chamber_role is not None and task_env & set(HOST_ONLY_ENV):
            raise ValueError(
                f"[environment.env] must not set {sorted(task_env & set(HOST_ONLY_ENV))}: "
                "Chamber delivers them to the world / verifier only"
            )
        self.compose_overlay_path: Path | None = None
        self._overlay_dir: Path | None = None

    # `type()` stays Harbor's "docker": DockerEnvironment keys GPU and SSH
    # support off it.

    @property
    def stamp(self) -> dict[str, Any]:
        return {
            "environment": CHAMBER_ENV_TYPE,
            "dev_only": False,
            "engine": self.runtime_spec.engine_id if self.runtime_spec else None,
            "pinned_gpu_ids": self.pinned_gpu_ids,
            "gpu_lease": self.gpu_slot.stamp() if self.gpu_slot else None,
        }

    @property
    def trial_name(self) -> str:
        return self.trial_paths.trial_dir.name

    def gpu_request(self) -> GpuRequest:
        resolved = resolve_role(self.environment_dir)
        return role_request(resolved.task_dir, resolved.role or "verifier", self._effective_gpus)

    async def start(self, force_build: bool) -> None:
        check_task_inputs(self.environment_dir)
        if self.pinned_gpu_ids is None and self.gpu_slot is None:
            request = self.gpu_request()
            if not request.empty:
                self.gpu_slot = await acquire_environment_slot(
                    self.trial_name, request, timeout_s=self.options.gpu_admission_timeout_sec
                )
        if self.gpu_slot is not None:
            self.pinned_gpu_ids = self.gpu_slot.gpu_ids
            self._persistent_env = {**self._persistent_env, **self.gpu_slot.env()}
        elif self.pinned_gpu_ids:
            self._persistent_env.setdefault(
                "CHAMBER_HOST_GPU", ",".join(str(i) for i in self.pinned_gpu_ids)
            )
        try:
            self.write_compose_overlay()
            await super().start(force_build)
        except BaseException:
            self._release_gpus()
            raise

    async def stop(self, delete: bool):
        try:
            return await super().stop(delete)
        finally:
            self._release_gpus()
            self.remove_compose_overlay()

    def record_secret(self) -> str | None:
        """The trial's record secret: created for the agent env, read by the verifier."""
        if self.chamber_role == "agent":
            return ensure_trial_secret(self.trial_paths.trial_dir)
        if self.chamber_role == "verifier":
            secret = read_trial_secret(self.trial_paths.trial_dir)
            if secret is None:
                self.logger.warning("no trial record secret; every record will grade 0")
            return secret
        return None

    def pinned_devices(self) -> list[int]:
        """The GPU ids `main` reserves explicitly (`[]`: leave Harbor's `count` reservation)."""
        gpus = self._effective_gpus
        if self.gpu_slot is not None:
            gpus = max(gpus, len(self.gpu_slot.gpu_ids))
        if gpus <= 0 or not self.pinned_gpu_ids:
            return []
        if len(self.pinned_gpu_ids) < gpus:
            raise ValueError(
                f"pinned_gpu_ids={self.pinned_gpu_ids} has fewer than the {gpus} GPU(s) "
                "the task requests"
            )
        return list(self.pinned_gpu_ids[:gpus])

    def compose_overlay(self) -> dict[str, Any]:
        """This environment's per-trial compose overlay (`{"services": {}}`: nothing to add).

        Agent: the `world` service gets the secret, the track, `/`-cwd + `PYTHONSAFEPATH`
        and the shared artifacts mount. Verifier: `main` gets the secret. Either: `main`
        reserves exactly the pinned GPU ids.
        """
        compose: dict[str, Any] = {"services": {}}
        role = self.chamber_role
        if role is not None:
            harden_world_service(compose, role)
            share_artifacts_volume(compose, role, getattr(self, "_host_mounts", ()))
            add_world_track(compose, role, self.options.track)
            add_record_secret(compose, role, self.record_secret())
        devices = self.pinned_devices()
        if devices:
            pin_gpu_devices(compose, devices)
        return compose

    def write_compose_overlay(self) -> Path | None:
        """Write `compose_overlay()` (0600, private dir) into `extra_docker_compose_paths`."""
        self.remove_compose_overlay()
        compose = self.compose_overlay()
        if not compose["services"]:
            return None
        self._overlay_dir = Path(tempfile.mkdtemp(prefix="chamber-compose-"))
        path = self._overlay_dir / OVERLAY_NAME
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump(compose, handle, indent=2)
        self.compose_overlay_path = path
        self.extra_docker_compose_paths.append(path)
        return path

    def remove_compose_overlay(self) -> None:
        if self.compose_overlay_path is not None:
            paths = self.extra_docker_compose_paths
            self.extra_docker_compose_paths = [p for p in paths if p != self.compose_overlay_path]
            self.compose_overlay_path = None
        if self._overlay_dir is not None:
            shutil.rmtree(self._overlay_dir, ignore_errors=True)
            self._overlay_dir = None

    def _release_gpus(self) -> None:
        if self.gpu_slot is not None:
            self.gpu_slot.release()


__all__ = [
    "ARTIFACTS_VOLUME",
    "CHAMBER_ENV_TYPE",
    "OVERLAY_NAME",
    "ChamberDockerEnvironment",
    "ChamberDockerOptions",
    "add_record_secret",
    "add_world_track",
    "chamber_role",
    "chamber_task_spec",
    "check_task_inputs",
    "harden_world_service",
    "pin_gpu_devices",
    "share_artifacts_volume",
]
