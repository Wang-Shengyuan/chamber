"""Host-side resolution of a task's read-only scene assets (`RuntimeSpec.readonly_assets`).

Task configs never name host paths. Every asset mounts at its standard in-sandbox path
(`/opt/chamber/assets/<name>/<version>`); only the host decides where the bytes live:

* `source = "task"`: `<task dir>/<host_path>` (shipped with the task).
* `source = "store"` (chamber/0.3) or `"pack"` (chamber/0.1-0.2): the host's asset store,
  resolved by `chamber.assets.store_path` (the one resolver): `$CHAMBER_ASSET_<NAME>` (one
  asset, e.g. `CHAMBER_ASSET_SCENE_REPO`), else `$CHAMBER_ASSETS_DIR/<name>/<version>`,
  else the `chamber assets pull` cache `~/.cache/chamber/assets/<name>/<version>`.

Backends bind the result read-only (bwrap stages sources under untraversable dirs such as
`/root` root-side, `staging.py`; nothing is copied or chmod-ed).

The chamber/0.3 multimodal primitives resolve the same way:

* `RuntimeSpec.readonly_inputs` (`build.inputs`): task-local under the task's `input/` dir,
  or store-backed by `name` + `version`. `stage_inputs` copies them into one host-owned
  dir (bound read-only at `/app/input`) and checks every declared `sha256` on the way, so
  a tampered task dir or store fails the trial before the sandbox starts.
* `RuntimeSpec.verifier_assets` (`verify.assets`): `verify_asset_mounts`, verifier only.
"""

import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from chamber.assets import store_path
from chamber.format.runtime_spec import (
    ASSET_ENV_PREFIX,
    ASSETS_DIR_ENV,
    ResolvedAsset,
    ResolvedInput,
    RuntimeSpec,
    asset_env_var,
)
from chamber.spec.digest import path_digest


class AssetResolutionError(FileNotFoundError):
    """A declared asset has no host source on this machine."""


@dataclass(frozen=True)
class AssetMount:
    name: str
    source: Path  # Host path.
    target: str  # In-sandbox mount path.


def asset_host_path(
    asset: ResolvedAsset | ResolvedInput,
    task_dir: Path,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Where `asset`'s bytes live on this host (must exist)."""
    env = os.environ if environ is None else environ
    if asset.source == "task":
        if asset.host_path is None:
            raise AssetResolutionError(f"task asset {asset.name!r} has no path")
        root = Path(task_dir).resolve()
        path = (root / asset.host_path).resolve()
        if not path.is_relative_to(root):
            raise AssetResolutionError(f"task asset {asset.name!r} escapes the task dir")
        if not path.exists():
            raise AssetResolutionError(f"task asset {asset.name!r}: {path} does not exist")
        return path
    path = store_path(asset.name, asset.version, env)
    if not path.is_absolute():
        raise AssetResolutionError(f"asset {asset.name!r}: {path} must be an absolute path")
    if not path.exists():
        raise AssetResolutionError(
            f"asset {asset.name}@{asset.version}: {path} does not exist (set "
            f"${asset_env_var(asset.name)}, or ${ASSETS_DIR_ENV} holding "
            f"{asset.name}/{asset.version}/, or run `chamber assets pull`)"
        )
    return path


def asset_mounts(
    spec: RuntimeSpec, task_dir: Path, environ: Mapping[str, str] | None = None
) -> list[AssetMount]:
    """Every read-only asset of `spec` with its host source and in-sandbox target."""
    return _mounts(spec.readonly_assets, task_dir, environ)


def verify_asset_mounts(
    spec: RuntimeSpec, task_dir: Path, environ: Mapping[str, str] | None = None
) -> list[AssetMount]:
    """The separate verifier's offline weights (`verify.assets`), read-only."""
    return _mounts(spec.verifier_assets, task_dir, environ)


def input_mounts(
    spec: RuntimeSpec, task_dir: Path, environ: Mapping[str, str] | None = None
) -> list[AssetMount]:
    """Every `build.inputs` entry with its host source and `/app/input/<name>` target."""
    return _mounts(spec.readonly_inputs, task_dir, environ)


def _mounts(
    refs: Sequence[ResolvedAsset | ResolvedInput],
    task_dir: Path,
    environ: Mapping[str, str] | None,
) -> list[AssetMount]:
    mounts = []
    for ref in refs:
        target = str(PurePosixPath(ref.mount_path))
        if not target.startswith("/"):
            raise AssetResolutionError(f"asset {ref.name!r} mount {target!r} is not absolute")
        mounts.append(AssetMount(ref.name, asset_host_path(ref, task_dir, environ), target))
    return mounts


class InputIntegrityError(AssetResolutionError):
    """A task input's bytes do not match its declared `sha256`."""


def verify_inputs(
    spec: RuntimeSpec,
    task_dir: Path,
    environ: Mapping[str, str] | None = None,
    *,
    require_store: bool = False,
) -> list[str]:
    """Check every resolvable input against its declared sha256 (in place, no copy).

    For backends that bind the task's bytes directly (Docker compose). Store-backed inputs
    the host does not expose by path (e.g. a pre-created named volume) are skipped unless
    `require_store`. Returns the checked names.
    """
    checked = []
    for ref in spec.readonly_inputs:
        try:
            source = asset_host_path(ref, task_dir, environ)
        except AssetResolutionError:
            if ref.source == "task" or require_store:
                raise
            continue
        if source.is_symlink():
            raise InputIntegrityError(f"input {ref.name!r}: {source} is a symlink")
        digest = path_digest(source)
        if digest != ref.sha256:
            raise InputIntegrityError(
                f"input {ref.name!r}: content sha256 {digest} != declared {ref.sha256}"
            )
        checked.append(ref.name)
    return checked


def stage_inputs(
    spec: RuntimeSpec,
    task_dir: Path,
    dest: Path,
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """Copy every input into `dest/<name>` (symlinks not followed), checking its sha256.

    `dest` is a fresh host-owned dir that the backend binds read-only at `/app/input`.
    Returns the staged names.
    """
    dest.mkdir(parents=True, exist_ok=True)
    staged = []
    for ref, mount in zip(spec.readonly_inputs, input_mounts(spec, task_dir, environ), strict=True):
        source = mount.source
        if source.is_symlink():
            raise InputIntegrityError(f"input {ref.name!r}: {source} is a symlink")
        target = dest / ref.name
        if source.is_dir():
            shutil.copytree(source, target, symlinks=True)
            links = [p for p in target.rglob("*") if p.is_symlink()]
            if links:
                raise InputIntegrityError(f"input {ref.name!r}: holds symlinks {links[:3]}")
        else:
            shutil.copyfile(source, target)
        digest = path_digest(target)
        if digest != ref.sha256:
            raise InputIntegrityError(
                f"input {ref.name!r}: content sha256 {digest} != declared {ref.sha256}"
            )
        staged.append(ref.name)
    return staged


__all__ = [
    "ASSETS_DIR_ENV",
    "ASSET_ENV_PREFIX",
    "AssetMount",
    "AssetResolutionError",
    "InputIntegrityError",
    "asset_env_var",
    "asset_host_path",
    "asset_mounts",
    "input_mounts",
    "stage_inputs",
    "verify_asset_mounts",
    "verify_inputs",
]
