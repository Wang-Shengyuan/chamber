#!/usr/bin/env bash
# Provision the read-only `mujoco` engine venv that `mujoco@3.2` worlds run in under
# `--env bwrap` (auto-discovered as <Chamber venv's parent>/mujoco, or set
# $CHAMBER_ENGINE_VENV_MUJOCO). Verified on 5090b (Ubuntu, /usr/bin/python3 3.12.3).
#
#   scripts/provision_mujoco_venv.sh /mnt/workspace/chamber/envs/mujoco ./chamber-repo
#
# Keep the venv on a world-readable path: bwrap sandboxes run as unprivileged uids.
set -euxo pipefail
VENV=${1:?usage: $0 <venv dir> <chamber repo>}
REPO=${2:?usage: $0 <venv dir> <chamber repo>}
UV=${UV:-uv}
LIBERO_COMMIT=8f1084e3132a39270c3a13ebe37270a43ece2a01

[ -d "$VENV" ] || "$UV" venv --python /usr/bin/python3 "$VENV"
mkdir -p "$VENV/src"
if [ ! -d "$VENV/src/LIBERO" ]; then
  git clone -q https://github.com/Lifelong-Robot-Learning/LIBERO.git "$VENV/src/LIBERO"
fi
git -C "$VENV/src/LIBERO" checkout -q "$LIBERO_COMMIT"
# torch < 2.6: LIBERO's benchmark init states use torch.load without weights_only.
"$UV" pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.5.1+cpu"
"$UV" pip install --python "$VENV/bin/python" "numpy==1.26.4" "mujoco==3.2.6" "robosuite==1.4.0" \
  "bddl==1.0.1" easydict "gym==0.25.2" PyYAML h5py imageio imageio-ffmpeg opencv-python-headless \
  pillow numba scipy future matplotlib termcolor cloudpickle "pydantic>=2"
# LIBERO's top-level `libero` is a namespace package that setuptools' editable finder
# misses; a plain .pth on the source tree works.
SITE=$("$VENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
echo "$VENV/src/LIBERO" > "$SITE/libero.pth"
# Meta-World (Farama `metaworld`) in the same venv: 3.0.0 is the newest release that accepts
# mujoco 3.2.6 (3.1.x pins mujoco==3.3.0); `uv pip install --dry-run` shows it only adds
# gymnasium + farama-notifications. Pinning mujoco/numpy keeps LIBERO's stack unchanged.
# Offline: pass a local copy of the wheel (sha256 f1dd9f8a...c137) as $METAWORLD_WHEEL.
"$UV" pip install --python "$VENV/bin/python" "${METAWORLD_WHEEL:-metaworld==3.0.0}" \
  "gymnasium==1.1.1" "mujoco==3.2.6" "numpy==1.26.4"
# Chamber itself, without Harbor: the world runtime needs pydantic only.
"$UV" pip install --python "$VENV/bin/python" --no-deps --reinstall "$REPO"
chmod -R a+rX "$VENV"
# The adapters live in the runtime packs; the world gets their dirs on PYTHONPATH.
PYTHONPATH="$REPO/packs/chamber-libero/src" \
"$VENV/bin/python" -c "from chamber_libero.adapter import ensure_libero_config as c; c(); \
import mujoco, robosuite, libero, libero.libero.envs, metaworld; \
print('ok', mujoco.__version__, robosuite.__version__, len(metaworld.ALL_V3_ENVIRONMENTS))"
