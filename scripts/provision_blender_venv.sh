#!/usr/bin/env bash
# Provision the read-only `blender` engine env that `blender@4.2` (kind = "build") tasks use
# under `--env bwrap` (auto-discovered as <Chamber venv's parent>/blender, or set
# $CHAMBER_ENGINE_VENV_BLENDER). BwrapEnvironment binds it read-only into BOTH the agent
# sandbox and the separate verifier and puts its bin/ first on PATH, so both get:
#
#   bin/blender  official headless Blender 4.2 LTS (Linux x64 tarball, bundled Python 3.11)
#   bin/python   a /usr/bin/python3 venv with numpy, trimesh, PyYAML, pydantic and Chamber
#                (--no-deps) for chamber.engines.blender's geometry checks
#
# Verified on 5090b (Ubuntu, /usr/bin/python3 3.12.3, 8x RTX 5090 / sm_120, driver 580.95.05):
# Blender 4.2.23 LTS needs no extra system libraries in background mode, Cycles CPU renders
# inside the unprivileged bwrap sandbox with no display.
#
#   scripts/provision_blender_venv.sh /mnt/workspace/chamber/envs/blender ./chamber-repo
#
# Keep the env on a world-readable path: bwrap sandboxes run as unprivileged uids.
set -euxo pipefail
VENV=${1:?usage: $0 <env dir> <chamber repo>}
REPO=${2:?usage: $0 <env dir> <chamber repo>}
UV=${UV:-uv}
BLENDER_VERSION=${BLENDER_VERSION:-4.2.23}
BLENDER_SHA256=${BLENDER_SHA256:-bea0eb3146be13eae6225409a117b215184f41b7f79e799f97cb3abb8f6dc404}
# download.blender.org rejects scripted clients (HTTP 403); official mirrors serve the
# same signed tarball, and the sha256 below pins it.
BLENDER_MIRROR=${BLENDER_MIRROR:-https://mirrors.tuna.tsinghua.edu.cn/blender/release}
CACHE=${CACHE:-$(dirname "$VENV")/../cache/blender}
TARBALL="blender-${BLENDER_VERSION}-linux-x64.tar.xz"
DIST="blender-${BLENDER_VERSION}-linux-x64"

mkdir -p "$CACHE"
if [ ! -f "$CACHE/$TARBALL" ]; then
  curl -sSfL --retry 3 -o "$CACHE/$TARBALL.part" \
    "$BLENDER_MIRROR/Blender${BLENDER_VERSION%.*}/$TARBALL"
  mv "$CACHE/$TARBALL.part" "$CACHE/$TARBALL"
fi
echo "$BLENDER_SHA256  $CACHE/$TARBALL" | sha256sum -c -

[ -d "$VENV" ] || "$UV" venv --python /usr/bin/python3 "$VENV"
if [ ! -x "$VENV/$DIST/blender" ]; then
  tar -xJf "$CACHE/$TARBALL" -C "$VENV"
fi
ln -sfn "../$DIST/blender" "$VENV/bin/blender"

"$UV" pip install --python "$VENV/bin/python" "numpy<2.3" "trimesh==4.5.3" PyYAML "pydantic>=2"
# Chamber itself, without Harbor: chamber.engines.blender needs numpy (+ optional trimesh).
"$UV" pip install --python "$VENV/bin/python" --no-deps --reinstall "$REPO"
chmod -R a+rX "$VENV"

"$VENV/bin/blender" -b --factory-startup --python-expr \
  "import bpy; print('blender ok', bpy.app.version_string)" 2>&1 | grep 'blender ok'
"$VENV/bin/python" -c "import numpy, trimesh, yaml, chamber.engines.blender as b; \
print('python ok', numpy.__version__, trimesh.__version__, b.__name__)"
