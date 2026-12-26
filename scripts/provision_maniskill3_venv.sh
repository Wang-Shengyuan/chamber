#!/usr/bin/env bash
# Provision the read-only `maniskill3` engine venv that `maniskill3@3.0` worlds run in under
# `--env bwrap` (auto-discovered as <Chamber venv's parent>/maniskill3, or set
# $CHAMBER_ENGINE_VENV_MANISKILL3). Verified on 5090b (Ubuntu, /usr/bin/python3 3.12.3,
# 8x RTX 5090 / sm_120, driver 580.95.05, NVIDIA Vulkan ICD in /usr/share/vulkan/icd.d).
#
#   scripts/provision_maniskill3_venv.sh /mnt/workspace/chamber/envs/maniskill3 ./chamber-repo
#
# Keep the venv on a world-readable path: bwrap sandboxes run as unprivileged uids.
set -euxo pipefail
VENV=${1:?usage: $0 <venv dir> <chamber repo>}
REPO=${2:?usage: $0 <venv dir> <chamber repo>}
UV=${UV:-uv}

[ -d "$VENV" ] || "$UV" venv --python /usr/bin/python3 "$VENV"
# torch cu128 wheels carry sm_120 (Blackwell) kernels; ManiSkill3 imports torch even for the
# CPU physics backend, and physx_cuda needs a CUDA build.
"$UV" pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cu128 \
  "torch==2.7.1+cu128"
# ManiSkill3 3.0.1 (stable) on SAPIEN 3.0.3. mplib 0.1.1 drives the official motion-planning
# solutions used to extract the oracle demos.
"$UV" pip install --python "$VENV/bin/python" "mani-skill==3.0.1" "sapien==3.0.3" \
  "mplib==0.1.1" "gymnasium==1.1.1" "numpy<2.3" imageio imageio-ffmpeg PyYAML "pydantic>=2"
# Chamber itself, without Harbor: the world runtime needs pydantic only.
"$UV" pip install --python "$VENV/bin/python" --no-deps --reinstall "$REPO"
chmod -R a+rX "$VENV"
"$VENV/bin/python" -c "import mani_skill, sapien, torch, mplib; \
print('ok', mani_skill.__version__, sapien.__version__, torch.__version__, torch.cuda.is_available())"
