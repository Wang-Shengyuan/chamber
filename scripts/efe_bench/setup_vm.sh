#!/usr/bin/env bash
# One-time (untimed) setup on the BLSC VM, after Chamber's bootstrap: stamped task copies, the EFE images (pulled and
# built from the tasks' own Dockerfiles), the EFE/Harbor venv (harbor==0.23.0 via EFE's pyproject), vLLM and the model.
#   bash setup_vm.sh images|efe|vllm|model     (each step logs to $B/logs/<step>.log; run them in parallel)
set -uo pipefail
B=/opt/efe_bench
export PATH="$HOME/.local/bin:$PATH"
export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export UV_HTTP_TIMEOUT=180 UV_PYTHON_INSTALL_MIRROR=https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone
MW=metaworldplus-assembly-i00-privileged
LMX=libero-max-goal-akita-black-bowl-in-wooden-cabinet-top-target-relocation-i00-privileged
mkdir -p "$B/logs" "$B/tasks"

pull() {  # ghcr direct first, then the DaoCloud mirror (retagged to the original name)
  local ref=$1 t0=$SECONDS
  docker image inspect "$ref" >/dev/null 2>&1 && { echo "have $ref"; return 0; }
  if timeout 600 docker pull -q "$ref" >/dev/null 2>&1; then echo "pulled $ref direct in $((SECONDS - t0))s"; return 0; fi
  case "$ref" in *@sha256:*) echo "FAILED $ref (digest-pinned: no mirror retag)"; return 1 ;; esac
  local m="ghcr.m.daocloud.io/${ref#ghcr.io/}"
  if timeout 900 docker pull -q "$m" >/dev/null 2>&1 && docker tag "$m" "$ref"; then
    echo "pulled $ref via $m in $((SECONDS - t0))s"; return 0
  fi
  echo "FAILED $ref"; return 1
}

case "${1:-}" in
images)
  for t in "metaworldplus/$MW" "libero-max/$LMX"; do
    [ -d "$B/tasks/${t#*/}" ] || python3 "$B/efe_repo/scripts/stamp_mtimes.py" stage "$B/efe_repo/tasks/$t" "$B/tasks"
  done
  for ref in ghcr.io/mll-lab-nu/efe:metaworld-0.1.0 ghcr.io/mll-lab-nu/efe:libero-max-0.1.1 \
    ghcr.io/mll-lab-nu/efe:metaworldplus-files-0.11.0@sha256:d0309d4b6dee6e2a31b08c51ec55f6d0c990ab0ebbaaae1ed78a546d8e8305d8 \
    ghcr.io/mll-lab-nu/efe:libero-max-files-0.10.0@sha256:b0c2a0be6203267543c1c7e7947bd09c94b0926cd4b0ce590edeb77a9e481edb \
    ghcr.io/mll-lab-nu/efe:monitor-0.5.0@sha256:ecc5f24f1516ca11711d7c2d3ac07c89f79cd9220812c1244498ec71e352402a; do
    pull "$ref"
  done
  for kt in "mw:$MW" "lmx:$LMX"; do
    k=${kt%%:*}; T="$B/tasks/${kt#*:}"
    t0=$SECONDS
    docker build -q -t "efe-bench/$k-env" "$T/environment" && \
      docker build -q -t "efe-bench/$k-verifier" -f "$T/tests/Dockerfile" "$T/tests" && \
      echo "built efe-bench/$k-{env,verifier} in $((SECONDS - t0))s"
  done
  docker images --format '{{.Repository}}:{{.Tag}} {{.Size}} {{.ID}}' | grep -E 'efe|monitor' | sort
  echo images-done
  ;;
efe)
  uv venv --allow-existing --python 3.12 "$B/efe-venv" && \
    uv pip install --python "$B/efe-venv/bin/python" -e "$B/efe_repo" && \
    "$B/efe-venv/bin/harbor" --version
  "$B/efe-venv/bin/python" -c "import harbor, importlib.metadata as m; print('harbor', m.version('harbor'))"
  echo efe-done
  ;;
vllm)
  uv venv --allow-existing --python 3.12 "$B/vllm-venv" && \
    uv pip install --python "$B/vllm-venv/bin/python" vllm && \
    "$B/vllm-venv/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda)"
  echo vllm-done
  ;;
model)
  export HF_ENDPOINT=https://hf-mirror.com
  uvx --from "huggingface_hub[cli]" hf download Qwen/Qwen3.5-2B --local-dir "$B/models/Qwen3.5-2B" && \
    du -sh "$B/models/Qwen3.5-2B"
  echo model-done
  ;;
*) echo "usage: $0 images|efe|vllm|model"; exit 2 ;;
esac
