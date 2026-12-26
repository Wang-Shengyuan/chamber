#!/bin/bash
# Untimed VM setup of the same-harness benchmark (after Chamber's bootstrap; images arrive via `docker load`):
#   bash same_harness_setup.sh tasks|efe|probe     (logs to $B/logs/<step>.log)
# tasks: stamped task copies: orig/ (unmodified) and harbor/ (agent allowlist + the Docker bridge gateway
#        172.17.0.1, where llm_timing_proxy.py listens, and the hosts Harbor's mini-swe-agent install needs).
set -uo pipefail
B=/opt/efe_bench
export PATH="$HOME/.local/bin:$PATH"
export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export UV_HTTP_TIMEOUT=180 UV_PYTHON_INSTALL_MIRROR=https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone
MW=metaworldplus-assembly-i00-privileged
EXTRA_HOSTS='["172.17.0.1", "pypi.tuna.tsinghua.edu.cn", "mirror.nju.edu.cn", "astral.sh", "github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com"]'
mkdir -p "$B/logs" "$B/tasks/orig" "$B/tasks/harbor"

case "${1:-}" in
tasks)
  for d in orig harbor; do
    [ -d "$B/tasks/$d/$MW" ] || python3 "$B/efe_repo/scripts/stamp_mtimes.py" stage "$B/efe_repo/tasks/metaworldplus/$MW" "$B/tasks/$d"
  done
  python3 - "$B/tasks/harbor/$MW/task.toml" "$EXTRA_HOSTS" <<'PY'
import json, re, sys
p, extra = sys.argv[1], json.loads(sys.argv[2])
s = open(p).read()
m = re.search(r'^(allowed_hosts = \[)(.*?)(\])', s, re.M)
assert m, "no allowed_hosts"
s = s[: m.end(2)] + ", " + ", ".join(json.dumps(h) for h in extra) + s[m.end(2):]
open(p, "w").write(s)
PY
  diff "$B/tasks/orig/$MW/task.toml" "$B/tasks/harbor/$MW/task.toml"
  echo tasks-done
  ;;
efe)
  uv venv --allow-existing --python 3.12 "$B/efe-venv" && \
    uv pip install --python "$B/efe-venv/bin/python" -e "$B/efe_repo" && \
    "$B/efe-venv/bin/python" -c "import importlib.metadata as m; print('harbor', m.version('harbor'))"
  echo efe-done
  ;;
probe)  # what Harbor's mini-swe-agent install needs, inside the unmodified task image
  docker run --rm --network none ghcr.io/mll-lab-nu/efe:metaworld-0.1.0 sh -c \
    'for c in curl bash git gcc make uv python3; do printf "%s=" $c; command -v $c || echo MISSING; done; cat /etc/os-release | head -2'
  for u in https://astral.sh/uv/install.sh https://github.com https://pypi.org/simple/mini-swe-agent/ \
           https://pypi.tuna.tsinghua.edu.cn/simple/mini-swe-agent/ http://deb.debian.org/debian/dists/; do
    printf "%s " "$u"; curl -s -o /dev/null -m 20 -w "%{http_code} %{time_total}s\n" "$u" || echo FAIL
  done
  ;;
*) echo "usage: $0 tasks|efe|probe"; exit 2 ;;
esac
