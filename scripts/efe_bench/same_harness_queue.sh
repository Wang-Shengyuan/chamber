#!/bin/bash
# Same-harness (mini-swe-agent==2.4.6) head-to-head on one BLSC VM, run sequentially (nothing overlaps):
#   EFE + Harbor:  harbor run -e docker -p <mw> -a mini-swe-agent   (k=4 n=1, then k=8 n=4)
#   EFE + Chamber: chamber run -p <mw> --mode rl -a mini-swe-agent  (k=8 workers=4, then k=16 workers=8)
# Both call the same Qwen/Qwen3.5-2B on 5090b through llm_timing_proxy.py (:18080 on the VM), which logs every call.
#   bash same_harness_queue.sh check|warmup|harbor|chamber      (logs: $R/<label>.log, walls: $R/<label>.wall)
set -uo pipefail
B=/opt/efe_bench
R=$B/results
H=$B/efe-venv/bin/harbor
HPY=$B/efe-venv/bin/python
CH=/opt/chamber-run/src/.venv/bin/chamber
MW_ORIG=$B/tasks/orig/metaworldplus-assembly-i00-privileged   # unmodified task.toml (stamped copy)
MW_H=$B/tasks/harbor/metaworldplus-assembly-i00-privileged    # + the Docker bridge gateway and PyPI mirror allowed
MODEL=Qwen/Qwen3.5-2B
KEY="$(cat /opt/efe_bench/.openai_key)"
mkdir -p "$R/jobs"
cd "$B"
export PATH="$HOME/.local/bin:$PATH"

# Harbor: the model through LiteLLM's OpenAI route (Harbor's documented route for an OpenAI-compatible server);
# Harbor forwards only MSWEA_API_KEY from the host env, but LiteLLM's openai/ route reads OPENAI_API_KEY in the
# container, so that one goes through --ae (argv on this single-user VM; scrubbed from pulled results). In-container installs use a China PyPI mirror (uv honors UV_*).
harbor_env() {
  export MSWEA_API_KEY="$KEY" OPENAI_API_KEY="$KEY" OPENAI_BASE_URL=http://172.17.0.1:18080/v1
}
HCFG='config={"agent":{"step_limit":6},"model":{"model_kwargs":{"temperature":0}}}'
MIRROR=(--ae UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
        --ae UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
        --ae PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
        --ae UV_PYTHON_INSTALL_MIRROR=https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone
        --ae UV_HTTP_TIMEOUT=180)
harbor_msa() {  # label task k n
  local label=$1 task=$2 k=$3 n=$4
  harbor_env
  echo "{\"label\":\"$label\",\"t0\":$(date +%s.%N)}" >> "$R/marks.jsonl"
  bash bin/timed.sh "$label" "$R" -- "$H" run -e docker -p "$task" -a mini-swe-agent -m "openai/$MODEL" \
    --ak version=2.4.6 --ak max_tokens=1024 --ak "$HCFG" "${MIRROR[@]}" --ae "OPENAI_API_KEY=$KEY" \
    -k "$k" -n "$n" -o "$R/jobs" --job-name "$label" -y -q
  echo "{\"label\":\"$label\",\"t1\":$(date +%s.%N)}" >> "$R/marks.jsonl"
  "$HPY" bin/harbor_summary.py "$R/jobs/$label" \
    --wall-sec "$(python3 -c "import json;print(json.load(open('$R/$label.wall'))['wall_sec'])")" \
    --out "$R/harbor_$label.json" > /dev/null || true
}
chamber_msa() {  # label k workers
  local label=$1 k=$2 w=$3
  cat > "$R/$label.config.json" <<EOF
{"mode": "rl", "workers": "$w", "max_turns": 6, "harness_version": "2.4.6", "temperature": 0, "max_tokens": 1024,
 "export_atif": true}
EOF
  # The worker image: the task's own environment/Dockerfile, built once (untimed) as efe-bench/mw-env.
  export OPENAI_API_KEY="$KEY" CHAMBER_EFE_IMAGE=efe-bench/mw-env
  # The same PyPI mirror Harbor's in-container install gets (--ae above): uv honors UV_*.
  export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple UV_HTTP_TIMEOUT=180
  echo "{\"label\":\"$label\",\"t0\":$(date +%s.%N)}" >> "$R/marks.jsonl"
  bash bin/timed.sh "$label" "$R" -- "$CH" run -p "$MW_ORIG" --mode rl -a mini-swe-agent \
    --policy-url http://127.0.0.1:18080/v1 -m "$MODEL" -k "$k" -c "$R/$label.config.json" \
    --jobs-dir "$R/chamber_jobs" --job-name "$label"
  echo "{\"label\":\"$label\",\"t1\":$(date +%s.%N)}" >> "$R/marks.jsonl"
  ls -d /tmp/chamber-harness-* /tmp/chamber-episode-* 2>/dev/null | wc -l > "$R/$label.leftover_tmp"
}

case "${1:-}" in
check)   # unmodified task.toml (network_mode = "allowlist"): does Harbor's mini-swe-agent get to the model?
  harbor_msa h_check_unmodified_allowlist "$MW_ORIG" 1 1 ;;
warmup)  # untimed: Docker layer / compose build cache warm
  harbor_msa h_warmup "$MW_H" 1 1 ;;
harbor)
  harbor_msa h_k4_n1 "$MW_H" 4 1
  harbor_msa h_k8_n4 "$MW_H" 8 4 ;;
chamber)
  chamber_msa c_k8_w4 8 4
  chamber_msa c_k16_w8 16 8 ;;
*) echo "usage: $0 check|warmup|harbor|chamber"; exit 2 ;;
esac
echo "QUEUE-$1-DONE"
