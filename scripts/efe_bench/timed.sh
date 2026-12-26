#!/usr/bin/env bash
# Run one timed benchmark command with nvidia-smi sampled every 1 s (both GPUs) into <out>/gpu_telemetry_<label>.csv.
#   bash timed.sh <label> <out dir> -- <command ...>
# Before the command: no stray chamber-* containers. Writes <out>/<label>.wall (seconds) and <out>/<label>.log.
set -uo pipefail
label=$1; out=$2; shift 2; [ "${1:-}" = "--" ] && shift
mkdir -p "$out"
docker ps -aq --filter name=chamber-efe- | xargs -r docker rm -f >/dev/null 2>&1
csv="$out/gpu_telemetry_$label.csv"
echo "timestamp,index,memory_used_mib,utilization_gpu_pct" > "$csv"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 1000 >> "$csv" &
smi=$!
t0=$(date +%s.%N)
"$@" > "$out/$label.log" 2>&1
code=$?
t1=$(date +%s.%N)
kill "$smi" 2>/dev/null; wait "$smi" 2>/dev/null
python3 - "$csv" "$t0" "$t1" "$code" > "$out/$label.wall" <<'PY'
import csv, json, sys
rows = list(csv.reader(open(sys.argv[1])))[1:]
g = {}
for r in rows:
    try:
        g.setdefault(r[1].strip(), []).append(float(r[2]))
    except (IndexError, ValueError):
        pass
print(json.dumps({"wall_sec": round(float(sys.argv[3]) - float(sys.argv[2]), 3), "exit_code": int(sys.argv[4]),
                  "vram_mib": {k: {"peak": max(v), "mean": round(sum(v) / len(v), 1), "samples": len(v)} for k, v in g.items()}}))
PY
cat "$out/$label.wall"
