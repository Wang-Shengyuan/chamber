#!/usr/bin/env bash
# Oracle: run the upstream ground-truth factory (3DCodeBench/ArmChair_seed0/ArmChair_seed0.py,
# verbatim, MIT) in Blender 4.2 and export its evaluated mesh as armchair.obj.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${CHAMBER_BUILD_OUTPUT_DIR:-/app/output}"
mkdir -p "$OUT"
cp "$HERE/ArmChair_seed0.py" "$OUT/generate.py"
blender -b --factory-startup --python "$HERE/export_obj.py" -- "$OUT/generate.py" "$OUT/armchair.obj"
ls -l "$OUT"
