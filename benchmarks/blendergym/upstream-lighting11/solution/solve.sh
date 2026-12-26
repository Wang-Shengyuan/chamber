#!/usr/bin/env bash
# Oracle: apply the upstream goal edit to the upstream scene and render Camera1 with
# Cycles on the CUDA GPU (CPU without one) with Blender 3.6, exactly like upstream
# single_render_script.py.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${CHAMBER_BUILD_OUTPUT_DIR:-/app/output}"
INPUT="${CHAMBER_INPUT_DIR:-/app/input}"
mkdir -p "$OUT"
cp "$HERE/edit.py" "$OUT/edit.py"
python3 - "$OUT/lighting.json" <<'PY'
import json, sys
lights = {n: {"energy": 0.0, "color": [1.0, 1.0, 1.0], "location": loc} for n, loc in {
    "top_area": [0.0, 0.0, 8.0], "side_area_1": [0.0, -5.0, 3.0], "side_area_2": [0.0, 5.0, 3.0],
    "top_point": [0.0, 0.0, 8.0], "side_point_1": [0.0, -5.0, 3.0], "side_point_2": [0.0, 5.0, 3.0]}.items()}
lights["top_area"]["energy"] = 400.0
json.dump(lights, open(sys.argv[1], "w"), indent=2)
PY
blender -b "$INPUT/scene.blend" --python "$HERE/render_edit.py" -- "$OUT/edit.py" "$OUT/render.png"
ls -l "$OUT"
