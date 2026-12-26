#!/usr/bin/env bash
# Oracle: the upstream ground-truth trajectory (solution/trajectory.json, from the upstream
# world worlds/B_03.h5) and, for render.mp4, the reference video rescaled to 640x360.
# solution/scene.py is Chamber's Blender 4.2 OptiX re-render of the upstream world meshes
# (it needs the world's per-frame meshes, which are not an agent input; see reports/waved/d5).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${CHAMBER_BUILD_OUTPUT_DIR:-/app/output}"
INPUT="${CHAMBER_INPUT_DIR:-/app/input}"
mkdir -p "$OUT"
cp "$HERE/scene.py" "$HERE/trajectory.json" "$OUT/"
ffmpeg -v error -y -i "$INPUT/reference.mp4" -vf scale=640:360 -r 24 -frames:v 130 \
  -c:v libx264 -pix_fmt yuv420p "$OUT/render.mp4"
python3 -m chamber.runtime.visual_check check --output-dir "$OUT"
ls -l "$OUT"
