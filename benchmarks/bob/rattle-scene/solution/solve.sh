#!/usr/bin/env bash
# Oracle: build the rattle in /app/input/scene_brief.json with the pure-Python reference
# kernel (solution/bob_rattle.py, from converters/families/): the revolved mesh plus a
# z-buffered preview in place of Bob's path-traced render.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${CHAMBER_BUILD_OUTPUT_DIR:-/app/output}"
INPUT="${CHAMBER_INPUT_DIR:-/app/input}"
mkdir -p "$OUT"
python3 "$HERE/make_rattle.py" --brief "$INPUT/scene_brief.json" --out "$OUT"
ls -l "$OUT"
