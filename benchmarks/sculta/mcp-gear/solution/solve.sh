#!/usr/bin/env bash
# Oracle: build the gear in /app/input/gear_spec.json with the pure-Python reference kernel
# (solution/sculta_gear.py, from converters/families/) and export the STL.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${CHAMBER_BUILD_OUTPUT_DIR:-/app/output}"
INPUT="${CHAMBER_INPUT_DIR:-/app/input}"
mkdir -p "$OUT"
python3 "$HERE/make_gear.py" --spec "$INPUT/gear_spec.json" --out "$OUT/gear.stl"
ls -l "$OUT"
