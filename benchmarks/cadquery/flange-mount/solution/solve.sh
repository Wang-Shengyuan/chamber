#!/usr/bin/env bash
# Oracle: build the flange in /app/input/flange_spec.json with the CadQuery program
# (solution/flange.py) when CadQuery imports, else with the pure-Python reference kernel
# (solution/cadquery_flange.py, from converters/families/cadquery_flange.py).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${CHAMBER_BUILD_OUTPUT_DIR:-/app/output}"
INPUT="${CHAMBER_INPUT_DIR:-/app/input}"
mkdir -p "$OUT"
python3 "$HERE/make_flange.py" --spec "$INPUT/flange_spec.json" --out "$OUT"
ls -l "$OUT"
