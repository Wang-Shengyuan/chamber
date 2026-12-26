#!/usr/bin/env bash
# Oracle: build the table + block tower parametrically from world/spec.yaml in headless
# Blender and save scene.blend + scene.stl.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${CHAMBER_BUILD_OUTPUT_DIR:-/app/output}"
SPEC="${CHAMBER_TASK_WORLD_DIR:-/chamber/task/world}/spec.yaml"
mkdir -p "$OUT"
python3 -c 'import json, sys, yaml; json.dump(yaml.safe_load(open(sys.argv[1])), open(sys.argv[2], "w"))' \
  "$SPEC" /tmp/stack-spec.json
blender -b --factory-startup --python "$HERE/build_scene.py" -- /tmp/stack-spec.json "$OUT"
ls -l "$OUT"
