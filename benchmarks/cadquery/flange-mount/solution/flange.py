"""CadQuery program: the bolted flange of the part spec, exported as flange.stl.

Run with the engine's Python (`python flange.py`); it reads
`$CHAMBER_INPUT_DIR/flange_spec.json` and writes `$CHAMBER_BUILD_OUTPUT_DIR/flange.stl`.
"""

import json
import os
from pathlib import Path

import cadquery as cq

INPUT = Path(os.environ.get("CHAMBER_INPUT_DIR", "/app/input"))
OUT = Path(os.environ.get("CHAMBER_BUILD_OUTPUT_DIR", "/app/output"))

spec = json.loads((INPUT / "flange_spec.json").read_text())
flange = (
    cq.Workplane("XY")
    .circle(spec["outer_diameter_mm"] / 2)
    .extrude(spec["thickness_mm"])
    .faces(">Z")
    .workplane()
    .hole(spec["bore_mm"])
    .faces(">Z")
    .workplane()
    .polarArray(spec["bolt_circle_mm"] / 2, 0, 360, int(spec["bolt_count"]))
    .hole(spec["bolt_hole_mm"])
)
OUT.mkdir(parents=True, exist_ok=True)
cq.exporters.export(flange, str(OUT / "flange.stl"), tolerance=0.01, angularTolerance=0.1)
print(f"wrote {OUT / 'flange.stl'}")
