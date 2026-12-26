# CadQuery: a six-bolt mounting flange

You have **CadQuery 2.4** (Python parametric CAD over the OpenCASCADE B-rep kernel) in the
sandbox's Python: `python3 -c "import cadquery"`. Write a CadQuery program and run it; there
is no display and no network.

**Part spec:** `$CHAMBER_INPUT_DIR/flange_spec.json` (`/app/input/flange_spec.json`, read-only)
gives a bolted flange in millimetres: `outer_diameter_mm`, `thickness_mm`, `bore_mm`,
`bolt_count`, `bolt_circle_mm` (the pitch-circle diameter of the bolt holes) and
`bolt_hole_mm`.

**Task:** model that flange (axis on z, bottom face at z = 0, the first bolt hole on +x,
the others evenly spaced) and save in `$CHAMBER_BUILD_OUTPUT_DIR` (`/app/output`):

* `flange.py`: your CadQuery program,
* `flange.stl`: the part it exports (millimetres, Z up): one closed, watertight solid
  whose only through holes are the centred bore and the `bolt_count` bolt holes.

The separate verifier never runs your program. It re-checks the STL itself
(watertightness, genus, outer / bore diameters, thickness, the number, pitch circle and
size of the bolt holes in a mid-thickness section) and that `flange.py` is a Python
program that uses CadQuery.
