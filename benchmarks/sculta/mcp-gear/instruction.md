# Sculta: an 18-tooth spur gear through MCP

You have **Sculta** (a headless polyhedral / B-rep modeller for agents) on your `PATH`:

* the MCP server `sculta-mcp --root /app/output` (stdio; its `eval` tool takes
  `{"code": "<Sculta-Pipe>", "out": ["/app/output/gear.stl"]}` and reports
  watertightness, genus, volume and bounding box of every part), and
* the CLI: `sculta spec` (the language), `sculta eval --strict --out gear.stl part.sculta`,
  `sculta inspect gear.stl --json`.

There is no display and no network.

**Part spec:** `$CHAMBER_INPUT_DIR/gear_spec.json` (`/app/input/gear_spec.json`, read-only) gives
a spur gear in millimetres: `teeth`, `module_mm`, `thickness_mm` and `bore_mm`.

**Task:** model that gear and export it as `$CHAMBER_BUILD_OUTPUT_DIR/gear.stl`
(`/app/output/gear.stl`, millimetres, Z up, the gear axis on z with the bottom face at
z = 0):

* one closed, watertight solid with exactly one through hole (the centred bore),
* outer (tip) diameter `module_mm * (teeth + 2)`, root diameter
  `module_mm * (teeth - 2.5)`, thickness `thickness_mm`, bore diameter `bore_mm`,
* exactly `teeth` teeth.

The separate verifier re-checks the STL itself (watertightness, genus, diameters,
thickness, tooth count); it never trusts Sculta's own report.
