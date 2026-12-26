"""`bob@0.1`: Bob, a single static binary 3D modeller, checker and CPU BVH path tracer.

* `tool`: `BobBuildTool`, a `chamber.sdk.BuildEngineTool` that runs one Bob script
  (`bob eval --json --out <mesh> --render <png> scene.pipe`) and re-checks every exported
  STL with `chamber.sdk.mesh`.
"""
