"""`BobBuildTool`: Bob behind `chamber.sdk.BuildEngineTool` (transport `cli`).

One `bob eval` builds every part of the script, checks it, exports the meshes named with
`--out` and path-traces the script's `render(...)` into the `--render` image:

    bob eval --json --out rattle.stl --render render.png scene.pipe

`ExternalBuildTool.build` then re-checks each exported STL with `chamber.sdk.mesh`, rather
than trusting Bob's own `WT=ok` report.
"""

import shutil
from pathlib import Path

from chamber.sdk.build_tool import BuildRequest, ExternalBuildTool, run_cli

SCRIPT_NAME = "scene.pipe"
IMAGE_SUFFIXES = (".png", ".gif")


class BobBuildTool(ExternalBuildTool):
    engine_id = "bob@0.1"
    transport = "cli"
    binary = "bob"

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    def _invoke(self, request: BuildRequest) -> str:
        workdir = Path(request.workdir).resolve()
        (workdir / SCRIPT_NAME).write_text(request.source, encoding="utf-8")
        argv = [self.binary, "eval", "--json"]
        for name in request.outputs:
            flag = "--render" if name.endswith(IMAGE_SUFFIXES) else "--out"
            argv += [flag, name]
        return run_cli([*argv, SCRIPT_NAME], cwd=workdir, timeout_s=request.timeout_s)


__all__ = ["IMAGE_SUFFIXES", "SCRIPT_NAME", "BobBuildTool"]
