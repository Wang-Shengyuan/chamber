"""`ScultaBuildTool`: Sculta behind `chamber.sdk.BuildEngineTool`.

Two transports, one result:

* `mcp_native` (the engine's declared transport): `sculta-mcp --root <workdir>` is a stdio
  MCP server; its `eval` tool takes `{"code": <Sculta-Pipe>, "out": [<paths>]}` and writes
  every export inside the root.
* `cli`: `sculta eval --strict --out a.stl,b.step part.sculta` (exit 3: a strict
  watertight / manifold invariant failed).

Either way, `ExternalBuildTool.build` re-checks each exported STL with `chamber.sdk.mesh`
rather than trusting Sculta's own `WT=ok` report.
"""

import shutil
from pathlib import Path

from chamber.sdk.build_tool import (
    BuildRequest,
    ExternalBuildTool,
    Transport,
    call_mcp_tool,
    mcp_text,
    run_cli,
)

SCRIPT_NAME = "part.sculta"
BINARIES: dict[str, str] = {"mcp_native": "sculta-mcp", "cli": "sculta"}


class ScultaBuildTool(ExternalBuildTool):
    engine_id = "sculta@0.1"

    def __init__(self, transport: Transport = "mcp_native") -> None:
        if transport not in BINARIES:
            raise ValueError(f"Sculta speaks {sorted(BINARIES)}, not {transport!r}")
        self.transport = transport
        self.binary = BINARIES[transport]

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    def _invoke(self, request: BuildRequest) -> str:
        workdir = Path(request.workdir).resolve()
        if self.transport == "mcp_native":
            result = call_mcp_tool(
                [self.binary, "--root", str(workdir)],
                "eval",
                {"code": request.source, "out": [str(workdir / o) for o in request.outputs]},
                cwd=workdir,
                timeout_s=request.timeout_s,
            )
            return mcp_text(result)
        script = workdir / SCRIPT_NAME
        script.write_text(request.source, encoding="utf-8")
        argv = [self.binary, "eval", "--strict", "--out", ",".join(request.outputs), SCRIPT_NAME]
        return run_cli(argv, cwd=workdir, timeout_s=request.timeout_s)


__all__ = ["BINARIES", "SCRIPT_NAME", "ScultaBuildTool"]
