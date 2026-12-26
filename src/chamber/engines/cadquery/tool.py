"""`CadQueryBuildTool`: CadQuery 2.4 behind `chamber.sdk.BuildEngineTool` (transport `cli`).

CadQuery is a Python library over OpenCASCADE, so "the engine CLI" is the engine venv's
Python running the agent's CadQuery program in the build dir::

    python part.py      # the program exports its own outputs (cq.exporters.export)

`available()` asks whether that Python can import `cadquery`. Where it cannot (CI on
macOS), `ExternalBuildTool.build` runs the request's pure-Python `reference` instead and
says so (`backend = "reference"`). Either way every exported STL is re-checked with
`chamber.sdk.mesh`, never trusted from OpenCASCADE's own report.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

from chamber.sdk.build_tool import BuildRequest, ExternalBuildTool, run_cli

SCRIPT_NAME = "part.py"


class CadQueryBuildTool(ExternalBuildTool):
    engine_id = "cadquery@2.4"
    transport = "cli"

    def __init__(self, python: str | None = None) -> None:
        self.python = python or sys.executable

    def available(self) -> bool:
        if self.python == sys.executable:
            return importlib.util.find_spec("cadquery") is not None
        probe = [self.python, "-c", "import cadquery"]
        try:
            return subprocess.run(probe, capture_output=True, timeout=60).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def _invoke(self, request: BuildRequest) -> str:
        workdir = Path(request.workdir).resolve()
        (workdir / SCRIPT_NAME).write_text(request.source, encoding="utf-8")
        return run_cli([self.python, SCRIPT_NAME], cwd=workdir, timeout_s=request.timeout_s)


__all__ = ["SCRIPT_NAME", "CadQueryBuildTool"]
