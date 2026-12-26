"""Oracle: deliver `flange.py` (the CadQuery program) and `flange.stl`.

With CadQuery importable (the cadquery@2.4 engine image) the program itself builds the
mesh; otherwise the pure-Python reference kernel (`cadquery_flange.py`, vendored from
`converters/families/cadquery_flange.py`) writes the same part.
"""

import argparse
import importlib.util
import os
import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "flange.py", args.out / "flange.py")
    if importlib.util.find_spec("cadquery") is not None:
        os.environ["CHAMBER_INPUT_DIR"] = str(args.spec.parent)
        os.environ["CHAMBER_BUILD_OUTPUT_DIR"] = str(args.out)
        runpy.run_path(str(HERE / "flange.py"), run_name="__main__")
        backend = "cadquery"
    else:
        from cadquery_flange import FlangeSpec, flange_stl

        spec = FlangeSpec.from_json(args.spec.read_text())
        (args.out / "flange.stl").write_bytes(flange_stl(spec))
        backend = "reference"
    print(f"wrote flange.py and flange.stl (backend: {backend})")


if __name__ == "__main__":
    main()
