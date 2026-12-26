"""Oracle: the gear of the part spec as a watertight STL (pure Python, no engine needed)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sculta_gear import GearSpec, gear_stl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = GearSpec.from_json(args.spec.read_text())
    args.out.write_bytes(gear_stl(spec))
    print(f"wrote {args.out} ({spec.teeth} teeth, tip diameter {spec.outer_diameter:g} mm)")


if __name__ == "__main__":
    main()
