"""Oracle: the rattle of the brief as a watertight STL and a preview PNG (pure Python)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bob_rattle import RattleSpec, rattle_mesh, rattle_stl, render_preview  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--brief", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = RattleSpec.from_json(args.brief.read_text())
    (args.out / "rattle.stl").write_bytes(rattle_stl(spec))
    vertices, faces = rattle_mesh(spec)
    image = render_preview(vertices, faces, spec.image_width, spec.image_height)
    (args.out / "render.png").write_bytes(image)
    print(f"wrote rattle.stl and render.png ({spec.image_width}x{spec.image_height})")


if __name__ == "__main__":
    main()
