"""D6 Polish-2, CHAMBER NATIVE side: `robodojo/general-pickup` through `IsaacSimNativeWorld`'s
USD backend (`IsaacSimUsdBackend` -> `UsdSceneLoader`) on real Isaac Sim 5.1, rendered at
640x480 after the scene settles for 0.5 s under PhysX, plus the RTX settings and the settled
object poses (for the diff against `robodojo_original_v2.py`).

    python native_parity_v2.py <chamber_root> <out>    (CUDA_VISIBLE_DEVICES=7)
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]).absolute()
sys.path.insert(0, str(ROOT / "src"))
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("CHAMBER_KIT_PORTABLE_ROOT", "/mnt/workspace/chamber/cache/isaacsim51-kit")
os.environ.setdefault("CHAMBER_ASSET_ROBODOJO_REPO", "/root/robodojo_xjb/RoboDojo")
t0 = time.time()

from chamber.engines.isaacsim.native import IsaacSimNativeWorld, IsaacSimUsdBackend  # noqa: E402
from chamber.engines.native_world import BatchEnvBackend  # noqa: E402
from chamber.sdk.config import WorldConfig  # noqa: E402

CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
world_dir = ROOT / "benchmarks" / "robodojo" / "general-pickup" / "world"
config = WorldConfig(
    scene_config=str(world_dir / "scene.yaml"),
    cameras=CAMS,
    image_hw=(480, 640),
    robot="arx_x5_dual",
    controller="bimanual_ee",
    task_name="robodojo/general-pickup",
)
world = IsaacSimNativeWorld(config)  # builds the backend (`_setup`)
backend = world.backend
assert isinstance(backend, BatchEnvBackend) and isinstance(backend.batch, IsaacSimUsdBackend)
usd = backend.batch
world.reset(0)  # writes the scene.yaml object poses
loader = usd.loader
t_build = time.time() - t0
loader.step(int(round(0.5 / loader.physics_dt)))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

for cam in CAMS:
    img = loader.render(cam, warmup=8)
    if img is not None:
        Image.fromarray(img).save(OUT / f"native_start_{cam}.png")
metrics = {
    "backend": usd.name,
    "scene_file": world.task.scene.raw.get("scene_file"),
    "resolved_scene_file": str(loader.scene_path),
    "look": loader.look,
    "build_s": round(t_build, 1),
    "objects": {
        n: {k: v.tolist() for k, v in zip(("pos", "quat"), loader.object_pose(n), strict=True)}
        for n in loader.objects
    },
    "camera_paths": loader.camera_paths,
}
import carb.settings  # noqa: E402

s = carb.settings.get_settings()
flat: dict = {}


def _flat(prefix, d):
    if isinstance(d, dict):
        for k, v in d.items():
            _flat(f"{prefix}/{k}", v)
    elif isinstance(d, (bool, int, float, str)) or d is None:
        flat[prefix] = d
    elif isinstance(d, (list, tuple)) and len(d) <= 16:
        flat[prefix] = list(d)


for root in ("/rtx", "/rtx-transient", "/renderer", "/omni/replicator", "/app/renderer"):
    _flat(root, s.get(root))
(OUT / "native_settings.json").write_text(json.dumps(flat, indent=0, sort_keys=True, default=str))
metrics["total_s"] = round(time.time() - t0, 1)
(OUT / "native_metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
print("DP2_NATIVE_DONE", json.dumps({k: metrics[k] for k in ("build_s", "total_s")}), flush=True)
_ = np
backend.close()
os._exit(0)
