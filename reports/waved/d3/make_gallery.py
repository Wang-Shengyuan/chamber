"""Wave D3: stitch the live gallery and write summary.json / summary.md from pulled runs.

`python make_gallery.py <runs dir>` (the `runs/` of `run_d3_live.py` on the 5090b, copied
back; needs Pillow). Writes next to this file.
"""

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
TILE = 256


def _load(runs: Path, name: str) -> dict:
    stage = "bench" if "bench" in name else "e2e"
    policy = "oracle" if stage == "bench" else name.rsplit("_", 1)[-1]
    return json.loads((runs / name / f"{stage}_{policy}.json").read_text())


def _tilt_deg(quat: list[float]) -> float:
    w, x, y, z = quat
    return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def tile(path: Path, caption: list[str]) -> Image.Image:
    im = Image.open(path).convert("RGB").resize((TILE, TILE), Image.NEAREST)
    out = Image.new("RGB", (TILE, TILE + 16 * len(caption) + 6), (20, 20, 24))
    out.paste(im, (0, 0))
    draw = ImageDraw.Draw(out)
    for i, line in enumerate(caption):
        draw.text((4, TILE + 3 + 16 * i), line, fill=(235, 235, 235), font=_font(12))
    return out


def main(runs: Path) -> None:
    gb8, gb64 = _load(runs, "gen_bench8"), _load(runs, "gen_bench64")
    go, gn = _load(runs, "gen_e2e_oracle"), _load(runs, "gen_e2e_nop")
    mb = {n: _load(runs, f"mjw_bench{n}") for n in (1, 64, 256, 1024)}
    mo, mn = _load(runs, "mjw_e2e_oracle"), _load(runs, "mjw_e2e_nop")
    io, inop = _load(runs, "m2a_isaac_oracle"), _load(runs, "m2a_isaac_nop")
    ro, rn = _load(runs, "m2a_oracle"), _load(runs, "m2a_nop")
    block = go["metrics"]["world_state"]["bodies"]["block"]["pos"]
    block_err = math.hypot(block[0] - 0.12, block[1])
    pel = mo["metrics"]["world_state"]["bodies"]["pelvis"]
    fallen = mb[1024]["bodies_after_env0"]["pelvis"]
    kf = lambda run, name: runs / run / "artifacts" / "keyframes" / name  # noqa: E731
    rows = [
        [
            tile(
                kf("gen_e2e_oracle", "top_step_0000.png"),
                ["Genesis 1.7 top, step 0", "single-env from_config"],
            ),
            tile(
                kf("gen_e2e_oracle", "top_step_0054.png"),
                ["step 54: block yaws in", "real contact (closed loop)"],
            ),
            tile(
                kf("gen_e2e_oracle", "top_step_0126.png"),
                ["oracle 1.0 @126 steps", f"block {block_err * 1000:.1f} mm from goal"],
            ),
            tile(
                runs / "gen_bench64" / "frame_top.png",
                [
                    f"batched 64 envs: {gb64['env_steps_per_s']:.0f} env-st/s",
                    f"8 envs: {gb8['env_steps_per_s']:.0f} env-st/s",
                ],
            ),
        ],
        [
            tile(
                kf("mjw_e2e_oracle", "front_step_0000.png"),
                ["MJWarp 4.2 G1 URDF, step 0", "floating base, lean pose"],
            ),
            tile(
                kf("mjw_e2e_oracle", "front_step_0023.png"),
                [
                    "oracle 1.0 @23 steps",
                    f"pelvis z {pel['pos'][2]:.3f} m tilt {_tilt_deg(pel['quat']):.1f} deg",
                ],
            ),
            tile(
                kf("mjw_e2e_oracle", "side_final_step_0023.png"),
                ["side camera, final", "upright, joints <0.05 rad"],
            ),
            tile(
                runs / "mjw_bench1024" / "frame_front.png",
                [
                    f"1024 worlds: {mb[1024]['env_steps_per_s']:.0f} env-st/s",
                    f"hold lean -> falls, z {fallen['pos'][2]:.2f} m",
                ],
            ),
        ],
        [
            tile(
                kf("m2a_isaac_oracle", "cam_head_step_0000.png"),
                ["Isaac Sim 5.1 mind2act/pr1", "cam_head step 0"],
            ),
            tile(
                kf("m2a_isaac_oracle", "cam_head_step_0031.png"),
                [f"oracle 1.0, {io['metrics']['resistance_ohm']} ohm", "Tier-2 hooks.py metric"],
            ),
            tile(
                kf("m2a_isaac_oracle", "cam_left_wrist_final_step_0031.png"),
                ["oracle left wrist, final", f"nop 0.0, {inop['metrics']['resistance_ohm']} ohm"],
            ),
            tile(
                runs / "gen_e2e_nop" / "artifacts" / "keyframes" / "top_step_0000.png",
                ["Genesis nop step 0 -> 0.0", "MJWarp nop -> 0.0"],
            ),
        ],
    ]
    w = sum(t.width for t in rows[0])
    h = sum(max(t.height for t in r) for r in rows)
    sheet = Image.new("RGB", (w, h + 30), (20, 20, 24))
    ImageDraw.Draw(sheet).text(
        (6, 6),
        "Wave D3 live, 5090b GPU 0: Genesis 1.7.0 / MuJoCo Warp 4.2.0 / Isaac Sim 5.1",
        fill=(255, 220, 120),
        font=_font(15),
    )
    y = 30
    for r in rows:
        x = 0
        for t in r:
            sheet.paste(t, (x, y))
            x += t.width
        y += max(t.height for t in r)
    sheet.save(HERE / "genesis_mjwarp_live_gallery.png")

    def bench(d: dict) -> dict:
        keys = (
            "num_envs",
            "substeps",
            "build_prewarm_s",
            "loop_s",
            "env_steps_per_s",
            "physics_steps_per_s",
        )
        return {k: d[k] for k in keys} | {"displacement_m": d["displacement_m"]}

    def e2e(d: dict) -> dict:
        m = d["metrics"]
        return {
            "reward": d["reward"],
            "total_steps": d["total_steps"],
            "episode_wall_s": d["episode_wall_s"],
            "physics_backend": m["physics_backend"],
            **({"resistance_ohm": m["resistance_ohm"]} if "resistance_ohm" in m else {}),
        }

    summary = {
        "host": "5090b",
        "gpu": "CUDA_VISIBLE_DEVICES=0 (RTX 5090)",
        "versions": {
            "genesis": "1.7.0",
            "mujoco_warp": "4.2.0",
            "warp": "1.20.1",
            "torch": "2.7.1+cu128",
            "isaacsim": "5.1 (RoboDojo conda env)",
        },
        "genesis/deformable-push": {
            "single_env_oracle": e2e(go)
            | {"block_final_xy": block[:2], "block_goal_err_m": round(block_err, 4)},
            "single_env_nop": e2e(gn),
            "batched_8": bench(gb8),
            "batched_64": bench(gb64),
        },
        "mjwarp/g1-balance": {
            "robot_model": "Unitree G1 29-DoF URDF (g1_29dof_rev_1_0.urdf) + free base",
            "single_env_oracle": e2e(mo)
            | {"pelvis_pos": pel["pos"], "pelvis_tilt_deg": round(_tilt_deg(pel["quat"]), 2)},
            "single_env_nop": e2e(mn),
            "batched_hold_lean": {str(n): bench(d) for n, d in mb.items()},
            "batched_1024_env0_pelvis_after_50_steps": fallen["pos"],
        },
        "mind2act/pr1": {
            "isaacsim_oracle": e2e(io),
            "isaacsim_nop": e2e(inop),
            "reference_oracle": e2e(ro),
            "reference_nop": e2e(rn),
        },
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1)[:3000])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
