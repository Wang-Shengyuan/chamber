import json, subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont
F = lambda s: ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", s)
def rgb(p): return np.asarray(Image.open(p).convert("RGB"), float)
def psnr(a, b): return float(10*np.log10(255**2/((a-b)**2).mean()))
def on_white(p, size):
    im = Image.open(p).convert("RGBA").resize((size, size), Image.LANCZOS)
    bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im); return bg.convert("RGB")
def alpha(p, s=512): return np.asarray(Image.open(p).convert("RGBA").resize((s, s)))[..., 3] > 127
M = {}
# BlenderGym
up_goal, up_start = "out/bench_data/lighting11/renders/goal/render1.png", "out/bench_data/lighting11/renders/start/render1.png"
ch_goal, ch_start = "fin/bg_goal_chamber_trial.png", "renders/bg_lighting11_start.png"
g_u, g_c, s_u, s_c = rgb(up_goal), rgb(ch_goal), rgb(up_start), rgb(ch_start)
M["blendergym"] = {"goal_psnr_db": psnr(g_u, g_c), "goal_mae_8bit": float(np.abs(g_u-g_c).mean()),
                   "start_psnr_db": psnr(s_u, s_c), "start_mae_8bit": float(np.abs(s_u-s_c).mean()),
                   "upstream_start_vs_goal_mae_8bit": float(np.abs(s_u-g_u).mean())}
# 3DCodeBench: upstream Image_0{05,15,25,35} == Chamber azimuth 270/180/90/0 (core/render.py camera)
views = {"005": 270, "015": 180, "025": 90, "035": 0}
M["3dcodebench"] = {"view_azimuth_deg": views, "mask_iou_full_material_ArmChair_000": {}, "mask_iou_gt_factory_ArmChair_seed0": {}}
for u, a in views.items():
    o = alpha(f"3d/Image_{u}.png")
    for key, d in (("mask_iou_full_material_ArmChair_000", "ArmChair_000"), ("mask_iou_gt_factory_ArmChair_seed0", "ArmChair_seed0")):
        c = alpha(f"fin/{d}/az{a:06.1f}.png"); M["3dcodebench"][key][u] = float((o & c).sum()/(o | c).sum())
# 4DCodeBench
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "4d/B_03.mp4", "-vf", "scale=640:360", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
ref = np.frombuffer(raw, np.uint8).reshape(-1, 360, 640, 3).astype(float)
ch = np.stack([rgb(f"4dr/B_03_frames/frame_{f:04d}.png") for f in range(130)])
ps = [psnr(ref[f], ch[f]) for f in range(130)]
ious = []
for f in range(4, 130, 2):
    a = np.abs(ref[f]-ref[f-4]).max(-1) > 40; b = np.abs(ch[f]-ch[f-4]).max(-1) > 40
    if a.sum()+b.sum() > 200: ious.append((a & b).sum()/(a | b).sum())
M["4dcodebench"] = {"frames": 130, "psnr_db_mean": float(np.mean(ps)), "psnr_db_min": float(np.min(ps)),
                    "moving_pixel_iou_mean": float(np.mean(ious)), "moving_pixel_iou_pairs": len(ious)}
json.dump(M, open("gallery_metrics.json", "w"), indent=2)
# ---- gallery
W, P, LH = 400, 16, 30
rows = []
def panel(img, label):
    img = img.resize((W, int(W*img.height/img.width)), Image.LANCZOS)
    c = Image.new("RGB", (W, img.height+LH), "white"); c.paste(img, (0, LH))
    ImageDraw.Draw(c).text((4, 5), label, fill=(20, 20, 20), font=F(17)); return c
def row(title, note, panels):
    h = max(p.height for p in panels); w = len(panels)*W + (len(panels)-1)*P
    r = Image.new("RGB", (w, h+70), (245, 245, 245)); d = ImageDraw.Draw(r)
    d.text((4, 4), title, fill=(0, 0, 0), font=F(24)); d.text((4, 36), note, fill=(70, 70, 70), font=F(17))
    for i, p in enumerate(panels): r.paste(p, (i*(W+P), 70))
    return r
diff = Image.fromarray(np.clip(np.abs(g_u-g_c)*4, 0, 255).astype(np.uint8))
b = M["blendergym"]
rows.append(row("BlenderGym lighting11 (upstream BG_bench_data, lighting_11_20.blend, verbatim)",
    f"goal edit: PSNR {b['goal_psnr_db']:.1f} dB, MAE {b['goal_mae_8bit']:.2f}/255 | start edit: PSNR {b['start_psnr_db']:.1f} dB, MAE {b['start_mae_8bit']:.2f} | upstream start vs goal MAE {b['upstream_start_vs_goal_mae_8bit']:.1f}",
    [panel(Image.open(up_goal).convert("RGB"), "Upstream goal render1.png"), panel(Image.open(ch_goal).convert("RGB"), "Chamber 0.4 trial: Blender 4.2.23 OptiX"),
     panel(diff, "|difference| x4"), panel(Image.open(ch_start).convert("RGB"), "Chamber OptiX: upstream start.py")]))
c3 = M["3dcodebench"]
rows.append(row("3DCodeBench ArmChair_seed0 (upstream YipengGao/3DCodeBench, MIT, verbatim factory + reference views)",
    "mask IoU vs upstream view 005 (az 270): full-material factory {:.2f}, geometry-only GT factory {:.2f}; colour = seeded fabric sample, not matched".format(c3["mask_iou_full_material_ArmChair_000"]["005"], c3["mask_iou_gt_factory_ArmChair_seed0"]["005"]),
    [panel(on_white("3d/Image_005.png", 1024), "Upstream reference Image_005.png"), panel(on_white("fin/ArmChair_000/az0270.0.png", 1024), "Chamber OptiX: ArmChair_000.py (materials)"),
     panel(on_white("fin/ArmChair_seed0/az0270.0.png", 1024), "Chamber OptiX: GT ArmChair_seed0.py"), panel(on_white("fin/ArmChair_000/az0000.0.png", 1024), "Chamber OptiX: front (upstream 035)")]))
def frame(f): return Image.fromarray(ref[f].astype(np.uint8))
c4 = M["4dcodebench"]
rows.append(row("4DCodeBench B_03 bowling_strike_pin_scatter (upstream Dataset-Synthetic, verbatim video + GT world)",
    f"130 frames: PSNR {c4['psnr_db_mean']:.1f} dB mean (materials approximated: world ships no shading); moving-pixel IoU {c4['moving_pixel_iou_mean']:.2f}; geometry, motion, camera exact",
    [panel(frame(60), "Upstream reference.mp4, frame 60"), panel(Image.open("4dr/B_03_frames/frame_0060.png").convert("RGB"), "Chamber OptiX: GT world meshes, frame 60"),
     panel(frame(120), "Upstream frame 120"), panel(Image.open("4dr/B_03_frames/frame_0120.png").convert("RGB"), "Chamber OptiX: frame 120")]))
H = sum(r.height for r in rows) + P*(len(rows)+1) + 60; Wt = max(r.width for r in rows) + 2*P
G = Image.new("RGB", (Wt, H), "white"); d = ImageDraw.Draw(G)
d.text((P, 14), "Wave D5: Original upstream scene/render vs Chamber 0.4 native render (Blender 4.2.23 LTS Cycles OptiX, RTX 5090, GPU 7)", fill=(0, 0, 0), font=F(26))
y = 60
for r in rows: G.paste(r, (P, y)); y += r.height + P
G.save("upstream_3d4d_parity_gallery.png"); print(G.size); print(json.dumps(M, indent=1))
