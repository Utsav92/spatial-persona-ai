"""60 s 4K (3840x2160, 30 fps) demo assembled ONLY from real pipeline outputs of runs/persona_set01.
 Scenes: title | input+landmarks | fitted GNM mesh | 250k point cloud | Metal 4D Gaussians at true 4K | visionOS simulator | metrics + disclosure.
 Run: PYTHONPATH=. python scripts/make_demo_video.py   (needs /tmp/splatcli built from visionos/SplatCLI)"""
import json, os, pickle, struct, subprocess, sys, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from plyfile import PlyData
from spatial_persona import camera as C, synth

A = "runs/persona_set01/assets"; OUT = "runs/demo/spatial_persona_demo_4k.mp4"
W, H, FPS = 3840, 2160, 30
BG = np.array([10, 11, 16], np.uint8)
FONT = lambda s, bold=False: ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", s, index=1 if bold else 0)

ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
count = 0
def put(img):  # img uint8 HxWx3
    global count; ff.stdin.write(np.ascontiguousarray(img).tobytes()); count += 1

def canvas(): return np.tile(BG, (H, W, 1))
def text_layer(items):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for (x, y, s, size, bold, col) in items: d.text((x, y), s, font=FONT(size, bold), fill=col)
    return im
def blend(base, layer, alpha=1.0):
    a = np.asarray(layer)[..., 3:4].astype(np.float32) / 255 * alpha
    return (base * (1 - a) + np.asarray(layer)[..., :3] * a).astype(np.uint8)
def paste(base, img, x, y):
    h, w = img.shape[:2]; base[y:y + h, x:x + w] = img
def fade(n, i, k=12): return min(1.0, i / k, (n - 1 - i) / k)
def fadeframe(fr, a): return (fr.astype(np.float32) * a + BG * (1 - a)).astype(np.uint8)
def caption(title, sub): return text_layer([(160, 1800, title, 84, True, (255, 255, 255, 255)), (160, 1915, sub, 46, False, (190, 198, 215, 255))])

d = pickle.load(open("runs/real_set01/fit_raw.pkl", "rb")); IM = np.asarray(d["images"]); LM = np.asarray(d["landmarks"]) if d.get("landmarks") is not None else None
mesh = open(f"{A}/mesh.bin", "rb").read(); _, nv, nf = struct.unpack("<III", mesh[4:16])
V0 = np.frombuffer(mesh, "<f4", nv * 3, 16).reshape(-1, 3).astype(np.float32)
Fc = np.frombuffer(mesh, "<u4", nf * 3, 16 + nv * 12).reshape(-1, 3).astype(np.int64)
RGB = np.frombuffer(mesh, "<f4", nv * 3, 16 + nv * 12 + nf * 12).reshape(-1, 3)
VS = np.fromfile(f"{A}/frames_verts.bin", "<f2").reshape(-1, nv, 3).astype(np.float32); T = len(VS)
man = json.load(open(f"{A}/manifest.json"))
CEN = np.array([0, 0.25, 0.07], np.float32)
def orbit(i, n, r=0.85, yaw=(-40, 40), pitch=6):
    t = i / max(n - 1, 1); y = np.deg2rad(yaw[0] + (yaw[1] - yaw[0]) * (0.5 - 0.5 * np.cos(np.pi * t)))
    p = np.deg2rad(pitch); eye = CEN + r * np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)], np.float32)
    return C.look_at(eye, CEN)

# ---- 1 title (0-5 s)
n = 5 * FPS; lay = text_layer([(240, 760, "Spatial Persona AI", 230, True, (255, 255, 255, 255)),
    (246, 1030, "Consented image/video  ->  GNM head fit  ->  point cloud  ->  3D / 4D Gaussians  ->  Vision Pro", 64, False, (170, 190, 235, 255)),
    (246, 1900, "All imagery: AI-generated synthetic subject (Google GNM sample clip, Apache-2.0). No real person is depicted.", 46, False, (150, 156, 170, 255))])
for i in range(n): put(fadeframe(blend(canvas(), lay), fade(n, i)))

# ---- 2 input + landmarks (5-13 s)
n = 8 * FPS; lm_img = np.asarray(Image.open(f"{A}/landmarks.jpg").convert("RGB")); ov = np.asarray(Image.open(f"{A}/mesh_overlay.jpg").convert("RGB"))
cap = caption("1  Observe", "Input clip (384x480 analysis resolution) / GNM 729-landmark fit / fitted mesh overlay")
for i in range(n):
    fr = canvas(); k = int(i / n * 99); sc = 2.9
    inp = cv2.resize(IM[k], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    for j, im in enumerate((inp, cv2.resize(lm_img, (inp.shape[1], inp.shape[0])), cv2.resize(ov, (inp.shape[1], inp.shape[0])))):
        paste(fr, im, 190 + j * 1174, 200)
    put(fadeframe(blend(fr, cap), fade(n, i)))

# ---- 3 fitted mesh turntable w/ animation (13-21 s)
n = 8 * FPS; cap = caption("2  Anatomical mesh", "17,821 vertices, 35,324 triangles, fitted GNM identity + per-frame expression; vertex colour projected from the video")
Kc = C.intrinsics(1500, 28.0); Kc.update(W=1200, H=1500, cx=600.0)
for i in range(n):
    v = VS[int(i / FPS * 10) % T]; img, _, _ = synth.render_mesh(v, Fc, RGB, orbit(i, n), Kc, bg=(10 / 255, 11 / 255, 16 / 255))
    fr = canvas(); paste(fr, (img * 255).astype(np.uint8), (W - 1200) // 2, 120); put(fadeframe(blend(fr, cap), fade(n, i)))

# ---- 4 point cloud (21-28 s)
n = 7 * FPS; ply = PlyData.read(f"{A}/pointcloud.ply")["vertex"]; P = np.stack([ply["x"], ply["y"], ply["z"]], 1).astype(np.float32)
Pc = np.stack([ply["red"], ply["green"], ply["blue"]], 1).astype(np.uint8)
cap = caption("3  Dense RGB point cloud", f"{len(P):,} points sampled on the fitted surface (observed colour only where visible; unseen surface is inferred)")
for i in range(n):
    view = orbit(i, n, yaw=(40, -40)); Kp = C.intrinsics(1500, 28.0); z = (P @ view[:3, :3].T + view[:3, 3])
    u = (Kp["fx"] * z[:, 0] / z[:, 2] + 750).astype(int); vv = (Kp["fy"] * z[:, 1] / z[:, 2] + 750).astype(int)
    o = np.argsort(-z[:, 2]); buf = np.zeros((1500, 1500, 3), np.uint8); buf[:] = BG
    ok = (u >= 1) & (u < 1499) & (vv >= 1) & (vv < 1499); o = o[ok[o]]
    for dx in (0, 1):
        for dy in (0, 1): buf[vv[o] + dy, u[o] + dx] = Pc[o]
    fr = canvas(); paste(fr, buf, (W - 1500) // 2, 100); put(fadeframe(blend(fr, cap), fade(n, i)))

# ---- 5 Metal 4D Gaussians, true 4K (28-46 s)
n = 18 * FPS; spg = f"{A}/gaussians_4d.spg4"; f = 0.5 * H / np.tan(np.deg2rad(28) / 2)
frames = []
cen = np.array([0, 0.19, 0.07], np.float32)
for i in range(n):
    t = i / (n - 1); y = np.deg2rad(-35 + 70 * (0.5 - 0.5 * np.cos(np.pi * t))); r = 0.9
    eye = cen + r * np.array([np.sin(y), 0.05, np.cos(y)], np.float32)
    frames.append(dict(frame=int(i / FPS * 10) % T, view=C.look_at(eye, cen).reshape(-1).tolist()))
json.dump(dict(W=W, H=H, fx=float(f), fy=float(f), cx=W / 2, cy=H / 2, bg=[10 / 255, 11 / 255, 16 / 255], frames=frames), open("runs/demo/path.json", "w"))
cap = caption("4  4D Gaussian avatar (custom Metal renderer, true 4K)", "14,913 mesh-bound Gaussians, 100 baked frames @10 fps, per-pixel sorted alpha blending. Mac GPU render - not Vision Pro.")
sp = subprocess.Popen(["/tmp/splatcli", "sequence", spg, "runs/demo/path.json"], stdout=subprocess.PIPE)
inset = cv2.resize(IM[0], (384 * 2, 480 * 2), interpolation=cv2.INTER_CUBIC)
for i in range(n):
    raw = sp.stdout.read(W * H * 3); fr = np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy()
    k = frames[i]["frame"]; ins = cv2.resize(IM[k], (384 * 2, 480 * 2), interpolation=cv2.INTER_CUBIC)
    fr[150:150 + 960, 3840 - 160 - 768:3840 - 160] = ins; cv2.rectangle(fr, (3840 - 160 - 768, 150), (3840 - 160, 1110), (255, 255, 255), 3)
    lab = text_layer([(3840 - 160 - 768, 1125, "source frame", 40, False, (200, 205, 220, 255))])
    put(fadeframe(blend(blend(fr, cap), lab), fade(n, i)))
sp.wait()

# ---- 6 visionOS simulator (46-52 s)
n = 6 * FPS; shots = [("runs/sim/mt2.png", "Metal Splat Studio (windowed, simulator)"), ("runs/sim/envs.png", "Four immersive environments (simulator)"), ("runs/sim/imm5.png", "Compositor Services immersive path (simulator)")]
cap = caption("5  Apple Vision Pro app", "visionOS Simulator only - no physical-device run, no on-device performance claim")
for i in range(n):
    p, lbl = shots[min(2, i * 3 // n)]; im = np.asarray(Image.open(p).convert("RGB")); s = min(3300 / im.shape[1], 1450 / im.shape[0]); im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    fr = canvas(); paste(fr, im, (W - im.shape[1]) // 2, 100)
    put(fadeframe(blend(blend(fr, cap), text_layer([(160, 1690, lbl, 52, False, (170, 190, 235, 255))])), fade(n, i // 1, 8)))

# ---- 7 metrics + disclosure (52-60 s)
n = 8 * FPS; ab = man["ablation"]
items = [(240, 150, "Measured on held-out frames (this clip, same camera)", 78, True, (255, 255, 255, 255)),
         (240, 260, "Masked PSNR / SSIM - every 5th frame withheld from training - single run, single seed", 44, False, (170, 175, 190, 255))]
for j, a in enumerate(ab):
    y = 430 + j * 170; items += [(240, y, a["name"].split(" (")[0], 62, False, (220, 224, 235, 255)), (2500, y, f"{a['psnr']:.2f} dB", 62, True, (140, 210, 255, 255)), (3040, y, f"SSIM {a['ssim']:.3f}", 62, False, (200, 205, 220, 255))]
items += [(240, 1220, "Not measured: LPIPS, 3D geometric error, novel-view accuracy, lip-sync, on-device Vision Pro performance.", 52, False, (255, 190, 130, 255)),
          (240, 1330, "Metal renderer vs PyTorch reference: 59.8 dB.  Mac GPU (Apple M5 Pro) stereo bench: 150k splats 30 ms, 1M 75 ms (synthetic replicated load).", 46, False, (190, 198, 215, 255)),
          (240, 1900, "Synthetic AI-generated subject (Google GNM sample data, Apache-2.0). Inferred geometry (sides/back/ears) is prior-driven, not observed.", 44, False, (150, 156, 170, 255))]
lay = text_layer(items)
for i in range(n): put(fadeframe(blend(canvas(), lay), fade(n, i)))
ff.stdin.close(); ff.wait(); print("frames", count, "seconds", count / FPS, "->", OUT)
