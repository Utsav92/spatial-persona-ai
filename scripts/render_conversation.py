"""Render a conversation turn: mesh + GNM expression-preset blendshapes driven by turn.json, muxed with reply audio.
Mesh-only synthetic-shaded preview of the fitted subject (vertex colours projected from the input video)."""
import sys, json, struct, subprocess, numpy as np, cv2
from spatial_persona import camera as C, synth
assets, turn, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = open(f"{assets}/mesh.bin", "rb").read(); _, nv, nf = struct.unpack("<III", d[4:16]); o = 16
V = np.frombuffer(d, "<f4", nv * 3, o).reshape(-1, 3).astype(np.float32); o += nv * 12
F = np.frombuffer(d, "<u4", nf * 3, o).reshape(-1, 3).astype(np.int64); o += nf * 12
RGB = np.frombuffer(d, "<f4", nv * 3, o).reshape(-1, 3)
b = open(f"{assets}/blendshapes.bin", "rb").read(); K, _ = struct.unpack("<II", b[4:12])
names = [b[12 + 32 * i:44 + 32 * i].rstrip(b"\0").decode() for i in range(K)]
D = np.frombuffer(b, "<f2", K * nv * 3, 12 + 32 * K).reshape(K, nv, 3).astype(np.float32)
t = json.load(open(turn)); W = {k: np.array(v) for k, v in t["weights"].items()}; T = len(next(iter(W.values())))
Wd, Ht = 400, 500; Kc = C.intrinsics(Ht, 28.0); Kc.update(W=Wd, cx=Wd / 2, H=Ht)
view = C.look_at(np.array([0.0, 0.27, 0.95]), np.array([0.0, 0.25, 0.07]))
tmp = out + ".silent.mp4"
p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{Wd}x{Ht}", "-r", str(t["fps"]), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
for i in range(T):
    v = V.copy()
    for k, w in W.items(): v += float(w[i]) * D[names.index(k)]
    img, _, _ = synth.render_mesh(v, F, RGB, view, Kc, bg=(0.02, 0.02, 0.03))
    p.stdin.write((img[..., ::-1] * 255).astype(np.uint8).tobytes())
p.stdin.close(); p.wait()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-i", f"{turn.rsplit('/',1)[0]}/{t['audio']}", "-c:v", "copy", "-c:a", "aac", "-shortest", out], check=True)
print("wrote", out, T, "frames")
