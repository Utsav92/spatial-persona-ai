"""Render a lip-sync turn on a fitted subject: textured mesh + GNM preset weights from turn.json, muxed with the Kokoro audio.
usage: render_lipsync.py <assets_dir> <turn.json> <out.mp4> [--frames-dir DIR]   (synthetic-shaded mesh preview from the fitted subject)"""
import sys, json, struct, subprocess, numpy as np, cv2
from spatial_persona import camera as C, synth
assets, turn, out = sys.argv[1:4]
d = open(f"{assets}/mesh.bin", "rb").read(); _, nv, nf = struct.unpack("<III", d[4:16]); o = 16
V = np.frombuffer(d, "<f4", nv * 3, o).reshape(-1, 3).astype(np.float32); o += nv * 12
F = np.frombuffer(d, "<u4", nf * 3, o).reshape(-1, 3).astype(np.int64); o += nf * 12
RGB = np.frombuffer(d, "<f4", nv * 3, o).reshape(-1, 3)
b = open(f"{assets}/blendshapes.bin", "rb").read(); K, _ = struct.unpack("<II", b[4:12])
names = [b[12 + 32 * i:44 + 32 * i].rstrip(b"\0").decode() for i in range(K)]
D = np.frombuffer(b, "<f2", K * nv * 3, 12 + 32 * K).reshape(K, nv, 3).astype(np.float32)
t = json.load(open(turn)); W = {k: np.array(v) for k, v in t["weights"].items()}; T = len(next(iter(W.values())))
Wd, Ht = 540, 540; Kc = C.intrinsics(Ht, 22.0); Kc.update(W=Wd, cx=Wd / 2, H=Ht)
view = C.look_at(np.array([0.0, 0.235, 0.78]), np.array([0.0, 0.225, 0.07]))
tmp = out + ".silent.mp4"; fdir = sys.argv[sys.argv.index("--frames-dir") + 1] if "--frames-dir" in sys.argv else None
p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{Wd}x{Ht}", "-r", str(t["fps"]), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
ph = t.get("phonemes", [])
for i in range(T):
    v = V.copy()
    for k, w in W.items():
        if k in names: v += float(w[i]) * D[names.index(k)]
    img, _, _ = synth.render_mesh(v, F, RGB, view, Kc, bg=(0.02, 0.02, 0.03)); im = (img[..., ::-1] * 255).astype(np.uint8).copy()
    tt = i / t["fps"]; cur = [c for c, a, bb in ph if a <= tt < bb]
    cv2.putText(im, cur[0] if cur else "", (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    if fdir: cv2.imwrite(f"{fdir}/f{i:04d}.png", im)
    p.stdin.write(im.tobytes())
p.stdin.close(); p.wait()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-i", f"{turn.rsplit('/', 1)[0]}/{t['audio']}", "-c:v", "copy", "-c:a", "aac", "-shortest", out], check=True)
print("wrote", out, T, "frames")
