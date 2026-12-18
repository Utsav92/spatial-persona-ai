"""Numerical check: Metal renderer (splatcli) vs PyTorch reference rasteriser on the same SPG4 frame + camera."""
import json, subprocess, sys, numpy as np, torch, cv2
from spatial_persona import exporters as X, gsplat_torch as G, camera as C
spg4 = sys.argv[1]; frame = int(sys.argv[2]); W, H = 240, 300
s = X.read_spg4(spg4); m, sc, q = [a.astype(np.float32) for a in s["frames"][frame]]
view = C.look_at((0.15, 0.27, 0.95), (0, 0.25, 0.07)); K = C.intrinsics(W, 28.0); K.update(H=H, cy=H / 2)
json.dump(dict(view=view.reshape(-1).tolist(), fx=K["fx"], fy=K["fy"], cx=K["cx"], cy=K["cy"], W=W, H=H), open("/tmp/cam.json", "w"))
subprocess.run(["/tmp/splatcli", "render", spg4, "/tmp/cam.json", "/tmp/out.f32", str(frame)], check=True)
mt = np.fromfile("/tmp/out.f32", np.float32).reshape(H, W, 4)
# reference: same quantised (f16) inputs, DC colour only
qn = q / np.linalg.norm(q, axis=1, keepdims=True)
m2d, z, conic, rad, valid = G.project(torch.tensor(m), torch.tensor(sc), torch.tensor(qn), torch.tensor(view), K)
col = torch.tensor(s["rgb"]).clamp(min=0)
rgb, dep, alp = G.rasterize(m2d, z, conic, torch.tensor(s["opacity"]), col, valid, K, radii=rad, max_radius=1024)
ref = rgb.numpy(); ra = alp.numpy()
err = np.abs(mt[..., :3] - ref); mse = float(((mt[..., :3] - ref) ** 2).mean())
print(f"N={len(m)} frame={frame}  PSNR(metal vs torch)={-10*np.log10(max(mse,1e-12)):.2f} dB  max|diff|={err.max():.4f}  mean|diff|={err.mean():.5f}  alpha max|diff|={np.abs(mt[...,3]-ra).max():.4f}")
sbs = np.concatenate([ref, mt[..., :3], np.clip(err * 8, 0, 1)], 1)
cv2.imwrite("runs/metal_vs_torch.png", (np.clip(sbs, 0, 1)[..., ::-1] * 255).astype(np.uint8))
