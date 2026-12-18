"""Synthetic sanity experiment: GNM point cloud -> static Gaussians, train on N views, test on held-out views."""
import sys, json, time, numpy as np, torch
from spatial_persona import gnm_io, pointcloud as P, camera as C, synth, static_gs as S
size = int(sys.argv[1]) if len(sys.argv) > 1 else 128
iters = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
h = gnm_io.Head(); rng = np.random.default_rng(1)
ident = (rng.standard_normal(h.id_dim) * 0.6).astype(np.float32)
v = h(identity=ident); col = h.synthetic_vertex_colors()
K = C.intrinsics(size)
tv = C.orbit_cameras(24, seed=1); te = C.orbit_cameras(8, yaw_deg=(-42, 42), pitch_deg=(-10, 10), seed=7)
t0 = time.time()
tr = [synth.render_mesh(v, h.faces, col, m, K)[0] for m in tv]
ho = [synth.render_mesh(v, h.faces, col, m, K)[0] for m in te]
print("rendered GT", time.time() - t0)
pc = P.remove_outliers(P.sample_surface(v, h.faces, col, 12000, "curvature"))
anat = P.sample_surface(v, h.faces, col, 60000).xyz
res = {}
for name, w in (("with_anatomy", 1.0), ("no_anatomy", 0.0)):
    m, hist = S.train_static(pc, tv, tr, K, iters=iters, max_gaussians=30000, anatomy_pts=anat, anatomy_w=w)
    r, _ = S.evaluate(m, te, ho, K); res[name] = dict(heldout=r, n=len(m), history=hist[-1])
    print(name, r, len(m))
json.dump(res, open("runs/synth_static.json", "w"), indent=1)
