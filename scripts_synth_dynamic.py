"""Synthetic 4D ablation. GT frames use TRUE GNM params; the models only see NOISY fitted params (simulated fit error)."""
import sys, json, time, numpy as np, torch
from spatial_persona import gnm_io, pointcloud as P, camera as C, synth, dynamic_gs as D, gsplat_torch as G
from gnm.shape import semantic_sampler as SS
size, T, iters = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
h = gnm_io.Head(); rng = np.random.default_rng(3)
ident = (rng.standard_normal(h.id_dim) * 0.6).astype(np.float32); col = h.synthetic_vertex_colors()
es = SS.ExpressionSampler()
ex = {n: es.sample_expression(k, num_samples=1)[0].astype(np.float32) for k, n in ((SS.Expression.HAPPY, "happy"), (SS.Expression.SURPRISE, "surprise"), (SS.Expression.WINK_LEFT, "wink"))}
key = [np.zeros(h.ex_dim, np.float32), ex["happy"], ex["surprise"], ex["wink"], np.zeros(h.ex_dim, np.float32)]
ts = np.linspace(0, len(key) - 1, T); expr_true = np.stack([(1 - (t % 1)) * key[int(t)] + (t % 1) * key[min(int(t) + 1, len(key) - 1)] for t in ts])
rot_true = np.zeros((T, h.n_joints, 3), np.float32); rot_true[:, 1, 1] = 0.25 * np.sin(np.linspace(0, 2 * np.pi, T))   # head yaw
sig = 0.35 * np.abs(expr_true).mean() * 0 + 0.25   # noise level relative to param scale
expr_obs = expr_true + rng.standard_normal(expr_true.shape).astype(np.float32) * 0.15 * (np.abs(expr_true).std() + 1e-3)
rot_obs = rot_true + rng.standard_normal(rot_true.shape).astype(np.float32) * 0.02
Vt = np.stack([h(ident, expr_true[i], rot_true[i]) for i in range(T)]); Vo = np.stack([h(ident, expr_obs[i], rot_obs[i]) for i in range(T)])
print("mesh fit error (mean vertex dist, mm):", 1000 * float(np.linalg.norm(Vt - Vo, axis=-1).mean()))
K = C.intrinsics(size)
tr_cams = [C.look_at(np.array([0, .25, .07]) + .85 * np.array([np.sin(np.deg2rad(y)), 0, np.cos(np.deg2rad(y))]), (0, .25, .07)) for y in (-25, 0, 25)]
te_cam = C.look_at(np.array([0, .25, .07]) + .85 * np.array([np.sin(np.deg2rad(14)), 0, np.cos(np.deg2rad(14))]), (0, .25, .07))
GT_tr = [[synth.render_mesh(Vt[i], h.faces, col, c, K)[0] for c in tr_cams] for i in range(T)]
GT_te = np.stack([synth.render_mesh(Vt[i], h.faces, col, te_cam, K)[0] for i in range(T)])
pc = P.remove_outliers(P.sample_surface(Vt[0] * 0 + h(ident), h.faces, col, 15000, "curvature"))
V0 = h(ident)
pca = np.linalg.svd  # conditioning uses raw first 32 expression coeffs (GNM PCA ordering)
res = {}
for name, deform, lam in (("mesh_only", False, 0.0), ("mesh+deform", True, 0.0), ("mesh+deform+temporal", True, 1.0)):
    m = D.DynamicGaussians(pc, h.faces, V0, cond_dim=33, use_deform=deform)
    D.train_dynamic(m, Vo, expr_obs, [tr_cams] * T, GT_tr, K, iters=iters, lam_temporal=lam)
    out = D.render_sequence(m, Vo, expr_obs, te_cam, K)
    ps = np.mean([G.psnr(torch.tensor(out[i]), torch.tensor(GT_te[i])) for i in range(T)])
    ss = np.mean([float(G.ssim(torch.tensor(out[i]), torch.tensor(GT_te[i]))) for i in range(T)])
    jit = float(np.abs(np.diff(out, axis=0) - np.diff(GT_te, axis=0)).mean())
    res[name] = dict(psnr=float(ps), ssim=float(ss), temporal_err=jit); print(name, res[name], flush=True)
    np.save(f"runs/synth4d_{name}.npy", (out * 255).astype(np.uint8))
res["fit_error_mm"] = 1000 * float(np.linalg.norm(Vt - Vo, axis=-1).mean())
np.save("runs/synth4d_gt.npy", (GT_te * 255).astype(np.uint8))
json.dump(res, open("runs/synth_dynamic.json", "w"), indent=1)
