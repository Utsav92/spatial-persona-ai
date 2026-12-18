"""Dynamic (4D) Gaussians bound to the GNM mesh (GaussianAvatars-style) + learned residual deformation.

Per frame t the posed GNM mesh V_t is supplied (from fitted identity/expression/pose). Each Gaussian g lives in the
local frame of its parent triangle (barycentric point + local offset, local rotation, local scale), so it follows
jaw / lips / eyelids / head rotation exactly as the mesh does. A small MLP adds residuals (offset, scale, rotation,
colour) conditioned on [expression PCA, time] to capture what the mesh cannot (wrinkles, fit error).
Identity is constant: only V_t changes per frame.
"""
from __future__ import annotations
import time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from . import gsplat_torch as G
from .static_gs import best_device, normal_to_quat, inv_sigmoid
from .pointcloud import PointCloud
from scipy.spatial import cKDTree


def tri_frames(V, faces):
    """V: (B,Vn,3) torch; returns origin-free frame R (B,F,3,3) [e1,e2,n columns] and mean edge length (B,F)."""
    a, b, c = V[:, faces[:, 0]], V[:, faces[:, 1]], V[:, faces[:, 2]]
    e1 = F.normalize(b - a, dim=-1); n = F.normalize(torch.cross(b - a, c - a, dim=-1), dim=-1)
    e2 = torch.cross(n, e1, dim=-1)
    R = torch.stack([e1, e2, n], -1)
    k = ((b - a).norm(dim=-1) + (c - b).norm(dim=-1) + (a - c).norm(dim=-1)) / 3
    return R, k


class DeformNet(nn.Module):
    def __init__(self, cond_dim, hidden=96, per_g_dim=8, n_gauss=0):
        super().__init__()
        self.emb = nn.Parameter(torch.zeros(n_gauss, per_g_dim))  # per-Gaussian latent
        nn.init.normal_(self.emb, std=0.1)
        self.net = nn.Sequential(nn.Linear(cond_dim + per_g_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 3 + 3 + 3 + 3))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, cond):  # cond (cond_dim,) -> (N,12)
        x = torch.cat([cond[None].expand(self.emb.shape[0], -1), self.emb], -1)
        o = self.net(x)
        return o[:, :3] * 0.5, o[:, 3:6] * 0.2, o[:, 6:9] * 0.1, o[:, 9:12] * 0.1  # d_offset(edge-lengths), d_logscale, d_rot, d_rgb


class DynamicGaussians(nn.Module):
    def __init__(self, pc: PointCloud, faces, V0, cond_dim, use_deform=True, sh_deg=1):
        super().__init__()
        self.register_buffer("faces", torch.as_tensor(faces, dtype=torch.long))
        self.register_buffer("tri", torch.as_tensor(pc.tri, dtype=torch.long))
        self.register_buffer("bary", torch.as_tensor(pc.bary, dtype=torch.float32))
        N = len(pc); self.sh_deg = sh_deg; self.use_deform = use_deform
        V0t = torch.as_tensor(V0, dtype=torch.float32)[None]
        R0, k0 = tri_frames(V0t, self.faces)
        d, _ = cKDTree(pc.xyz).query(pc.xyz, k=4); s = np.clip(d[:, 1:].mean(1), 1e-4, None)
        self._off = nn.Parameter(torch.zeros(N, 3))           # local offset (triangle frame, in units of edge length)
        self._log_s = nn.Parameter(torch.tensor(np.log(np.stack([s, s, s * 0.3], 1) / k0[0, self.tri].numpy()[:, None]), dtype=torch.float32))
        self._q = nn.Parameter(torch.tensor([1., 0, 0, 0]).repeat(N, 1))   # local rotation (identity => aligned to triangle)
        self._op = nn.Parameter(inv_sigmoid(torch.full((N,), 0.5)))
        K = (sh_deg + 1) ** 2; sh = torch.zeros(N, K, 3); sh[:, 0] = torch.as_tensor((pc.rgb - 0.5) / G.SH_C0)
        self._sh = nn.Parameter(sh)
        self.deform = DeformNet(cond_dim, n_gauss=N) if use_deform else None
        self.N = N

    def pose(self, V, cond=None):
        """V: (Vn,3) posed mesh for this frame -> dict(means, scales, quats(as R), opacity, sh)."""
        R, k = tri_frames(V[None], self.faces); R, k = R[0, self.tri], k[0, self.tri]
        tv = self.faces[self.tri]
        base = (self.bary[..., None] * V[tv]).sum(1)
        off, ls, q, sh = self._off, self._log_s, self._q, self._sh
        d_rot = torch.zeros_like(off)
        if self.deform is not None and cond is not None:
            do, dls, dr, dc = self.deform(cond)
            off = off + do
            ls = ls + dls; d_rot = dr
            sh = torch.cat([sh[:, :1] + (dc / G.SH_C0)[:, None], sh[:, 1:]], 1)
        means = base + (R @ (off * k[:, None]).unsqueeze(-1)).squeeze(-1)
        Rl = G.quat_to_rotmat(q)
        if self.deform is not None and cond is not None:
            Rl = G.quat_to_rotmat(F.normalize(torch.cat([torch.ones_like(d_rot[:, :1]), d_rot * 0.5], -1), dim=-1)) @ Rl
        Rw = R @ Rl
        scales = torch.exp(ls) * k[:, None]
        return dict(means=means, scales=scales, Rw=Rw, opacity=torch.sigmoid(self._op), sh=sh, d_off=off)


class _View:  # adapter so gsplat_torch.render can consume a posed frame
    def __init__(self, p):
        self.means, self.scales, self.opacity, self.sh = p["means"], p["scales"], p["opacity"], p["sh"]
        self.Rw = p["Rw"]


def _render_posed(p, view, K, bg, sh_deg, retain=False):
    # convert Rw to quaternion-free path: build covariance directly
    R, t = view[:3, :3], view[:3, 3]
    means, scales = p["means"], p["scales"]
    M = p["Rw"] * scales.unsqueeze(-2); cov3 = M @ M.transpose(-1, -2)
    pc = means @ R.T + t; z = pc[:, 2].clamp(min=0.05); x, y = pc[:, 0], pc[:, 1]
    lx, ly = 1.3 * K["W"] / (2 * K["fx"]), 1.3 * K["H"] / (2 * K["fy"])
    xc = (x / z).clamp(-lx, lx) * z; yc = (y / z).clamp(-ly, ly) * z
    m2d = torch.stack([K["fx"] * x / z + K["cx"], K["fy"] * y / z + K["cy"]], -1)
    zero = torch.zeros_like(z)
    J = torch.stack([K["fx"] / z, zero, -K["fx"] * xc / (z * z), zero, K["fy"] / z, -K["fy"] * yc / (z * z)], -1).reshape(-1, 2, 3)
    T = J @ R; cov2 = T @ cov3 @ T.transpose(-1, -2)
    a, b, c = cov2[:, 0, 0] + 0.3, cov2[:, 0, 1], cov2[:, 1, 1] + 0.3
    det = (a * c - b * b).clamp(min=1e-8); conic = torch.stack([c / det, -b / det, a / det], -1)
    mid = 0.5 * (a + c); rad = 3.0 * torch.sqrt(mid + torch.sqrt((mid * mid - det).clamp(min=0.1)))
    valid = (pc[:, 2] > 0.05) & (m2d[:, 0] + rad > 0) & (m2d[:, 0] - rad < K["W"]) & (m2d[:, 1] + rad > 0) & (m2d[:, 1] - rad < K["H"])
    cam = -(R.T @ t); col = G.eval_sh(sh_deg, p["sh"], F.normalize(means - cam, dim=-1)).clamp(min=0)
    rgb, dep, alp = G.rasterize(m2d, pc[:, 2], conic, p["opacity"], col, valid, K, bg, radii=rad)
    return dict(rgb=rgb, depth=dep, alpha=alp)


def cond_vector(expr_pca, t, n_pca=32):
    e = torch.as_tensor(expr_pca[:n_pca], dtype=torch.float32)
    return torch.cat([e, torch.tensor([float(t)])])


def train_dynamic(model: DynamicGaussians, verts_seq, expr_seq, views_seq, targets_seq, K, iters=600, lam_temporal=0.0,
                  lam_scale=0.01, lr=2e-3, device=None, log=print, seed=0, bg=(0, 0, 0), train_frames=None, masks=None):
    """verts_seq: (T,V,3); expr_seq: (T,E); views_seq/targets_seq: per-frame lists (views per frame as (4,4))."""
    dev = device or best_device(); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model.to(dev); Vs = torch.as_tensor(verts_seq, dtype=torch.float32, device=dev)
    conds = [cond_vector(e, i / max(len(expr_seq) - 1, 1)).to(dev) for i, e in enumerate(expr_seq)]
    bgt = torch.tensor(bg, dtype=torch.float32, device=dev)
    tg = [[torch.tensor(t, dtype=torch.float32, device=dev) for t in ts] for ts in targets_seq]; vw = [[torch.tensor(v, device=dev) for v in vs] for vs in views_seq]
    groups = [dict(params=[model._off], lr=lr * 0.1), dict(params=[model._sh], lr=2.5e-3), dict(params=[model._op], lr=2e-2),
              dict(params=[model._log_s], lr=3e-3), dict(params=[model._q], lr=1e-3)]
    if model.deform is not None: groups.append(dict(params=model.deform.parameters(), lr=lr))
    opt = torch.optim.Adam(groups, eps=1e-15); T = len(Vs); t0 = time.time(); hist = []
    tf = list(range(T)) if train_frames is None else list(train_frames); tset = set(tf)
    mk = None if masks is None else [torch.tensor(m, dtype=torch.float32, device=dev) for m in masks]
    pair_ok = [i for i in tf if (i + 1) in tset]
    for it in range(1, iters + 1):
        use_pair = lam_temporal > 0 and len(pair_ok) > 0
        i = int(rng.choice(pair_ok)) if use_pair else int(rng.choice(tf)); j = i + 1; c = int(rng.integers(len(vw[i])))
        pi = model.pose(Vs[i], conds[i]); out = _render_posed(pi, vw[i][c], K, bgt, model.sh_deg)
        if mk is not None: out = dict(out, rgb=out["rgb"] * mk[i])
        loss = 0.8 * (out["rgb"] - tg[i][c]).abs().mean() + 0.2 * (1 - G.ssim(out["rgb"], tg[i][c]))
        if use_pair:     # temporal consistency: appearance/shape change between neighbouring frames must match the target's
            pj = model.pose(Vs[j], conds[j]); oj = _render_posed(pj, vw[j][c], K, bgt, model.sh_deg)
            if mk is not None: oj = dict(oj, rgb=oj["rgb"] * mk[j])
            loss = loss + 0.4 * (oj["rgb"] - tg[j][c]).abs().mean()
            d_pred = oj["rgb"] - out["rgb"]; d_gt = tg[j][c] - tg[i][c]
            loss = loss + lam_temporal * (d_pred - d_gt).abs().mean()
            # Gaussian-level: residual offsets / rgb may not jump between adjacent frames (anti-popping, anti-drift)
            loss = loss + lam_temporal * 20.0 * ((pi["d_off"] - pj["d_off"]).abs().mean() + (pi["sh"][:, 0] - pj["sh"][:, 0]).abs().mean())
        loss = loss + lam_scale * (pi["scales"].max(-1).values / pi["scales"].min(-1).values.clamp(min=1e-6)).clamp(min=8).sub(8).mean() * 0.01
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if it % 100 == 0 or it == 1:
            p = G.psnr(out["rgb"].detach(), tg[i][c]); hist.append(dict(iter=it, loss=float(loss.detach()), psnr=p))
            log(f"[4d] it {it:4d} loss {float(loss.detach()):.4f} psnr {p:5.2f} {time.time()-t0:.0f}s")
    return hist


@torch.no_grad()
def render_sequence(model, verts_seq, expr_seq, view, K, bg=(0, 0, 0)):
    dev = next(model.parameters()).device
    Vs = torch.as_tensor(verts_seq, dtype=torch.float32, device=dev); bgt = torch.tensor(bg, dtype=torch.float32, device=dev)
    vw = torch.tensor(view, device=dev); frames = []
    for i in range(len(Vs)):
        c = cond_vector(expr_seq[i], i / max(len(Vs) - 1, 1)).to(dev)
        frames.append(_render_posed(model.pose(Vs[i], c), vw, K, bgt, model.sh_deg)["rgb"].clamp(0, 1).cpu().numpy())
    return np.stack(frames)
