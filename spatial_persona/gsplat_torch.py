"""Differentiable 3D Gaussian rasteriser in pure PyTorch (runs on MPS/CPU/CUDA).

Reference implementation: EWA splatting (Zwicker 2002) as in 3DGS (Kerbl 2023).
Depth-sorted, front-to-back alpha compositing, chunked + gradient-checkpointed so memory stays bounded.
It is NOT tile-based, so cost is O(N * pixels): use it for <=~60k Gaussians at <=256px on a Mac;
the Metal renderer / gsplat-CUDA is the production path.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199


def quat_to_rotmat(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def covariance_3d(scales, quats):
    R = quat_to_rotmat(quats)
    M = R * scales.unsqueeze(-2)          # R @ diag(s)
    return M @ M.transpose(-1, -2)


def eval_sh(deg, sh, dirs):
    """sh: (N,K,3) with K=(deg+1)^2 (deg<=1 supported), dirs: (N,3) unit view directions (cam->point)."""
    out = SH_C0 * sh[:, 0]
    if deg >= 1:
        x, y, z = dirs.unbind(-1)
        out = out - SH_C1 * y[:, None] * sh[:, 1] + SH_C1 * z[:, None] * sh[:, 2] - SH_C1 * x[:, None] * sh[:, 3]
    return out + 0.5


def project(means, scales, quats, view, K, near=0.05):
    """Returns means2d (N,2), depth (N,), conic (N,3: a,b,c of inverse cov2d), radius px (N,), valid (N,)."""
    R, t = view[:3, :3], view[:3, 3]
    pc = means @ R.T + t
    z = pc[:, 2].clamp(min=near)
    x, y = pc[:, 0], pc[:, 1]
    # clamp to frustum guard band for stable Jacobian
    lim_x, lim_y = 1.3 * K["W"] / (2 * K["fx"]), 1.3 * K["H"] / (2 * K["fy"])
    xc = (x / z).clamp(-lim_x, lim_x) * z
    yc = (y / z).clamp(-lim_y, lim_y) * z
    m2d = torch.stack([K["fx"] * x / z + K["cx"], K["fy"] * y / z + K["cy"]], -1)
    zeros = torch.zeros_like(z)
    J = torch.stack([K["fx"] / z, zeros, -K["fx"] * xc / (z * z),
                     zeros, K["fy"] / z, -K["fy"] * yc / (z * z)], -1).reshape(-1, 2, 3)
    cov3 = covariance_3d(scales, quats)
    T = J @ R                                  # (N,2,3)
    cov2 = T @ cov3 @ T.transpose(-1, -2)
    a = cov2[:, 0, 0] + 0.3; b = cov2[:, 0, 1]; c = cov2[:, 1, 1] + 0.3  # low-pass filter as in 3DGS
    det = (a * c - b * b).clamp(min=1e-8)
    conic = torch.stack([c / det, -b / det, a / det], -1)
    mid = 0.5 * (a + c)
    lam = mid + torch.sqrt((mid * mid - det).clamp(min=0.1))
    radius = 3.0 * torch.sqrt(lam)
    valid = (pc[:, 2] > near) & (m2d[:, 0] + radius > 0) & (m2d[:, 0] - radius < K["W"]) & \
            (m2d[:, 1] + radius > 0) & (m2d[:, 1] - radius < K["H"])
    return m2d, pc[:, 2], conic, radius, valid


def _composite_chunk(m2d, conic, alpha0, color, depth, pix, T_in, acc_c, acc_d, acc_a):
    d = pix[None] - m2d[:, None]                                    # (K,P,2)
    power = -0.5 * (conic[:, 0, None] * d[..., 0] ** 2 + conic[:, 2, None] * d[..., 1] ** 2) \
            - conic[:, 1, None] * d[..., 0] * d[..., 1]
    alpha = (alpha0[:, None] * torch.exp(power.clamp(max=0.0))).clamp(max=0.99)
    alpha = torch.where(alpha < 1.0 / 255.0, torch.zeros_like(alpha), alpha)
    one_m = 1.0 - alpha
    cp = torch.cumprod(one_m, 0)
    Tex = torch.cat([torch.ones_like(cp[:1]), cp[:-1]], 0) * T_in[None]  # exclusive transmittance
    w = alpha * Tex                                                  # (K,P)
    acc_c = acc_c + w.T @ color
    acc_d = acc_d + w.T @ depth[:, None]
    acc_a = acc_a + w.sum(0)[:, None]
    return T_in * cp[-1], acc_c, acc_d, acc_a


def rasterize_dense(means2d, depth, conic, opacity, colors, valid, K, bg=None, chunk_px_budget=3_000_000, use_ckpt=True):
    """Front-to-back composite of already-projected Gaussians. Returns rgb (H,W,3), depth (H,W), alpha (H,W)."""
    H, W = K["H"], K["W"]
    dev = means2d.device
    idx = torch.nonzero(valid).squeeze(-1)
    idx = idx[torch.argsort(depth[idx])]
    ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    pix = torch.stack([xs, ys], -1).reshape(-1, 2).float() + 0.5
    P = pix.shape[0]
    Tt = torch.ones(P, device=dev); ac = torch.zeros(P, 3, device=dev)
    ad = torch.zeros(P, 1, device=dev); aa = torch.zeros(P, 1, device=dev)
    k = max(16, chunk_px_budget // P)
    for s in range(0, len(idx), k):
        j = idx[s:s + k]
        args = (means2d[j], conic[j], opacity[j], colors[j], depth[j], pix, Tt, ac, ad, aa)
        if use_ckpt and torch.is_grad_enabled():
            Tt, ac, ad, aa = checkpoint(_composite_chunk, *args, use_reentrant=False)
        else:
            Tt, ac, ad, aa = _composite_chunk(*args)
    bgv = torch.zeros(3, device=dev) if bg is None else bg
    rgb = ac + Tt[:, None] * bgv
    return rgb.reshape(H, W, 3), ad.reshape(H, W), aa.reshape(H, W)


def rasterize(means2d, depth, conic, opacity, colors, valid, K, bg=None, radii=None, max_radius=24):
    """Sparse rasteriser: builds (gaussian,pixel) pairs inside each 3-sigma box, sorts by (pixel, depth),
    and does segmented front-to-back compositing with log-space cumsum. O(sum of footprints)."""
    H, W = K["H"], K["W"]; dev = means2d.device
    idx = torch.nonzero(valid).squeeze(-1)
    bgv = torch.zeros(3, device=dev) if bg is None else bg
    if idx.numel() == 0:
        z = torch.zeros(H, W, device=dev)
        return bgv.expand(H, W, 3).clone(), z, z
    m = means2d[idx]; r = radii[idx].clamp(max=max_radius)
    x0 = torch.floor(m[:, 0] - r).clamp(min=0).long(); x1 = torch.ceil(m[:, 0] + r).clamp(max=W).long()
    y0 = torch.floor(m[:, 1] - r).clamp(min=0).long(); y1 = torch.ceil(m[:, 1] + r).clamp(max=H).long()
    w = (x1 - x0).clamp(min=0); hgt = (y1 - y0).clamp(min=0); cnt = w * hgt
    tot = int(cnt.sum())
    if tot == 0:
        z = torch.zeros(H, W, device=dev)
        return bgv.expand(H, W, 3).clone(), z, z
    rank = torch.empty_like(idx); rank[torch.argsort(depth[idx])] = torch.arange(len(idx), device=dev)
    gi = torch.repeat_interleave(torch.arange(len(idx), device=dev), cnt)
    start = torch.cumsum(cnt, 0) - cnt
    off = torch.arange(tot, device=dev) - start[gi]
    wg = w[gi].clamp(min=1)
    px = x0[gi] + off % wg; py = y0[gi] + off // wg
    d0 = px.float() + 0.5 - m[gi, 0]; d1 = py.float() + 0.5 - m[gi, 1]
    cg = conic[idx][gi]
    power = -0.5 * (cg[:, 0] * d0 * d0 + cg[:, 2] * d1 * d1) - cg[:, 1] * d0 * d1
    alpha = (opacity[idx][gi] * torch.exp(power.clamp(max=0.0))).clamp(max=0.99)
    keep = (alpha >= 1.0 / 255.0) & (power <= 0)
    gi, px, py, alpha = gi[keep], px[keep], py[keep], alpha[keep]
    if gi.numel() == 0:
        z = torch.zeros(H, W, device=dev)
        return bgv.expand(H, W, 3).clone(), z, z
    pix = py * W + px
    key = pix * len(idx) + rank[gi]
    order = torch.argsort(key)
    gi, pix, alpha = gi[order], pix[order], alpha[order]
    l1m = torch.log1p(-alpha)
    cs = torch.cumsum(l1m, 0); excl = cs - l1m
    flag = torch.ones_like(pix, dtype=torch.bool); flag[1:] = pix[1:] != pix[:-1]
    sidx = torch.nonzero(flag).squeeze(-1)
    lens = torch.diff(torch.cat([sidx, torch.tensor([len(pix)], device=dev)]))
    base = torch.repeat_interleave(excl[sidx], lens)
    wgt = alpha * torch.exp(excl - base)
    col = colors[idx][gi]; dep = depth[idx][gi]
    out_c = torch.zeros(H * W, 3, device=dev).index_add(0, pix, wgt[:, None] * col)
    out_d = torch.zeros(H * W, device=dev).index_add(0, pix, wgt * dep)
    out_a = torch.zeros(H * W, device=dev).index_add(0, pix, wgt)
    rgb = out_c + (1 - out_a)[:, None] * bgv
    return rgb.reshape(H, W, 3), out_d.reshape(H, W), out_a.reshape(H, W)


def render(g, view, K, bg=None, sh_deg=1, retain_grad=False):
    """g: GaussianModel-like with get_* accessors. view: (4,4) world->cam tensor."""
    scales, quats, op = g.scales, g.quats, g.opacity
    m2d, z, conic, rad, valid = project(g.means, scales, quats, view, K)
    if retain_grad and m2d.requires_grad:
        m2d.retain_grad()
    cam_pos = -(view[:3, :3].T @ view[:3, 3])
    dirs = F.normalize(g.means - cam_pos, dim=-1)
    col = eval_sh(sh_deg, g.sh, dirs).clamp(min=0)
    rgb, dep, alp = rasterize(m2d, z, conic, op, col, valid, K, bg, radii=rad)
    return dict(rgb=rgb, depth=dep, alpha=alp, means2d=m2d, radii=rad, valid=valid)


# ---- losses / metrics ---------------------------------------------------------------------------
def _gauss_window(size=11, sigma=1.5, device="cpu"):
    g = torch.exp(-((torch.arange(size, device=device) - size // 2) ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] @ g[None]).expand(3, 1, size, size).contiguous()


def ssim(a, b, size=11):
    """a,b: (H,W,3) in 0..1."""
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    w = _gauss_window(size, 1.5, a.device)
    mu = lambda t: F.conv2d(t, w, padding=size // 2, groups=3)
    mx, my = mu(x), mu(y)
    sxx, syy, sxy = mu(x * x) - mx ** 2, mu(y * y) - my ** 2, mu(x * y) - mx * my
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))).mean()


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean().clamp(min=1e-10)))
