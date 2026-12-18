"""Static 3D Gaussian splatting initialised from a GNM point cloud, with a GNM anatomical prior."""
from __future__ import annotations
import time, json
import numpy as np, torch, torch.nn as nn
from scipy.spatial import cKDTree
from . import gsplat_torch as G
from .pointcloud import PointCloud

QUALITY = {"low": 50_000, "medium": 150_000, "high": 500_000, "ultra": 1_000_000}  # runtime tiers (Metal renderer)


def best_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def inv_sigmoid(x): return torch.log(x / (1 - x))


def normal_to_quat(n):
    """Quaternion rotating +z onto n (so the flattest Gaussian axis follows the surface normal)."""
    z = np.array([0, 0, 1.0], np.float32)
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    v = np.cross(np.broadcast_to(z, n.shape), n); c = n @ z
    q = np.concatenate([(1 + c)[:, None], v], 1)
    flip = c < -0.9999
    q[flip] = np.array([0, 1, 0, 0], np.float32)
    return q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)


class GaussianModel(nn.Module):
    def __init__(self, xyz, rgb, normals, init_opacity=0.5, sh_deg=1):
        super().__init__()
        d, _ = cKDTree(xyz).query(xyz, k=4)
        s = np.clip(d[:, 1:].mean(1), 1e-4, None)
        K = (sh_deg + 1) ** 2
        sh = np.zeros((len(xyz), K, 3), np.float32); sh[:, 0] = (rgb - 0.5) / G.SH_C0
        self.sh_deg = sh_deg
        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float32))
        self._log_s = nn.Parameter(torch.tensor(np.log(np.stack([s, s, s * 0.3], 1)), dtype=torch.float32))
        self._q = nn.Parameter(torch.tensor(normal_to_quat(normals), dtype=torch.float32))
        self._op = nn.Parameter(inv_sigmoid(torch.full((len(xyz),), init_opacity)))
        self._sh = nn.Parameter(torch.tensor(sh))

    means = property(lambda s: s._xyz)
    scales = property(lambda s: torch.exp(s._log_s))
    quats = property(lambda s: s._q)
    opacity = property(lambda s: torch.sigmoid(s._op))
    sh = property(lambda s: s._sh)
    def __len__(self): return self._xyz.shape[0]

    # -- structural ops (densify / split / prune), rebuild params ---------------------------------
    def _replace(self, keep=None, add=None):
        names = ["_xyz", "_log_s", "_q", "_op", "_sh"]
        new = {}
        for n in names:
            p = getattr(self, n).data
            if keep is not None: p = p[keep]
            if add is not None: p = torch.cat([p, add[n]], 0)
            new[n] = nn.Parameter(p)
        for n in names: setattr(self, n, new[n])

    def clone(self, m):
        self._replace(add={n: getattr(self, n).data[m].clone() for n in ["_xyz", "_log_s", "_q", "_op", "_sh"]})

    def split(self, m, n_split=2):
        idx = torch.nonzero(m).squeeze(-1)
        sc = self.scales.data[idx].repeat(n_split, 1); R = G.quat_to_rotmat(self._q.data[idx]).repeat(n_split, 1, 1)
        off = (R @ (torch.randn_like(sc) * sc).unsqueeze(-1)).squeeze(-1)
        add = dict(_xyz=self._xyz.data[idx].repeat(n_split, 1) + off,
                   _log_s=torch.log(sc / (0.8 * n_split)), _q=self._q.data[idx].repeat(n_split, 1),
                   _op=self._op.data[idx].repeat(n_split), _sh=self._sh.data[idx].repeat(n_split, 1, 1))
        keep = torch.ones(len(self), dtype=torch.bool, device=m.device); keep[idx] = False
        self._replace(keep=keep, add=add)


class AnatomyPrior:
    """Keeps Gaussians within `tol` metres of the fitted GNM surface (dense surface samples + KD-tree)."""
    def __init__(self, surface_pts, tol=0.006):
        self.tree = cKDTree(surface_pts); self.pts = torch.tensor(surface_pts, dtype=torch.float32); self.tol = tol

    def loss(self, means):
        _, i = self.tree.query(means.detach().cpu().numpy())
        tgt = self.pts[torch.as_tensor(i)].to(means.device)
        d = (means - tgt).norm(dim=-1)
        return torch.relu(d - self.tol).mean()


def _grad_view(model, lr_scale=1.0):
    return [dict(params=[model._xyz], lr=1.6e-4 * lr_scale, name="xyz"),
            dict(params=[model._sh], lr=2.5e-3, name="sh"),
            dict(params=[model._op], lr=5e-2, name="op"),
            dict(params=[model._log_s], lr=5e-3, name="s"),
            dict(params=[model._q], lr=1e-3, name="q")]


def train_static(pc: PointCloud, views, targets, K, iters=1500, max_gaussians=40_000, anatomy_pts=None,
                 anatomy_w=1.0, densify=(300, 1200, 100), device=None, log=print, seed=0, lambda_ssim=0.2,
                 xyz_lr_scale=1.0, bg=(0, 0, 0)):
    """views: list of (4,4) np world->cam; targets: list of (H,W,3) float arrays. Returns (model, history)."""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = device or best_device()
    model = GaussianModel(pc.xyz, pc.rgb, pc.normal).to(dev)
    prior = AnatomyPrior(anatomy_pts) if (anatomy_pts is not None and anatomy_w > 0) else None
    V = [torch.tensor(v, device=dev) for v in views]; T = [torch.tensor(t, dtype=torch.float32, device=dev) for t in targets]
    bgt = torch.tensor(bg, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(_grad_view(model, xyz_lr_scale), eps=1e-15)
    gacc = torch.zeros(len(model), device=dev); gcnt = torch.zeros(len(model), device=dev)
    hist = []; t0 = time.time()
    start, stop, every = densify
    for it in range(1, iters + 1):
        i = np.random.randint(len(V))
        out = G.render(model, V[i], K, bg=bgt, sh_deg=model.sh_deg, retain_grad=True)
        l1 = (out["rgb"] - T[i]).abs().mean()
        loss = (1 - lambda_ssim) * l1 + lambda_ssim * (1 - G.ssim(out["rgb"], T[i]))
        if prior is not None and it % 5 == 0:
            loss = loss + anatomy_w * 5.0 * prior.loss(model.means)
        opt.zero_grad(set_to_none=True); loss.backward()
        g2 = out["means2d"].grad
        if g2 is not None:
            gn = g2.norm(dim=-1) * 0.5 * max(K["W"], K["H"]); v = out["valid"]
            gacc[v] += gn[v]; gcnt[v] += 1
        opt.step()
        if start <= it < stop and it % every == 0:
            avg = gacc / gcnt.clamp(min=1)
            big = model.scales.max(-1).values > 0.01 * 1.0
            hi = (avg > 2e-4 * 0 + 0.0002 * 1.0) & (gcnt > 0)
            room = max_gaussians - len(model)
            if room > 0:
                cl = hi & ~big
                cl_n = int(cl.sum()); 
                if cl_n > room: 
                    idx = torch.nonzero(cl).squeeze(-1); cl = torch.zeros_like(cl); cl[idx[torch.topk(avg[idx], room).indices]] = True
                model.clone(cl)
                sp = (hi & big)[:len(avg)]
                sp = torch.cat([sp, torch.zeros(len(model) - len(sp), dtype=torch.bool, device=dev)])
                if int(sp.sum()) * 1 < max_gaussians - len(model): model.split(sp)
            # prune
            keep = (model.opacity > 0.01) & (model.scales.max(-1).values < 0.05)
            if int(keep.sum()) > 100: model._replace(keep=keep)
            opt = torch.optim.Adam(_grad_view(model, xyz_lr_scale), eps=1e-15)
            gacc = torch.zeros(len(model), device=dev); gcnt = torch.zeros(len(model), device=dev)
        if it % 100 == 0 or it == 1:
            p = G.psnr(out["rgb"].detach(), T[i])
            hist.append(dict(iter=it, loss=float(loss), train_psnr=p, n=len(model), sec=time.time() - t0))
            log(f"[static] it {it:5d} loss {float(loss):.4f} psnr {p:5.2f} N={len(model)} {time.time()-t0:.0f}s")
    return model, hist


@torch.no_grad()
def evaluate(model, views, targets, K, bg=(0, 0, 0), device=None):
    dev = next(model.parameters()).device
    bgt = torch.tensor(bg, dtype=torch.float32, device=dev)
    ps, ss, imgs = [], [], []
    for v, t in zip(views, targets):
        o = G.render(model, torch.tensor(v, device=dev), K, bg=bgt, sh_deg=model.sh_deg)["rgb"].clamp(0, 1)
        tt = torch.tensor(t, dtype=torch.float32, device=dev)
        ps.append(G.psnr(o, tt)); ss.append(float(G.ssim(o, tt))); imgs.append(o.cpu().numpy())
    return dict(psnr=float(np.mean(ps)), ssim=float(np.mean(ss))), imgs
