"""Dense RGB point cloud from a fitted GNM mesh.

Every point carries: xyz, rgb, normal, confidence, source triangle + barycentric coords
(needed later to bind Gaussians to the mesh).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from .gnm_io import face_normals, vertex_normals

POINT_COUNTS = (10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000)


@dataclass
class PointCloud:
    xyz: np.ndarray            # (N,3) float32 metres
    rgb: np.ndarray            # (N,3) float32 0..1
    normal: np.ndarray         # (N,3)
    confidence: np.ndarray     # (N,) 0..1
    tri: np.ndarray            # (N,) int64 source triangle
    bary: np.ndarray           # (N,3) barycentric coords in that triangle

    def __len__(self): return len(self.xyz)

    def select(self, m):
        return PointCloud(*(a[m] for a in (self.xyz, self.rgb, self.normal, self.confidence, self.tri, self.bary)))


def triangle_areas(v, f):
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)


def vertex_curvature(v, f):
    """Cheap curvature proxy: 1 - mean cosine between a vertex normal and its 1-ring neighbours' normals."""
    n = vertex_normals(v, f)
    cos_sum = np.zeros(len(v)); cnt = np.zeros(len(v))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        c = (n[f[:, a]] * n[f[:, b]]).sum(1)
        np.add.at(cos_sum, f[:, a], c); np.add.at(cnt, f[:, a], 1)
        np.add.at(cos_sum, f[:, b], c); np.add.at(cnt, f[:, b], 1)
    return 1.0 - cos_sum / np.maximum(cnt, 1)


def sample_surface(v, f, vcol, n_points, mode="uniform", seed=0, face_mask=None, curvature_gain=4.0,
                   observed_conf_vertex=None):
    """mode: 'uniform' (area-weighted) or 'curvature' (area * (1 + gain*curvature))."""
    rng = np.random.default_rng(seed)
    w = triangle_areas(v, f)
    if mode == "curvature":
        cur = vertex_curvature(v, f)[f].mean(1)
        w = w * (1.0 + curvature_gain * cur / (cur.mean() + 1e-9))
    if face_mask is not None:
        w = w * face_mask
    w = w / w.sum()
    tri = rng.choice(len(f), size=n_points, p=w)
    r1, r2 = rng.random(n_points), rng.random(n_points)
    s = np.sqrt(r1)
    bary = np.stack([1 - s, s * (1 - r2), s * r2], 1).astype(np.float32)
    tv = f[tri]
    xyz = np.einsum("nk,nkd->nd", bary, v[tv])
    rgb = np.einsum("nk,nkd->nd", bary, vcol[tv])
    vn = vertex_normals(v, f)
    nrm = np.einsum("nk,nkd->nd", bary, vn[tv]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    conf = np.ones(n_points, np.float32) if observed_conf_vertex is None else np.einsum("nk,nk->n", bary, observed_conf_vertex[tv]).astype(np.float32)
    return PointCloud(xyz.astype(np.float32), rgb.astype(np.float32), nrm.astype(np.float32), conf, tri, bary)


def remove_outliers(pc: PointCloud, k=16, std_ratio=2.5):
    """Statistical outlier removal on mean kNN distance."""
    d, _ = cKDTree(pc.xyz).query(pc.xyz, k=k + 1)
    m = d[:, 1:].mean(1)
    keep = m < m.mean() + std_ratio * m.std()
    return pc.select(keep)


def voxel_downsample(pc: PointCloud, voxel):
    key = np.floor(pc.xyz / voxel).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    return pc.select(np.sort(first))


def denoise_normal_smooth(pc: PointCloud, k=8):
    """Laplacian-style denoising: pull each point toward its kNN centroid along the normal only."""
    _, nn = cKDTree(pc.xyz).query(pc.xyz, k=k + 1)
    cen = pc.xyz[nn].mean(1)
    off = ((cen - pc.xyz) * pc.normal).sum(1, keepdims=True)
    return PointCloud(pc.xyz + 0.5 * off * pc.normal, *(getattr(pc, a) for a in ("rgb", "normal", "confidence", "tri", "bary")))


def rigid_icp(src, dst, iters=30):
    """Point-to-point ICP (SVD). Returns 4x4 transform src->dst. Used to register multi-view clouds."""
    T = np.eye(4); cur = src.copy(); tree = cKDTree(dst)
    for _ in range(iters):
        _, i = tree.query(cur)
        a, b = cur - cur.mean(0), dst[i] - dst[i].mean(0)
        U, _, Vt = np.linalg.svd(a.T @ b)
        R = (U @ Vt).T
        if np.linalg.det(R) < 0: Vt[-1] *= -1; R = (U @ Vt).T
        t = dst[i].mean(0) - R @ cur.mean(0)
        cur = cur @ R.T + t
        S = np.eye(4); S[:3, :3] = R; S[:3, 3] = t; T = S @ T
    return T


# ---- export -------------------------------------------------------------------------------------
def save_ply(path, pc: PointCloud):
    n = len(pc)
    hdr = ("ply\nformat binary_little_endian 1.0\n" f"element vertex {n}\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property float nx\nproperty float ny\nproperty float nz\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty float confidence\nend_header\n")
    dt = np.dtype([("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3), ("q", "<f4")])
    a = np.empty(n, dt); a["p"], a["n"] = pc.xyz, pc.normal
    a["c"] = np.clip(pc.rgb * 255 + 0.5, 0, 255).astype(np.uint8); a["q"] = pc.confidence
    with open(path, "wb") as f: f.write(hdr.encode()); f.write(a.tobytes())


def save_pcd(path, pc: PointCloud):
    n = len(pc)
    rgb = (np.clip(pc.rgb * 255 + .5, 0, 255).astype(np.uint32))
    packed = ((rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]).astype(np.uint32).view(np.float32)
    hdr = (f"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
           f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n")
    arr = np.concatenate([pc.xyz, packed[:, None]], 1).astype(np.float32)
    with open(path, "wb") as f: f.write(hdr.encode()); f.write(arr.tobytes())


def save_xyz(path, pc: PointCloud):
    c = np.clip(pc.rgb * 255 + .5, 0, 255).astype(int)
    np.savetxt(path, np.concatenate([pc.xyz, c], 1), fmt="%.6f %.6f %.6f %d %d %d")
