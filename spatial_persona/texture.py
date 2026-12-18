"""Multi-frame UV texture baking for the fitted GNM mesh.

Replaces frame-0, per-vertex colour (blocky, with nearest-neighbour fills -> patches) by an atlas fused over ALL frames:
  per texel -> 3D point on each frame's fitted mesh -> project into that frame -> depth-tested visibility, facing and border weights
  -> robust (IRLS) weighted mean so frames where the mouth/eyes differ do not smear -> pull-push fill for texels never observed.
Texture convention: row = (1 - v) * size  (v up, OBJ/USD style).  Provenance: `observed` mask is saved with the texture; filled texels are INFERRED.
"""
from __future__ import annotations
import cv2, numpy as np
from .synth import render_mesh


# GNM uses 7 UDIM tiles: 0 skin, 1/2 left eye interior/exterior, 3/4 right eye interior/exterior, 5 teeth, 6 tongue.
# Packed into one atlas AW x AH (skin gets the big 2048^2 block). tile -> (x0, y0, size) in pixels.
AW, AH = 4096, 3072
TILES = {0: (0, 0, 2048), 1: (2048, 0, 1024), 2: (3072, 0, 1024), 3: (2048, 1024, 1024), 4: (3072, 1024, 1024), 5: (0, 2048, 1024), 6: (1024, 2048, 1024)}


def packed_uvs(udim_uvs: np.ndarray):
    """udim_uvs (nf,3,2) with u in [k,k+1) -> (px (nf,3,2) atlas pixel coords, tile (nf,), uv01 (nf,3,2) atlas-normalised, v up)."""
    tile = np.floor(udim_uvs[:, :, 0].mean(1)).astype(int).clip(0, 6)
    px = np.zeros_like(udim_uvs)
    for k, (x0, y0, sz) in TILES.items():
        m = tile == k
        px[m, :, 0] = x0 + (udim_uvs[m, :, 0] - k) * sz; px[m, :, 1] = y0 + (1 - udim_uvs[m, :, 1]) * sz
    uv01 = np.stack([px[..., 0] / AW, 1 - px[..., 1] / AH], -1).astype(np.float32)
    return px.astype(np.float32), tile, uv01


def uv_atlas(tri_px: np.ndarray, size=None):
    """tri_px (nf,3,2) pixel coords in the AWxAH atlas -> tri_id (AH,AW) int32 (-1 = empty)."""
    ids = np.zeros((AH, AW, 3), np.uint8)
    for t, uv in enumerate(tri_px):
        p = np.round(uv * 16).astype(np.int32)
        k = t + 1; cv2.fillConvexPoly(ids, p, (k & 255, (k >> 8) & 255, (k >> 16) & 255), lineType=cv2.LINE_8, shift=4)
    k = ids[..., 0].astype(np.int32) | (ids[..., 1].astype(np.int32) << 8) | (ids[..., 2].astype(np.int32) << 16)
    return k - 1


def texel_bary(tri_px, tri, xs, ys, size=None):
    uv = np.stack([xs + 0.5, ys + 0.5], 1).astype(np.float32); tri_uvs = tri_px
    a, b, c = tri_uvs[tri, 0], tri_uvs[tri, 1], tri_uvs[tri, 2]
    v0, v1, v2 = b - a, c - a, uv - a
    d = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]; d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    w1 = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / d; w2 = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / d
    return np.stack([1 - w1 - w2, w1, w2], 1).clip(0, 1).astype(np.float32)


def _sample(img, u, v):
    H, W = img.shape[:2]; x = np.clip(u - 0.5, 0, W - 1.001); y = np.clip(v - 0.5, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int); fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy


def pull_push(tex, valid):
    """Multi-scale hole filling: coarse levels (valid-weighted averages) are pushed into holes. tex (H,W,3) float, valid (H,W) bool."""
    levels = [(tex * valid[..., None], valid.astype(np.float32))]
    while min(levels[-1][1].shape) > 4:
        c, w = levels[-1]; h, wd = (c.shape[0] // 2) * 2, (c.shape[1] // 2) * 2
        c = c[:h, :wd]; w = w[:h, :wd]
        c2 = c.reshape(h // 2, 2, wd // 2, 2, 3).sum((1, 3)); w2 = w.reshape(h // 2, 2, wd // 2, 2).sum((1, 3)); levels.append((c2, w2))
    fill = None
    for c, w in reversed(levels):
        cur = c / np.maximum(w, 1e-6)[..., None]
        if fill is not None:
            up = cv2.resize(fill, (cur.shape[1], cur.shape[0]), interpolation=cv2.INTER_LINEAR)
            cur = np.where((w > 1e-6)[..., None], cur, up)
        fill = cur
    out = np.where(valid[..., None], tex, cv2.resize(fill, (tex.shape[1], tex.shape[0]), interpolation=cv2.INTER_LINEAR) if fill.shape[:2] != tex.shape[:2] else fill)
    return out.astype(np.float32)


def bake(images, Vc, faces, tri_px, K, chunk=150_000, log=print):
    """images (T,H,W,3) float [0,1] at the resolution K describes; Vc (T,V,3) camera-space fitted vertices. -> tex (size,size,3) float, observed (size,size) float [0,1] confidence."""
    T = len(images); tid = uv_atlas(tri_px); ys, xs = np.nonzero(tid >= 0); tri = tid[ys, xs]
    bary = texel_bary(tri_px, tri, xs, ys); n = len(tri); log(f"texels in atlas: {n:,} / {AW*AH:,}")
    eye = np.eye(4, dtype=np.float32); ones = np.ones((Vc.shape[1], 3), np.float32)
    depth = [render_mesh(Vc[t], faces, ones, eye, K)[1] for t in range(T)]
    acc_rgb = np.zeros((n, 3), np.float32); acc_conf = np.zeros(n, np.float32)
    H, W = K["H"], K["W"]
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk)); m = sl.stop - sl.start
        C = np.zeros((T, m, 3), np.float32); Wt = np.zeros((T, m), np.float32)
        for t in range(T):
            tr = faces[tri[sl]]; Pv = Vc[t][tr]                                        # (m,3,3)
            P = (Pv * bary[sl][..., None]).sum(1)
            nrm = np.cross(Pv[:, 1] - Pv[:, 0], Pv[:, 2] - Pv[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
            facing = -(nrm * P).sum(1) / (np.linalg.norm(P, axis=1) + 1e-9)             # camera at origin; |cos| (winding-independent)
            facing = np.abs(facing)
            z = P[:, 2]; u = K["fx"] * P[:, 0] / z + K["cx"]; v = K["fy"] * P[:, 1] / z + K["cy"]
            inb = (u >= 2) & (u < W - 3) & (v >= 2) & (v < H - 3)
            uu = np.clip(u.astype(int), 0, W - 1); vv = np.clip(v.astype(int), 0, H - 1)
            zb = depth[t][vv, uu]
            vis = inb & (zb > 0) & (z <= zb + 0.004) & (facing > 0.2)
            edge = np.clip(np.minimum.reduce([u, W - u, v, H - v]) / 12, 0, 1)
            Wt[t] = np.where(vis, facing ** 3 * edge, 0)
            C[t] = _sample(images[t], np.where(inb, u, 2), np.where(inb, v, 2))
        w = Wt.copy()
        for it in range(3):                                                             # IRLS: down-weight frames that disagree (mouth open, blink, specular)
            mean = (w[..., None] * C).sum(0) / np.maximum(w.sum(0), 1e-9)[:, None]
            r = np.linalg.norm(C - mean[None], axis=2); w = Wt * np.exp(-(r / 0.10) ** 2)
        wsum = w.sum(0); acc_rgb[sl] = (w[..., None] * C).sum(0) / np.maximum(wsum, 1e-9)[:, None]
        acc_conf[sl] = np.clip(Wt.sum(0) / 2.0, 0, 1)                                    # total evidence (before IRLS), saturating
        log(f"  baked {sl.stop:,}/{n:,}")
    tex = np.zeros((AH, AW, 3), np.float32); conf = np.zeros((AH, AW), np.float32)
    tex[ys, xs] = acc_rgb; conf[ys, xs] = acc_conf
    observed = conf > 0.02
    for k, (x0, y0, sz) in TILES.items():                                                # per-tile fill: no colour bleeding between skin / eyes / teeth / tongue
        sl2 = (slice(y0, y0 + sz), slice(x0, x0 + sz))
        if observed[sl2].any(): tex[sl2] = pull_push(tex[sl2], observed[sl2])
        else: tex[sl2] = np.array([0.55, 0.40, 0.35], np.float32)
    return tex, conf, observed, tid


def sample_texture(tex, tri_px, tri, bary):
    """Colour of surface points given (triangle, barycentric); tri_px are atlas pixel coords."""
    uv = (tri_px[tri] * bary[..., None]).sum(1)
    return _sample(tex, uv[:, 0], uv[:, 1]).astype(np.float32)
