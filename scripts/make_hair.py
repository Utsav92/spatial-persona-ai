"""Procedural hair for the GNM sample heads (demo accessory, NOT reconstructed from the video).
Writes hair.bin + hair_streaks.png into each SampleAssets/gnm-sample-setNN directory.
hair.bin: 'SPHR' | u32 V | u32 I | f32 rgb[3] | f32 rough | f32 pos[V*3] | f32 nrm[V*3] | f32 uv[V*2] | u32 idx[I]"""
import numpy as np, struct, sys, os
from PIL import Image
ROOT = os.path.expanduser('~/SpatialPersona/visionos/SpatialPersona/SampleAssets')
STYLES = {  # dir: (colour, rough, kind, cap thickness m, curl noise m, drop-to y, hairline front y)
    'gnm-sample-set01': ((0.34, 0.20, 0.10), 0.60, 'long', 0.011, 0.0012, 0.12, 0.338),   # Maya  – long brown
    'gnm-sample-set02': ((0.07, 0.06, 0.055), 0.85, 'short', 0.011, 0.0035, None, 0.348), # Marcus – short tight curls
    'gnm-sample-set03': ((0.10, 0.08, 0.075), 0.72, 'short', 0.012, 0.0009, None, 0.330),   # Kenji – short, fringe
    'gnm-sample-set04': ((0.07, 0.055, 0.06), 0.88, 'long', 0.011, 0.0010, 0.07, 0.334), # Priya – very long black
}
def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def load(d):
    b = open(d + '/mesh.bin', 'rb').read(); V, F = struct.unpack('<II', b[8:16])
    v = np.frombuffer(b[16:16 + V * 12], np.float32).reshape(V, 3).astype(np.float64)
    o = 16 + V * 12; t = np.frombuffer(b[o:o + F * 12], np.uint32).reshape(F, 3).astype(np.int64)
    return v, t
def normals(v, t):
    n = np.zeros_like(v); fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    for k in range(3): np.add.at(n, t[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
def streaks():
    rng = np.random.default_rng(3); H = W = 512
    base = np.zeros((H, W)); 
    for sc, amp in ((220, .5), (90, .3), (30, .2)):
        col = rng.random(sc); col = np.interp(np.linspace(0, sc, W, endpoint=False), np.arange(sc + 1), np.append(col, col[0]))
        base += amp * col[None, :]
    base += 0.12 * rng.random((H, 1)) * np.sin(np.linspace(0, 40, H))[:, None]
    base = (base - base.min()) / (base.max() - base.min()); g = 0.55 + 0.55 * base
    return Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8))
def build(name, st):
    colour, rough, kind, th, curl, drop_y, front_y = st
    d = f'{ROOT}/{name}'; v, t = load(d); nrm = normals(v, t); rng = np.random.default_rng(abs(hash(name)) % 1000)
    # ---------- cap: head vertices above a hairline, pushed out along normals ----------
    x, y, z = v.T
    front = z > 0.025
    back_low = 0.10 if kind == 'long' else 0.06
    yh = np.where(front, front_y - 0.0 * np.abs(x),
                  0.327 - back_low * smooth(0.0 if kind == 'long' else 0.03, 0.085, -z))
    sdf = y - yh                                   # analytic signed height above the hairline (metres)
    ear = (np.abs(x) > 0.072) & (z > -0.035) & (y < 0.327)
    sdf = np.where(ear, -1.0, sdf)
    # --- clip triangles exactly on sdf=0 (no stair-stepping): Sutherland-Hodgman per triangle ---
    newv = {}; Pv = []; Nv = []; Sv = []; vid = {}
    def addv(key, pos, nn, sd):
        if key not in vid: vid[key] = len(Pv); Pv.append(pos); Nv.append(nn); Sv.append(sd)
        return vid[key]
    tris_out = []
    for tri in t:
        sv = sdf[tri]
        if (sv <= 0).all(): continue
        poly = []
        for i in range(3):
            a_, b_ = tri[i], tri[(i + 1) % 3]; sa, sb = sdf[a_], sdf[b_]
            if sa > 0: poly.append(addv(('v', a_), v[a_], nrm[a_], sa))
            if (sa > 0) != (sb > 0):
                u = sa / (sa - sb); key = ('e',) + tuple(sorted((a_, b_)))
                pos = v[a_] + u * (v[b_] - v[a_]); nn = nrm[a_] + u * (nrm[b_] - nrm[a_]); nn /= np.linalg.norm(nn) + 1e-12
                poly.append(addv(key, pos, nn, 0.0))
        for i in range(1, len(poly) - 1): tris_out.append([poly[0], poly[i], poly[i + 1]])
    Pv = np.array(Pv); Nv = np.array(Nv); Sv = np.array(Sv); ci = np.array(tris_out)
    k = smooth(0.0, 0.010, Sv)
    # low-frequency lumps (curls) from a smooth function of position, no per-vertex noise
    lump = np.sin(Pv[:, 0] * 260 + 1.3) * np.sin(Pv[:, 2] * 240 + .4) * np.sin(Pv[:, 1] * 220 + .9)
    cp = Pv + ((th * (0.25 + 0.75 * k) + curl * lump * k)[:, None] * Nv); cn = Nv
    ang = np.arctan2(Pv[:, 0], -(Pv[:, 2] + 0.01)); rad = np.hypot(Pv[:, 0], Pv[:, 2] + 0.01)
    cuv = np.stack([ang / np.pi * 6.0 + 0.5, (rad / 0.10) * 1.0], 1)
    x, y, z = v.T
    P, N, UV, I = [cp], [cn], [cuv], [ci.ravel()]; base = len(cp)
    # ---------- long hair: curtain falling from the cap behind/around the head ----------
    if kind == 'long':
        cx, cz = 0.0, -0.01
        th_n, y_n = 120, 60; angs = np.linspace(-np.radians(112), np.radians(112), th_n)
        ys = np.linspace(0.325, drop_y, y_n)
        # head radial extent per (angle bin, y band)
        hx, hz = x - cx, z - cz; hang = np.arctan2(hx, -hz); hr = np.hypot(hx, hz)
        R = np.zeros((th_n, y_n))
        for j, yy in enumerate(ys):
            band = np.abs(y - max(yy, 0.2)) < 0.007
            for i, a in enumerate(angs):
                m = band & (np.abs(hang - a) < np.radians(7))
                R[i, j] = hr[m].max() if m.any() else 0.07
        R = np.maximum.accumulate(R, axis=1)                     # hair never narrows as it falls
        drop = (ys[0] - ys)[None, :]
        wave = 0.0035 * np.sin(angs[:, None] * 9 + drop * 55) * (1 if name.endswith('01') else 0.6)
        R = R + th * 0.9 + 0.034 * (drop / 0.2) ** 1.1 + wave * smooth(0, .05, drop)
        A = np.broadcast_to(angs[:, None], R.shape); Y = np.broadcast_to(ys[None, :], R.shape)
        pos = np.stack([cx + R * np.sin(A), Y, cz - R * np.cos(A)], -1)
        # tuck the front edge in toward the neck/shoulders
        front_t = smooth(0.6, 1.0, np.abs(A) / np.radians(112))
        pos[..., 0] *= (1 - 0.12 * front_t * smooth(0, .15, drop)); 
        pos = pos.reshape(-1, 3)
        nn = np.stack([np.sin(A), np.zeros_like(A), -np.cos(A)], -1).reshape(-1, 3)
        uv = np.stack([np.broadcast_to(angs[:, None] / np.pi * 6.0, R.shape).ravel() + 3.0, (drop.repeat(th_n, 0) * 6.0).ravel()], 1)
        idx = []
        for i in range(th_n - 1):
            for j in range(y_n - 1):
                a0 = i * y_n + j; a1 = (i + 1) * y_n + j; idx += [a0, a1, a0 + 1, a1, a1 + 1, a0 + 1]
        P.append(pos); N.append(nn); UV.append(uv); I.append(np.array(idx) + base)
    P = np.vstack(P).astype(np.float32); N = np.vstack(N).astype(np.float32); UV = np.vstack(UV).astype(np.float32); I = np.concatenate(I).astype(np.uint32)
    hdr = b'SPHR' + struct.pack('<II', len(P), len(I)) + struct.pack('<4f', *colour, rough)
    open(d + '/hair.bin', 'wb').write(hdr + P.tobytes() + N.tobytes() + UV.tobytes() + I.tobytes())
    streaks().save(d + '/hair_streaks.png')
    print(name, kind, 'verts', len(P), 'tris', len(I) // 3, 'cap verts', len(cp))
for n, s in STYLES.items(): build(n, s)
