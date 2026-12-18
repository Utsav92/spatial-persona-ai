"""Synthetic ground-truth renderer for GNM meshes (painter's algorithm, flat+Lambert).

Used ONLY to validate the optimisation stack on synthetic heads; never presented as photographic data.
"""
from __future__ import annotations
import cv2, numpy as np
from .gnm_io import face_normals


def render_mesh(v, f, vcol, view, K, light=(0.3, 0.5, 1.0), bg=(0.0, 0.0, 0.0)):
    """Returns rgb float32 (H,W,3), depth (H,W) (0=empty), mask."""
    H, W = K["H"], K["W"]
    Vc = v @ view[:3, :3].T + view[:3, 3]
    z = Vc[:, 2]
    px = np.stack([K["fx"] * Vc[:, 0] / z + K["cx"], K["fy"] * Vc[:, 1] / z + K["cy"]], 1)
    fn = face_normals(Vc, f)
    facing = fn[:, 2] < 0  # normal toward camera (-z in cam space)
    L = np.asarray(light, np.float32); L /= np.linalg.norm(L)
    # light direction in camera space, from the camera side
    shade = np.clip(-(fn @ np.array([0.2, -0.3, 1.0], np.float32) / 1.0) * 0.5 + 0.5, 0, 1) * 0.65 + 0.35
    fc = vcol[f].mean(1) * shade[:, None]
    fz = z[f].mean(1)
    S = 4  # supersample
    img = np.zeros((H * S, W * S, 3), np.float32); img[:] = bg
    dep = np.zeros((H * S, W * S), np.float32)
    idx = np.where(facing & (z[f].min(1) > 0.05))[0]
    idx = idx[np.argsort(-fz[idx])]  # far -> near
    P = np.round(px * S * 16).astype(np.int32)
    for t in idx:
        tri = P[f[t]]
        c = tuple(float(x) for x in fc[t])
        cv2.fillConvexPoly(img, tri, c, lineType=cv2.LINE_8, shift=4)
        cv2.fillConvexPoly(dep, tri, float(fz[t]), lineType=cv2.LINE_8, shift=4)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    dep = cv2.resize(dep, (W, H), interpolation=cv2.INTER_NEAREST)
    return np.clip(img, 0, 1), dep, (dep > 0)
