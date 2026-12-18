"""Pinhole cameras, OpenCV convention (x right, y down, z forward). World = GNM space."""
from __future__ import annotations
import numpy as np


def look_at(eye, target, up=(0, 1, 0)):
    """World->camera 4x4 (OpenCV axes)."""
    eye, target, up = map(lambda a: np.asarray(a, np.float64), (eye, target, up))
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # rows
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = -R @ eye
    return M.astype(np.float32)


def orbit_cameras(n, center=(0, 0.25, 0.07), radius=0.85, yaw_deg=(-50, 50), pitch_deg=(-12, 12), seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        yaw = np.deg2rad(np.linspace(*yaw_deg, n)[i]) if n > 1 else 0.0
        pitch = np.deg2rad(rng.uniform(*pitch_deg))
        c = np.asarray(center)
        eye = c + radius * np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
        out.append(look_at(eye, c))
    return out


def intrinsics(size, fov_deg=28.0):
    f = 0.5 * size / np.tan(np.deg2rad(fov_deg) / 2)
    return dict(fx=float(f), fy=float(f), cx=size / 2, cy=size / 2, W=size, H=size)
