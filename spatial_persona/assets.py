"""Build an interchange asset bundle (docs/INTERCHANGE_SPEC.md)."""
from __future__ import annotations
import json, os, struct, numpy as np


def write_spms(path, verts, faces, rgb):
    with open(path, "wb") as f:
        f.write(b"SPMS"); f.write(struct.pack("<III", 1, len(verts), len(faces)))
        f.write(verts.astype("<f4").tobytes()); f.write(faces.astype("<u4").tobytes()); f.write(rgb.astype("<f4").tobytes())


def write_frames_verts(path, vseq):
    with open(path, "wb") as f: f.write(vseq.astype("<f2").tobytes())


def write_blendshapes(path, names, deltas):
    K, V = deltas.shape[0], deltas.shape[1]
    with open(path, "wb") as f:
        f.write(b"SPBS"); f.write(struct.pack("<II", K, V))
        for n in names: f.write(n.encode()[:32].ljust(32, b"\0"))
        f.write(deltas.astype("<f2").tobytes())


def write_binding(path, tri, bary, off, log_scale, quat_wxyz, rgb, opacity):
    N = len(tri)
    rec = np.dtype([("tri", "<u4"), ("bary", "<f4", 3), ("off", "<f4", 3), ("ls", "<f4", 3), ("q", "<f4", 4), ("rgb", "<f4", 3), ("op", "<f4")])
    a = np.empty(N, rec); a["tri"], a["bary"], a["off"], a["ls"], a["q"], a["rgb"], a["op"] = tri, bary, off, log_scale, quat_wxyz, rgb, opacity
    assert rec.itemsize == 72
    with open(path, "wb") as f: f.write(b"SPBD"); f.write(struct.pack("<II", 1, N)); f.write(a.tobytes())
