"""Thin wrapper around the official google/gnm Head model (v4).

Units: metres. Axes: GNM native (x right, y up, z towards viewer/front). 
"""
from __future__ import annotations
import numpy as np
from gnm.shape import gnm_numpy

# Per-region albedo used ONLY for synthetic (non-photographic) test renders.
SYNTH_ALBEDO = {
    "skin": (0.80, 0.60, 0.50), "upper_lip": (0.66, 0.34, 0.34), "lower_lip": (0.66, 0.34, 0.34),
    "mouth_sock": (0.45, 0.12, 0.14), "tongue": (0.78, 0.38, 0.40), "gums": (0.70, 0.35, 0.36),
    "teeth": (0.90, 0.88, 0.80), "scleras": (0.93, 0.93, 0.90), "irises": (0.30, 0.20, 0.12),
    "pupils": (0.02, 0.02, 0.02), "ears": (0.78, 0.57, 0.47),
}
ORDER = ["skin", "ears", "mouth_sock", "gums", "teeth", "tongue", "upper_lip", "lower_lip", "scleras", "irises", "pupils"]


class Head:
    def __init__(self):
        self.gnm = gnm_numpy.GNM.from_remote(
            version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
        g = self.gnm
        self.id_dim, self.ex_dim, self.n_joints = g.identity_dim, g.expression_dim, g.num_joints
        self.faces = np.asarray(g.triangles, dtype=np.int64)
        self.n_verts = g.num_vertices

    def zeros(self):
        return dict(identity=np.zeros(self.id_dim, np.float32), expression=np.zeros(self.ex_dim, np.float32),
                    rotations=np.zeros((self.n_joints, 3), np.float32), translation=np.zeros(3, np.float32))

    def __call__(self, identity=None, expression=None, rotations=None, translation=None) -> np.ndarray:
        z = self.zeros()
        out = self.gnm(z["identity"] if identity is None else identity,
                       z["expression"] if expression is None else expression,
                       z["rotations"] if rotations is None else rotations,
                       z["translation"] if translation is None else translation)
        return np.asarray(out, dtype=np.float32)

    def group_vertices(self, name: str) -> np.ndarray:
        return np.asarray(self.gnm.vertex_group_indices(name))

    def synthetic_vertex_colors(self) -> np.ndarray:
        col = np.tile(np.array(SYNTH_ALBEDO["skin"], np.float32), (self.n_verts, 1))
        for name in ORDER[1:]:
            try:
                idx = self.group_vertices(name)
            except Exception:
                continue
            col[idx] = SYNTH_ALBEDO[name]
        return col

    def vertex_normals(self, verts: np.ndarray) -> np.ndarray:
        return vertex_normals(verts, self.faces)


def face_normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def vertex_normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # area-weighted
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], n)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)


def write_obj(path, v, f, vn=None, vc=None):
    with open(path, "w") as fh:
        for i, p in enumerate(v):
            fh.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" + (f" {vc[i,0]:.4f} {vc[i,1]:.4f} {vc[i,2]:.4f}" if vc is not None else "") + "\n")
        if vn is not None:
            for p in vn:
                fh.write(f"vn {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
        for t in f + 1:
            fh.write(f"f {t[0]}//{t[0]} {t[1]}//{t[1]} {t[2]}//{t[2]}\n" if vn is not None else f"f {t[0]} {t[1]} {t[2]}\n")
