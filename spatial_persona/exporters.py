"""Asset exporters. See docs/INTERCHANGE_SPEC.md for the authoritative format definitions."""
from __future__ import annotations
import json, struct, os
import numpy as np
from .gnm_io import write_obj, vertex_normals
from . import gsplat_torch as G

SPG4_MAGIC = b"SPG4"


def export_mesh_all(outdir, name, verts, faces, vcol, uv=None):
    """OBJ (+vertex colours), GLB (trimesh), USDZ (pxr). Returns dict of paths."""
    import trimesh
    os.makedirs(outdir, exist_ok=True)
    vn = vertex_normals(verts, faces); paths = {}
    p = f"{outdir}/{name}.obj"; write_obj(p, verts, faces, vn, vcol); paths["obj"] = p
    tm = trimesh.Trimesh(verts, faces, vertex_normals=vn, vertex_colors=(np.clip(vcol, 0, 1) * 255).astype(np.uint8), process=False)
    p = f"{outdir}/{name}.glb"; tm.export(p); paths["glb"] = p
    paths["usdz"] = export_usdz(f"{outdir}/{name}.usdz", verts, faces, vn, vcol)
    return paths


def export_usdz(path, verts, faces, vn, vcol):
    from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, Vt, UsdUtils
    usda = path.replace(".usdz", ".usd")
    st = Usd.Stage.CreateNew(usda); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y); UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/Head"); st.SetDefaultPrim(root.GetPrim())
    m = UsdGeom.Mesh.Define(st, "/Head/Mesh")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(vn.astype(np.float32))); m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    m.CreateSubdivisionSchemeAttr("none")
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec3fArray.FromNumpy(vcol.astype(np.float32)))
    mat = UsdShade.Material.Define(st, "/Head/Mat"); sh = UsdShade.Shader.Define(st, "/Head/Mat/PBR"); sh.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(st, "/Head/Mat/Color"); rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor"); rd.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rd.ConnectableAPI(), "result")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55); sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface"); UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    st.GetRootLayer().Save()
    if os.path.exists(path): os.remove(path)
    UsdUtils.CreateNewUsdzPackage(usda, path); os.remove(usda)
    return path


def export_gaussians_ply(path, means, scales, quats_wxyz, opacity, sh):
    """Standard 3DGS PLY (Kerbl et al.): f_dc_*, f_rest_*, opacity (logit), scale_* (log), rot_* (w,x,y,z)."""
    N, K, _ = sh.shape
    dc = sh[:, 0]; rest = sh[:, 1:].transpose(0, 2, 1).reshape(N, -1)  # (N, 3*(K-1)) channel-major as in 3DGS
    props = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(rest.shape[1])] + \
            ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    op = np.log(np.clip(opacity, 1e-6, 1 - 1e-6) / (1 - np.clip(opacity, 1e-6, 1 - 1e-6)))
    arr = np.concatenate([means, np.zeros_like(means), dc, rest, op[:, None], np.log(scales), quats_wxyz], 1).astype("<f4")
    hdr = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {N}\n" + "".join(f"property float {p}\n" for p in props) + "end_header\n"
    with open(path, "wb") as f: f.write(hdr.encode()); f.write(arr.tobytes())


def rotmat_to_quat_wxyz(R):
    R = np.asarray(R, np.float64); N = len(R); q = np.zeros((N, 4))
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    for i in range(N):
        r = R[i]
        if tr[i] > 0:
            s = np.sqrt(tr[i] + 1) * 2; q[i] = [s / 4, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1 + r[0, 0] - r[1, 1] - r[2, 2]) * 2; q[i] = [(r[2, 1] - r[1, 2]) / s, s / 4, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1 + r[1, 1] - r[0, 0] - r[2, 2]) * 2; q[i] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, s / 4, (r[1, 2] + r[2, 1]) / s]
        else:
            s = np.sqrt(1 + r[2, 2] - r[0, 0] - r[1, 1]) * 2; q[i] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, s / 4]
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


def export_spg4(path, base_rgb, opacity, per_frame, fps, sh_dc=None):
    """Baked dynamic Gaussians. per_frame: list of dict(means (N,3), scales (N,3), quats_wxyz (N,4)); rgb/opacity static.
    Layout (little endian): magic 'SPG4' | u32 version=1 | u32 N | u32 T | f32 fps | u32 flags(bit0: f16 frames)
    | static: rgb f32[N*3], opacity f32[N] | frames: for t in T: means f16[N*3], log? NO: scales f16[N*3] (linear), quat f16[N*4]."""
    N = len(opacity); T = len(per_frame)
    with open(path, "wb") as f:
        f.write(SPG4_MAGIC); f.write(struct.pack("<IIIfI", 1, N, T, float(fps), 1))
        f.write(base_rgb.astype("<f4").tobytes()); f.write(opacity.astype("<f4").tobytes())
        for fr in per_frame:
            f.write(fr["means"].astype("<f2").tobytes()); f.write(fr["scales"].astype("<f2").tobytes()); f.write(fr["quats_wxyz"].astype("<f2").tobytes())


def read_spg4(path):
    b = open(path, "rb").read(); assert b[:4] == SPG4_MAGIC
    ver, N, T, fps, flags = struct.unpack("<IIIfI", b[4:24]); o = 24
    rgb = np.frombuffer(b, "<f4", N * 3, o).reshape(N, 3); o += N * 12
    opa = np.frombuffer(b, "<f4", N, o); o += N * 4; frames = []
    for _ in range(T):
        r = []
        for k in (3, 3, 4):
            r.append(np.frombuffer(b, "<f2", N * k, o).reshape(N, k)); o += N * k * 2
        frames.append(r)
    return dict(N=N, T=T, fps=fps, rgb=rgb, opacity=opa, frames=frames)


def export_animated_usd(path, verts_seq, faces, rgb, fps=10.0, name="Head"):
    """Time-sampled mesh animation as USD (.usdc/.usda). Substitute for Alembic: no Alembic writer (PyAlembic/Imath) is available
    in this environment; USD is the open equivalent and Blender/Maya/Houdini/Reality Composer Pro read it."""
    from pxr import Usd, UsdGeom, Gf, Vt, Sdf
    st = Usd.Stage.CreateNew(path); st.SetTimeCodesPerSecond(fps); st.SetStartTimeCode(0); st.SetEndTimeCode(len(verts_seq) - 1)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y); UsdGeom.SetStageMetersPerUnit(st, 1.0)
    m = UsdGeom.Mesh.Define(st, f"/{name}")
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces))); m.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.reshape(-1).astype(int).tolist()))
    pts = m.CreatePointsAttr()
    for t, v in enumerate(verts_seq): pts.Set(Vt.Vec3fArray.FromNumpy(v.astype("float32")), t)
    m.CreateSubdivisionSchemeAttr("none")
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec3fArray.FromNumpy(rgb.astype("float32")))
    st.GetRootLayer().Save(); return path


def export_textured_mesh(outdir, name, verts, faces, uv01, tex_rgb01, texture_name="head_texture.png"):
    """Textured mesh with the fused UV atlas (corners unshared so UDIM-packed tiles/seams are exact).
    uv01 (nf,3,2) atlas-normalised, v up; tex (H,W,3) float. Writes <name>.obj/.mtl, <name>.glb, <name>.usdz + texture PNG."""
    import cv2, trimesh
    from PIL import Image
    os.makedirs(outdir, exist_ok=True); nf = len(faces)
    P = verts[faces].reshape(-1, 3).astype(np.float32); UV = uv01.reshape(-1, 2).astype(np.float32); F = np.arange(nf * 3).reshape(nf, 3)
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    vn = vertex_normals(verts, faces)[faces].reshape(-1, 3)
    tpath = f"{outdir}/{texture_name}"; cv2.imwrite(tpath, (np.clip(tex_rgb01, 0, 1)[..., ::-1] * 255).astype(np.uint8)); out = {"texture": tpath}
    with open(f"{outdir}/{name}.mtl", "w") as f: f.write(f"newmtl head\nKd 1 1 1\nmap_Kd {texture_name}\n")
    with open(f"{outdir}/{name}.obj", "w") as f:
        f.write(f"mtllib {name}.mtl\nusemtl head\n")
        np.savetxt(f, P, "v %.6f %.6f %.6f"); np.savetxt(f, UV, "vt %.6f %.6f"); np.savetxt(f, vn, "vn %.5f %.5f %.5f")
        idx = F + 1; np.savetxt(f, np.stack([idx[:, 0], idx[:, 0], idx[:, 0], idx[:, 1], idx[:, 1], idx[:, 1], idx[:, 2], idx[:, 2], idx[:, 2]], 1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
    out["obj"] = f"{outdir}/{name}.obj"
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(tpath).convert("RGB"), metallicFactor=0.0, roughnessFactor=0.7)
    tm = trimesh.Trimesh(P, F, vertex_normals=vn, visual=trimesh.visual.TextureVisuals(uv=UV, material=mat), process=False)
    tm.export(f"{outdir}/{name}.glb"); out["glb"] = f"{outdir}/{name}.glb"
    from pxr import Usd, UsdGeom, UsdShade, Sdf, Vt, UsdUtils
    usd = f"{outdir}/{name}.usdc"; st = Usd.Stage.CreateNew(usd); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y); UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/Head"); st.SetDefaultPrim(root.GetPrim()); m = UsdGeom.Mesh.Define(st, "/Head/Mesh")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P)); m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(nf, 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.reshape(-1).astype(np.int32))); m.CreateSubdivisionSchemeAttr("none")
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(vn.astype(np.float32))); m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    st_pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex); st_pv.Set(Vt.Vec2fArray.FromNumpy(UV))
    mt = UsdShade.Material.Define(st, "/Head/Mat"); sh = UsdShade.Shader.Define(st, "/Head/Mat/PBR"); sh.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(st, "/Head/Mat/st"); rd.CreateIdAttr("UsdPrimvarReader_float2"); rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st"); rd.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tx = UsdShade.Shader.Define(st, "/Head/Mat/tex"); tx.CreateIdAttr("UsdUVTexture"); tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{texture_name}")
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result"); tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB"); tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb"); sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7); sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mt.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface"); UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mt); st.GetRootLayer().Save()
    z = f"{outdir}/{name}.usdz"; UsdUtils.CreateNewUsdzPackage(usd, z); os.remove(usd); out["usdz"] = z
    return out
