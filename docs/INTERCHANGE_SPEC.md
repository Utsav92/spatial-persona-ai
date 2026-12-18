# Spatial Persona interchange specification v1

Authoritative contract between the Python reconstruction engine (`spatial_persona/exporters.py`, `assets.py`) and the visionOS app (`visionos/SpatialPersona/AssetLoader.swift`). All binary files are **little-endian**.

## Conventions
| Item | Value |
|---|---|
| Units | metres |
| Handedness / axes | right-handed, **+Y up**, **+Z out of the face (front)**, +X = subject's left-of-image / viewer's right when facing the face. This is GNM-native and identical to RealityKit's world frame, so no conversion is applied on device. |
| Placement | A face looks along +Z; place the entity at `z = -d` in front of the viewer and rotate 0° about Y so the face points at the viewer (GNM faces +Z, the viewer looks along −Z). |
| Time | `fps` from `manifest.json`; frame `t` shows at `t / fps` seconds. Mesh, point cloud and Gaussians share one clock. |
| Topology | GNM Head v4: 17,821 vertices, 35,324 triangles, 4 joints (neck, head, left_eye, right_eye). Triangle winding is CCW seen from outside. |
| Quaternions | `(w, x, y, z)` |
| Colour | linear-ish sRGB 0..1 as produced by the pipeline (no transfer function applied by the exporter) |

## Directory `assets/<id>/`
| File | Format | Contents |
|---|---|---|
| `manifest.json` | JSON | id, title, `provenance` (kind, licence, consent statement), `fps`, `frames`, counts, `files`, `metrics` (only measured values), `notes` (observed-vs-inferred statements) |
| `mesh.bin` | `SPMS` | `char[4]='SPMS'`, `u32 version=1`, `u32 V`, `u32 F`, `f32 verts[V*3]` (neutral identity, expression 0), `u32 tris[F*3]`, `f32 rgb[V*3]` |
| `frames_verts.bin` | raw | `f16 verts[T][V*3]` fitted/posed GNM vertices per frame (observed motion from video) |
| `blendshapes.bin` | `SPBS` | `char[4]='SPBS'`, `u32 K`, `u32 V`, `char names[K][32]`, `f16 delta[K][V*3]` = `V(identity, expr=preset_k) − V(identity, 0)`; on-device `V = V_neutral + Σ w_k·delta_k` (GNM shape is linear in expression coefficients; pose correctives are NOT applied on device) |
| `binding.bin` | `SPBD` | `char[4]='SPBD'`, `u32 version=1`, `u32 N`, then per-Gaussian struct (see below) |
| `gaussians_4d.spg4` | `SPG4` | baked dynamic Gaussians including learned residual deformation (see below) |
| `gaussians_static.ply` | 3DGS PLY | standard 3DGS fields (`f_dc_*`, `f_rest_*`, `opacity` logit, `scale_*` log, `rot_*` wxyz) |
| `pointcloud.ply` / `.pcd` / `.xyz` | PLY/PCD/XYZ | xyz, normals, rgb, confidence |
| `head.obj` `head.glb` `head.usdz` | mesh | neutral head with vertex colours |
| `params.npz` / `animation.json` | NPZ/JSON | identity(253), expression(T,383), rotations(T,4,3), translation(T,3), intrinsics |
| `input_frame.jpg`, `landmarks.jpg`, `mesh_overlay.jpg`, `depth.png` | images | Reconstruction Lab panels |

### `SPBD` per-Gaussian record (52 floats-equivalent = 64 bytes)
`u32 tri`, `f32 bary[3]`, `f32 off[3]` (local offset in triangle-frame, units of the triangle's mean edge length k), `f32 logScale[3]` (log of local scale / k), `f32 quat[4]` (local rotation wxyz), `f32 rgb[3]`, `f32 opacity` → 4+12+12+12+16+12+4 = **72 bytes**.
Triangle frame: `e1 = norm(b−a)`, `n = norm((b−a)×(c−a))`, `e2 = n×e1`, `R=[e1 e2 n]`, `k = mean(|b−a|,|c−b|,|a−c|)`.
World mean = `Σ bary_i·V[tri_i] + R·(off·k)`; world rotation = `R · R(quat)`; world scale = `exp(logScale)·k`.

### `SPG4`
`'SPG4'`, `u32 version=1`, `u32 N`, `u32 T`, `f32 fps`, `u32 flags(bit0 = frames are f16)`, `f32 rgb[N*3]`, `f32 opacity[N]`, then for each frame: `f16 means[N*3]`, `f16 scales[N*3]` (linear, metres), `f16 quat_wxyz[N*4]`.

## Observed vs inferred
`manifest.notes` must state which geometry/appearance was observed (visible in the input) and which is inferred (GNM prior, unseen side of the head, teeth/tongue/eyes interior). Metrics are only written when computed against real references.

## Not implemented (v1)
Alembic (`.abc`) export — no usable Python Alembic writer in this environment; animated meshes are provided as `frames_verts.bin` + `params.npz`.
