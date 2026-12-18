"""End-to-end offline reconstruction: video/image -> GNM fit -> mesh/point cloud -> 4D Gaussians -> asset bundle.

  python -m spatial_persona.pipeline --input clip.mp4 --out runs/job1 [--fit-pkl runs/real_set01/fit_raw.pkl]

Stages are checkpointed in <out>/checkpoints (a finished stage is skipped on re-run).
"""
from __future__ import annotations
import argparse, json, os, pickle, subprocess, sys, time
import numpy as np, cv2, torch
from scipy.spatial import cKDTree
from . import texture as TX
from . import gnm_io, pointcloud as P, synth, dynamic_gs as D, gsplat_torch as G, exporters as X, assets as A, static_gs as S

val = lambda x: np.asarray(getattr(x, "value", x))


class Status:
    def __init__(self, path): self.path = path
    def set(self, **kw):
        if not self.path: return
        s = json.load(open(self.path)) if os.path.exists(self.path) else {}
        s.update(kw); s["updated"] = time.time(); json.dump(s, open(self.path, "w"), indent=1)
    def stage(self, name, progress): print(f"[stage] {name} {progress:.0%}", flush=True); self.set(state="running", stage=name, progress=progress)
    def checkpoint(self, name):
        s = json.load(open(self.path)) if self.path and os.path.exists(self.path) else {}
        self.set(checkpoints=sorted(set(s.get("checkpoints", []) + [name])))


def sample_image(img, uv):
    """Bilinear sampling at pixel-centre coordinates (u,v in pixels, pixel i centre = i+0.5)."""
    H, W = img.shape[:2]; x = np.clip(uv[:, 0] - 0.5, 0, W - 1.001); y = np.clip(uv[:, 1] - 0.5, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int); fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float32)
    return (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy) + im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy)


def project_colors(img, pts, normals, K, depth):
    """Image-based colour projection with depth-tested visibility. Returns rgb, observed(bool), confidence."""
    z = pts[:, 2]; u = K["fx"] * pts[:, 0] / z + K["cx"]; v = K["fy"] * pts[:, 1] / z + K["cy"]
    inb = (u >= 0) & (u < K["W"] - 1) & (v >= 0) & (v < K["H"] - 1)
    uu = np.clip(u.astype(int), 0, K["W"] - 1); vv = np.clip(v.astype(int), 0, K["H"] - 1)
    zbuf = depth[vv, uu]
    vis = inb & (zbuf > 0) & (z <= zbuf + 0.006)
    facing = np.clip(-(normals * pts).sum(1) / (np.linalg.norm(pts, axis=1) + 1e-9), 0, 1)   # camera at origin, normal toward camera
    vis &= facing > 0.15
    rgb = np.zeros((len(pts), 3), np.float32)
    rgb[inb] = sample_image(img, np.stack([u, v], 1)[inb])
    conf = np.where(vis, 0.4 + 0.6 * facing, 0.0).astype(np.float32)
    return rgb, vis, conf


def fill_unobserved(xyz, rgb, vis, conf):
    if vis.all() or not vis.any(): return rgb, conf
    _, nn = cKDTree(xyz[vis]).query(xyz[~vis]); rgb = rgb.copy(); rgb[~vis] = rgb[vis][nn]
    conf = conf.copy(); conf[~vis] = 0.1  # colour INFERRED from nearest observed point
    return rgb, conf


def rigid_fit(A_, B_):
    ca, cb = A_.mean(0), B_.mean(0); U, _, Vt = np.linalg.svd((A_ - ca).T @ (B_ - cb)); R = (U @ Vt).T
    if np.linalg.det(R) < 0: Vt[-1] *= -1; R = (U @ Vt).T
    return R, cb - R @ ca


def run(a):
    out = os.path.abspath(a.out); os.makedirs(out + "/assets", exist_ok=True); os.makedirs(out + "/checkpoints", exist_ok=True)
    st = Status(a.status); st.set(state="running", stage="start", progress=0.0, error=None)
    bundle = out + "/assets"; ck = lambda n: os.path.exists(f"{out}/checkpoints/{n}.done")
    mark = lambda n: (open(f"{out}/checkpoints/{n}.done", "w").write("ok"), st.checkpoint(n))
    t_start = time.time()

    # ---- 1. fit (official GNM Prediction) ------------------------------------------------------
    pkl = a.fit_pkl or f"{out}/fit_raw.pkl"
    if not os.path.exists(pkl):
        st.stage("gnm_fit", 0.05)
        cmd = [sys.executable, "run_fit_video.py", a.input, pkl] + ([str(a.max_frames)] if a.max_frames else [])
        subprocess.run(cmd, check=True)
    mark("gnm_fit")
    d = pickle.load(open(pkl, "rb")); g, c = d["params"]["gnm"], d["params"]["camera"]
    ident = val(g.identity)[0, 0, 0]; ex = val(g.expression)[0, :, 0]; ro = val(g.rotations)[0, :, 0]; tr = val(g.translation)[0, :, 0]
    imgs = d["images"]
    if imgs.ndim == 3: imgs = imgs[None]            # single image
    T, H0, W0 = imgs.shape[:3]; single = T == 1
    f = val(c.focal_length)[0, 0, 0]; pp = val(c.principal_point)[0, 0, 0]
    head = gnm_io.Head()
    st.stage("geometry", 0.25)
    Vc = np.stack([head(ident, ex[i], ro[i], tr[i]) for i in range(T)])               # camera space (OpenCV axes), metres
    s = 0.5; Kf = dict(fx=float(f[0]), fy=float(f[1]), cx=float(pp[0]), cy=float(pp[1]), W=W0, H=H0)
    K = dict(fx=Kf["fx"] * s, fy=Kf["fy"] * s, cx=Kf["cx"] * s, cy=Kf["cy"] * s, W=int(W0 * s), H=int(H0 * s))
    imgs_s = np.stack([cv2.resize(i, (K["W"], K["H"]), interpolation=cv2.INTER_AREA) for i in imgs]).astype(np.float32) / 255
    eye = np.eye(4, dtype=np.float32); vcol_dummy = np.ones((head.n_verts, 3), np.float32)
    masks, depths = [], []
    for i in range(T):
        _, dep, m = synth.render_mesh(Vc[i], head.faces, vcol_dummy, eye, K)
        m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)); masks.append(m[..., None].astype(np.float32)); depths.append(dep)
    masks = np.stack(masks)

    # ---- 2. colour projection -> point cloud + mesh colours ------------------------------------
    vn0 = head.vertex_normals(Vc[0])
    vrgb, vvis, vconf = project_colors(imgs_s[0], Vc[0], vn0, K, depths[0]); vrgb, vconf = fill_unobserved(Vc[0], vrgb, vvis, vconf)
    pc = P.sample_surface(Vc[0], head.faces, vrgb, a.gaussians, "curvature", observed_conf_vertex=vconf)
    prgb, pvis, pconf = project_colors(imgs_s[0], pc.xyz, pc.normal, K, depths[0]); prgb, pconf = fill_unobserved(pc.xyz, prgb, pvis, pconf)
    pc.rgb, pc.confidence = prgb.astype(np.float32), pconf
    pc = P.remove_outliers(pc)
    dense = P.sample_surface(Vc[0], head.faces, vrgb, 250_000, "curvature")
    drgb, dvis, dconf = project_colors(imgs_s[0], dense.xyz, dense.normal, K, depths[0]); drgb, dconf = fill_unobserved(dense.xyz, drgb, dvis, dconf)
    dense.rgb, dense.confidence = drgb.astype(np.float32), dconf
    # ---- 2b. fused multi-frame UV texture (replaces frame-0 per-vertex colour; see texture.py) ------------------------------
    px_uv, tile_id, uv01 = TX.packed_uvs(np.asarray(head.gnm.triangle_uvs_udim, np.float32))
    cache = f"{out}/texture_cache.npz"
    if os.path.exists(cache): z_ = np.load(cache); tex, tconf = z_["tex"].astype(np.float32), z_["conf"]
    else:
        st.stage("texture", 0.3); tex, tconf, _, _ = TX.bake(imgs.astype(np.float32) / 255, Vc, head.faces, px_uv, Kf); np.savez_compressed(cache, tex=tex.astype(np.float16), conf=tconf)
    def tex_colors(Pc_):
        rgb_ = TX.sample_texture(tex, px_uv, Pc_.tri, Pc_.bary); uvp = (px_uv[Pc_.tri] * Pc_.bary[..., None]).sum(1)
        c_ = tconf[np.clip(uvp[:, 1].astype(int), 0, tconf.shape[0] - 1), np.clip(uvp[:, 0].astype(int), 0, tconf.shape[1] - 1)]
        return rgb_.astype(np.float32), np.where(c_ > 0.02, 0.4 + 0.6 * np.clip(c_, 0, 1), 0.1).astype(np.float32)
    pc.rgb, pc.confidence = tex_colors(pc); dense.rgb, dense.confidence = tex_colors(dense)
    vrgb = np.zeros((head.n_verts, 3), np.float32)
    for k_ in range(3): vrgb[head.faces[:, k_]] = TX._sample(tex, px_uv[:, k_, 0], px_uv[:, k_, 1])
    mark("geometry")

    # ---- 3. canonical (upright, GNM-native) frame: remove frame-0 head pose --------------------
    ref = head(ident, ex[0], np.zeros_like(ro[0]), np.zeros(3))
    R0, t0 = rigid_fit(ref, Vc[0])               # canon -> cam
    to_canon = lambda X_: (X_ - t0) @ R0         # cam -> canon  (R0^T (x - t0))
    Vk = np.stack([to_canon(v) for v in Vc]).astype(np.float32)
    V_neutral = head(ident, np.zeros_like(ex[0]), np.zeros_like(ro[0]), np.zeros(3))
    # neutral-pose colours: same vertex order, so vertex colours transfer directly
    # ---- 4. dynamic Gaussians + ablation --------------------------------------------------------
    held = [] if single else [i for i in range(T) if i % 5 == 2]; train = [i for i in range(T) if i not in set(held)]
    masked_t = imgs_s * masks
    views = [[eye]] * T; targets = [[m_] for m_ in masked_t]
    dev = S.best_device(); V0 = Vc[0]
    cfgs = [("init_only (frame-0 colour projection, no training)", False, 0.0, 0), ("mesh-bound", False, 0.0, a.iters),
            ("mesh-bound + deformation net", True, 0.0, a.iters), ("mesh-bound + deformation net + temporal reg.", True, 1.0, a.iters)]
    if single: cfgs = cfgs[:3]            # no temporal regularisation possible with one frame
    results, models = [], {}
    for k, (name, deform, lam, iters) in enumerate(cfgs):
        st.stage(f"4d_train[{name}]", 0.3 + 0.5 * k / len(cfgs))
        ckp = f"{out}/checkpoints/model_{k}.pt"
        m = D.DynamicGaussians(pc, head.faces, V0, cond_dim=33, use_deform=deform)
        if os.path.exists(ckp): m.load_state_dict(torch.load(ckp)); hist = []
        else:
            m.to(dev)
            hist = D.train_dynamic(m, Vc, ex, views, targets, K, iters=iters, lam_temporal=lam, train_frames=train, masks=masks, device=dev) if iters else []
            torch.save(m.state_dict(), ckp)
        m.to(dev); seq = D.render_sequence(m, Vc, ex, eye, K)
        def mpsnr(i): 
            mk = masks[i]; e = ((seq[i] * mk - masked_t[i]) ** 2).sum() / (mk.sum() * 3 + 1e-9); return float(-10 * np.log10(max(e, 1e-10)))
        mssim = lambda i: float(G.ssim(torch.tensor(seq[i] * masks[i]), torch.tensor(masked_t[i])))
        diff = lambda x: (np.diff(x, axis=0)); jm = masks[1:] * masks[:-1]
        temporal = float((np.abs(diff(seq * masks) - diff(masked_t)) * jm).sum() / (jm.sum() * 3 + 1e-9)) if not single else 0.0
        ev = held if held else train          # single image: the training view itself (a fit, NOT generalisation)
        r = dict(name=name, psnr_heldout=float(np.mean([mpsnr(i) for i in ev])), ssim_heldout=float(np.mean([mssim(i) for i in ev])),
                 psnr_train=float(np.mean([mpsnr(i) for i in train[::4]])), temporal_err=temporal, iters=iters)
        print("[eval]", r, flush=True); results.append(r); models[k] = (m, hist, seq)
    mark("train")
    mfull, hist, seq = models[len(cfgs) - 1]

    # ---- 5. export -------------------------------------------------------------------------------
    st.stage("export", 0.9)
    Xc = lambda arr: to_canon(arr).astype(np.float32)
    # point cloud + mesh in canonical frame
    for pcc in (pc, dense): pcc.xyz = Xc(pcc.xyz); pcc.normal = (pcc.normal @ R0).astype(np.float32)
    P.save_ply(f"{bundle}/pointcloud.ply", dense); P.save_pcd(f"{bundle}/pointcloud.pcd", dense); P.save_xyz(f"{bundle}/pointcloud.xyz", dense)
    paths = X.export_mesh_all(bundle, "head", V_neutral, head.faces, vrgb)
    paths.update({"tex_" + k_: v_ for k_, v_ in X.export_textured_mesh(bundle, "head_textured", V_neutral, head.faces, uv01, tex).items()})
    uv01.astype("<f4").tofile(f"{bundle}/mesh_uv.bin")             # (nf,3,2) per-corner uv, v up, atlas-normalised (see INTERCHANGE_SPEC)
    X.export_animated_usd(f"{bundle}/head_animated.usdc", Vk, head.faces, vrgb)
    A.write_spms(f"{bundle}/mesh.bin", V_neutral, head.faces, vrgb)
    Vk_exp = np.stack([head(ident, ex[i], ro[i] * 0 + ro[i], tr[i] * 0) for i in range(T)]) if False else Vk
    A.write_frames_verts(f"{bundle}/frames_verts.bin", Vk_exp)
    # blendshapes (real GNM expression presets, fitted identity)
    from gnm.shape import semantic_sampler as SS
    es = SS.ExpressionSampler(); np.random.seed(0); names, deltas = [], []
    for k, nm in es.expression_label_mapping.items():
        e = np.asarray(es.sample_expression(SS.Expression(k), num_samples=1)[0], np.float32)
        deltas.append(head(ident, e) - V_neutral); names.append(nm)
    A.write_blendshapes(f"{bundle}/blendshapes.bin", names, np.stack(deltas))
    # Gaussians: static binding + baked 4D
    mfull.eval(); mfull.to("cpu")
    with torch.no_grad():
        N = mfull.N
        # static binding is expressed relative to the frame-0 camera-space triangles; triangle-local quantities are pose-invariant
        quat = mfull._q.detach().numpy(); q = quat / np.linalg.norm(quat, axis=1, keepdims=True)
        rgb_dc = np.clip(mfull._sh.detach().numpy()[:, 0] * G.SH_C0 + 0.5, 0, 1); op = torch.sigmoid(mfull._op).numpy()
        A.write_binding(f"{bundle}/binding.bin", pc_tri := np.asarray(mfull.tri.numpy(), np.uint32), mfull.bary.numpy(), mfull._off.detach().numpy(),
                        mfull._log_s.detach().numpy(), q.astype(np.float32), rgb_dc.astype(np.float32), op.astype(np.float32))
        per = []; Vt = torch.tensor(Vc, dtype=torch.float32)
        for i in range(T):
            cnd = D.cond_vector(ex[i], i / max(T - 1, 1)); p = mfull.pose(Vt[i], cnd)
            Rw = R0.T @ p["Rw"].numpy()                                        # rotate into canonical frame
            per.append(dict(means=Xc(p["means"].numpy()), scales=p["scales"].numpy(), quats_wxyz=X.rotmat_to_quat_wxyz(Rw)))
            if i == 0:
                X.export_gaussians_ply(f"{bundle}/gaussians_static.ply", per[0]["means"], per[0]["scales"], per[0]["quats_wxyz"], p["opacity"].numpy(),
                                       p["sh"].numpy())
        X.export_spg4(f"{bundle}/gaussians_4d.spg4", rgb_dc.astype(np.float32), op.astype(np.float32), per, fps=10.0)
    np.savez(f"{bundle}/params.npz", identity=ident, expression=ex, rotations=ro, translation=tr, focal=f, principal_point=pp, image_size=np.array([W0, H0]))
    json.dump(dict(fps=10.0, frames=T, expression=ex.tolist(), rotations=ro.tolist(), translation=tr.tolist()), open(f"{bundle}/animation.json", "w"))
    # Lab panels
    cv2.imwrite(f"{bundle}/input_frame.jpg", imgs[0][..., ::-1])
    _, dep0, m0 = synth.render_mesh(Vc[0], head.faces, vrgb, np.eye(4, dtype=np.float32), Kf)
    sh_img, _, _ = synth.render_mesh(Vc[0], head.faces, np.full((head.n_verts, 3), .8, np.float32), np.eye(4, dtype=np.float32), Kf)
    ov = imgs[0].astype(np.float32) / 255; ov[m0] = 0.45 * ov[m0] + 0.55 * sh_img[m0]; cv2.imwrite(f"{bundle}/mesh_overlay.jpg", (ov[..., ::-1] * 255).astype(np.uint8))
    dn = np.where(dep0 > 0, 1 - (dep0 - dep0[dep0 > 0].min()) / (np.ptp(dep0[dep0 > 0]) + 1e-9), 0); cv2.imwrite(f"{bundle}/depth.png", (dn * 255).astype(np.uint8))
    lm_img = imgs[0].copy(); lm_label = "glr"
    try:
        from .fit_real import landmarks, catalog, iterative_detector, V4, HEAD
        lm = landmarks.LandmarkModel.from_remote(version=V4, variant=HEAD, preset=catalog.LandmarkModelPreset.VIT_LARGE)
        det = iterative_detector.IterativeDetector(model=lm); boxes = det.predict_from_image(imgs[0]); roi = lm.roi_from_box(boxes[0])
        pts = lm.predict_from_image(imgs[0], roi=roi).image_coordinates[0]
        for x_, y_ in pts: cv2.circle(lm_img, (int(x_), int(y_)), 1, (0, 255, 120), -1, cv2.LINE_AA)
        np.save(f"{bundle}/landmarks_frame0.npy", pts)
    except Exception as e:
        lm_label = f"unavailable: {e}"; print("landmark overlay failed", e)
    cv2.imwrite(f"{bundle}/landmarks.jpg", lm_img[..., ::-1])
    # comparison video (held-out frames labelled)
    vw = cv2.VideoWriter(f"{out}/compare_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (K["W"] * 3, K["H"]))
    for i in range(T):
        orig = (masked_t[i] * 255).astype(np.uint8); rec = (np.clip(seq[i] * masks[i], 0, 1) * 255).astype(np.uint8)
        err = np.clip(np.abs(seq[i] * masks[i] - masked_t[i]) * 4, 0, 1); err = (err * 255).astype(np.uint8)
        fr = np.concatenate([orig, rec, err], 1)[..., ::-1].copy()
        cv2.putText(fr, "HELD-OUT frame" if i in held else "train frame", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(fr)
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{out}/compare_raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", f"{out}/compare_original_recon_error.mp4"], check=False)
    # manifest
    manifest = dict(
        id=a.id, title=a.title, fps=10.0, frames=T,
        counts=dict(vertices=int(head.n_verts), triangles=int(len(head.faces)), gaussians=int(N), points=int(len(dense))),
        provenance=dict(kind=a.kind, license=a.license, consent=a.consent),
        notes=["Observed: face surface visible in the video, fitted by the official GNM Prediction stack (GLR+GMR+Fitter), one shared identity for the whole clip.",
               "Inferred: GNM anatomical prior for the whole head surface, teeth/tongue/eyes interior, ears and neck; colour of surface regions not visible in frame 0 is copied from the nearest observed point (confidence 0.1).",
               "Hair, background and clothing are NOT reconstructed (GNM Head has no hair); training loss is restricted to the fitted-mesh silhouette.",
               *(["SINGLE IMAGE: one observed view. Everything outside the visible surface (sides, ears, back, interior) is inferred from the GNM prior, and there is NO observed motion: the 'animation' is one static frame; expressions come only from blendshape presets (synthesised)."] if single else []),
               "Monocular input: novel viewpoints far from the camera are extrapolation, not measurement.",
               f"Landmark panel: {lm_label}. Depth panel: rendered from the fitted mesh, not sensor depth."],
        ablation=[dict(name=r["name"], psnr=r["psnr_heldout"], ssim=r["ssim_heldout"], temporal_err=r["temporal_err"]) for r in results],
        training_curve=[dict(iter=h["iter"], psnr=h["psnr"]) for h in hist],
        metrics_note=("SINGLE IMAGE: PSNR/SSIM are measured on the SAME view used for fitting (training fit), not generalisation. No held-out data exists." if single else f"Masked PSNR/SSIM on {len(held)} held-out frames (every 5th frame, never used for training) of the SAME clip from the SAME camera: a temporal-interpolation test, not a novel-view or novel-identity test. Resolution {K['W']}x{K['H']}. Single run, single seed. No LPIPS, no 3D error (no ground truth)."),
        files=sorted(os.listdir(bundle)))
    json.dump(manifest, open(f"{bundle}/manifest.json", "w"), indent=1)
    json.dump(dict(results=results, held=held, seconds=time.time() - t_start), open(f"{out}/results.json", "w"), indent=1)
    st.set(state="done", stage="done", progress=1.0); mark("export")
    print("DONE", bundle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--out", required=True); ap.add_argument("--status")
    ap.add_argument("--gaussians", type=int, default=15000); ap.add_argument("--iters", type=int, default=1000); ap.add_argument("--max-frames", type=int)
    ap.add_argument("--fit-pkl"); ap.add_argument("--id", default="persona-001"); ap.add_argument("--title", default="Persona")
    ap.add_argument("--kind", default="user-supplied"); ap.add_argument("--license", default="unspecified"); ap.add_argument("--consent", default="User asserts consent for this footage.")
    a = ap.parse_args()
    try: run(a)
    except Exception as e:
        import traceback; traceback.print_exc()
        Status(a.status).set(state="failed", error=repr(e)); raise


if __name__ == "__main__":
    main()
