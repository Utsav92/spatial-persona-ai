# Spatial Persona AI: an end-to-end, Apple-Silicon-native pipeline from monocular video to a mesh-bound 4D Gaussian head on visionOS

*Engineering / systems report. Draft. No claim of methodological novelty (see `NOVELTY_CHECK.md`).*

## Abstract
We describe a reproducible pipeline that takes a consented monocular portrait video, fits Google's GNM Head model (729 landmarks, 253 identity / 383 expression coefficients), builds an anatomical mesh and dense colour point cloud, optimises Gaussians bound to the mesh triangles (static and dynamic), and renders them with a custom Metal alpha-splatting renderer inside a visionOS app. Everything runs on a 24 GB Apple-Silicon Mac without CUDA. On **one** AI-generated sample clip, with every 5th frame withheld, the mesh-bound Gaussians reach 31.5 dB masked PSNR versus 21.4 dB for colour projection alone. These numbers measure temporal interpolation on the training clip and camera only; we report no novel-view, 3D-geometry or lip-sync accuracy and no on-device Vision Pro performance.

## 1 Related work (not exhaustive)
3D Gaussian Splatting (Kerbl et al. 2023); GaussianAvatars (Qian et al., arXiv 2312.02069), which binds Gaussians to FLAME triangles, and monocular follow-ups (FATE, SAGA, GTAvatar); FLAME; Google GNM Head; MetalSplatter (Metal splat viewer incl. visionOS). Our contribution is integration and an openly specified interchange format, **not** a new representation.

## 2 Method
**Fit.** Official GNM prediction stack (GLR landmarks, JAX first-order fitter, video preset); identity shared over frames. 100 frames took ~17 min on CPU.
**Geometry.** Neutral mesh in a canonical frame (Kabsch from frame 0); 250k surface samples (curvature-weighted) coloured by depth-tested projection into the video; mesh silhouette used as mask (no learned segmentation).
**Gaussians.** Each Gaussian stores (triangle, barycentre, local offset, log-scale, rotation, SH degree ≤ 1, opacity) and moves with its triangle frame (GaussianAvatars-style). An optional MLP (`DeformNet`, expression-PCA + time + per-Gaussian latent) predicts residuals. A pure-PyTorch sparse (Gaussian, pixel) rasteriser runs on MPS.
**Metal renderer.** Per-eye projection kernel (EWA covariance, cull, SH), GPU bitonic sort of depth keys (local shared-memory sort + global steps), indirect instanced quads with premultiplied over-blending, an adaptive Gaussian budget driven by measured GPU time, and Compositor Services integration.
**Interchange.** Versioned binary formats (mesh, blendshapes, binding, baked 4D frames) + standard 3DGS PLY, OBJ/GLB/USDZ, animated USD (Alembic substitute), NPZ/JSON (`INTERCHANGE_SPEC.md`).

## 3 Experiments (all measured; single run, single seed)
**Data.** Google GNM `video/set_01/clip_01.mp4` (AI-generated, Apache-2.0), 100 frames @10 fps, analysis resolution 192×240 for training. Held out: frames i mod 5 = 2 (20 frames). Metrics are masked PSNR/SSIM.

| Configuration | PSNR (dB) | SSIM | temporal err |
|---|---|---|---|
| Colour projection only | 21.41 | 0.829 | 0.0242 |
| Mesh-bound Gaussians | 30.30 | 0.959 | 0.0147 |
| + deformation net | 31.59 | 0.964 | 0.0141 |
| + deformation net + temporal reg. | 31.51 | 0.962 | 0.0139 |

The deformation net adds ~1.3 dB; temporal regularisation lowers temporal error slightly but does not improve PSNR. With one seed and 20 correlated frames we cannot claim these small differences are significant.
**Synthetic validation.** Static Gaussians on a synthetic GNM head with known cameras: 43.0 dB / 0.997; the anatomy prior had no measurable effect (43.00 vs 42.99). Dynamic with 5.5 mm simulated fit error: 28.8-29.2 dB.
**Renderer correctness.** Metal vs PyTorch reference, 14,913 Gaussians, frame 30: 59.84 dB (max abs diff 0.015).
**Renderer speed (Apple M5 Pro GPU, NOT Vision Pro; replicated synthetic load).** Stereo 1832×1920/eye, 28° vertical FOV (head fills much of the view): 15k 22 ms, 150k 30 ms, 500k 44 ms, 1M 75 ms (median GPU time). With a 100° FOV the head occupies less screen area: 150k 9.5 ms, 1M 59 ms. These figures are dominated by fragment overdraw and say nothing about Vision Pro; the adaptive controller recovered from a simulated 7× load spike in a unit test.
**Single image.** The pipeline also runs from one image; its PSNR (42 dB) measures fit to the sole training view and is not generalisation.
**Core ML.** The trained DeformNet converts to Core ML (fp16) with max abs error 2.5e-2 vs PyTorch (output magnitude ≤ 0.94), 2.1 ms/call on this Mac.

## 4 Limitations
One synthetic subject; no ground truth for geometry or novel views; masks from the fitted mesh silhouette (no SAM-class segmentation); fit is offline and slow (no real-time/webcam avatar); no physical-device test; heuristic audio→expression (no lip-sync metric); no body (SMPL-X needs licensed weights); no LPIPS. The 4D result is baked per-frame, not a free-form drivable model beyond the 20 expression presets.

## 5 Reproducibility
`README.md`, `requirements.lock.txt`, `scripts/setup_mac.sh`, outputs in `runs/`, tests in `tests/`.
