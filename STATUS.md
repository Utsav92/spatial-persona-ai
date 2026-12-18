# STATUS (2026-12-18) — Phases 1-6 + extras

## Verified (run on this Mac)
- GNM v4 Head loads (253 id / 383 expr / 4 joints / 17,821 verts / 35,324 tris). Official GLR + GMR + JAX Fitter run end-to-end on `video/set_01` (100 frames, CPU, 17 min); identity shared across the clip.
- Fitted mesh overlay lines up with the video (visually checked frames 0/40/80).
- Pure-PyTorch differentiable Gaussian rasteriser (MPS), matches a dense reference in tests; 4 pytest tests pass.
- Asset bundle exports validated by independent readers: OBJ, GLB (trimesh), USDZ (pxr), PLY/PCD/XYZ, 3DGS PLY, SPG4 round-trip, blendshapes.
- visionOS app builds and runs in the Vision Pro **simulator**: library, lab panels, solid mesh, point cloud, bound Gaussians, baked 4D Gaussians, expression sliders (real GNM blendshape deltas), timeline.

## Measured results (all on the bundled synthetic Veo clip; single run, single seed)
Real clip, 15k Gaussians, 1000 iters, masked metrics on 20 held-out frames (every 5th; same clip, same camera, so this is a **temporal-interpolation** test, not novel-view):
| config | PSNR | SSIM | temporal err |
|---|---|---|---|
| init only (frame-0 colour projection) | 21.41 | 0.829 | 0.0242 |
| mesh-bound | 30.30 | 0.959 | 0.0147 |
| + deformation net | 31.59 | 0.964 | 0.0141 |
| + deformation + temporal reg. | 31.51 | 0.962 | 0.0139 |
Synthetic (GNM-rendered, flat shaded) static GS: held-out 43.0 dB / 0.997 SSIM; the anatomy prior made no measurable difference (43.00 vs 42.99). Synthetic 4D with 5.5 mm simulated fit error: 28.8 / 29.1 / 29.1 dB. Differences between the last two real configs are within what a single seed can't resolve.
Targets in the brief (PSNR>30, SSIM>0.95) are met only for this easy same-camera interpolation test; no LPIPS, no 3D error, no lip-sync/latency numbers exist.

## Kno## Added since (all run on this Mac unless stated)
- **Metal Gaussian renderer** (`visionos/SplatRenderer`): per-eye projection, GPU bitonic sort, indirect instanced alpha blending, adaptive budget. **Verified vs the PyTorch reference: 59.84 dB** (14,913 Gaussians, frame 30). Adaptive controller unit test passes (recovers from a 7x load spike).
- **Benchmarks, Apple M5 Pro Mac GPU, NOT Vision Pro, synthetic replicated load** (median GPU ms). Mono 1920x1080: 15k 3.6, 50k 4.5, 150k 9.7, 500k 19.8, 1M 38.5. Stereo 1832x1920/eye (28 deg FOV): 15k 22, 50k 24, 150k 30, 500k 44, 1M 75; at 100 deg FOV: 1.7 / 2.9 / 9.5 / 29 / 59. (`runs/metal_bench_*.txt`). Do not read as a Vision Pro frame rate.
- App: **Metal Splat Studio** (windowed CAMetalLayer view, quality tiers, adaptive HUD) screenshot-verified in the simulator; **Compositor Services immersive space** opens and renders (verified in simulator via screenshot; stereo/foveation/device pose untested - simulator gives one view).
- **Four immersive environments** opened in the simulator and screenshotted (mixed-reality, cinematic black, research lab, telepresence). Gestures not exercised.
- **FastAPI backend run**: consent gate (400 without), type validation, job run to completion (4 frames), cancel, asset list/download; found and fixed an asset-path bug; path traversal blocked.
- **Single-image path** run end to end (`runs/persona_img01`): PSNR 42 dB is a fit to the sole view, not generalisation; manifest says so.
- Point-cloud **opacity + colour-tint sliders** (simulator-verified). Per-point confidence view is not in the app.
- **Conversation module** (`spatial_persona/conversation.py`): local mlx-whisper ASR -> local Qwen2.5-0.5B (mlx-lm) -> macOS `say` TTS -> heuristic audio->GNM-preset blendshape track -> rendered clip with audio. ASR correctly transcribed one TTS-generated utterance. The 0.5B model's answers are weak/hallucinated. Not a learned lip-sync model; no lip-sync metric. Stage timings from first run were polluted by model downloads and CPU contention, so no latency figure is claimed. No live microphone test.
- **Core ML**: trained DeformNet -> `.mlpackage`, max abs error 2.5e-2 vs PyTorch (fp16; output magnitude <= 0.94), 2.1 ms/call.
- **Animated USD** (`head_animated.usdc`, 100 time samples) as the Alembic substitute (no Alembic writer available).
- **60 s 4K demo** `runs/demo/spatial_persona_demo_4k.mp4`: only real pipeline outputs; Gaussian scene rendered at true 3840x2160 by the Metal renderer (mean 25 ms GPU/frame). 4D motion is at the clip's native 10 fps.
- **Paper draft** `docs/PAPER.md`, **novelty check** `docs/NOVELTY_CHECK.md` (negative: GaussianAvatars, MetalSplatter etc. exist -> no novelty claimed), `docs/DATASETS_AND_LICENSES.md`.
- `scripts/capture_webcam.py` (consent prompt, local file): written, **not run** (would switch on the camera). Not real-time.


## Quality upgrade (2026-12-18, after user feedback "poor mesh, empty patches, not product quality")
Cause of the patches: colour came from **frame 0 only**, **one colour per vertex** (17.8k), unseen areas copied from the nearest observed point. Fixes (all run):
- **Fused UV texture** (`spatial_persona/texture.py`): GNM's 7 UDIM tiles packed into a 4096x3072 atlas (2048^2 skin + eyes/teeth/tongue). All 100 frames projected with depth-tested visibility, facing/border weights and robust (IRLS) outlier rejection; unseen texels filled per tile (pull-push), flagged as inferred. ~33% of texels are directly observed (frontal clip); the rest (back/sides/ears/scalp) is inferred.
- Point cloud + Gaussian init colours now sampled from that texture; 40k Gaussians (was 15k). Held-out PSNR for set 01: 31.77 dB / SSIM 0.963 (was 31.51 / 0.962) - same-clip interpolation test only.
- Textured exports: `head_textured.obj/.mtl/.glb/.usdz` + `head_texture.png`, `mesh_uv.bin` (per-corner UV).
- App: lit PBR skin material with the real texture and smooth normals; avatar now auto-fits the panel (was oversized/cropped); `scripts/package_for_app.py` ships only the files the app reads.
- Library has more avatars: GNM sample subjects 01-04 (`scripts/build_avatars.sh`, ~10 min each + ~17 min fit for 02-04).
Honest limits that remain: source video is 384x480 (texture sharpness is capped by it), GNM mesh is 17,821 vertices, **no hair/eyelash/pore geometry** (hair is texture only on a skin cap), back of head is inferred, lighting is baked into the texture. This is a research-grade avatar, **not** a finished commercial-grade scan. Before any commercial use verify the GNM model licence and the sample-data terms yourself.

## Still not done / limits
- SMPL-X body: blocked on user registering for the licensed weights (see docs/DATASETS_AND_LICENSES.md).
- SAM2/learned segmentation: not done (mask = fitted-mesh silhouette).
- Dataset splits, FaceScape/NeRSemble/Multiface evaluation, multi-view, RGB-D, cloud-GPU path: not done; no ground truth, so no 3D-error/novel-view/lip-sync metrics.
- Live (real-time) webcam avatar: not feasible with the current CPU fitter (~10 s/frame).
- Compositor path: no physical device; foveation off; stereo untested; SH rest coefficients and live GPU posing not implemented (baked frames only).
- Gestures in the immersive scenes not exercised; RealityKit fallback uses opaque discs and flat per-face colour.
- Single identity (synthetic), hair/background not reconstructed; unseen regions inferred. No LPIPS. No physical-device run; no performance claims.


## Voice + lip sync (restored)
- Kokoro-82M voice (`af_heart`, 24 kHz, local) with **phoneme-timed lip sync** from Kokoro's own predicted durations -> visemes -> real GNM presets (`spatial_persona/lipsync.py`, `docs/LIPSYNC.md`). Replaces the loudness heuristic (kept only as fallback if Kokoro fails).
- `/chat` returns weights + phoneme timeline + engine; in-app **Talk Studio** (text / mic / bundled demo line / 7 voices / speed) drives the mesh from the audio clock.
- Verified: alignment check, rendered viseme frames, 5 unit tests, simulator round trip through the real server. NOT verified: audio audibility in the simulator, microphone path, any lip-sync accuracy metric (none exists here), physical device.
- Also added since the 4-avatar library: Product Studio (AirPods Pro + case: hierarchy manipulation, auto-expansion, clipping), environment lighting, SharePlay collaboration (compile-checked; sync logic unit-tested standalone; never run with two people).
