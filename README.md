# Spatial Persona AI

Research prototype: consented portrait/video → Google **GNM** head fit → textured mesh / point cloud / 3D & 4D Gaussians → native **visionOS** viewer (RealityKit + Metal), with voice + lip sync, a structured-model "Product Studio", lighting, and SharePlay plumbing.

**Demo (2:38, visionOS simulator):** [`docs/demo/SpatialPersona_AirPods_Showcase.mp4`](docs/demo/SpatialPersona_AirPods_Showcase.mp4) — four GNM avatars with different voices discuss an exploding AirPods Pro model (tap-to-open auto-expansion along the widest axis, per-part labels, glassy cross-section clipping).

## What is here
- `spatial_persona/` Python pipeline (GNM fit, texture bake, Gaussians, exports, FastAPI, voice/lip-sync). `tests/`, `scripts/`, `docs/` (interchange spec, lip sync, datasets/licences, novelty check, paper draft). `STATUS.md` is the honest per-phase status.
- `visionos/` SwiftUI/RealityKit app (`make_xcodeproj.py` regenerates the Xcode project), Metal splat renderer, Showcase scene (`Showcase.swift`).
- `product/make_airpods.py` Blender script for the **procedural** AirPods Pro model.
- `scripts/make_showcase.py` dialogue → Kokoro voices → timed lip-sync tracks + stereo mix (`runs/showcase/showcase_mix.wav`).

## Honest caveats
- Run only in the **visionOS simulator**; no physical-device or performance claims. Clipping needs visionOS 27. SharePlay is compiled but never tested with two people.
- The AirPods model is a **procedural approximation, not Apple CAD** (battery/board layout is illustrative); feature lines in the dialogue are general public descriptions, not verified specs. Not affiliated with or endorsed by Apple.
- Avatars are GNM fits to Google's **AI-generated** Veo sample clips (Apache-2.0); names/personas are fictional. Face texture comes from 384×480 frontal video, so it is soft and degrades when the head turns (the demo keeps heads fixed).
- Lip sync has no accuracy metric; the video's audio is mixed offline and aligned to the recording by caption timing.
- Not in this repo (too large / not ours): `third_party_gnm/` (clone google/gnm), the four ~80 MB `gaussians_4d.spg4` files and `runs/` (regenerate with the pipeline), the Python venv.
- Licences: check `docs/DATASETS_AND_LICENSES.md` before reuse. Optional SMPL-X body needs your own licensed weights (not built).


## iPhone 18 Pro product tour (unofficial demo)

`docs/demo/SpatialPersona_iPhone18Pro_Showcase.mp4` (3:15): four AI-generated personas present an iPhone 18 Pro marketing walkthrough. Specs quoted come from Apple's published announcement and tech-specs pages (Sept 2026). The model is a **procedural approximation** (`product/make_iphone.py`) at Apple's published outer size; the internal layers are illustrative and it is **not Apple CAD**. Not affiliated with Apple. Simulator-recorded only.
