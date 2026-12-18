# Novelty check (web search, 2026-12-18; quick, not a systematic literature review)

Findings that **rule out novelty claims** for the main components:
* Mesh-bound Gaussian head avatars are established: *GaussianAvatars* (arXiv 2312.02069; FLAME-rigged Gaussians per triangle) and monocular follow-ups (FATE 2411.15604, SAGA 2412.00845, GeoDiff4D 2602.24161, GTAvatar 2512.09162, RMAvatar/GoMAvatar for related settings).
* Metal Gaussian splat rendering on Apple platforms incl. visionOS exists: *MetalSplatter* (open source). Apple also documents RealityKit Gaussian-splat rendering on visionOS 27.
* Per-tile bitonic sorting on Metal exists in other projects (msplat).
* No search hit combined **Google GNM** with Gaussian splatting - but absence in a few searches is **not proof** it has not been done.

Therefore this project is documented as an **engineering integration / reproducible systems report, not a novel-method paper**. The only unverified candidate for novelty is the specific GNM-binding + interchange format + Compositor Services bitonic-sort pipeline combination, and that is not claimed.
