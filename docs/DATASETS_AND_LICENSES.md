# Datasets, licences and what could not be done

**Honesty note.** The licence summaries below are from general knowledge and were **not re-verified against the live sites in this session**.
Confirm each licence before downloading or redistributing. Nothing below was downloaded; **no dataset split was created**, and no result in this repo
uses any of these datasets.

| Dataset / model | Purpose here | Access (as I understand it) | Status |
|---|---|---|---|
| Google GNM sample clips (in `third_party_gnm/.../sample_data`) | **Used.** Real fit + all measured numbers | Apache-2.0 repo; clips are AI-generated (Veo) synthetic faces | used |
| FaceScape | 3D face GT for geometric error | request form + agreement, non-commercial research | not used |
| NeRSemble | multi-view head video (true novel-view eval) | request + agreement, research use | not used |
| Multiface (Meta) | multi-view GT | non-commercial licence (CC-BY-NC family) | not used |
| VOCASET | audio-driven 3D face GT (lip-sync metrics) | MPI registration, non-commercial | not used |
| HDTF | talking-head video | videos scraped from YouTube: copyright/consent concerns | **avoid** unless clearance is confirmed |
| AMASS / SMPL-X | body | registration + licence acceptance, non-commercial | **blocked: needs user to register and download** |

## Consequences
* Metrics that need ground truth (3D vertex error, novel-view PSNR, lip-sync error) **cannot be reported** until such a dataset is obtained. `splits/` is intentionally empty.
* The repo ships the evaluation code paths for held-out *frames* only (temporal interpolation on the same clip/camera).

## SMPL-X body (not built)
SMPL-X weights require registering at the model owner's site and accepting a licence; they cannot be fetched non-interactively and must not be redistributed.
Plan once the user supplies `SMPLX_NEUTRAL.npz`: body fit (e.g. from a consented full-body video), attach the GNM head via neck-joint alignment, extend the interchange spec with an `SPBB` body block. Not started.
