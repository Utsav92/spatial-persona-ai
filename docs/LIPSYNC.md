# Voice and lip sync

**Pipeline (all local):** text or mic → mlx-whisper (ASR) → Qwen2.5-3B 4-bit (reply) → **Kokoro-82M** (voice `af_heart`, 24 kHz, via mlx-audio) → phoneme-timed visemes → GNM expression-preset weights @30 fps.

**Why this is phoneme-timed:** Kokoro predicts a duration (25 ms frames) for every phoneme it speaks. `spatial_persona/lipsync.py` uses those durations from the same pass that produced the audio, maps each phoneme to a viseme (diphthongs split in two), each viseme to a weighted mix of real GNM presets, then interpolates with cosine coarticulation. Bilabials (p/b/m) hold a closure plateau; vowel amplitude follows the measured speech energy; the track leads the audio by 50 ms.

**Preset choices** came from rendering all 20 GNM presets at weight 1 on a fitted subject: `stretch_face` = wide open, `surprise` = slight open, `funneler`/`pucker` = rounded, `compress_face`+`lips_roll_in` = closed lips, `smile_wide` = spread (ee), `snarl`+`lips_roll_in` = f/v, `tongue_center` = th/l.

## What was checked
- Alignment (90-phoneme utterance): last phoneme ends 6.89 s vs 7.04 s audio; 0 alignment fallbacks; mean audio energy under vowel events 0.68 vs 0.00 under pauses; audio onset 0.37 s vs first phoneme 0.43 s.
- Mouth-opening track vs audio energy envelope: correlation 0.43 at the best lag (-0.067 s, which set the 50 ms lead). This is a sanity check, not an accuracy score.
- Frames rendered on a fitted subject show distinct, correctly placed shapes (ee spread, p/b closed, aa open with teeth, oo/oh rounded). Unit tests: `tests/test_lipsync.py`.
- visionOS simulator: Talk Studio talks to the local FastAPI `/chat`, plays the reply and drives the head from the **audio clock**; mouth opens during speech and returns to neutral after. Sound output itself was not heard/verified from the simulator.
- Latency on M5 Pro: ~3.3 s TTS+lip-sync and ~3.7 s LLM for a ~9 s utterance (≈7 s to audio ready, not streaming).

## Not done / not claimed
- The phoneme→viseme table and weights are hand-authored. **No learned lip-sync model, no ground-truth speech video, no LSE-C/LSE-D or other accuracy metric.**
- Mesh only: no tongue-articulation fidelity beyond the single `tongue_center` preset, no teeth/lip occlusion refinement, no head/eye motion, no emotion beyond a constant smile tag. English only (Kokoro lang `a`).
- Microphone path (`/chat/voice`, in-app Mic button) is implemented but not exercised in the simulator; it needs a device mic and a microphone permission prompt.
- Gaussian/point/baked representations are not yet driven by the live weights (mesh representation only).
- Voice quality is Kokoro-82M's; there is no voice cloning and no listening test.

## Run
```
source .venv/bin/activate
python -m spatial_persona.conversation --text "Hello!" --out runs/conversation_kokoro
PYTHONPATH=. python scripts/render_lipsync.py runs/persona_hq_01/assets runs/conversation_kokoro/turn.json out.mp4
uvicorn spatial_persona.api.server:app --port 8000      # then use Talk Studio in the app
```
Extra deps installed for Kokoro's English front end: `misaki[en] num2words spacy espeakng-loader phonemizer-fork` (and `spacy-curated-transformers` removed: it breaks on this torch build).
