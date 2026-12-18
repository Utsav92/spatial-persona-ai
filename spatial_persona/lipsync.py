"""Phoneme-timed lip sync driven by Kokoro-82M's own predicted phoneme durations (local, Apple-Silicon MLX).

Kokoro predicts a duration (in 25 ms frames) for every phoneme it speaks, so the viseme timeline comes from the *same* model pass
that produced the audio rather than being guessed from the waveform. Each phoneme is mapped to a viseme, each viseme to a weighted
combination of real GNM expression presets (chosen by rendering every preset; see docs/LIPSYNC.md), then a coarticulation-aware
smoother produces a 30 fps track of GNM preset weights.

Honest scope: the phoneme->viseme table and weights are hand-authored, not learned or fitted to ground-truth speech video, and no
lip-sync accuracy (e.g. LSE-C/D) is measured. Alignment is checked against the audio length, and an audio-envelope correlation is
reported only as a sanity check.
"""
from __future__ import annotations
import re, numpy as np

SR = 24000; FRAME_S = 600 / SR          # one Kokoro duration frame = 25 ms

# misaki (US English) phoneme symbols -> viseme.  Diphthongs are split into two visemes.
VOWEL = {"ɑ": "AA", "a": "AA", "æ": "AA", "ʌ": "AA", "ɐ": "AA", "ɛ": "EH", "e": "EH", "ə": "EH", "ᵻ": "IH", "ɪ": "IH", "i": "IY", "ɚ": "RR",
         "ɔ": "OW", "ɒ": "OW", "ʊ": "UW", "u": "UW", "ᵊ": "EH"}
DIPH = {"A": ("EH", "IY"), "I": ("AA", "IY"), "O": ("OW", "UW"), "W": ("AA", "UW"), "Y": ("OW", "IY"), "Q": ("EH", "UW")}   # Q = British /əʊ/
CONS = {"p": "PP", "b": "PP", "m": "PP", "f": "FF", "v": "FF", "θ": "TH", "ð": "TH", "s": "SS", "z": "SS", "ʃ": "SH", "ʒ": "SH", "ʧ": "SH", "ʤ": "SH",
        "t": "DD", "d": "DD", "n": "DD", "T": "DD", "l": "LL", "ɹ": "RR", "r": "RR", "k": "KK", "g": "KK", "ŋ": "KK", "h": "HH", "j": "IY", "w": "UW", "ɡ": "KK"}
PAUSE = set(" .,!?;:—-…\"'()")

# viseme -> {GNM preset: weight}.  Presets verified by rendering each at weight 1 (runs/.../presets sheet).
VIS = {
    "SIL": {},
    "AA": {"stretch_face": 0.78, "surprise": 0.12},
    "EH": {"surprise": 0.70, "smile_wide": 0.15, "stretch_face": 0.12},
    "IH": {"surprise": 0.36, "smile_wide": 0.38},
    "IY": {"smile_wide": 0.72, "surprise": 0.14},
    "OW": {"funneler": 0.95, "stretch_face": 0.18},
    "UW": {"pucker": 1.0, "funneler": 0.15},
    "RR": {"funneler": 0.35, "surprise": 0.18},
    "PP": {"compress_face": 1.0, "lips_roll_in": 0.40, "suck": 0.0},
    "FF": {"snarl": 0.40, "lips_roll_in": 0.35, "surprise": 0.06},
    "TH": {"tongue_center": 0.70, "surprise": 0.20},
    "DD": {"surprise": 0.26, "smile_wide": 0.14},
    "LL": {"tongue_center": 0.35, "surprise": 0.24},
    "SS": {"smile_wide": 0.35, "surprise": 0.08},
    "SH": {"funneler": 0.38, "surprise": 0.12},
    "KK": {"surprise": 0.30},
    "HH": {"surprise": 0.22},
}
LEAD_S = 0.05                          # measured: mouth track lagged the audio envelope by ~0.067 s; visible speech also leads sound slightly
CLOSURE = {"PP"}                        # must visibly close: gets tight timing and no look-ahead blur
NAMES = ["suck", "surprise", "stretch_face", "funneler", "pucker", "compress_face", "lips_roll_in", "snarl", "tongue_center", "smile_wide", "happy"]


def phoneme_events(ps: str, durations: list[int], t0: float = 0.0):
    """ps: misaki phoneme string; durations: Kokoro pred_dur (len(ps)+2: bos, one per char, eos). -> [(symbol, start_s, end_s)]."""
    d = list(durations)
    if len(d) != len(ps) + 2:       # characters Kokoro dropped (not in vocab) would shift alignment; fall back to proportional split
        raise ValueError(f"duration/phoneme mismatch: {len(d)} vs {len(ps) + 2}")
    t = t0 + max(0, d[0] - 3) * 0 * FRAME_S    # bos frames are silent lead-in that the synthesised audio keeps
    t = t0 + d[0] * FRAME_S
    ev = []
    for ch, n in zip(ps, d[1:-1]):
        ev.append((ch, t, t + n * FRAME_S)); t += n * FRAME_S
    return ev, t + d[-1] * FRAME_S


def to_visemes(events):
    """Phoneme events -> viseme segments [(viseme, start, end)], splitting diphthongs and treating punctuation/space as silence."""
    out = []
    for ch, a, b in events:
        if ch in DIPH:
            m = (a + b) / 2; v1, v2 = DIPH[ch]; out += [(v1, a, m), (v2, m, b)]
        elif ch in VOWEL: out.append((VOWEL[ch], a, b))
        elif ch in CONS: out.append((CONS[ch], a, b))
        elif ch in PAUSE or ch == "ˈ" or ch == "ˌ": 
            if ch in PAUSE and ch != " ": out.append(("SIL", a, b))
            elif ch == " ": out.append(("SIL", a, b))
        # stress / length marks carry no mouth shape
    return out


def viseme_track(segs, total_s: float, fps=30, energy: np.ndarray | None = None, smile=0.0):
    """Viseme segments -> {preset: (T,) weights}.
    Keyframes sit at each segment centre; between them weights are cosine-interpolated (smooth coarticulation).  Closures (p/b/m) hold their
    full value over most of the segment so the lips actually meet.  Vowel amplitude follows the measured speech energy."""
    T = int(np.ceil(total_s * fps)) + 1; tt = np.arange(T) / fps + LEAD_S          # sample the curve slightly ahead of the audio clock
    W = {k: np.zeros(T, np.float32) for k in NAMES}
    if not segs: return W
    for k in NAMES:
        keys_t, keys_v = [0.0], [0.0]
        for v, a, b in segs:
            w = VIS.get(v, {}).get(k, 0.0)
            amp = 1.0
            if energy is not None and v not in CLOSURE and v != "SIL":
                e = energy[min(len(energy) - 1, int(((a + b) / 2) * fps))]; amp = 0.55 + 0.6 * float(e)
            if v in CLOSURE:
                keys_t += [a + 0.35 * (b - a), a + 0.8 * (b - a)]; keys_v += [w, w]         # plateau
            else:
                keys_t.append((a + b) / 2); keys_v.append(min(1.0, w * amp))
        keys_t.append(total_s); keys_v.append(0.0)
        kt = np.array(keys_t); kv = np.array(keys_v); o = np.argsort(kt, kind="stable"); kt, kv = kt[o], kv[o]
        i = np.clip(np.searchsorted(kt, tt, side="right") - 1, 0, len(kt) - 2)
        u = np.clip((tt - kt[i]) / np.maximum(kt[i + 1] - kt[i], 1e-4), 0, 1); u = 0.5 - 0.5 * np.cos(np.pi * u)
        W[k] = (kv[i] * (1 - u) + kv[i + 1] * u).astype(np.float32)
    W["happy"] = np.maximum(W["happy"], np.float32(0.45 * smile) * (W["surprise"] * 0 + 1))      # constant warm expression, not speech-driven
    return W


def energy_envelope(x: np.ndarray, sr: int, fps=30):
    hop = sr // fps; T = len(x) // hop
    if T < 1: return np.zeros(1)
    r = np.sqrt((x[:T * hop].reshape(T, hop) ** 2).mean(1) + 1e-12); db = 20 * np.log10(r)
    return np.clip((db + 50) / 30, 0, 1)


# ---------------- Kokoro ----------------
_K = {}
def _pipe(lang="a"):
    """One Kokoro model, one G2P pipeline per accent ('a' American, 'b' British: bf_*/bm_* voices need British phonemes)."""
    if "m" not in _K:
        from mlx_audio.tts.utils import load_model
        _K["repo"] = "mlx-community/Kokoro-82M-bf16"; _K["m"] = load_model(_K["repo"])
    if lang not in _K:
        from mlx_audio.tts.models.kokoro.pipeline import KokoroPipeline
        _K[lang] = KokoroPipeline(lang_code=lang, model=_K["m"], repo_id=_K["repo"])
    return _K[lang]


def synthesize(text: str, voice="af_heart", speed=1.0):
    """-> (audio float32 @24 kHz, phoneme events [(sym,start,end)], info dict).  Sentences are synthesised separately and concatenated."""
    pipe = _pipe(voice[0] if voice[:1] in ("a", "b") else "a"); chunks, ev, t = [], [], 0.0; mism = 0
    sil = np.zeros(int(0.12 * SR), np.float32)
    for r in pipe(text, voice=voice, speed=speed, split_pattern=r"(?<=[.!?])\s+"):
        out = r.output
        if out is None or out.audio is None: continue
        a = np.array(out.audio, dtype=np.float32).reshape(-1); d = np.array(out.pred_dur).astype(int).tolist()
        try:
            e, end = phoneme_events(r.phonemes, d, t)
            ev += e
        except ValueError:
            mism += 1; n = len(r.phonemes) or 1; ev += [(c, t + i * len(a) / SR / n, t + (i + 1) * len(a) / SR / n) for i, c in enumerate(r.phonemes)]
        chunks.append(a); t += len(a) / SR
        chunks.append(sil); t += len(sil) / SR
    audio = np.concatenate(chunks) if chunks else np.zeros(1, np.float32)
    info = {"voice": voice, "speed": speed, "sample_rate": SR, "audio_s": len(audio) / SR, "phonemes": len(ev), "alignment_fallbacks": mism}
    return audio, ev, info


def speak(text: str, out_wav: str, voice="af_heart", speed=1.0, fps=30, smile=0.0):
    """text -> wav + lip-sync track.  Returns (weights dict, phoneme events, info)."""
    import soundfile as sf
    audio, ev, info = synthesize(text, voice, speed)
    sf.write(out_wav, audio, SR, subtype="PCM_16")
    env = energy_envelope(audio, SR, fps)
    W = viseme_track(to_visemes(ev), len(audio) / SR, fps, env, smile)
    return W, ev, info
