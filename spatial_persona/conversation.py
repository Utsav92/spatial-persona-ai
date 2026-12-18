"""Optional conversational layer: speech/text -> ASR -> LLM -> TTS -> audio-driven expression -> GNM blendshape track.

Everything runs LOCALLY (no audio, text or imagery leaves the machine):
  ASR : mlx-whisper   LLM : mlx-lm (Qwen2.5-3B 4-bit)   TTS : Kokoro-82M via mlx-audio (voice af_heart, 24 kHz)
Lip sync: Kokoro's predicted per-phoneme durations -> visemes -> weighted real GNM expression presets (spatial_persona/lipsync.py).
macOS `say` + the old loudness heuristic remain only as a fallback if Kokoro cannot load.  No lip-sync accuracy metric is claimed.
"""
from __future__ import annotations
import json, os, subprocess, time, wave, numpy as np

ASR_MODEL = "mlx-community/whisper-tiny-mlx"
LLM_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
SYSTEM = ("You are a warm, conversational AI digital persona shown as a 3D head in a Vision Pro demo. Talk naturally like a friend, in one to three short spoken sentences, "
          "no lists or markdown. You are an AI, not a real person, and you only know what is said in this conversation.")


def asr(wav_path: str) -> str:
    import mlx_whisper
    return mlx_whisper.transcribe(wav_path, path_or_hf_repo=ASR_MODEL, fp16=True)["text"].strip()


_llm = {}
HISTORY: list = []
def llm(prompt: str, max_tokens=80, history=None) -> str:
    from mlx_lm import load, generate
    if "m" not in _llm: _llm["m"], _llm["t"] = load(LLM_MODEL)
    t = _llm["t"]
    h = HISTORY if history is None else history
    msgs = [{"role": "system", "content": SYSTEM}] + h[-8:] + [{"role": "user", "content": prompt}]
    chat = t.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    out = generate(_llm["m"], t, prompt=chat, max_tokens=max_tokens).strip()
    h += [{"role": "user", "content": prompt}, {"role": "assistant", "content": out}]
    return out


def tts(text: str, out_wav: str, voice="Samantha", rate=175) -> str:
    aiff = out_wav + ".aiff"
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", aiff, text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@22050", "-c", "1", aiff, out_wav], check=True)
    os.remove(aiff); return out_wav


def read_wav(p):
    with wave.open(p) as w:
        sr = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        if w.getnchannels() > 1: x = x.reshape(-1, w.getnchannels()).mean(1)
    return x, sr


def audio_to_weights(x: np.ndarray, sr: int, fps=30, sentiment=0.0):
    """-> dict name -> (T,) weights in [0,1] for GNM expression presets. Heuristic, causal-ish (one-frame look-ahead)."""
    hop = sr // fps; T = len(x) // hop
    fr = np.stack([x[i * hop:(i + 1) * hop] for i in range(T)])
    rms = np.sqrt((fr ** 2).mean(1) + 1e-12)
    env = np.clip((20 * np.log10(rms) + 55) / 35, 0, 1)                 # -55..-20 dBFS -> 0..1
    spec = np.abs(np.fft.rfft(fr * np.hanning(hop), axis=1)); f = np.fft.rfftfreq(hop, 1 / sr)
    low = spec[:, f < 700].sum(1) / (spec.sum(1) + 1e-9)               # low-formant share -> rounded vowels (o/u)
    sm = lambda a, k=0.55: np.array([a[:i + 1][-1] if i == 0 else 0 for i in range(len(a))]) if False else _ema(a, k)
    open_ = sm(env)
    return {"surprise": 0.55 * open_,                                   # jaw-open preset
            "funneler": sm(np.clip(env * (low - 0.45) * 3, 0, 1)) * 0.8,  # rounding
            "happy": np.full(T, float(np.clip(sentiment, 0, 1))) * 0.7}


def _ema(a, k):
    o = np.zeros_like(a); s = 0.0
    for i, v in enumerate(a): s = k * v + (1 - k) * s if v > s else 0.35 * v + 0.65 * s; o[i] = s   # fast attack, slower release
    return o


def turn(text: str | None = None, wav_in: str | None = None, out_dir="runs/conversation", use_llm=True, voice="af_heart", speed=1.0):
    os.makedirs(out_dir, exist_ok=True); tm = {}; t0 = time.time()
    if wav_in:
        t = time.time(); text = asr(wav_in); tm["asr_s"] = time.time() - t
    assert text
    t = time.time(); reply = llm(text) if use_llm else f"You said: {text}"; tm["llm_s"] = time.time() - t
    smile = 1.0 if any(k in reply.lower() for k in ("glad", "happy", "great", "hello", "hi ", "welcome", "nice")) else 0.0
    phon, engine = [], "kokoro-82m+phoneme-visemes"
    t = time.time()
    try:
        from . import lipsync
        w, ev, info = lipsync.speak(reply, f"{out_dir}/reply.wav", voice=voice, speed=speed, smile=smile)
        phon = [[c, round(a, 3), round(b, 3)] for c, a, b in ev]; tm["tts_and_lipsync_s"] = time.time() - t; tm["audio_s"] = info["audio_s"]
        tm["alignment_fallbacks"] = info["alignment_fallbacks"]
    except Exception as e:                                   # fallback keeps the demo usable, and says so
        engine = f"macOS-say+loudness-heuristic (Kokoro failed: {type(e).__name__}: {str(e)[:80]})"
        wav = tts(reply, f"{out_dir}/reply.wav"); x, sr = read_wav(wav); w = audio_to_weights(x, sr, sentiment=smile)
        tm["tts_and_lipsync_s"] = time.time() - t; tm["audio_s"] = len(x) / sr
    tm["total_to_audio_ready_s"] = time.time() - t0
    json.dump({"fps": 30, "text_in": text, "reply": reply, "weights": {k: v.round(4).tolist() for k, v in w.items()}, "timing": tm, "audio": "reply.wav",
               "phonemes": phon, "engine": engine,
               "note": "phoneme-timed visemes from Kokoro durations; hand-authored viseme->GNM-preset table; no lip-sync accuracy metric"}, open(f"{out_dir}/turn.json", "w"), indent=1)
    return reply, w, tm


if __name__ == "__main__":
    import argparse; ap = argparse.ArgumentParser(); ap.add_argument("--text"); ap.add_argument("--wav"); ap.add_argument("--out", default="runs/conversation"); ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args(); r, w, tm = turn(a.text, a.wav, a.out, not a.no_llm); print(json.dumps({"reply": r, "timing": tm}, indent=1))
