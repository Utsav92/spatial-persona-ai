"""Build the 4-avatar AirPods Pro showcase: dialogue -> per-line Kokoro audio + phoneme-timed lip-sync tracks -> timeline JSON for the visionOS app,
plus a stereo-panned mix for the video.  Personas are AI-generated synthetic faces (official GNM sample data); names are fictional.
Feature statements are general descriptions of publicly advertised AirPods Pro features, not verified specifications."""
import json, os, sys, wave, numpy as np, soundfile as sf
from spatial_persona import lipsync as L

OUT = sys.argv[1] if len(sys.argv) > 1 else "visionos/SpatialPersona/SampleAssets/showcase"
MIX = sys.argv[2] if len(sys.argv) > 2 else "runs/showcase/showcase_mix.wav"
os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.dirname(MIX), exist_ok=True)

PEOPLE = [  # asset id, name, role, Kokoro voice, stereo pan
    {"asset": "gnm-sample-set01", "name": "Maya",   "role": "Host",             "voice": "af_heart", "pan": -0.55, "speed": 1.0},
    {"asset": "gnm-sample-set02", "name": "Marcus", "role": "Audio engineer",   "voice": "am_adam",  "pan": -0.20, "speed": 0.98},
    {"asset": "gnm-sample-set03", "name": "Kenji",  "role": "Product designer", "voice": "bm_george","pan":  0.20, "speed": 1.0},
    {"asset": "gnm-sample-set04", "name": "Priya",  "role": "Everyday user",    "voice": "bf_emma",  "pan":  0.55, "speed": 1.0},
]
# (speaker, text, gap_before_s, chip, product action, focus parts)   action keys: exp (0..1), lid (0..1), light, clip {on,axis,from,to,dur}
BUDS = ["bud_left", "bud_right"]
LINES = [
 (0, "Welcome, everyone! Today we're doing a design review of the AirPods Pro and their charging case, right here in a shared space.", 0.0, "AirPods Pro design review", {"exp": 0.0, "lid": 0.0}, []),
 (1, "First, the structure. This model is a nested hierarchy of named parts, not one flat mesh, so we can grab exactly the piece we want.", 0.30, "Structured hierarchy", {}, []),
 (2, "Let's start with the lid. It pivots on a hinge pin, and a small magnet holds it closed.", 0.30, "Lid · hinge · magnet", {"lid": 1.0}, ["top_enclosure", "hinge", "lid_retention_magnet"]),
 (3, "Now let's open it up. One tap, and the assembly opens itself.", 0.28, "Tap to open", {"lid": 0.0, "exp": 1.0}, []),
 (1, "Nobody picks a direction. The app measures how far the parts are spread, weighted by their volume, and expands along the widest axis. For the AirPods, that's up.", 0.30, "Auto-expansion: widest axis", {}, []),
 (0, "At the top is the top enclosure, the lid, with the magnet and the hinge just beneath it.", 0.30, "Top enclosure", {}, ["top_enclosure", "lid_retention_magnet", "hinge"]),
 (2, "Next, the two earbuds. Each has a microphone, a speaker grille, charging contacts on the stem, and a soft silicone tip.", 0.30, "Earbuds", {}, BUDS),
 (3, "That tip comes in several sizes, and a good seal is what makes noise cancellation work so well.", 0.25, "Ear tips and seal", {}, BUDS),
 (0, "Under them is the bottom insert. It's the tray with the two sockets that hold each earbud in place.", 0.30, "Bottom insert", {}, ["bottom_insert"]),
 (1, "Then the bottom enclosure, the main shell of the case, with the status light, the USB-C port, and the pairing button.", 0.30, "Bottom enclosure", {}, ["bottom_enclosure"]),
 (2, "And at the very bottom, the battery and the logic board. Their layout here is illustrative, but those are the parts that charge the earbuds.", 0.30, "Battery · logic board", {}, ["battery", "logic_board"]),
 (3, "Okay, now let's look inside. I'll close it up and slice through it.", 0.30, "Close the assembly", {"exp": 0.0}, []),
 (1, "Clipping is a cross-section plane. Slide it, and everything past it is discarded, so the interior is right there.", 0.30, "Interactive clipping", {"clip": {"on": True, "axis": 1, "from": 0.98, "to": 0.42, "dur": 5.0}}, []),
 (2, "There they are. The sockets, the insert, the battery, everything in place.", 0.25, "Cross-section", {}, []),
 (0, "And because manipulation moves down to the children, every part can also move on its own.", 0.30, "Manipulate each part", {"clip": {"on": False}, "exp": 0.75}, []),
 (3, "With SharePlay, we all see the same model, at the same time, in the same space.", 0.25, "SharePlay collaboration", {}, []),
 (1, "Meanwhile, what you hear is active noise cancellation, transparency mode, and adaptive audio that blends the two.", 0.30, "ANC · Transparency · Adaptive", {"light": "Daylight window"}, []),
 (2, "Plus spatial audio with head tracking, and a speaker in the case, so you can find it if it goes missing.", 0.30, "Spatial audio · Find My speaker", {"light": "Sunset"}, []),
 (0, "Alright, let's close it back up.", 0.30, "Closing the case", {"exp": 0.0, "light": "Studio softbox"}, []),
 (3, "It all folds into something that fits in your pocket.", 0.25, "Pocket-sized", {}, []),
 (0, "Thanks for joining our design review!", 0.35, "AirPods Pro", {}, []),
 (2, "Thanks, everyone!", -0.30, "", {}, []),
 (1, "See you next time.", -0.05, "", {}, []),
]
START = 2.0       # seconds before the first line (sync flash + establishing shot)
SR = L.SR; FPS = 30
lines, t = [], START; end_prev = START; audios = []
for i, (sp, text, gap, chip, act, focus) in enumerate(LINES):
    P = PEOPLE[sp]; wav = f"{OUT}/line_{i:02d}.wav"
    W, ev, info = L.speak(text, wav, voice=P["voice"], speed=P["speed"], fps=FPS, smile=0.0)
    dur = info["audio_s"]; t0 = end_prev + gap if i else START
    lines.append({"i": i, "speaker": sp, "t0": round(t0, 3), "t1": round(t0 + dur, 3), "text": text, "chip": chip, "action": act, "focus": focus, "audio": f"line_{i:02d}.wav",
                  "weights": {k: [round(float(x), 3) for x in v] for k, v in W.items() if k != "happy"},
                  "phonemes": [[c, round(a, 3), round(b, 3)] for c, a, b in ev]})
    audios.append((t0, sf.read(wav, dtype="float32")[0], P["pan"])); end_prev = t0 + dur; print(i, P["name"], round(t0, 2), round(dur, 2), flush=True)
total = end_prev + 3.0
script = {"fps": FPS, "total": round(total, 3), "start": START, "people": PEOPLE, "lines": lines, "note": "synthetic AI-generated personas; features are general, not verified specs"}
json.dump(script, open(f"{OUT}/script.json", "w"))
# stereo mix, equal-power pan
mix = np.zeros((int(total * SR) + SR, 2), np.float32)
for t0, a, pan in audios:
    th = (pan + 1) * np.pi / 4; i0 = int(t0 * SR); mix[i0:i0 + len(a), 0] += a * np.cos(th); mix[i0:i0 + len(a), 1] += a * np.sin(th)
mix /= max(1.0, np.abs(mix).max() / 0.9); sf.write(MIX, mix[:int(total * SR)], SR, subtype="PCM_16")
print("total", round(total, 1), "s ->", OUT, MIX)
