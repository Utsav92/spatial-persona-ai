"""4-avatar iPhone 18 Pro marketing showcase: dialogue -> Kokoro audio + phoneme lip-sync tracks -> timeline JSON + stereo mix.
Personas are AI-generated GNM sample faces with fictional names. Product facts are taken from Apple's published iPhone 18 Pro
newsroom release and tech-specs page (Sept 2026); this is an UNOFFICIAL demo, not affiliated with or endorsed by Apple.
Internal layout of the 3D model (battery/board/vapor-chamber placement) is illustrative, not Apple CAD."""
import json, os, sys, numpy as np, soundfile as sf
from spatial_persona import lipsync as L

OUT = sys.argv[1] if len(sys.argv) > 1 else "visionos/SpatialPersona/SampleAssets/showcase-iphone"
MIX = sys.argv[2] if len(sys.argv) > 2 else "runs/showcase/showcase_mix_iphone.wav"
os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.dirname(MIX), exist_ok=True)

# Positions are interchanged vs the AirPods demo (left->right is now Priya, Kenji, Marcus, Maya), so pans are mirrored.
PEOPLE = [
    {"asset": "gnm-sample-set01", "name": "Maya",   "role": "Host",               "voice": "af_heart", "pan":  0.55, "speed": 1.0},
    {"asset": "gnm-sample-set02", "name": "Marcus", "role": "Camera specialist",  "voice": "am_adam",  "pan":  0.20, "speed": 0.98},
    {"asset": "gnm-sample-set03", "name": "Kenji",  "role": "Silicon & power",    "voice": "bm_george","pan": -0.20, "speed": 1.0},
    {"asset": "gnm-sample-set04", "name": "Priya",  "role": "Everyday user",      "voice": "bf_emma",  "pan": -0.55, "speed": 1.0},
]
FR, GL, BG, CP = "aluminum_frame", "front_glass", "back_glass", "camera_plateau"
LINES = [  # (speaker, text, gap_before_s, chip, action{exp,clip,ghost,hide,yaw(deg)}, focus parts)
 (0, "Meet iPhone eighteen Pro. Today we're taking it apart, layer by layer, to show you what makes it a Pro.", 0.0, "iPhone 18 Pro", {"exp": 0.0, "yaw": 0}, []),
 (1, "Start with the outside. An aluminum unibody frame, Ceramic Shield two on the front, and Ceramic Shield on the back. The enclosure is eighty-five percent recycled aluminum.", 0.30, "Design and materials", {}, [FR, GL, BG]),
 (2, "And it comes in black, silver, glacier, and a brand new burgundy.", 0.25, "Four finishes", {}, [FR, BG]),
 (3, "Up front, Ceramic Shield two, with an anti-reflective coating, over a six point three inch Super Retina XDR display.", 0.28, "Display", {}, [GL, "oled_display"]),
 (0, "ProMotion goes up to one hundred twenty hertz, and outdoors the display reaches up to three thousand nits of peak brightness.", 0.30, "ProMotion · 3,000 nits", {}, ["oled_display"]),
 (2, "The Dynamic Island is smaller now, and it can show up to three Live Activities at once.", 0.28, "Dynamic Island", {}, [GL]),
 (3, "Now flip it over. That's the camera plateau, home to the Pro camera system.", 0.28, "Pro camera system", {"yaw": 180}, [CP]),
 (1, "A forty-eight megapixel Fusion Main camera with a variable aperture. Choose from four settings, from f one point four eight, all the way to f four.", 0.30, "Fusion Main · variable aperture", {}, [CP]),
 (0, "Add a forty-eight megapixel Fusion Ultra Wide, and a forty-eight megapixel Fusion Telephoto with a tetraprism design, for eight times optical-quality zoom.", 0.30, "Ultra Wide · 8x Telephoto", {}, [CP]),
 (3, "And for selfies and video calls, there's an eighteen megapixel Center Stage front camera.", 0.28, "Center Stage camera", {"yaw": 0}, [GL]),
 (1, "Now watch this. One tap, and iPhone eighteen Pro opens itself up.", 0.28, "Tap to open", {"exp": 1.0}, []),
 (2, "Now the brains. The logic board carries the new A twenty Pro, built on a two nanometer process.", 0.30, "A20 Pro", {"ghost": True, "hide": [GL, "oled_display"]}, ["logic_board"]),
 (0, "Apple says the GPU is up to forty percent faster than A nineteen Pro, and the Neural Engine doubles the AI processing power.", 0.30, "GPU +40% · Neural Engine 2x", {}, ["logic_board"]),
 (1, "Beside it, the Apple C two modem, and the N one wireless chip, bringing Wi-Fi seven and Bluetooth six.", 0.28, "C2 modem · N1 · Wi-Fi 7", {}, ["logic_board"]),
 (3, "All that power makes heat, so there's a next generation vapor chamber, with three times the surface area of last year's.", 0.30, "Vapor chamber", {}, ["vapor_chamber"]),
 (2, "Apple says that adds up to forty percent more sustained performance than the previous generation.", 0.25, "Sustained performance", {}, ["vapor_chamber"]),
 (0, "And down here, the battery. Up to thirty-six hours of video playback, according to Apple.", 0.30, "Battery life", {}, ["battery"]),
 (1, "Charging is quick, too. Up to fifty percent in about fifteen minutes with a compatible adapter, and up to twenty-five watts wirelessly with MagSafe or Qi two.", 0.30, "Fast charging", {}, ["battery"]),
 (2, "Okay, let's close it up, and slice right through it.", 0.30, "Close the assembly", {"exp": 0.0, "ghost": True, "hide": []}, []),
 (3, "Clipping lets you see how every layer stacks, from the glass, to the board, to the battery.", 0.28, "Cross-section", {"clip": {"on": True, "axis": 1, "from": 0.98, "to": 0.40, "dur": 6.0}}, []),
 (0, "On the side, the Action button, and Camera Control, with options like exposure, zoom, and styles.", 0.30, "Action button · Camera Control", {"clip": {"on": False}, "ghost": False, "exp": 0.0}, [FR]),
 (1, "It's rated I P sixty-eight, and ships with i O S twenty-seven, bringing Apple Intelligence, with on-device processing and Private Cloud Compute.", 0.30, "IP68 · iOS 27 · Apple Intelligence", {}, [FR]),
 (3, "Storage runs from two fifty-six gigabytes up to two terabytes, starting at one thousand one hundred ninety-nine dollars in the U.S.", 0.30, "From $1,199", {}, []),
 (0, "That's iPhone eighteen Pro. Pro, in every layer.", 0.30, "iPhone 18 Pro", {}, []),
 (2, "Thanks for watching.", -0.30, "", {}, []),
 (1, "See you next time.", -0.05, "", {}, []),
]
START = 2.0; SR = L.SR; FPS = 30; TARGET_RMS = 0.06
lines, end_prev, audios = [], START, []
for i, (sp, text, gap, chip, act, focus) in enumerate(LINES):
    P = PEOPLE[sp]; wav = f"{OUT}/line_{i:02d}.wav"
    W, ev, info = L.speak(text, wav, voice=P["voice"], speed=P["speed"], fps=FPS, smile=0.0)
    dur = info["audio_s"]; t0 = end_prev + gap if i else START
    lines.append({"i": i, "speaker": sp, "t0": round(t0, 3), "t1": round(t0 + dur, 3), "text": text, "chip": chip, "action": act, "focus": focus, "audio": f"line_{i:02d}.wav",
                  "weights": {k: [round(float(x), 3) for x in v] for k, v in W.items() if k != "happy"},
                  "phonemes": [[c, round(a, 3), round(b, 3)] for c, a, b in ev]})
    audios.append((t0, sf.read(wav, dtype="float32")[0], P["pan"])); end_prev = t0 + dur; print(i, P["name"], round(t0, 2), round(dur, 2), flush=True)
total = end_prev + 3.0
script = {"product": "iphone", "title": "iPhone 18 Pro · product tour", "fps": FPS, "total": round(total, 3), "start": START, "people": PEOPLE, "lines": lines,
          "note": "unofficial demo; synthetic personas; facts from Apple's published iPhone 18 Pro pages; internal layout illustrative"}
json.dump(script, open(f"{OUT}/script.json", "w"))
mix = np.zeros((int(total * SR) + SR, 2), np.float32)
for t0, a, pan in audios:
    a = a * (TARGET_RMS / (np.sqrt((a ** 2).mean()) + 1e-9))                     # level every voice the same
    th = (pan + 1) * np.pi / 4; i0 = int(t0 * SR); mix[i0:i0 + len(a), 0] += a * np.cos(th); mix[i0:i0 + len(a), 1] += a * np.sin(th)
mix /= max(1.0, np.abs(mix).max() / 0.9); sf.write(MIX, mix[:int(total * SR)], SR, subtype="PCM_16")
print("total", round(total, 1), "s ->", OUT, MIX)
