"""Consented webcam capture -> local MP4 -> existing offline pipeline.  NOT real-time: the official GNM fitter runs at ~10 s/frame on CPU,
so 'live' avatars are not feasible here; this records a short clip you then process (see README).
Nothing is uploaded; the file stays on this machine.   usage: python scripts/capture_webcam.py out.mp4 [--seconds 5]"""
import argparse, sys, time, cv2
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--seconds", type=float, default=5); ap.add_argument("--yes", action="store_true", help="skip the prompt (you consent)")
a = ap.parse_args()
if not a.yes and input("This records YOUR webcam to a local file. Only record yourself or someone who has consented. Type 'I consent': ").strip() != "I consent": sys.exit("aborted: no consent")
cap = cv2.VideoCapture(0)
if not cap.isOpened(): sys.exit("camera unavailable (grant Camera permission to your terminal in System Settings > Privacy)")
w, h = int(cap.get(3)), int(cap.get(4)); vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h)); t0 = time.time(); n = 0
while time.time() - t0 < a.seconds:
    ok, f = cap.read()
    if not ok: break
    vw.write(f); n += 1
vw.release(); cap.release(); print(f"wrote {a.out}: {n} frames; next: python -m spatial_persona.pipeline --input {a.out} --consent 'self-recorded' ...")
