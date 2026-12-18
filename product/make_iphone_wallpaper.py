"""Generates the demo lock-screen wallpaper used on the oled_display. Run: python make_iphone_wallpaper.py <out_dir>"""
import sys, os
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
# ---- display wallpaper texture (generated) ----
from PIL import Image, ImageDraw
import numpy as np
w, h = 720, 1500
yy, xx = np.mgrid[0:h, 0:w]; u = xx / w; v = yy / h
r = 0.55 + 0.45 * np.exp(-((u - 0.25) ** 2 + (v - 0.30) ** 2) / 0.12); g = 0.10 + 0.30 * np.exp(-((u - 0.75) ** 2 + (v - 0.55) ** 2) / 0.10); b = 0.22 + 0.45 * np.exp(-((u - 0.5) ** 2 + (v - 0.85) ** 2) / 0.15)
img = Image.fromarray((np.clip(np.stack([r, g, b], -1), 0, 1) * 255).astype("uint8"))
d = ImageDraw.Draw(img, "RGBA"); d.rounded_rectangle((w * .5 - 95, 34, w * .5 + 95, 34 + 56), 28, fill=(0, 0, 0, 255))           # Dynamic Island
for k in range(4):
    d.rounded_rectangle((60 + k * 160, 1250, 60 + k * 160 + 130, 1250 + 130), 30, fill=(255, 255, 255, 60))
d.rounded_rectangle((60, 380, w - 60, 560), 40, fill=(255, 255, 255, 38)); d.rounded_rectangle((60, 600, w // 2 - 15, 800), 40, fill=(255, 255, 255, 38)); d.rounded_rectangle((w // 2 + 15, 600, w - 60, 800), 40, fill=(255, 255, 255, 38))
from PIL import ImageFont
try: f1 = ImageFont.load_default(size=210); f2 = ImageFont.load_default(size=44)
except Exception: f1 = f2 = None
d.text((w / 2, 250), "9:41", fill=(255, 255, 255, 235), font=f1, anchor="mm"); d.text((w / 2, 360), "Tuesday 9", fill=(255, 255, 255, 200), font=f2, anchor="mm")
# black bezel with rounded inner corners (the OLED never reaches the glass edge)
mask = Image.new("L", (w, h), 0); ImageDraw.Draw(mask).rounded_rectangle((26, 26, w - 26, h - 26), 70, fill=255)
img = Image.composite(img, Image.new("RGB", (w, h), (0, 0, 0)), mask)
d = ImageDraw.Draw(img); d.rounded_rectangle((w * .5 - 95, 52, w * .5 + 95, 52 + 56), 28, fill=(0, 0, 0))
img.save(f"{out}/wallpaper.png")

