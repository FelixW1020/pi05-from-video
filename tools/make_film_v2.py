"""The film: what is read out of a plain video, then all 100 tries of the final test at once, then the numbers.
  make_film.py DIR OUT.mp4 [seconds: write only stills at these times]     DIR: read/{video,read}.mp4, label/N.mp4, lora/N.mp4, label.jsonl, lora.jsonl (N = 0..99)"""
import json, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

D, OUT = sys.argv[1:3]; STILLS = [float(x) for x in sys.argv[3:]]; W, H, FPS = 1080, 1350, 50; INK, SOFT, GREEN, LINE = (18, 18, 20), (105, 105, 110), (24, 160, 88), (214, 214, 218); F = {}
def font(size, bold=False):
    if (size, bold) not in F: F[size, bold] = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index=1 if bold else 0)
    return F[size, bold]
def clip(path, box, size):   # the part of a 640 x 480 clip inside box, scaled
    x, y, w, h = box; b = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"crop={w}:{h}:{x}:{y},scale={size[0]}:{size[1]}:flags=area,eq=brightness=0.06:contrast=1.15", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, size[1], size[0], 3)
def page(title, sub=None):
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); d.text((40, 34), title, font=font(56, True), fill=INK)
    if sub: d.text((40, 104), sub, font=font(34), fill=SOFT)
    return im, d


def reading():
    size = (1000, 520); a, b = (clip(f"{D}/read/{n}.mp4", (94, 118, 452, 235), size) for n in ("video", "read"))
    for k in range(len(a)):
        im, d = page("A plain video. No arm data.", "V-JEPA reads the arm's joints straight out of it")
        for y, v, t in ((166, a, "The video"), (756, b, "A simulated arm moved only by what was read")): im.paste(Image.fromarray(v[k]), (40, y)); d.text((40, y + size[1] + 12), t, font=font(30, True), fill=INK)
        yield im
    for _ in range(int(0.6 * FPS)): yield im


def tries():
    tw, th, gap = 98, 49, 2; box = (94, 118, 452, 226); sides = []
    for n in ("lora", "label"):
        r = {x["n"]: x for x in map(json.loads, open(f"{D}/{n}.jsonl"))}; assert len(r) == 100; sides.append(([clip(f"{D}/{n}/{k}.mp4", box, (tw, th)) for k in range(100)], [r[k]["success"] for k in range(100)]))
    long = max(len(v) for s in sides for v in s[0])
    for k in range(int(long + 2.2 * FPS)):
        im, d = page("Hand the cube over: 100 tries each", "Same 100 starting positions, new to both. Real speed.")
        for y, name, (vs, ok) in ((172, "10 demos", sides[0]), (766, "10 demos + 35 plain videos", sides[1])):
            done = 0
            for j in range(100):
                v = vs[j]; x0, y0 = 40 + (j % 10) * (tw + gap), y + 52 + (j // 10) * (th + gap); p = v[min(k, len(v) - 1)]; over = k >= len(v) - 1
                if over and ok[j]: done += 1; p = (p * 0.45 + np.array(GREEN) * 0.55).astype(np.uint8)
                elif over: p = (p * 0.35 + 255 * 0.65).astype(np.uint8)
                im.paste(Image.fromarray(p), (x0, y0))
            d.text((40, y), name, font=font(36, True), fill=INK); t = f"{done} done"; d.text((W - 40 - d.textlength(t, font=font(36, True)), y), t, font=font(36, True), fill=GREEN)
        yield im


def numbers():
    im, d = page("Cube handed over, of 100 tries"); y = 190
    for name, n, col in (("10 demos", 9, SOFT), ("10 demos + 35 plain videos", 46, GREEN), ("45 demos with real arm data", 82, SOFT)):
        d.text((40, y), name, font=font(42, col == GREEN), fill=INK); d.rectangle((40, y + 66, 40 + 8.4 * n, y + 176), fill=col if col == GREEN else (176, 176, 182)); d.text((40 + 8.4 * n + 22, y + 82), str(n), font=font(64, True), fill=INK); y += 290
    d.text((40, y + 10), "Trained a second time: 4 with 10 demos, 45 with the videos added.", font=font(34), fill=INK); d.text((40, y + 62), "pi0.5 by Physical Intelligence, V-JEPA 2 by Meta. Simulation.", font=font(30), fill=SOFT)
    for _ in range(int(4.5 * FPS)): yield im


def film(): yield from reading(); yield from tries(); yield from numbers()
if STILLS:
    want = {int(s * FPS): s for s in STILLS}
    for k, im in enumerate(film()):
        if k in want: im.save(f"{OUT}_{want[k]:g}.png")
    print(k / FPS, "s")
else:
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
    for im in film(): ff.stdin.write(im.tobytes())
    ff.stdin.close(); ff.wait()
