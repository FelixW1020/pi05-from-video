"""The film of the post, sharp and plain. Three scenes, each written by its own process and then joined.
  film.py DIR OUT.mp4 [stills]     DIR: v3/{hero.mp4,spots.npy,demo.npz}, labels_aloha.npz, film/{lora,label}/N.mp4 and .jsonl
Scene 1: one of the 35 videos, played again in the simulator from its recorded commands to draw it at full resolution (the cube is on average 1 pixel of 640 away from the recording), and on it the joints read from the recording."""
import json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

D, OUT = Path(sys.argv[1]), sys.argv[2]; STILL = "stills" in sys.argv; W, H, FPS, M = 1080, 1350, 50, 32
WHITE, GREY, DIM, GREEN = (245, 245, 247), (134, 134, 139), (58, 58, 62), (48, 209, 120); FONTS = {}
def font(size, weight="Medium"):
    if (size, weight) not in FONTS: FONTS[size, weight] = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index={"Regular": 0, "Bold": 1, "Light": 7, "Medium": 10}[weight])
    return FONTS[size, weight]
ease = lambda x: (lambda t: t * t * (3 - 2 * t))(float(np.clip(x, 0, 1)))
mix = lambda a, b, t: tuple(int(round(p + (q - p) * t)) for p, q in zip(a, b))
def text(d, xy, s, size, col=WHITE, a=1.0, weight="Medium", anchor="ls"):
    if a > 0.01: d.text(xy, s, font=font(size, weight), fill=mix((0, 0, 0), col, a), anchor=anchor)
def fade(im, t, n, k=12): return (im * min(1.0, (t + 1) / k, (n - t) / k)).astype(np.uint8) if min(t + 1, n - t) < k else im


def read():
    f0, n, on = 40, 325, 95; spots = np.load(D / "v3/spots.npy")[:, :, 2:]; z = np.load(D / "labels_aloha.npz"); said = z["state"][z["rows"] // 400 == 25]; arm = [c for c in range(14) if c not in (6, 13)]
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", str(D / "v3/hero.mp4"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout; v = np.frombuffer(b, np.uint8).reshape(-1, 640, 1080, 3)
    px = (spots * 2880 - [270, 386]) * (1080 / 2340); top = 236; c = said[:, arm]; c = (c - c.min(0)) / (np.ptp(c, 0) + 1e-6); gx, gy, gw, gh = M, 1000, W - 2 * M, 210
    for t in range(n):
        k = f0 + t; im = np.zeros((H, W, 3), np.uint8); im[top:top + 640] = v[k]; a = ease((t - on) / 20)
        if a > 0:   # the joints, four times finer than a pixel, then smoothed
            o = np.zeros((640 * 2, W * 2, 4), np.uint8); q = lambda p: tuple(int(round(x * 2 * 16)) for x in p)
            for L in px[k]:
                for i, j in ((0, 1), (1, 2), (2, 3), (3, 4), (3, 5)): cv2.line(o, q(L[i]), q(L[j]), (*WHITE, 235), 5, cv2.LINE_AA, 4)
                for p in L: cv2.circle(o, q(p), 15 * 16, (*GREEN, 255), -1, cv2.LINE_AA, 4)
            o = cv2.resize(o, (W, 640), interpolation=cv2.INTER_AREA).astype(np.float32); w = o[..., 3:] / 255 * a; s = im[top:top + 640]; im[top:top + 640] = np.clip(s * (1 - w) + o[..., :3] * a, 0, 255) if a == 1 else np.clip(s * (1 - w) + o[..., :3] * w, 0, 255)
        p = Image.fromarray(im); d = ImageDraw.Draw(p); first = 1 - ease((t - on + 18) / 14); second = ease((t - on) / 16)
        text(d, (M, 128), "A plain video.", 64, WHITE, first); text(d, (M, 180), "No joints recorded.", 34, GREY, first, "Regular")
        text(d, (M, 128), "A small model reads the joints.", 64, WHITE, second); text(d, (M, 180), "pi0.5 trains on these.", 34, GREY, second, "Regular")
        im = np.array(p)
        if t > on:
            m = t - on; xs = gx + np.arange(m + 1) * gw / (n - on - 1); o = im[gy - 20:gy + gh + 20].copy()
            for j in range(12): y = (1 - c[f0 + on:f0 + on + m + 1, j]) * gh + 20; cv2.polylines(o, [np.round(np.stack([xs, y], 1) * 16).astype(np.int32)], False, (150, 150, 156), 2, cv2.LINE_AA, 4); cv2.circle(o, (int(xs[-1] * 16), int(y[-1] * 16)), 6 * 16, GREEN, -1, cv2.LINE_AA, 4)
            im[gy - 20:gy + gh + 20] = o
        yield fade(im, t, n)


def clips(name, size, ks, a=0, b=None):
    """{k: frames a to b of try k}, the part with the table, scaled to size"""
    def one(k):
        x = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", str(D / f"film/{name}/{k}.mp4"), "-vf", f"trim=start_frame={a}" + (f":end_frame={b}" if b else "") + f",setpts=PTS-STARTPTS,crop=452:226:94:120,scale={size[0]}:{size[1]}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        return k, np.frombuffer(x, np.uint8).reshape(-1, size[1], size[0], 3)
    with ThreadPoolExecutor(6) as ex: return dict(ex.map(one, ks))


def tries():
    hold, zoom, tail = 130, 75, 90; BW, BH = W - 2 * M, 508; z0 = 452 / (BW / 10); sides = []
    for name, label in (("lora", "10 demos"), ("label", "10 demos + 35 videos")):
        r = {x["n"]: x for x in map(json.loads, open(D / f"film/{name}.jsonl"))}; assert len(r) == 100; small = clips(name, (112, 56), range(100))
        big = clips(name, (452, 226), [10 * i + j for i in range(3) for j in range(3)], 0, hold + zoom); mid = clips(name, (226, 112), [10 * i + j for i in range(7) for j in range(7)], hold, hold + zoom); sides.append((label, [r[k]["success"] for k in range(100)], small, big, mid))
    long = max(len(v) for s in sides for v in s[2].values()); n = long + tail
    for t in range(n):
        z = z0 ** (1 - ease((t - hold) / zoom)); im = np.zeros((H, W, 3), np.uint8); text_at = []
        for (label, ok, small, big, mid), y0 in zip(sides, (134, 790)):
            tw = BW / 10 * z; th = BH / 10 * z; block = np.zeros((BH, BW, 3), np.uint8); done = 0
            for k in range(100):
                over = t >= len(small[k]) - 1; done += over and ok[k]; i, j = divmod(k, 10); xa, xb, ya, yb = (int(round(v)) for v in (j * tw, (j + 1) * tw, i * th, (i + 1) * th))
                if xa >= BW or ya >= BH: continue
                g = max(2, int(round(2.4 * z))); src, f = (big, t) if tw > 226 and k in big else (mid, t - hold) if tw > 112 and k in mid and t >= hold else (small, t); v = src[k]; p = v[min(f, len(v) - 1)]
                p = cv2.resize(p, (xb - xa - g, yb - ya - g), interpolation=cv2.INTER_AREA if xb - xa <= p.shape[1] + 2 else cv2.INTER_CUBIC).astype(np.float32)
                p = np.clip(p * 1.25, 0, 255)
                if over: s = ease((t - len(small[k]) + 1) / 10); p = p * (1 - s) + s * ((p * 0.35 + np.array(GREEN) * 0.65) if ok[k] else p * 0.28)
                q = p[:BH - ya, :BW - xa]; block[ya:ya + q.shape[0], xa:xa + q.shape[1]] = q
            im[y0:y0 + BH, M:M + BW] = block; text_at.append((label, done, y0))
        p = Image.fromarray(im); d = ImageDraw.Draw(p)
        for (label, done, y0), col in zip(text_at, (WHITE, GREEN)):
            text(d, (M, y0 - 26), label, 44); text(d, (W - M, y0 - 26), str(done), 76, col, anchor="rs")
        a = ease((t - hold - zoom + 15) / 20); text(d, (M, 1334), "100 tries each, from starting positions neither had seen. Real speed.", 28, GREY, a, "Regular")
        yield fade(np.array(p), t, n)


def numbers():
    n = 210; rows = (("10 demos", 9, WHITE), ("10 demos + 35 videos", 46, GREEN), ("45 demos, joints recorded", 82, WHITE))
    for t in range(n):
        im = Image.new("RGB", (W, H)); d = ImageDraw.Draw(im); text(d, (M, 128), "Cubes handed over in 100 tries", 64)
        for i, (label, v, col) in enumerate(rows):
            g = ease((t - 8 - 10 * i) / 40); y = 330 + 290 * i; text(d, (M, y), label, 44, WHITE if col == GREEN else GREY); text(d, (W - M, y), str(int(round(v * g))), 110, col, anchor="rs")
            d.rectangle((M, y + 40, W - M, y + 45), fill=(34, 34, 37)); d.rectangle((M, y + 40, M + (W - 2 * M) * v / 100 * g, y + 45), fill=col)
        a = ease((t - 50) / 20); text(d, (M, 1230), "Trained a second time: 4 without the videos, 45 with them.", 34, GREY, a, "Regular"); text(d, (M, 1280), "Simulation. pi0.5 by Physical Intelligence.", 34, GREY, a, "Regular")
        yield fade(np.array(im), t, n)


SCENES = dict(read=read, tries=tries, numbers=numbers)
def write(name):
    if STILL:
        want = dict(read=(50, 90, 150, 300), tries=(60, 165, 260, 470), numbers=(30, 150))[name]
        for t, im in enumerate(SCENES[name]()):
            if t in want: Image.fromarray(im).save(D / f"v3/s_{name}_{t:03d}.png")
        return name, t + 1
    f = str(D / f"v3/{name}.mp4"); ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-crf", "13", "-preset", "slow", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", f], stdin=subprocess.PIPE); n = 0
    for im in SCENES[name](): ff.stdin.write(im.tobytes()); n += 1
    ff.stdin.close(); assert ff.wait() == 0; return name, n


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: print(dict(ex.map(write, SCENES)))
    if not STILL:
        (D / "v3/list.txt").write_text("".join(f"file '{n}.mp4'\n" for n in SCENES)); subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", str(D / "v3/list.txt"), "-c", "copy", "-movflags", "+faststart", OUT], check=True)
