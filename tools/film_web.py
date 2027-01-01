"""The film as an animated WebP for the README.   film_web.py IN.mp4 OUT.webp"""
import subprocess, sys
from PIL import Image
W, H, FPS = 640, 800, 20
b = subprocess.run(["ffmpeg", "-v", "error", "-i", sys.argv[1], "-vf", f"fps={FPS},scale={W}:{H}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
f = [Image.frombytes("RGB", (W, H), b[i:i + W * H * 3]) for i in range(0, len(b), W * H * 3)]
f[0].save(sys.argv[2], save_all=True, append_images=f[1:], duration=1000 // FPS, loop=0, quality=70, method=3)
