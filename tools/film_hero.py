"""Draws the replayed demo at full resolution, and where the joints read from the video are in the picture.   hero.py [still]"""
import os, subprocess, sys; os.environ.setdefault("MUJOCO_GL", "glfw")
import numpy as np, gymnasium, gym_aloha, pyarrow.parquet as pq
from gym_aloha.constants import unnormalize_puppet_gripper_position as fingers
d = np.load("demo.npz"); z = np.load("../labels_aloha.npz"); read = z["state"][z["rows"] // 400 == 25]; rows = d["rows"]
T = [pq.read_table(f"d{i}.parquet", columns=["observation.state"]) for i in range(3)]; true = np.concatenate([np.stack(t["observation.state"].to_pylist()) for t in T])[rows]; arm = [c for c in range(14) if c not in (6, 13)]
print("read against true joints:", round(float(np.abs(read - true)[:, arm].mean()), 4), "rad (0.045 in the notebook)")
env = gymnasium.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos").unwrapped; env.reset(seed=0); phys = env._env.physics; m = phys.model
W, H = 2880, 2160; m.vis.global_.offwidth, m.vis.global_.offheight = W, H; m.vis.quality.offsamples = 8; m.vis.quality.shadowsize = 16384
phys._free_rendering_contexts() if hasattr(phys, "_free_rendering_contexts") else None
cam = m.name2id("top", "camera"); f = 0.5 * H / np.tan(np.deg2rad(m.cam_fovy[cam]) / 2)
def spot(p): v = phys.data.cam_xmat[cam].reshape(3, 3).T @ (p - phys.data.cam_xpos[cam]); return [W / 2 + f * v[0] / -v[2], H / 2 - f * v[1] / -v[2]]
links = [[f"vx300s_{s}/{n}" for n in ("shoulder_link", "upper_arm_link", "upper_forearm_link", "lower_forearm_link", "wrist_link", "gripper_link")] + [f"vx300s_{s}/left_finger_link", f"vx300s_{s}/right_finger_link"] for s in ("left", "right")]
S = []
for s in read:
    q = phys.data.qpos
    for o, k in ((0, 0), (8, 7)): g = fingers(np.clip(s[k + 6], 0, 1)); q[o:o + 6] = s[k:k + 6]; q[o + 6], q[o + 7] = g, -g
    phys.forward(); S.append([[spot(phys.data.body(n).xpos) for n in L] for L in links])
np.save("spots.npy", np.array(S) / W)   # [frame, arm, joint, xy], in picture widths
def draw(i): phys.data.qpos[:] = d["q"][i]; phys.forward(); return phys.render(height=H, width=W, camera_id="top")
if "still" in sys.argv:
    from PIL import Image, ImageDraw
    for i in (60, 200, 330):
        im = Image.fromarray(draw(i)); g = ImageDraw.Draw(im)
        for L in np.array(S[i]): g.line([tuple(p) for p in L[:6]], fill=(255, 255, 255), width=8); [g.ellipse((x - 16, y - 16, x + 16, y + 16), fill=(60, 220, 130)) for x, y in L]
        im.crop((0, 300, W, 1900)).resize((1440, 800), Image.LANCZOS).save(f"still_{i}.png")
else:
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "50", "-i", "-", "-vf", "crop=2340:1386:270:386,scale=1080:640:flags=area", "-c:v", "libx264", "-crf", "4", "-preset", "fast", "-pix_fmt", "yuv444p", "hero.mp4"], stdin=subprocess.PIPE)
    for i in range(len(d["q"])): ff.stdin.write(np.ascontiguousarray(draw(i)).tobytes())
    ff.stdin.close(); ff.wait()
