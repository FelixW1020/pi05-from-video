"""The demo of the film, played again in the simulator from its recorded commands, and compared with its video frame by frame."""
import os, subprocess, sys; os.environ.setdefault("MUJOCO_GL", "glfw")
import numpy as np, pyarrow.parquet as pq, gymnasium, gym_aloha
from scipy.optimize import minimize
T = [pq.read_table(f"d{i}.parquet", columns=["observation.state", "action", "episode_index", "frame_index", "index"]) for i in range(3)]
col = lambda k: np.concatenate([np.stack(t[k].to_pylist()) for t in T]); state, act, ep, idx = col("observation.state"), col("action"), col("episode_index"), col("index"); assert (idx == np.arange(len(idx))).all()
b = subprocess.run(["ffmpeg", "-v", "error", "-i", "../film/read/video.mp4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout; real = np.frombuffer(b, np.uint8).reshape(-1, 480, 640, 3)
from gym_aloha.constants import unnormalize_puppet_gripper_position as fingers
env = gymnasium.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos").unwrapped; env.reset(seed=0); P = lambda: env._env.physics
def pose(s):
    q = P().data.qpos
    for o, k in ((0, 0), (8, 7)): g = fingers(np.clip(s[k + 6], 0, 1)); q[o:o + 6] = s[k:k + 6]; q[o + 6], q[o + 7] = g, -g
    q[16:19] = 0, 0, -9; P().forward(); return P().render(height=480, width=640, camera_id="top").astype(int)
miss = {int(k): np.mean([np.abs(pose(state[ep == k][i]) - real[i]).mean() for i in (120, 200, 280)]) for k in np.unique(ep)}; order = sorted(miss, key=miss.get); demo = order[0]
print("best matches", [(k, round(float(miss[k]), 2)) for k in order[:3]]); z = np.load("../labels_aloha.npz"); tab = np.unique(np.diff(z["rows"]), return_counts=True); print("label rows", z["rows"][[0, -1]], len(z["rows"]), {k: v.shape for k, v in z.items()})
rows = np.where(ep == demo)[0]; e = ep[z["rows"]]; print(len(real), "frames of video,", len(rows), "rows; labels there:", int((e == demo).sum()))
def start(xy):
    import gym_aloha.env as g; import gym_aloha.tasks.sim as s
    s.BOX_POSE[0] = np.array([xy[0], xy[1], 0.05, 1, 0, 0, 0]); ts = env._env.reset(); return ts
def see(): return P().render(height=480, width=640, camera_id="top").copy()
red = lambda im: (lambda m: np.array([np.nonzero(m)[1].mean(), np.nonzero(m)[0].mean()]))((im[..., 0].astype(int) - im[..., 1]) > 90)
at = lambda xy: (start(xy), red(see()))[1]
p0 = np.array([0.1, 0.5]); r0 = at(p0); J = np.stack([(at(p0 + d) - r0) / 0.03 for d in ([0.03, 0], [0, 0.03])], 1); xy = p0
for _ in range(4): xy = xy + np.linalg.solve(J, red(real[0]) - at(xy))
m = minimize(lambda v: (start(v), float(np.square(see().astype(float) - real[0]).mean()))[1], xy, method="Nelder-Mead", options=dict(initial_simplex=[xy, xy + [0.002, 0], xy + [0, 0.002]], xatol=1e-5, maxiter=50)); xy = m.x
print("cube started at", xy.round(4), "first frame differs by", round(float(np.abs(see().astype(int) - real[0]).mean()), 3)); start(xy); Q = [P().data.qpos.copy()]; D = [np.abs(see().astype(int) - real[0]).mean()]; C = []
for k in range(len(rows) - 1):
    ts = env._env.step(act[rows[k]]); Q.append(P().data.qpos.copy()); im = see(); D.append(np.abs(im.astype(int) - real[min(k + 1, len(real) - 1)]).mean()); C.append(np.linalg.norm(red(im) - red(real[min(k + 1, len(real) - 1)])))
print("reward at the end", ts.reward, "| a frame differs by", np.round([np.mean(D), np.max(D)], 2), "of 255 | cube off by", np.round([np.nanmean(C), np.nanmax(C)], 2), "pixels (mean, worst)")
np.savez("demo.npz", q=np.stack(Q), read=z["state"][e == demo], rows=rows, demo=demo, d=D, c=C)
