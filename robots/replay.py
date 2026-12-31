"""What was read out of the video, played back: the simulated arms put in the joint positions of DATA/aloha/labels.npz, frame by frame, next to the
demo they were read from. The cube is not part of the labels, so it is not shown.   python -m robots.replay OUT_DIR [demo]   (simulator environment)
Without a demo number it takes the one whose joint error is the median of all labelled demos, so neither a good nor a bad example."""
import subprocess, sys
import numpy as np
from .cells import DATA


def main(out, demo=None):
    import gymnasium, gym_aloha  # noqa: F401
    from gym_aloha.constants import unnormalize_puppet_gripper_position as fingers
    t = np.load(DATA / "aloha/table.npz"); z = np.load(DATA / "aloha/labels.npz"); ep = t["episode"][z["rows"]]; arm = [c for c in range(14) if c not in (6, 13)]; true = t["state"][z["rows"]]
    err = {int(e): float(np.abs(z["state"] - true)[ep == e][:, arm].mean()) for e in np.unique(ep)}; order = sorted(err, key=err.get); demo = order[len(order) // 2] if demo is None else int(demo)
    print("demo", demo, "mean joint error", round(err[demo], 4), "rad; best", round(err[order[0]], 4), "worst", round(err[order[-1]], 4)); rows = z["rows"][ep == demo]; said = z["state"][ep == demo]
    env = gymnasium.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos").unwrapped; env.reset(seed=0); phys = env._env.physics; real = np.load(DATA / "aloha/act_base.npy", mmap_mode="r")
    pipe = lambda n: subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x480", "-r", "50", "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", f"{out}/{n}.mp4"], stdin=subprocess.PIPE)
    a, b = pipe("video"), pipe("read"); gap = []
    for i, s in zip(rows, said):
        for source in (true[z["rows"] == i][0], s):   # the true pose first: how far apart the two pictures are says how well this playback works
            q = phys.data.qpos
            for o, k in ((0, 0), (8, 7)): g = fingers(np.clip(s[k + 6] if source is s else source[k + 6], 0, 1)); q[o:o + 6] = source[k:k + 6]; q[o + 6], q[o + 7] = g, -g
            q[16:19] = 0, 0, -9; phys.forward(); im = phys.render(height=480, width=640, camera_id="top")
            if source is not s: gap.append(np.abs(im.astype(int) - np.asarray(real[i], int)).mean())
        a.stdin.write(np.ascontiguousarray(real[i]).tobytes()); b.stdin.write(np.ascontiguousarray(im).tobytes())
    for p in (a, b): p.stdin.close(); p.wait()
    print(len(rows), "frames; the true pose rendered here differs from the recording by", round(float(np.mean(gap)), 2), "of 255 a pixel")


if __name__ == "__main__": main(*sys.argv[1:3])
