"""The reader of `points` for ALOHA, taught as on the real arm: joint positions from the ten demos and from the robot's own earlier tries (100 filmed
tries of the 10-demo policy, most of them failures, joints on record), the command as a step from the position from the demos alone. pi0.5 never
trains on the tries.   python -m robots.tries DIR [demos to test on] [0 = without the tries]   DIR: N.mp4 and lora.jsonl. Writes DATA/aloha/labels_points.npz"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .cells import DATA, GAP, split
from .data import Store
from .jepa import FRAMES, MODEL, WIDTH, clip_rows
from .label import Spots

STEP = 5   # the tries' joints were written down every fifth step; that is also how often V-JEPA looks at them


def watch(folder):
    """V-JEPA 2 on the tries, prepared like the demos' pictures (224 x 224 with black bars, then 256)."""
    from transformers import VJEPA2Model
    p = DATA / "aloha/tries.npz"
    if p.exists(): z = np.load(p); return np.load(DATA / "aloha/tries.npy"), z["state"], z["last"]
    net = VJEPA2Model.from_pretrained(MODEL, dtype=torch.float16, attn_implementation="sdpa").cuda().eval(); f, s, last = [], [], []; n = 0; mean, std = (torch.tensor(v, device="cuda").view(1, 1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225]))
    for r in map(json.loads, open(folder / "lora.jsonl")):
        b = subprocess.run(["ffmpeg", "-v", "error", "-i", str(folder / f"{r['n']}.mp4"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout; x = torch.frombuffer(bytearray(b), dtype=torch.uint8).view(-1, 480, 640, 3)
        assert abs(len(x) - r["steps"]) <= 1, (r["n"], len(x), r["steps"]); rows = np.arange(0, len(x), STEP)[:len(r["path"])]; x = x.cuda().permute(0, 3, 1, 2).float() / 255
        x = F.pad(F.interpolate(x, (168, 224), mode="bilinear", antialias=True), (0, 0, 28, 28)); x = F.interpolate(x, (256, 256), mode="bicubic", antialias=True).clamp(0, 1); clips = clip_rows(np.zeros(len(rows), int), rows, GAP["aloha"])
        for a in range(0, len(rows), 24):
            with torch.inference_mode(): f.append(net.get_vision_features(((x[torch.from_numpy(clips[a:a + 24]).cuda()] - mean) / std).half()).view(-1, FRAMES // 2, 256, WIDTH)[:, -1].cpu().numpy())
        s.append(np.array(r["path"], np.float32)[:len(rows)]); n += len(rows); last.append(np.full(len(rows), n - 1))
    f, s, last = map(np.concatenate, (f, s, last)); np.save(DATA / "aloha/tries.npy", f); np.savez(p, state=s, last=last); return f, s, last


def main(folder, test=0, tries=1, steps=4000, nets=3, batch=64, n=14):
    st = Store("aloha", "all"); few = np.array(split("aloha")["few"]); learn, tell = (few[:-test], few[-test:]) if test else (few, np.setdiff1d(split("aloha")["all"], few)); t = time.time()
    z = np.load(DATA / "aloha/jepa_all_about.npz"); f = np.load(DATA / "aloha/jepa_all.npy", mmap_mode="r"); at = np.full(len(st.ep), -1); at[z["rows"]] = np.arange(len(z["rows"])); mine = np.flatnonzero(np.isin(st.ep, learn)); to = np.flatnonzero(np.isin(st.ep, tell)); jump = 5 * GAP["aloha"]; later = lambda i: np.minimum(i + jump, st.end[i] - 1)
    own = np.asarray(f[at[mine]]); m, s = own[::7].astype(np.float32).mean((0, 1)), own[::7].astype(np.float32).std((0, 1)); M, S = (torch.from_numpy(v).cuda() for v in (m, s)); put = lambda a: torch.cat([((torch.from_numpy(a[k:k + 256]).cuda().float() - M) / S).half() for k in range(0, len(a), 256)])
    X = put(own); here = np.full(len(st.ep), -1); here[mine] = np.arange(len(mine)); y = np.concatenate([st.state, st.action - st.state], 1)[mine]; nxt = here[later(mine)]; N = len(mine)
    if tries: g, q, last = watch(folder); X = torch.cat([X, put(g)]); nxt = np.concatenate([nxt, N + np.minimum(np.arange(len(q)) + jump // STEP, last)]); y = np.concatenate([y, np.concatenate([q, np.zeros_like(q)], 1)]); print(len(q), "pictures of tries", f"{time.time() - t:.0f} s", flush=True)
    lo, hi = y.min(0), y.max(0); lo[n:], hi[n:] = y[:N, n:].min(0), y[:N, n:].max(0); sc = np.maximum(hi - lo, 1e-3); goal = torch.from_numpy((y - lo) / sc).float().cuda(); nxt = torch.from_numpy(nxt).cuda(); out = []
    for k in range(nets):
        torch.manual_seed(k); r = np.random.default_rng(k); net = Spots(2 * n).cuda(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=0.1); t = time.time(); half = batch // 2 if tries else 0
        for i in range(steps):
            b = torch.from_numpy(np.concatenate([r.integers(0, N, batch - half), r.integers(N, len(X), half) if half else np.zeros(0, int)])).cuda(); x = torch.stack([X[b], X[nxt[b]]], 1).float(); x = x + 0.1 * torch.randn_like(x)
            with torch.autocast("cuda", torch.bfloat16): o = net(x).float()
            d = (o - goal[b]).abs(); l = d[:, :n].mean() + d[:batch - half, n:].mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        net.eval(); p = []
        for a in range(0, len(to), 128):
            i = to[a:a + 128]
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16): p.append(net(torch.stack([put(np.asarray(f[at[j]])) for j in (i, later(i))], 1).float()).float().cpu().numpy())
        out.append(np.concatenate(p)); print("net", k, "loss", round(l.item(), 4), f"{time.time() - t:.0f} s", flush=True)
    p = np.mean(out, 0) * sc + lo; p[:, n:] += p[:, :n]; grip = [6, 13, 20, 27]
    for e in tell: j = np.flatnonzero(st.ep[to] == e); w = np.pad(p[j], ((2, 2), (0, 0)), "edge"); sm = np.stack([np.convolve(w[:, c], np.ones(5) / 5, "valid") for c in range(2 * n)], 1); sm[:, grip] = p[j][:, grip]; p[j] = sm
    true = np.concatenate([st.state, st.action], 1)[to]; err = np.abs(p - true); arm = [c for c in range(n) if c not in (6, 13)]; g = true[:, [20, 27]]; mid = (g.min(0) + g.max(0)) / 2
    print(f"{'with' if tries else 'without'} the tries, {len(tell)} demos without arm data: joints {np.median(err[:, arm]):.4f} rad in the median, 90 % under {np.quantile(err[:, arm], .9):.4f}; commands {np.median(err[:, [n + c for c in arm]]):.4f}, {np.quantile(err[:, [n + c for c in arm]], .9):.4f}; gripper open or closed right in {100 * np.mean((p[:, [20, 27]] > mid) == (g > mid)):.1f} %")
    print("   by joint:", np.round(np.median(err[:, :n], 0), 3).tolist())
    if not test: np.savez(DATA / "aloha/labels_points.npz", rows=to, state=p[:, :n].astype(np.float32), action=p[:, n:].astype(np.float32)); print("labels written for", len(to), "frames")


if __name__ == "__main__": main(Path(sys.argv[1]).expanduser(), *map(int, sys.argv[2:]))
