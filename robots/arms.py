"""The reader for the real arm, taught on poses and not only on demos.

Twelve demos show too few poses: half way through a new demo the nearest pose ever shown is 20 to 35 degrees away, and there the reader guesses. The
arm's own earlier runs with other policies (recordings `eval_*`, most of them failures) are no use as demos but show many poses with the joints on
record. The reader learns joint positions from those and the few demos, and the command (as a small step from the position) from the demos alone.
pi0.5 never trains on the extra runs.

  python -m robots.arms see             V-JEPA 2 on the extra runs, kept to 256 numbers a square     -> DATA/desk/arms_{base,wrist}.npy
  python -m robots.arms read [test=4] [extra=0] [kind=spots] [noise=0.1]     as robots.label; writes DATA/desk/labels.npz when no demos are held back"""
import subprocess, sys, time
import numpy as np, torch, torch.nn as nn
from .cells import DATA, DS, GAP, split
from .data import Store
from .jepa import FRAMES, MODEL, WIDTH, clip_rows
from .label import Reader

class Spots(nn.Module):
    """Finds points on the arm in each picture and works out the joints from where they are: a place averaged over squares is finer than one square."""
    def __init__(self, out, looks=4, w=256, points=48, drop=0.0):
        super().__init__(); self.drop, self.points = drop, points; self.up = nn.Sequential(nn.Linear(KEEP, w), nn.GELU()); self.mix = nn.ModuleList([nn.Conv2d(w, w, 3, padding=1) for _ in range(2)]); self.view = nn.Parameter(torch.zeros(looks, w, 1, 1))
        self.where = nn.Conv2d(w, points, 1); self.what = nn.Linear(w, 8); g = torch.linspace(-1, 1, 16); self.register_buffer("xy", torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(256, 2))
        self.say = nn.Sequential(nn.Linear(looks * points * 10, 768), nn.GELU(), nn.Dropout(0.1), nn.Linear(768, 768), nn.GELU(), nn.Linear(768, out))
    def forward(self, f):   # [batch, looks, 256 squares, KEEP]
        b, v = f.shape[:2]; x = self.up(nn.functional.dropout(f, self.drop, self.training)).transpose(2, 3).reshape(b, v, -1, 16, 16) + self.view; x = x.flatten(0, 1)
        for m in self.mix: x = x + nn.functional.gelu(m(x))
        a = self.where(x).flatten(2).float().softmax(-1); p = a @ self.xy; q = self.what(torch.einsum("bpc,bdc->bpd", a.to(x.dtype), x.flatten(2))); return self.say(torch.cat([p.to(q.dtype), q], -1).reshape(b, -1))


D, CAMS, KEEP, SKIP, JUMP = DATA / "desk", {"base": "", "wrist": "_wrist"}, 256, 6, 12


def basis(cam):
    """The 256 directions in which V-JEPA's features of the desk differ most, measured on the desk videos (no arm data used)."""
    p = D / f"arms_basis_{cam}.npz"
    if not p.exists():
        f = np.load(D / f"jepa_all{CAMS[cam]}.npy", mmap_mode="r"); x = torch.from_numpy(np.asarray(f[::9]).reshape(-1, WIDTH)[::3]).cuda().float(); m, s = x.mean(0), x.std(0); x = (x - m) / s
        v, w = torch.linalg.eigh(x.T @ x / len(x)); w = w[:, -KEEP:].flip(1); print(cam, f"{KEEP} directions hold {100 * float(v[-KEEP:].sum() / v.sum()):.0f} % of the differences", flush=True)
        np.savez(p, m=m.cpu().numpy(), s=s.cpu().numpy(), w=w.cpu().numpy())
    z = np.load(p); m, s, w = (torch.from_numpy(z[k]).cuda() for k in "msw"); return lambda x: ((x.float() - m) / s @ w).half()


def see():
    import pyarrow.parquet as pq
    from transformers import VJEPA2Model
    net = VJEPA2Model.from_pretrained(MODEL, dtype=torch.float16, attn_implementation="sdpa").cuda().eval(); less = {c: basis(c) for c in CAMS}; out = {c: [] for c in CAMS}; state, start = [], []
    mean, std = (torch.tensor(v, device="cuda").view(1, 1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225])); n = 0; t = time.time()
    for run in sorted((DATA / "recordings").glob("eval_*")):
        for k, table in enumerate(sorted((run / "data").rglob("*.parquet"))):
            s = np.stack(pq.read_table(table, columns=["observation.state"])["observation.state"].to_pylist()).astype(np.float32); rows = np.arange(0, len(s), SKIP); clips = clip_rows(np.zeros(len(rows), int), rows, GAP["desk"])
            for name, cam in DS["desk"]["cams"].items():
                v = sorted((run / "videos" / name).rglob("*.mp4"))[k]
                b = subprocess.run(["ffmpeg", "-v", "error", "-i", str(v), "-vf", "scale=256:256:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
                x = torch.frombuffer(bytearray(b), dtype=torch.uint8).view(-1, 256, 256, 3); assert len(x) == len(s), (str(v), len(x), len(s)); x = x.cuda().permute(0, 3, 1, 2)
                for a in range(0, len(rows), 24):
                    with torch.inference_mode(): y = net.get_vision_features(((x[torch.from_numpy(clips[a:a + 24]).cuda()].float() / 255 - mean) / std).half()); out[cam].append(less[cam](y.view(-1, FRAMES // 2, 256, WIDTH)[:, -1]).cpu().numpy())
            state.append(s[rows]); start.append(np.full(len(rows), n)); n += len(rows)
        print(run.name, n, "frames", f"{time.time() - t:.0f} s", flush=True)
    for c, o in out.items(): np.save(D / f"arms_{c}.npy", np.concatenate(o))
    np.savez(D / "arms.npz", state=np.concatenate(state), start=np.concatenate(start))


def read(test=0, extra=1, steps=4000, nets=3, batch=64, kind="look", noise=0.3, rate=5e-4):
    st = Store("desk", "all"); z = np.load(D / "jepa_all_about.npz"); rows, true = z["rows"], np.concatenate([st.state, st.action - st.state], 1); n = 6
    few = np.array(split("desk")["few"]); learn, tell = (few[:-test], few[-test:]) if test else (few, np.setdiff1d(split("desk")["all"], few))
    F = []
    for c, tag in CAMS.items():
        f, less = np.load(D / f"jepa_all{tag}.npy", mmap_mode="r"), basis(c); own = torch.cat([less(torch.from_numpy(np.asarray(f[a:a + 256])).cuda()) for a in range(0, len(f), 256)])
        F.append(torch.cat([own, torch.from_numpy(np.load(D / f"arms_{c}.npy")).cuda()]) if extra else own)
    e = st.ep[rows]; N = len(rows); last = np.array([np.flatnonzero(e == k)[-1] for k in e]); later = np.minimum(np.arange(N) + JUMP // 3, last); y = true[rows]; mine = np.flatnonzero(np.isin(e, learn)); more = np.zeros(0, int)
    if extra:
        x = np.load(D / "arms.npz"); s, b = x["state"], x["start"]; end = np.append(b[1:][np.diff(b) > 0], len(b)); stop = end[np.searchsorted(np.unique(b), b)] - 1
        later = np.concatenate([later, N + np.minimum(np.arange(len(s)) + JUMP // SKIP, stop)]); y = np.concatenate([y, np.concatenate([s, np.zeros_like(s)], 1)]); more = N + np.arange(len(s))
    known = np.concatenate([mine, more]); lo, hi = y[known].min(0), y[known].max(0); lo[n:], hi[n:] = y[mine][:, n:].min(0), y[mine][:, n:].max(0); sc = np.maximum(hi - lo, 1e-3)
    goal = torch.from_numpy((y - lo) / sc).cuda().float(); later = torch.from_numpy(later).cuda(); to = np.flatnonzero(np.isin(e, tell)); each = []; look = lambda b: torch.stack([f[j] for f in F for j in (b, later[b])], 1).float()
    for k in range(nets):
        torch.manual_seed(k); r = np.random.default_rng(k); net = Spots(2 * n) if kind == "spots" else Reader(2 * n, 256, looks=4)
        if kind != "spots": net.up = nn.Linear(KEEP, 256)
        net = net.cuda(); opt = torch.optim.AdamW(net.parameters(), rate, weight_decay=0.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, rate, steps, pct_start=0.1); t = time.time()
        for i in range(steps):
            half = batch // 2 if extra else 0; b = torch.from_numpy(np.concatenate([r.choice(mine, batch - half), r.choice(more, half) if half else more[:0]])).cuda(); x = look(b); x = x + noise * torch.randn_like(x)
            with torch.autocast("cuda", torch.bfloat16): o = net(x).float()
            d = (o - goal[b]).abs(); l = d[:, :n].mean() + d[:batch - half, n:].mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        net.eval()
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16): each.append(torch.cat([net(look(torch.from_numpy(to[a:a + 128]).cuda())).float() for a in range(0, len(to), 128)]).cpu().numpy())
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16): b = torch.from_numpy(mine[::7]).cuda(); own = np.abs((net(look(b)).float() - goal[b]).cpu().numpy() * sc)[:, :5]
        print("net", k, f"on its own demos {np.median(own):.2f} degrees, loss", round(l.item(), 4), f"{time.time() - t:.0f} s", flush=True)
    pred = np.mean(each, 0); split_up = (np.std(each, 0) * sc)[:, :5].mean(1); doubt = {int(k): float(split_up[e[to] == k].mean()) for k in tell}   # how much the networks disagree on a video, in degrees: needs no arm data
    pred = pred * sc + lo; pred[:, n:] += pred[:, :n]; full = np.flatnonzero(np.isin(st.ep, tell)); parts = []
    for k in dict.fromkeys(st.ep[full].tolist()):   # every third frame was read: fill in the others, then average over 5 frames (not the gripper)
        q = to[e[to] == k]; p = np.stack([np.interp(np.flatnonzero(st.ep == k), rows[q], pred[e[to] == k][:, c]) for c in range(2 * n)], 1); w = np.pad(p, ((2, 2), (0, 0)), "edge"); sm = np.stack([np.convolve(w[:, c], np.ones(5) / 5, "valid") for c in range(2 * n)], 1); sm[:, [5, 11]] = p[:, [5, 11]]; parts.append(sm)
    pred = np.concatenate(parts); y = np.concatenate([st.state, st.action], 1)[full]; err = np.abs(pred - y); part = np.concatenate([np.arange(k) / k for k in np.unique(st.ep[full], return_counts=True)[1]]); g = y[:, 11]; mid = (g.min() + g.max()) / 2
    print(f"{'with' if extra else 'without'} the extra runs, {len(tell)} demos without arm data: joints {np.median(err[:, :5]):.2f} degrees off in the median, 90 % under {np.quantile(err[:, :5], .9):.2f}; commands {np.median(err[:, 6:11]):.2f}, {np.quantile(err[:, 6:11], .9):.2f}; gripper {np.median(err[:, 11]):.2f}, open or closed right in {100 * np.mean((pred[:, 11] > mid) == (g > mid)):.1f} %")
    print("   by joint:", np.round(np.median(err[:, :5], 0), 2).tolist(), " mean by tenth of the demo:", [round(float(err[(part * 10).astype(int) == k][:, :5].mean()), 1) for k in range(10)], " by demo:", {int(k): round(float(err[st.ep[full] == k][:, :5].mean()), 1) for k in tell})
    wrong = np.array([err[st.ep[full] == k][:, :5].mean() for k in tell]); d = np.array([doubt[int(k)] for k in tell]); bad = d > 2 * np.median(d)
    print("   disagreement by demo:", {k: round(v, 2) for k, v in doubt.items()}, f" goes with the true error: correlation {np.corrcoef(d, wrong)[0, 1]:.2f}; over twice the median: {[int(k) for k in tell[bad]]}, error there {wrong[bad].mean() if bad.any() else 0:.1f}, elsewhere {wrong[~bad].mean():.1f}")
    if not test: use = ~np.isin(st.ep[full], tell[bad]); np.savez(D / "labels.npz", rows=full[use], state=pred[use, :n].astype(np.float32), action=pred[use, n:].astype(np.float32), skip=tell[bad], doubt=d, demo=tell); print("labels written for", int(use.sum()), "frames, without demos", tell[bad].tolist())


if __name__ == "__main__": see() if sys.argv[1] == "see" else read(**{k: type({**dict(zip(read.__code__.co_varnames, read.__defaults__))}[k])(v) for k, v in (a.split("=") for a in sys.argv[2:])})
