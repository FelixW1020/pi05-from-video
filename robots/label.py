"""Reads the arm's motion out of plain video, so that pi0.5 can learn from demos that come without arm data.

  python -m robots.label DATASET [demos to test on]    PyTorch environment; needs run.sh targets DATASET few and all

A small network looks at V-JEPA 2's features of a video now and a moment later and says which joint positions and commands belong to it. It is
taught on the few demos that have arm data and then labels all other training demos. With a number of demos to test on, it only learns from the
rest of the few and prints its error on those: that is how its settings were chosen. The true arm data of the labelled demos is read
once, at the end, to report how good the labels are. Writes DATA/DATASET/labels.npz."""
import os, sys, time
import numpy as np, torch, torch.nn as nn
from .cells import DATA, DS, EVERY, GAP, split
from .data import Store
from .jepa import TAG, WIDTH

POINTS = os.environ.get("READER") == "points"   # the second reader, found on the real arm


class Reader(nn.Module):
    def __init__(self, out, cells=256, w=256, looks=2, layers=2):
        super().__init__(); self.up = nn.Linear(1024, w); self.place = nn.Parameter(torch.randn(1, looks, cells, w) * .02); self.ask = nn.Parameter(torch.randn(1, 4, w) * .02)
        self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(w, 4, 2 * w, 0.1, "gelu", batch_first=True, norm_first=True), layers); self.say = nn.Sequential(nn.LayerNorm(4 * w), nn.Linear(4 * w, out))
    def forward(self, f):   # f: [batch, looks, 256 squares, 1024]
        x = self.up(nn.functional.dropout(f, 0.2, self.training)) + self.place; x = torch.cat([self.ask.expand(len(f), -1, -1), x.flatten(1, 2)], 1); return self.say(self.net(x)[:, :4].flatten(1))


class Spots(nn.Module):
    """Finds points on the arm in each picture and works out the joints from where they are: a place averaged over squares is finer than one square."""
    def __init__(self, out, wide=WIDTH, looks=2, w=256, points=48, drop=0.0):
        super().__init__(); self.drop, self.points = drop, points; self.up = nn.Sequential(nn.Linear(wide, w), nn.GELU()); self.mix = nn.ModuleList([nn.Conv2d(w, w, 3, padding=1) for _ in range(2)]); self.view = nn.Parameter(torch.zeros(looks, w, 1, 1))
        self.where = nn.Conv2d(w, points, 1); self.what = nn.Linear(w, 8); g = torch.linspace(-1, 1, 16); self.register_buffer("xy", torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(256, 2))
        self.say = nn.Sequential(nn.Linear(looks * points * 10, 768), nn.GELU(), nn.Dropout(0.1), nn.Linear(768, 768), nn.GELU(), nn.Linear(768, out))
    def forward(self, f):   # [batch, looks, 256 squares, wide]
        b, v = f.shape[:2]; x = self.up(nn.functional.dropout(f, self.drop, self.training)).transpose(2, 3).reshape(b, v, -1, 16, 16) + self.view; x = x.flatten(0, 1)
        for m in self.mix: x = x + nn.functional.gelu(m(x))
        a = self.where(x).flatten(2).float().softmax(-1); p = a @ self.xy; q = self.what(torch.einsum("bpc,bdc->bpd", a.to(x.dtype), x.flatten(2))); return self.say(torch.cat([p.to(q.dtype), q], -1).reshape(b, -1))


def main(ds, test=0, steps=1500, nets=3, batch=48):
    if POINTS: steps, batch = 4000, 64
    st, few = Store(ds, "all"), Store(ds, "few"); z = np.load(DATA / ds / f"jepa{TAG}_all_about.npz"); cams = [""] + ["_" + c for c in list(st.img)[1:]]; F = [np.load(DATA / ds / f"jepa{TAG}_all{c}.npy", mmap_mode="r") for c in cams]; at = np.full(len(st.ep), -1); at[z["rows"]] = np.arange(len(z["rows"]))
    eps = np.array(split(ds)["few"]); learn = eps[:len(eps) - test] if test else eps; tell = eps[len(eps) - test:] if test else np.setdiff1d(split(ds)["all"], eps)
    rows = np.flatnonzero(np.isin(st.ep, learn) & (at >= 0)); every = EVERY.get(ds, 1); jump = -(-5 * GAP[ds] // every) * every; final = lambda i: st.end[i] - 1 - (st.end[i] - 1 - st.start[i]) % every
    later = lambda i: np.minimum(i + jump, final(i))
    own, M, Q = [], [], []
    for f in F:
        o = np.asarray(f[at[rows]]); some = o[::7].astype(np.float32); M.append(some.mean((0, 1))); Q.append(some.std((0, 1))); del some
        for a in range(0, len(o), 256): o[a:a + 256] = (o[a:a + 256].astype(np.float32) - M[-1]) / Q[-1]   # in place, 16 bits: two copies in 32 bits filled the machine's memory
        own.append(torch.from_numpy(o).cuda() if POINTS else torch.from_numpy(o))
    look = lambda i: np.concatenate([np.stack([(np.asarray(f[at[j]], np.float32) - m) / q for j in (i, later(i))], 1) for f, m, q in zip(F, M, Q)], 1); here = np.full(len(st.ep), -1); here[rows] = np.arange(len(rows))
    y = np.concatenate([st.state, st.action], 1); lo, hi = y[rows].min(0), y[rows].max(0); sc = np.maximum(hi - lo, 1e-3); goal = torch.from_numpy((y - lo) / sc).float(); n = st.state.shape[1]; pred = 0; full = np.flatnonzero(np.isin(st.ep, tell)); to = full[at[full] >= 0]
    for k in range(nets):
        torch.manual_seed(k); r = np.random.default_rng(k); net = (Spots(2 * n, looks=2 * len(F)) if POINTS else Reader(2 * n, F[0].shape[1], looks=2 * len(F))).cuda(); rate = 1e-3 if POINTS else 5e-4; opt = torch.optim.AdamW(net.parameters(), rate, weight_decay=0.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, rate, steps, pct_start=0.1); t = time.time()
        for i in range(steps):
            b = r.choice(rows, batch); x = torch.stack([o[here[j]] for o in own for j in (b, later(b))], 1).cuda().float(); x = x + (0.1 if POINTS else 0.3) * torch.randn_like(x)
            with torch.autocast("cuda", torch.bfloat16): l = (net(x).float() - goal[b].cuda()).abs().mean()
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        net.eval(); out = []
        for a in range(0, len(to), 128):
            x = torch.from_numpy(look(to[a:a + 128])).cuda()
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16): out.append(net(x).float().cpu().numpy())
        pred = pred + np.concatenate(out) / nets; print("net", k, "error on its own demos", round(l.item(), 4), f"{time.time() - t:.0f} s", flush=True)
    pred = pred * sc + lo
    if every > 1: pred = np.concatenate([np.stack([np.interp(np.flatnonzero(st.ep == e), to[st.ep[to] == e], pred[st.ep[to] == e, c]) for c in range(2 * n)], 1) for e in dict.fromkeys(st.ep[full].tolist())]); to = full
    for e in np.unique(st.ep[to]):   # joints move smoothly: average over 5 neighbouring frames, grippers left as they are
        j = np.flatnonzero(st.ep[to] == e); p = np.pad(pred[j], ((2, 2), (0, 0)), "edge"); sm = np.stack([np.convolve(p[:, c], np.ones(5) / 5, "valid") for c in range(p.shape[1])], 1)
        keep = [c for c in range(2 * n) if c % n not in DS[ds]["delta"]]; sm[:, keep] = pred[j][:, keep]; pred[j] = sm
    err = np.abs(pred - y[to]); arm = DS[ds]["delta"]; mean = np.abs(y[rows].mean(0) - y[to]); g = [c for c in range(n) if c not in arm]
    print(f"{len(tell)} demos it had no arm data for: joint error, median {np.median(err[:, arm]):.4f}, 90 % under {np.quantile(err[:, arm], .9):.4f}; commands {np.median(err[:, [n + c for c in arm]]):.4f}, {np.quantile(err[:, [n + c for c in arm]], .9):.4f}   (always the average pose: {np.median(mean[:, arm]):.4f})")
    part = np.concatenate([np.arange(k) / k for k in np.unique(st.ep[to], return_counts=True)[1]]); print("   joint error by joint:", np.round(np.median(err[:, :n], 0), 3).tolist(), " by tenth of the demo:", [round(float(err[(part * 10).astype(int) == k][:, arm].mean()), 3) for k in range(10)])
    if g: q = [n + c for c in g]; mid = (lo + hi)[q] / 2; print(f"   gripper command open or closed: right in {100 * np.mean((pred[:, q] > mid) == (y[to][:, q] > mid)):.1f} %")
    if not test: np.savez(DATA / ds / ("labels_points.npz" if POINTS else "labels.npz"), rows=to, state=pred[:, :n].astype(np.float32), action=pred[:, n:].astype(np.float32)); print("labels written for", len(to), "frames")


if __name__ == "__main__": main(sys.argv[1], *map(int, sys.argv[2:]))
