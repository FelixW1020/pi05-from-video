"""Downloads a dataset, keeps the frames the grid needs as plain arrays, and fixes which demos are held out.

  python -m robots.data NAME [max frames]   ->  DATA/NAME/{img_<cam>.npy, act_<cam>.npy, table.npz, meta.json}, splits/NAME.json

pi0.5 and ACT both read these arrays, so they see the same demos. Pictures are resized once here with the function used when
the policy is run."""
import io, json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .cells import DATA, DS, REPO, split


def resize(im, h, w):
    from openpi_client.image_tools import resize_with_pad
    return resize_with_pad(np.ascontiguousarray(im), h, w)


def _decode(args):
    from PIL import Image
    raw, sizes = args
    im = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")) if isinstance(raw, bytes) else raw
    return [resize(im, *s) for s in sizes]


def _files(d):
    """Yields (table of numbers, {cam: list of png bytes or None}) per data file."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    get = lambda f: hf_hub_download(d["repo"], f, repo_type="dataset")
    names = sorted(f for f in HfApi().list_repo_files(d["repo"], repo_type="dataset") if f.startswith("data/"))
    tasks = pq.read_table(get("meta/tasks.parquet")).to_pandas().reset_index()
    text = {int(r["task_index"]): r[[c for c in tasks.columns if c != "task_index"][0]] for _, r in tasks.iterrows()}
    if "tasks" in d:   # only the files that hold the chosen tasks
        ep = pq.read_table(get("meta/episodes/chunk-000/file-000.parquet"), columns=["tasks", "data/file_index", "data/chunk_index"]).to_pandas()
        ep = ep[ep["tasks"].map(lambda t: t[0] in d["tasks"].values())]
        want = {f"data/chunk-{c:03d}/file-{f:03d}.parquet" for c, f in zip(ep["data/chunk_index"], ep["data/file_index"])}
        names = [n for n in names if n in want]
    for n in names: yield pq.read_table(get(n)).to_pandas(), text


def _video(d, cam):
    import av
    from huggingface_hub import hf_hub_download
    with av.open(hf_hub_download(d["repo"], f"videos/{cam}/chunk-000/file-000.mp4", repo_type="dataset")) as v:
        for f in v.decode(video=0): yield f.to_ndarray(format="rgb24")


def convert(ds, limit=None):
    d = DS[ds]; out = DATA / ds; out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    sizes = [(224, 224)] + ([d["act"]["size"]] if "size" in d["act"] else [])
    rows = {k: [] for k in ("state", "action", "episode", "task")}; texts = {}; stores = {}; n = 0
    def put(cam, ims):   # append to raw files, given .npy headers at the end
        for tag, part in zip(("img", "act"), zip(*ims)):
            if (tag, cam) not in stores: stores[tag, cam] = open(out / f"{tag}_{cam}.raw", "wb")
            stores[tag, cam].write(np.stack(part).tobytes())
    with ProcessPoolExecutor() as pool:
        for t, text in _files(d):
            if limit and n >= limit: break
            if limit: t = t[t["episode_index"] < t["episode_index"].iloc[min(limit, len(t)) - 1]]
            keep = t["task_index"].map(lambda i: text[int(i)] in d["tasks"].values()).to_numpy() if "tasks" in d else np.ones(len(t), bool)
            t = t[keep].copy()
            if not len(t): continue
            if "late" in d: t["action"] = t.groupby("episode_index")["action"].shift(-d["late"]); t = t[t["action"].notna()]
            s = np.stack(t["observation.state"]).astype(np.float32); a = np.stack(t["action"]).astype(np.float32)
            if "clip" in d: a = np.clip(a, -d["clip"], d["clip"])
            rows["state"].append(s); rows["action"].append(a); rows["episode"].append(t["episode_index"].to_numpy()); rows["task"].append(t["task_index"].to_numpy())
            texts |= {int(i): text[int(i)] for i in t["task_index"].unique()}; n += len(t)
            for cam, short in d["cams"].items():
                if cam in t: put(short, list(pool.map(_decode, [(c["bytes"], sizes) for c in t[cam]], chunksize=32)))
            print(f"{ds}: {n} frames, {time.time() - t0:.0f} s", flush=True)
        for cam, short in d["cams"].items():
            if ("img", short) in stores: continue
            buf, m = [], 0
            for f in _video(d, cam):
                buf.append((f, sizes)); m += 1
                if len(buf) == 256: put(short, list(pool.map(_decode, buf, chunksize=16))); buf = []
                if limit and m == n: break
            if buf: put(short, list(pool.map(_decode, buf, chunksize=16)))
            assert m == n, f"{cam}: {m} pictures for {n} rows"
    for (tag, cam), f in stores.items():
        f.close(); h, w = sizes[tag == "act"]; raw = np.memmap(f.name, np.uint8, "r").reshape(n, h, w, 3)
        with open(out / f"{tag}_{cam}.npy", "wb") as g:
            np.lib.format.write_array_header_1_0(g, dict(descr="|u1", fortran_order=False, shape=raw.shape))
            for i in range(0, n, 2048): g.write(raw[i:i + 2048].tobytes())
        dark = [i for i in range(0, n, 50) if raw[i].max() < 40]; assert not dark, f"{tag}_{cam}: black pictures at rows {dark[:5]}"
        del raw; (out / f"{tag}_{cam}.raw").unlink()
    r = {k: np.concatenate(v) for k, v in rows.items()}; np.savez(out / "table.npz", **r)
    (out / "meta.json").write_text(json.dumps(dict(texts=texts, frames=n, episodes=len(np.unique(r["episode"])))))
    print(ds, "done", n, "frames", f"{time.time() - t0:.0f} s")


def make_split(ds):
    """Held-out demos and nested few/all sets, drawn once per task with a fixed seed from the episode table alone.
    Recordings whose own success flag is never set are dropped where the scripted expert can fail (Meta-World)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    d = DS[ds]; e = pq.read_table(hf_hub_download(d["repo"], "meta/episodes/chunk-000/file-000.parquet", repo_type="dataset")).to_pandas()
    e["name"] = e["tasks"].map(lambda t: t[0]); e = e[e["name"].isin(d["tasks"].values())] if "tasks" in d else e
    rng = np.random.default_rng(0); hold, few, rest, bad = [], [], [], []
    for _, g in sorted(e.groupby("name")):
        if ds == "metaworld": ok = g["stats/next.success/max"].map(lambda x: bool(np.ravel(x)[0])); bad += g["episode_index"][~ok].tolist(); g = g[ok]
        x = [int(v) for v in rng.permutation(sorted(g["episode_index"]))]
        hold += x[:d["hold"]]; few += x[d["hold"]:d["hold"] + d["few"]]; rest += x[d["hold"] + d["few"]:]
    s = dict(hold=sorted(hold), few=sorted(few), all=sorted(few + rest), dropped=bad)
    (REPO / "splits").mkdir(exist_ok=True); (REPO / "splits" / f"{ds}.json").write_text(json.dumps(s)); return s


class Store:
    """Frames of one dataset. which: "few", "all" or "hold"."""
    def __init__(self, ds, which, tag="img"):
        self.ds, self.d = ds, DS[ds]; p = DATA / ds; t = np.load(p / "table.npz"); meta = json.loads((p / "meta.json").read_text())
        self.state, self.action, self.ep, self.task = t["state"], t["action"], t["episode"], t["task"]
        self.names = sorted(int(k) for k in meta["texts"]); self.texts = {int(k): v for k, v in meta["texts"].items()}
        ends = np.flatnonzero(np.diff(self.ep)) + 1; self.end = np.repeat(np.r_[ends, len(self.ep)], np.diff(np.r_[0, ends, len(self.ep)]))
        self.start = np.repeat(np.r_[0, ends], np.diff(np.r_[0, ends, len(self.ep)]))
        self.index = np.flatnonzero(np.isin(self.ep, split(ds)[which]))
        tag = tag if (p / f"{tag}_{next(iter(self.d['cams'].values()))}.npy").exists() else "img"
        self.img = {c: np.load(p / f"{tag}_{c}.npy", mmap_mode="r") for c in self.d["cams"].values()}

    def fill(self, kind=""):
        """The other training demos too, their joint readings and actions replaced by those read out of the video. Returns the rows with true arm data."""
        own = self.index; z = np.load(DATA / self.ds / f"labels{kind}.npz"); other = np.flatnonzero(np.isin(self.ep, split(self.ds)["all"]) & ~np.isin(np.arange(len(self.ep)), own) & ~np.isin(self.ep, z["skip"] if "skip" in z else []))   # skip: videos the reader was unsure of
        assert np.array_equal(np.sort(z["rows"]), other), "the labels are not for exactly the demos without arm data"
        self.state, self.action = self.state.copy(), self.action.copy(); self.state[z["rows"]], self.action[z["rows"]] = z["state"], z["action"]; self.index = np.union1d(own, other); return own

    def prompt(self, i): return self.d.get("prompt") or self.texts[int(self.task[i])]
    def chunk(self, i, h):
        """Recorded actions from frame i on, the last one repeated past the end, and which of them are real."""
        j = np.asarray(i)[..., None] + np.arange(h); e = self.end[i][..., None]
        return self.action[np.minimum(j, e - 1)], j < e
    def pictures(self, i):
        o = np.argsort(i); back = np.argsort(o); i = np.asarray(i)[o]
        return {c: np.asarray(m[i])[back] for c, m in self.img.items()}
    def scale(self):
        """Spread of each action number over all training demos: the unit recorded errors are given in, the same for every policy."""
        a = self.action[np.isin(self.ep, split(self.ds)["all"])]; s = a.std(0); return np.maximum(s, 0.05 * s.max())


if __name__ == "__main__":
    ds = sys.argv[1]; lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if not (REPO / "splits" / f"{ds}.json").exists(): make_split(ds)
    if not (DATA / ds / "meta.json").exists() and lim != 0: convert(ds, lim)
    print({k: len(v) for k, v in split(ds).items()})
