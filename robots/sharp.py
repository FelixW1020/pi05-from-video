"""The desk videos at 384 x 384 with nothing cut off and no black bars, for the reader only.   python -m robots.sharp   writes DATA/desk/img_{base,wrist}.npy"""
import sys
from concurrent.futures import ThreadPoolExecutor
import av, numpy as np
from .cells import DATA, DS


def one(rec, cam, n, size=384):
    f = np.lib.format.open_memmap(DATA / "desk" / f"img_{cam}.npy", "w+", np.uint8, (n, size, size, 3)); i = 0
    for v in sorted((DATA / "recordings" / DS["desk"]["local"] / "videos" / rec).rglob("*.mp4")):
        with av.open(str(v)) as c:
            c.streams.video[0].thread_type = "AUTO"
            for x in c.decode(video=0):
                if i == n: break
                f[i] = x.reformat(size, size, "rgb24", interpolation="AREA").to_ndarray(); i += 1
    assert i == n, (cam, i, n); f.flush(); print(cam, n, "pictures", flush=True)


if __name__ == "__main__":
    e = np.load(DATA / "desk/table.npz")["episode"]; n = int((e < 48).sum()); assert (e[:n] < 48).all()
    with ThreadPoolExecutor(2) as p: list(p.map(lambda c: one(*c, n), DS["desk"]["cams"].items()))
