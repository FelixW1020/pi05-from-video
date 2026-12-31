"""Takes finished checkpoints in turn: error on held-out recordings, then simulator episodes. Runs beside training.

  python -m robots.evaluate pi|act [CELL ...]    keeps going until every named cell's last checkpoint is measured (or marked FAILED)

Writes RUNS/recorded/CELL/STEP.{json,npz} and RUNS/rollouts/CELL/STEP.jsonl. The earlier checkpoints of a full fine-tune (6.7 GB
each) are removed once measured."""
import asyncio, fcntl, json, os, subprocess, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .cells import DS, EPISODES, REPO, RUNS, all_cells, parse, recipe
from .data import Store
from .metrics import errors

PYTHON = {"libero": os.path.expanduser("~/sim38/bin/python")}
WORKERS = int(os.environ.get("SIM_WORKERS", 6)); SMALL = os.environ.get("ROBOTS_REHEARSE")
NEW, FIRST = {"1": ("_new", 6000), "film": ("_film", 6000), "2": ("_new2", 7000)}.get(os.environ.get("ROBOTS_NEW"), ("", 1000))   # the final test: finished policies only, on 100 starting positions nothing was tested on before; "film" repeats it with every try filmed, 2 is a second such set for the version `points`


class Server:
    """Joins requests that arrive within 6 ms into one batch for the engine."""
    def __init__(self, port): self.engine, self.port = None, port; self.n = [0, 0]; up = threading.Event(); threading.Thread(target=lambda: asyncio.run(self.main(up)), daemon=True).start(); up.wait()

    async def batcher(self):
        pool = ThreadPoolExecutor(1)
        while True:
            batch = [await self.q.get()]; end = time.monotonic() + 0.006
            while len(batch) < 16 and (left := end - time.monotonic()) > 0:
                try: batch.append(await asyncio.wait_for(self.q.get(), left))
                except asyncio.TimeoutError: break
            t = time.monotonic()
            try: out = [dict(actions=np.asarray(a, np.float32)) for a in await asyncio.get_running_loop().run_in_executor(pool, self.engine.act, [r for r, _ in batch])]
            except Exception: out = [dict(error=traceback.format_exc()[-1500:])] * len(batch)
            self.n[0] += 1; self.n[1] += len(batch); ms = 1000 * (time.monotonic() - t)
            for (_, f), o in zip(batch, out):
                if not f.done(): f.set_result(dict(o, ms=ms))

    async def handle(self, conn):
        from openpi_client import msgpack_numpy
        from websockets.exceptions import ConnectionClosed
        pack = msgpack_numpy.Packer()
        try:
            await conn.send(pack.pack({}))
            async for m in conn:
                f = asyncio.get_running_loop().create_future(); await self.q.put((msgpack_numpy.unpackb(m), f)); await conn.send(pack.pack(await f))
        except ConnectionClosed: pass   # a simulator process ends without saying goodbye

    async def main(self, up):
        import websockets.asyncio.server as ws
        self.q = asyncio.Queue(); keep = asyncio.create_task(self.batcher())  # noqa: F841
        async with ws.serve(self.handle, "127.0.0.1", self.port, compression=None, max_size=None) as s: up.set(); await s.serve_forever()


def recorded(engine, cell, out, k=4):
    """Error on held-out demos (every frame number divisible by the stride) and on the first few training demos, for comparison."""
    ds, pol, _ = parse(cell); d = DS[ds]; k = 1 if pol == "act" else k; res, keep = {}, {}
    for part, most in (("hold", 400), ("few", 200)):
        st = Store(ds, part, "act" if pol == "act" else "img"); i = st.index[::max(1, len(st.index) // (16 if SMALL else most))]; pred = []
        for a in range(0, len(i), 16):
            b = i[a:a + 16]; p = st.pictures(b)
            pred += engine.act([dict(images={c: v[n] for c, v in p.items()}, state=st.state[j], prompt=st.prompt(j), task=int(st.task[j]), seed=[0, int(j)]) for n, j in enumerate(b)], k)
        pred = np.stack(pred)[:, :, :d["h"]].astype(np.float32); true, ok = st.chunk(i, d["h"]); res[part] = dict(errors(pred, true, ok, st.scale(), d["run"]), frames=len(i))
        keep |= {f"{part}_pred": pred, f"{part}_frame": i}
    out.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(out.with_suffix(".npz"), **keep); out.write_text(json.dumps(res)); return res


def jobs(cell, step, last):
    """The same starting positions for every policy; the first 50 are the first 50 of the 100."""
    ds, pol, _ = parse(cell); d = DS[ds]; n = 2 if SMALL else EPISODES["last" if last else "earlier"]; run = d["act"]["run"] if pol == "act" else d["run"]
    st = Store(ds, "hold"); text = [st.texts[t] for t in st.names]; out = []
    for j in range(n):
        t = j % len(text)
        env_task = {"libero": text[t].replace(" ", "_"), "metaworld": {v: k for k, v in d.get("tasks", {}).items()}.get(text[t])}.get(ds, ds)
        seed = j // len(text) + (0 if ds == "libero" else FIRST)
        out.append(dict(id=f"{cell}/{step}{NEW}/{j}", n=j, env=ds, task=env_task, seed=seed, steps=d["steps"], run=run, prompt=d.get("prompt") or text[t], task_index=st.names[t],
                        video=str(RUNS / "videos" / cell / f"{step}{NEW}_{j}.mp4") if last and (j < 10 or NEW == "_film") else None))
    return out


def rollouts(server, cell, step, last):
    js = jobs(cell, step, last); f = RUNS / "jobs" / cell / f"{step}{NEW}.jsonl"; out = RUNS / "rollouts" / cell / f"{step}{NEW}.jsonl"
    for p in (f, out): p.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(map(json.dumps, js)))
    py = PYTHON.get(js[0]["env"], os.environ.get("SIM_PYTHON", os.path.expanduser("~/robots-env/bin/python")))
    lock = open(RUNS / "simulators.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)   # one evaluator's simulators at a time, the cores are few
    for _ in range(3):   # a crashed simulator is retried; finished episodes are not repeated
        if subprocess.run(["nice", "-n", "5", py, str(REPO / "robots" / "sims.py"), str(f), str(out), str(WORKERS), str(server.port)], env={**os.environ, "PYTHONPATH": os.path.expanduser("~/openpi/third_party/libero")} if js[0]["env"] == "libero" else None).returncode == 0: break
    lock.close(); r = {}
    for l in map(json.loads, open(out)):
        if "error" not in l: r[l["id"]] = l
    assert len(r) == len(js), f"{cell} {step}: {len(r)} of {len(js)} episodes"
    return sum(x["success"] for x in r.values()) / len(r), len(r)


def main():
    kind = sys.argv[1]; mine = ("act",) if kind == "act" else ("lora", "jepa", "now", "watch", "label", "points"); cells = sys.argv[2:] or all_cells(mine)
    if kind == "act": from .act import Engine
    else: os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.14"); from .pi import Engine
    server = Server(8001 if kind == "act" else 8000)
    while True:
        left = 0
        for cell in cells:
            ds, pol, _ = parse(cell); r = recipe(pol)
            for step in r["saves"][-1:] if NEW else r["saves"]:
                path, last = RUNS / "ckpt" / cell / str(step), step == r["steps"]; mark = RUNS / "done" / f"{cell}-{step}{NEW}"
                tries = RUNS / "trouble" / f"{cell}-{step}{NEW}"
                if mark.exists() or (tries.exists() and tries.read_text().count("\n--\n") >= 3): continue
                left += not (RUNS / "failed" / cell).exists()
                if not (path / "DONE").exists(): continue
                try:
                    t = time.time(); server.engine = None; server.engine = eng = Engine(cell, path)
                    e = dict(hold=dict(nrmse=float("nan"))) if NEW else recorded(eng, cell, RUNS / "recorded" / cell / f"{step}.json"); t1 = time.time(); s = rollouts(server, cell, step, last) if DS[ds]["steps"] else (None, 0)
                    print(f"{cell} {step}{NEW}: recorded error {e['hold']['nrmse']:.3f}, success {s[0]} of {s[1]}, {t1 - t:.0f} s + {time.time() - t1:.0f} s", flush=True)
                    mark.parent.mkdir(parents=True, exist_ok=True); mark.touch()
                    if pol == "full" and not last: (path / "trained.npz").unlink()
                except Exception: traceback.print_exc(); log = RUNS / "trouble" / f"{cell}-{step}{NEW}"; log.parent.mkdir(parents=True, exist_ok=True); log.open("a").write(traceback.format_exc()[-1500:] + "\n--\n"); time.sleep(20)
        if not left: break
        time.sleep(5)
    os._exit(0)


if __name__ == "__main__": main()
