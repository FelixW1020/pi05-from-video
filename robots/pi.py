"""pi0.5 on one cell.  python -m robots.pi CELL  trains it; Engine answers the evaluator. Runs in openpi's environment.

The model, the training step, optimiser, LoRA, augmentation and tokeniser are openpi's own. Two things differ, neither of which
changes the numbers computed (tests/test_pi.py): cameras a robot does not have are left out rather than sent in black and masked,
and the prompt is padded to what the dataset needs rather than 200. With one camera that is 356 inputs a frame instead of 968."""
import functools, json, os, queue, shutil, sys, threading, time
import numpy as np

sys.path.insert(0, os.path.expanduser(os.environ.get("OPENPI", "~/openpi")))
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.78")
import einops, flax.nnx as nnx, jax, jax.numpy as jnp
from flax import traverse_util
import openpi.models.model as _model
import openpi.models.tokenizer as _tokenizer
import openpi.shared.download as download
from openpi.models.pi0 import make_attn_mask
from openpi.models.pi0_config import Pi0Config
from openpi.policies import aloha_policy
from .cells import DS, RUNS, WEIGHT, forget, parse, recipe, seed
from .data import Store, resize

jax.config.update("jax_compilation_cache_dir", os.environ.get("JAX_COMPILATION_CACHE_DIR", os.path.expanduser("~/.cache/jax")))
BASE = "gs://openpi-assets/checkpoints/pi05_base/params"
_preprocess = _model.preprocess_observation
_model.preprocess_observation = lambda rng, obs, *, train=False, image_keys=None, **k: _preprocess(rng, obs, train=train, image_keys=tuple(obs.images), **k)


def model_config(ds, policy):
    d, v = DS[ds], ("" if policy == "full" else "_lora")
    if os.environ.get("ROBOTS_DUMMY"): return Pi0Config(pi05=True, action_horizon=d["h"], max_token_len=d["tokens"], paligemma_variant="dummy", action_expert_variant="dummy")
    return Pi0Config(pi05=True, action_horizon=d["h"], max_token_len=d["tokens"], paligemma_variant="gemma_2b" + v, action_expert_variant="gemma_300m" + v)


class Space:
    """Robot units <-> pi0.5's: ALOHA joint signs and gripper angle, joint positions as changes from now, 1st-99th percentile to [-1, 1]."""
    def __init__(self, ds, stats=None): self.ds, self.d, self.q = ds, DS[ds], stats and {k: np.asarray(v, np.float32) for k, v in stats.items()}

    def _raw(self, s, a=None):
        s = np.array(s, np.float32); a = None if a is None else np.array(a, np.float32)
        if self.ds == "aloha":
            f = aloha_policy._joint_flip_mask().astype(np.float32); g = [6, 13]
            s *= f; s[..., g] = aloha_policy._gripper_to_angular(s[..., g])
            if a is not None: a *= f; a[..., g] = aloha_policy._gripper_from_angular_inv(a[..., g])
        if a is not None: a[..., self.d["delta"]] -= s[..., None, self.d["delta"]]
        return s, a

    def fit(self, s, a, ok):
        s, a = self._raw(s, a); v = a[ok]
        self.q = dict(s1=np.quantile(s, .01, 0), s99=np.quantile(s, .99, 0), a1=np.quantile(v, .01, 0), a99=np.quantile(v, .99, 0))
        self.q = {k: v.astype(np.float32) for k, v in self.q.items()}; return self

    def encode(self, s, a=None):
        q, (s, a) = self.q, self._raw(s, a); up = lambda x, lo, hi: (x - lo) / (hi - lo + 1e-6) * 2 - 1
        return up(s, q["s1"], q["s99"]), None if a is None else up(a, q["a1"], q["a99"])

    def decode(self, x, s):
        q = self.q; n = len(q["a1"]); a = (np.asarray(x)[..., :n] + 1) / 2 * (q["a99"] - q["a1"] + 1e-6) + q["a1"]; s, _ = self._raw(s)
        a[..., self.d["delta"]] += s[..., None, self.d["delta"]]
        if self.ds == "aloha": a *= aloha_policy._joint_flip_mask(); a[..., [6, 13]] = aloha_policy._gripper_from_angular(a[..., [6, 13]])
        return a


pad = lambda x, n=32: np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])]).astype(np.float32)


class Prompts:
    def __init__(self, ds): self.d = DS[ds]; self.tok = _tokenizer.PaligemmaTokenizer(self.d["tokens"])
    def __call__(self, texts, states=None):
        """Without states: the instruction only, for video that comes without joint readings."""
        t, m = zip(*[self.tok.tokenize(p, s if self.d["state_in_prompt"] else None) for p, s in zip(texts, states if states is not None else [None] * len(texts))])
        assert not np.stack(m).all(1).any(), "a prompt fills all its places: raise `tokens`"
        return dict(tokenized_prompt=np.stack(t).astype(np.int32), tokenized_prompt_mask=np.stack(m))


def observation(x):
    """Pictures go to the card as bytes and become floats there."""
    ims = {k: v.astype(jnp.float32) / 255.0 * 2.0 - 1.0 for k, v in x["image"].items()}
    return _model.Observation(images=ims, image_masks={k: jnp.ones(v.shape[0], bool) for k, v in ims.items()}, state=x["state"],
                              tokenized_prompt=x["tokenized_prompt"], tokenized_prompt_mask=x["tokenized_prompt_mask"])


def batches(store, space, n, seed=0, future=None, video=None):
    rng = np.random.default_rng(seed); prompts = Prompts(store.ds); q = queue.Queue(8); vrng = np.random.default_rng([seed, 1])   # its own dice, so the demos come in the same order with and without video
    def watch():
        if video is None: return ()
        v = np.sort(vrng.choice(video.index, n, replace=False)); return (dict(image=store.pictures(v), state=np.zeros((n, 32), np.float32), **prompts([store.prompt(j) for j in v])), future.batch(v)),
    def make():
        left = np.zeros(0, int)
        while True:
            while len(left) < n: left = np.r_[left, rng.permutation(store.index)]
            i, left = left[:n], left[n:]; a, _ = store.chunk(i, store.d["h"]); s, a = space.encode(store.state[i], a)
            q.put((dict(image=store.pictures(i), state=pad(s), **prompts([store.prompt(j) for j in i], s)), pad(a), future.batch(i) if future else None, *watch()))
    threading.Thread(target=make, daemon=True).start()
    while True: yield q.get()


def train(cell):
    from openpi.training import config as _config, optimizer as _optimizer, sharding, weight_loaders
    from scripts import train as T   # openpi's training script; its init and step are used as they are
    ds, policy, count = parse(cell); r = recipe(policy); out = RUNS / "ckpt" / cell; dummy = os.environ.get("ROBOTS_DUMMY")
    if (out / str(r["steps"]) / "DONE").exists(): return print(cell, "already trained")
    forget(cell); jax.config.update("jax_enable_compilation_cache", False)   # a training step read back from the cache gave NaN
    m = model_config(ds, policy); extra = policy in ("jepa", "now", "watch")
    if extra: from .jepa import Future, Loader, Unseen, config_with_head, train_step; m = config_with_head(m)
    cfg = _config.TrainConfig(name=cell, exp_name="run", model=m, batch_size=r["batch"], num_train_steps=r["steps"], ema_decay=None, wandb_enabled=False,
        weight_loader=weight_loaders.NoOpWeightLoader() if dummy else (Loader(BASE) if extra else weight_loaders.CheckpointWeightLoader(BASE)),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=r["warmup"], peak_lr=r["lr"], decay_steps=r["steps"], decay_lr=r["lr"] / 10),
        freeze_filter=m.get_freeze_filter())
    store = Store(ds, count); i = store.fill({"label": "", "points": "_points"}[policy]) if policy in ("label", "points") else store.index; space = Space(ds).fit(store.state[i], *store.chunk(i, store.d["h"]))
    data = batches(store, space, r["batch"], seed(cell), Future(store, now=policy == "now", which="all" if policy == "watch" else None) if extra else None, Unseen(store) if policy == "watch" else None); mesh = sharding.make_mesh(1); rng, init = jax.random.split(jax.random.key(seed(cell)))
    state, _ = T.init_train_state(cfg, init, mesh, resume=False)
    mean = jax.tree.map(jnp.copy, state.params.filter(cfg.trainable_filter)); d = r["ema"]   # openpi averages the frozen weights as well, 6 GB for nothing

    @functools.partial(jax.jit, donate_argnums=(1, 2))
    def step(rng, st, mean, x, a, f, video=None):
        st, info = train_step(cfg, rng, st, observation(x), a, f, WEIGHT, video and (observation(video[0]), video[1])) if extra else T.train_step(cfg, rng, st, (observation(x), a))
        return st, jax.tree.map(lambda o, n: d * o + (1 - d) * n, mean, st.params.filter(cfg.trainable_filter)), info

    log = RUNS / "train" / f"{cell}.jsonl"; log.parent.mkdir(parents=True, exist_ok=True); log.unlink(missing_ok=True); losses, t0, last = [], time.time(), time.time()
    for n in range(1, r["steps"] + 1):
        state, mean, info = step(rng, state, mean, *next(data)); losses.append(info["loss"]); more = {k: v for k, v in info.items() if k.startswith("jepa")}
        if n % 25 == 0 or n in (1, 10):
            e = dict(step=n, loss=round(float(jnp.mean(jnp.stack(losses))), 5), grad=round(float(info["grad_norm"]), 4), s_step=round((time.time() - last) / len(losses), 3), min=round((time.time() - t0) / 60, 1), **{k: round(float(v), 4) for k, v in more.items()})
            print(cell, e, flush=True); open(log, "a").write(json.dumps(e) + "\n"); losses, last = [], time.time(); assert np.isfinite(e["loss"]), "the loss is not a number"
        if n in r["saves"]: save(mean, space, out / str(n)); last = time.time()
    print(cell, "peak GB", round((jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9, 1))


def save(mean, space, path):
    """Only what was trained, in 16 bits (LoRA 0.9 GB, full 6.7 GB); openpi's own format spends minutes compressing all of it."""
    while shutil.disk_usage(RUNS).free < 30e9 and not os.environ.get("ROBOTS_DUMMY"): print("disk nearly full, waiting for the evaluator", flush=True); time.sleep(60)
    path.mkdir(parents=True); np.savez(path / "trained.npz", **{"/".join(map(str, k)): np.asarray(v.value.astype(jnp.bfloat16)).view(np.uint16) for k, v in mean.flat_state().items()})
    (path / "norm.json").write_text(json.dumps({k: v.tolist() for k, v in space.q.items()})); (path / "DONE").touch()


_base = {}


def weights(path, head=False):
    """A checkpoint's weights: pi05_base, held once, with the trained ones put in their places. Published checkpoints are read as they are."""
    if not (path / "trained.npz").exists(): return _model.restore_params(path / "params", dtype=jnp.bfloat16)
    if not _base and not os.environ.get("ROBOTS_DUMMY"):
        _base.update(traverse_util.flatten_dict(_model.restore_params(download.maybe_download(BASE), dtype=jnp.bfloat16)))
    z = np.load(path / "trained.npz"); names = [n for n in z.files if head or not n.startswith("jepa")]   # the prediction head is not part of the policy
    new = {tuple(int(k) if k.isdigit() else k for k in n.split("/")): jnp.asarray(z[n].view(jnp.bfloat16)) for n in names}
    return traverse_util.unflatten_dict({**_base, **new})


def sample(model, obs, noise, steps=10):
    """Pi0.sample_actions for several noise draws from one look. noise: [b, k, h, 32] -> actions of that shape."""
    obs = _model.preprocess_observation(None, obs, train=False); b, k = noise.shape[:2]
    tokens, mask, ar = model.embed_prefix(obs)
    _, cache = model.PaliGemma.llm([tokens, None], mask=make_attn_mask(mask, ar), positions=jnp.cumsum(mask, 1) - 1)
    cache = jax.tree.map(lambda c: jnp.repeat(c, k, axis=1), cache); mask = jnp.repeat(mask, k, 0); dt = -1.0 / steps

    def move(carry, _):
        x, t = carry; s, sm, sar, cond = model.embed_suffix(obs, x, jnp.broadcast_to(t, b * k))
        full = jnp.concatenate([einops.repeat(mask, "b p -> b s p", s=s.shape[1]), make_attn_mask(sm, sar)], -1)
        (_, y), _ = model.PaliGemma.llm([None, s], mask=full, positions=mask.sum(-1)[:, None] + jnp.cumsum(sm, -1) - 1, kv_cache=cache, adarms_cond=[None, cond])
        return (x + dt * model.action_out_proj(y[:, -model.action_horizon:]), t + dt), None

    (x, _), _ = jax.lax.scan(move, (noise.reshape(b * k, *noise.shape[2:]), jnp.asarray(1.0)), None, length=steps)
    return x.reshape(noise.shape)


_compiled = {}   # one compiled sampler per dataset and model kind, shared by all their checkpoints


class Engine:
    sizes = (4, 16)   # few sizes, each has to be compiled

    def __init__(self, cell, path):
        self.ds, policy, _ = parse(cell); self.d = DS[self.ds]; self.space = Space(self.ds, json.loads((path / "norm.json").read_text())); self.prompts = Prompts(self.ds)
        m = model_config(self.ds, policy).load(weights(path)); m.eval(); graph, self.state = nnx.split(m)
        self.run = _compiled.setdefault((self.ds, policy), jax.jit(lambda state, x, noise: sample(nnx.merge(graph, state), observation(x), noise)))

    def act(self, reqs, k=1):
        """reqs: dicts of images {camera: picture}, state, prompt, seed. Returns [k, h, actions] in robot units for each."""
        size = next(z for z in self.sizes if z >= len(reqs)); r = reqs + [reqs[0]] * (size - len(reqs))
        raw = np.stack([x["state"] for x in r]); s, _ = self.space.encode(raw)
        x = dict(image={c: np.stack([resize(q["images"][c], 224, 224) for q in r]) for c in self.d["cams"].values()}, state=pad(s), **self.prompts([q["prompt"] for q in r], s))
        noise = np.stack([np.random.default_rng(q["seed"]).standard_normal((k, self.d["h"], 32)) for q in r]).astype(np.float32)
        out = np.asarray(self.run(self.state, x, noise)); assert np.isfinite(out).all(), "actions are not numbers"
        return [self.space.decode(out[i], np.broadcast_to(raw[i], (k, raw.shape[1]))) for i in range(len(reqs))]


if __name__ == "__main__": train(sys.argv[1])
