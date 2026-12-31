"""pi0.5 that also learns to predict what V-JEPA 2 will see a moment later. Only training changes; the policy that runs is pi0.5 as it was.

pi0.5 cuts a picture into 16 x 16 squares and so does V-JEPA 2. A small head reads pi0.5's last layer at each square and predicts V-JEPA 2's
features of that square `AHEAD` steps later. The head is thrown away after training.

  python -m robots.jepa DATASET WHICH     writes DATA/DATASET/jepa_WHICH.{npy,npz}: V-JEPA 2 (frozen) on every training frame. PyTorch environment."""
import dataclasses, os, sys, time
import numpy as np
from .cells import AHEAD, DATA, DS, EVERY, GAP

MODEL, FRAMES, WIDTH = "facebook/vjepa2-vitl-fpc64-256", 8, 1024
SIZE = int(os.environ.get("JEPA_SIZE", 256)); EYES = os.environ.get("EYES", "vjepa2"); TAG = ("" if EYES == "vjepa2" else EYES) + ("" if SIZE == 256 else str(SIZE))   # larger pictures for reading an arm precisely; positions in V-JEPA 2 are rotary, so it takes them


# ---------- targets ----------
def clip_rows(start, i, gap):
    """The 8 pictures ending at row i, `gap` apart, none from before the demo began."""
    return np.maximum(np.asarray(i)[:, None] - gap * np.arange(FRAMES - 1, -1, -1), np.asarray(start)[:, None])


def dinov2():
    """The comparison for the reader: a strong model of single pictures with the same 16 x 16 squares and the same width, which never sees movement."""
    import torch
    from transformers import AutoModel
    net = AutoModel.from_pretrained("facebook/dinov2-large", dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    def see(x):   # [batch, pictures, 3, 256, 256], normalised: only the last picture counts
        x = torch.nn.functional.interpolate(x[:, -1].float(), (224, 224), mode="bicubic", antialias=True).half(); y = net(x).last_hidden_state[:, 1:]
        assert y.shape[1:] == (256, WIDTH); return y
    return see


def make(ds, which, cam=None, batch=24):
    import torch, torch.nn.functional as F
    from transformers import VJEPA2Model
    from .data import Store
    st = Store(ds, which, "act" if SIZE > 256 else "img"); idx = st.index;   # larger pictures come from the larger copy, where there is one (ALOHA: 480 x 640)
    idx = idx[(idx - st.start[idx]) % EVERY.get(ds, 1) == 0]; first = next(iter(st.img)); cam = cam or first; which += "" if cam == first else "_" + cam; im = st.img[cam]; out = DATA / ds
    net = VJEPA2Model.from_pretrained(MODEL, dtype=torch.float16, attn_implementation="sdpa", crop_size=SIZE).cuda().eval(); cells = (SIZE // 16) ** 2; see = dinov2() if EYES == "dinov2" else None; assert see is None or SIZE == 256
    mean, std = (torch.tensor(v, device="cuda").view(1, 1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225]))
    f = np.lib.format.open_memmap(out / f"jepa{TAG}_{which}.npy", "w+", np.float16, (len(idx), cells, WIDTH)); t = time.time()
    s1 = s2 = 0
    for a in range(0, len(idx), batch):
        r = clip_rows(st.start[idx[a:a + batch]], idx[a:a + batch], GAP[ds]); u, back = np.unique(r, return_inverse=True)
        x = torch.from_numpy(np.asarray(im[u])).cuda().permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, (SIZE, SIZE), mode="bicubic", antialias=True).clamp(0, 1)[torch.from_numpy(back.reshape(r.shape)).cuda()]
        with torch.inference_mode(): x = ((x - mean) / std).half(); y = see(x) if see else net.get_vision_features(x).view(len(r), FRAMES // 2, cells, WIDTH)[:, -1]
        y = y.float()   # the newest two pictures' squares, seen in the light of the six before
        assert torch.isfinite(y).all(); f[a:a + len(r)] = y.cpu().numpy().astype(np.float16)
        s1 = s1 + y.double().mean(1).sum(0); s2 = s2 + (y.double() ** 2).mean(1).sum(0)
    f.flush(); m = (s1 / len(idx)).cpu().numpy(); sd = np.sqrt((s2 / len(idx)).cpu().numpy() - m ** 2)
    np.savez(out / f"jepa{TAG}_{which}_about.npz", rows=idx, mean=m.astype(np.float32), std=sd.astype(np.float32), ahead=AHEAD[ds], gap=GAP[ds])
    print(ds, which, len(idx), "frames", f"{time.time() - t:.0f} s,", f"{(out / f'jepa{TAG}_{which}.npy').stat().st_size / 1e9:.1f} GB")


class Future:
    """For training rows i: V-JEPA's view later on (or, for the control, now), and how much each square changes until then."""
    def __init__(self, store, which=None, now=False):
        p = DATA / store.ds; which = which or ("all" if (p / "jepa_all.npy").exists() and not (p / "jepa_few.npy").exists() else "few")
        z = np.load(p / f"jepa_{which}_about.npz"); assert np.isin(store.index, z["rows"]).all(), "targets are missing for some training frames"
        if which == "all": assert np.isin(Unseen(store).index, z["rows"]).all(), "targets are missing for some video frames"
        self.f = np.load(p / f"jepa_{which}.npy", mmap_mode="r"); self.at = np.full(len(store.ep), -1); self.at[z["rows"]] = np.arange(len(z["rows"]))
        self.mean, self.std, self.end, self.ahead, self.now = z["mean"], z["std"], store.end, AHEAD[store.ds], now
    def look(self, i): return (np.asarray(self.f[self.at[i]], np.float32) - self.mean) / self.std
    def later(self, i): return np.minimum(np.asarray(i) + self.ahead, self.end[i] - 1)   # past the end of a demo: its last picture
    def batch(self, i):
        a, b = self.look(i), self.look(self.later(i)); change = np.linalg.norm(b - a, axis=-1)
        w = 0.5 + 0.5 * change / np.maximum(change.mean(1, keepdims=True), 1e-3)   # half the weight on every square alike, half where things change
        return (a if self.now else b).astype(np.float16), w.astype(np.float32), a.astype(np.float16)


class Unseen:
    """Rows of the training demos the policy gets no arm data for."""
    def __init__(self, store):
        from .data import Store
        self.index = np.setdiff1d(Store(store.ds, "all").index, store.index); assert len(self.index), "no other demos to watch"


# ---------- model ----------
def cosine(p, t):
    import jax.numpy as jnp
    return jnp.sum(p * t, -1) / (jnp.linalg.norm(p, axis=-1) * jnp.linalg.norm(t, axis=-1) + 1e-6)


def model_class():
    import flax.nnx as nnx, jax, jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.models.pi0 import Pi0, make_attn_mask

    class Pi0Jepa(Pi0):
        def __init__(self, config, rngs):
            super().__init__(config, rngs)   # first, so that pi0.5's own new weights (LoRA) start the same as without the head
            w = width(config)
            self.jepa_norm = nnx.LayerNorm(w, rngs=rngs); self.jepa_in = nnx.Linear(w, WIDTH, rngs=rngs); self.jepa_out = nnx.Linear(WIDTH, WIDTH, rngs=rngs)

        def predict(self, prefix_out):
            """V-JEPA features for the first camera's 256 squares, from pi0.5's last layer."""
            x = self.jepa_norm(prefix_out[:, :256].astype(jnp.float32)); return self.jepa_out(nnx.gelu(self.jepa_in(x)))

        def watch(self, rng, observation):
            """The picture and text part alone, as openpi runs it before it samples actions."""
            observation = _model.preprocess_observation(rng, observation, train=True); t, m, a = self.embed_prefix(observation)
            (out, _), _ = self.PaliGemma.llm([t, None], mask=make_attn_mask(m, a), positions=jnp.cumsum(m, 1) - 1); return self.predict(out)

        def losses(self, rng, observation, actions, *, train=False):
            """openpi's Pi0.compute_loss line by line; it also returns the last layer of the picture and text part, which openpi drops."""
            preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
            observation = _model.preprocess_observation(preprocess_rng, observation, train=train); batch = actions.shape[:-2]
            noise = jax.random.normal(noise_rng, actions.shape); time = jax.random.beta(time_rng, 1.5, 1, batch) * 0.999 + 0.001
            t = time[..., None, None]; x_t = t * noise + (1 - t) * actions; u_t = noise - actions
            pt, pm, pa = self.embed_prefix(observation); st, sm, sa, cond = self.embed_suffix(observation, x_t, time)
            mask = jnp.concatenate([pm, sm], 1); attn = make_attn_mask(mask, jnp.concatenate([pa, sa], 0))
            (prefix_out, suffix_out), _ = self.PaliGemma.llm([pt, st], mask=attn, positions=jnp.cumsum(mask, 1) - 1, adarms_cond=[None, cond])
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:]); return jnp.mean(jnp.square(v_t - u_t), -1), prefix_out

    return Pi0Jepa


def width(config):
    from openpi.models import gemma
    return gemma.get_config(config.paligemma_variant).width


def config_with_head(m):
    import flax.nnx as nnx
    from openpi.models.pi0_config import Pi0Config
    cls = model_class()

    @dataclasses.dataclass(frozen=True)
    class Config(Pi0Config):
        def create(self, rng): return cls(self, rngs=nnx.Rngs(rng))
    return Config(**{f.name: getattr(m, f.name) for f in dataclasses.fields(m)})


class Loader:
    """pi05_base's weights; what it does not have (LoRA, the head) starts fresh."""
    def __init__(self, path): self.path = path
    def load(self, params):
        from openpi.models import model as _model
        from openpi.shared import download
        from openpi.training import weight_loaders
        return weight_loaders._merge_params(_model.restore_params(download.maybe_download(self.path), restore_type=np.ndarray), params, missing_regex=".*(lora|jepa).*")


def train_step(cfg, rng, state, observation, actions, future, weight, video=None):
    """openpi's train_step with the prediction loss added. At weight 0 it makes the same update (tests/test_jepa.py)."""
    import flax.nnx as nnx, jax, jax.numpy as jnp, optax
    target, w, now = (x.astype(jnp.float32) for x in future)
    model = nnx.merge(state.model_def, state.params); model.train()

    def loss_fn(model, rng, observation, actions):
        act, prefix_out = model.losses(rng, observation, actions, train=True); act = jnp.mean(act)
        c = cosine(model.predict(prefix_out), target); pred = jnp.mean(w * (1 - c)); moving = w > 1.0
        seen = {}
        if video is not None:   # demos without arm data: only the prediction can teach anything here
            vt, vw, _ = (x.astype(jnp.float32) for x in video[1]); vc = cosine(model.watch(jax.random.fold_in(rng, 1), video[0]), vt); seen = dict(jepa_video=jnp.mean(vw * (1 - vc)))
        return act + weight * (pred + sum(seen.values())), (act, pred, dict(seen, jepa_moving=jnp.sum(c * moving) / jnp.sum(moving)))

    diff = nnx.DiffState(0, cfg.trainable_filter)
    (_, (act, pred, seen)), grads = nnx.value_and_grad(loss_fn, argnums=diff, has_aux=True)(model, jax.random.fold_in(rng, state.step), observation, actions)
    params = state.params.filter(cfg.trainable_filter); updates, opt = state.tx.update(grads, state.opt_state, params)
    nnx.update(model, optax.apply_updates(params, updates)); moving = w > 1.0
    still = jnp.sum(cosine(now, target) * moving) / jnp.sum(moving)   # what "nothing will change" would score on the same squares
    return dataclasses.replace(state, step=state.step + 1, params=nnx.state(model), opt_state=opt), dict(loss=act, grad_norm=optax.global_norm(grads), jepa_loss=pred, jepa_copy=still, **seen)


if __name__ == "__main__": make(*sys.argv[1:4])
