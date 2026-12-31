"""How strong should the prediction loss be? Compares the two gradients on pi0.5's picture and text weights at an ordinary fine-tune's checkpoint.

  python -m robots.balance CELL STEP     e.g. aloha-lora-few 1000. Trains only the head for 200 steps first, so that its gradient is not a beginner's."""
import json, sys
from .pi import *   # noqa: F403  the same data, units and weights as training
from . import jepa, pi


def main(cell, step, warm=200, looks=24, n=16):
    import optax
    from openpi.shared import nnx_utils
    ds, _, count = parse(cell); path = RUNS / "ckpt" / cell / step; m = jepa.config_with_head(model_config(ds, "jepa"))
    store = Store(ds, count); space = Space(ds, json.loads((path / "norm.json").read_text())); data = batches(store, space, n, 7, jepa.Future(store))
    graph, shapes = nnx.split(nnx.eval_shape(m.create, jax.random.key(0))); have = traverse_util.flatten_dict(weights(path)); pi._base.clear(); free = m.get_freeze_filter(); flat = {}
    for n, (k, v) in enumerate(dict(shapes.flat_state()).items()):   # frozen weights in 16 bits as in training; the head, which the checkpoint has not, starts at random
        if k in have: flat[k] = v.replace(have.pop(k) if free(k, v) else have.pop(k).astype(jnp.float32)); continue
        assert str(k[0]).startswith("jepa"), k; z = v.value.shape
        flat[k] = v.replace(jax.random.normal(jax.random.key(n), z) / z[0] ** 0.5 if k[-1] == "kernel" else jnp.full(z, float(k[-1] == "scale")))
    assert not have, list(have)[:3]; state = nnx.State.from_flat_path(flat); del flat
    head = nnx_utils.PathRegex("jepa.*"); body = nnx.All(nnx.Param, nnx.Not(m.get_freeze_filter()), nnx.Not(head), nnx.Not(nnx_utils.PathRegex(".*(_1|action|time_mlp).*")))
    hs, bs, rest = nnx.split_state(state, head, body, ...) if hasattr(nnx, "split_state") else state.split(head, body, ...); tx = optax.adam(1e-3); opt = tx.init(hs)

    def losses(hs, bs, rest, rng, x, a, f):
        net = nnx.merge(graph, hs, bs, rest); net.train(); act, out = net.losses(rng, observation(x), a, train=True); t, w, _ = (v.astype(jnp.float32) for v in f)
        return jnp.mean(act), jnp.mean(w * (1 - jepa.cosine(net.predict(out), t)))

    @jax.jit
    def teach(hs, opt, bs, rest, rng, x, a, f):   # the model is passed in: as a constant it would be copied into the compiled program
        l, g = jax.value_and_grad(lambda h: losses(h, bs, rest, rng, x, a, f)[1])(hs); u, opt = tx.update(g, opt, hs); return optax.apply_updates(hs, u), opt, l

    @jax.jit
    def norms(hs, bs, rest, rng, x, a, f):
        _, back = jax.vjp(lambda b: losses(hs, b, rest, rng, x, a, f), bs); one = jnp.ones(()); return tuple(optax.global_norm(back(c)[0]) for c in ((one, 0 * one), (0 * one, one)))

    for i in range(warm):
        hs, opt, l = teach(hs, opt, bs, rest, jax.random.key(i), *next(data))
        if i % 50 == 0 or i == warm - 1: print("head only", i, round(float(l), 4), flush=True)
    r = np.array([[float(v) for v in norms(hs, bs, rest, jax.random.key(1000 + i), *next(data))] for i in range(looks)]); a, p = np.median(r, 0)
    print(json.dumps(dict(cell=cell, step=step, action_gradient=round(a, 5), prediction_gradient=round(p, 5), equal_at_weight=float(f"{a / p:.2g}"))))


if __name__ == "__main__": main(*sys.argv[1:3])
