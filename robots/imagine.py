"""What does the model expect to see next? Runs the prediction head on demos it was not trained on.

  python -m robots.imagine CELL STEP [demos]     needs targets for the held-out demos (run.sh targets DATASET hold)
Writes RUNS/imagine/CELL/STEP.json (scores) and STEP.npz: for every frame the row, and in the first three demos the predicted, real and present
features in 3 colours, and the training picture whose V-JEPA features are closest to the prediction."""
import json, sys
from .pi import *   # noqa: F403
from . import jepa, pi


def main(cell, step, demos=6, n=16):
    ds, _, count = parse(cell); path = RUNS / "ckpt" / cell / step; m = jepa.config_with_head(model_config(ds, "jepa"))
    model = m.load(weights(path, head=True)); model.eval(); graph, state = nnx.split(model); del model
    space = Space(ds, json.loads((path / "norm.json").read_text())); st, tr = Store(ds, "hold"), Store(ds, count); fut, known = jepa.Future(st, "hold"), jepa.Future(tr)
    fut.mean, fut.std = known.mean, known.std; prompts = Prompts(ds)

    @jax.jit
    def look(state, x):
        net = nnx.merge(graph, state); o = pi._model.preprocess_observation(None, observation(x), train=False); t, mask, ar = net.embed_prefix(o)
        (out, _), _ = net.PaliGemma.llm([t, None], mask=make_attn_mask(mask, ar), positions=jnp.cumsum(mask, 1) - 1); return net.predict(out)

    eps = np.unique(st.ep[st.index])[:demos]; rows = np.concatenate([np.flatnonzero(st.ep == e)[::2] for e in eps]); pred = []
    for a in range(0, len(rows), n):
        i = rows[a:a + n]; k = np.r_[i, np.repeat(i[:1], n - len(i))]; s, _ = space.encode(st.state[k])
        pred.append(np.asarray(look(state, dict(image=st.pictures(k), state=pad(s), **prompts([st.prompt(j) for j in k], s))))[:len(i)])
    pred = np.concatenate(pred); real, w, now = (v.astype(np.float32) for v in fut.batch(rows)); cos = lambda a, b: (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-6)
    mv = w > 1; r = dict(cell=cell, step=int(step), frames=len(rows), moving_predicted=float(cos(pred, real)[mv].mean()), moving_if_nothing_changes=float(cos(now, real)[mv].mean()),
                         all_predicted=float(cos(pred, real).mean()), all_if_nothing_changes=float(cos(now, real).mean()))
    unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)   # closest training picture: squares compared place by place, moving ones only
    some = tr.index[::4]; bank = unit(known.look(some)).astype(np.float32); first = np.isin(st.ep[rows], eps[:3]); near = []
    for p, q in zip(unit(pred[first]), mv[first]): near.append(some[np.argmax(np.einsum("nsd,sd->n", bank[:, q], p[q]))])
    _, _, v = np.linalg.svd(real.reshape(-1, real.shape[-1])[::37] - 0, full_matrices=False); three = lambda f: (f[first] @ v[:3].T).astype(np.float16)
    out = RUNS / "imagine" / cell; out.mkdir(parents=True, exist_ok=True); (out / f"{step}.json").write_text(json.dumps(r)); print(json.dumps(r))
    np.savez_compressed(out / f"{step}.npz", rows=rows[first], later=fut.later(rows[first]), nearest=np.array(near), predicted=three(pred), real=three(real), now=three(now), moving=mv[first])


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
