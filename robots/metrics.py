"""Recorded error of a policy: how far its predicted actions are from a held-out demo's."""
import numpy as np


def errors(pred, true, ok, scale, run, delta_free=None):
    """pred [n, k, h, a] (k samples per frame), true [n, h, a], ok [n, h] real steps, scale [a], run steps executed per look.
    nrmse (the main number): root mean squared error of one sample over the h-step window, each action number in units of its own
    spread over the training demos. The rest are the alternatives fixed in NOTEBOOK.md before training."""
    e = (pred - true[:, None]) / scale; m = ok[:, None, :, None]; n = ok.sum() * true.shape[-1]
    rms = lambda x, w, c: float(np.sqrt((x ** 2 * w).sum() / c))
    first = rms(e[:, :1, :run], m[:, :, :run], ok[:, :run].sum() * true.shape[-1])
    mean = (pred.mean(1) - true) / scale; per = (e ** 2 * m).sum((2, 3)) / (ok.sum(1)[:, None] * true.shape[-1])
    return dict(nrmse=rms(e[:, :1], m, n), nmae=float((np.abs(e[:, :1]) * m).sum() / n), nrmse_run=first, nrmse_first=float(np.sqrt((e[:, 0, 0] ** 2).mean())),
                nrmse_mean=rms(mean, ok[..., None], n), nrmse_best=float(np.sqrt((per.min(1) * ok.sum(1)).sum() / ok.sum())),
                spread=float(np.sqrt((((pred - pred.mean(1, keepdims=True)) / scale) ** 2 * m).sum() / n / pred.shape[1])))


def wilson(k, n, z=1.96):
    if not n: return (0.0, 1.0)
    p = k / n; c = p + z * z / (2 * n); r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); d = 1 + z * z / n
    return max(0.0, (c - r) / d), min(1.0, (c + r) / d)
