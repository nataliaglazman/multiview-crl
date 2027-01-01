"""RULES_1MM.md's test before any ADNI scan is read: (1) detail192.detail with 2 mm settings is local418.seven; (2) plain is K.patterns; (3) a thin folded sheet, 2 to 3 mm thick, at 1 mm and at 2 mm voxels: how well does each read the thickness?"""
import json
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

import detail192 as X
import local418 as D
import look418 as K

rng = np.random.default_rng(1)
e, n = 48, 40
g = np.indices((e,) * 3) - 23.5
mask = ((g[0] / 17) ** 2 + (g[1] / 20) ** 2 + (g[2] / 15) ** 2) < 1
x = np.stack([(gaussian_filter(rng.standard_normal((e,) * 3), 1) * 4 + 3) * mask for _ in range(n)]).astype(np.float16)
K.N_FIT = 30
(at, y), = K.flat([x])
a, b = D.seven(at, y, x.shape[1:], own=False), X.detail(x, (.7, 1.4, 2.8), 2.5, 2, 8)
p, q = K.patterns(y)["numbers"].double().numpy()[:, :20], X.plain(x)[:, :20]
gap = float(np.abs(a - b).max()), float(np.abs(np.abs(p) - np.abs(q)).max() / np.abs(p).max())
print("same as local418.seven, largest gap; same as K.patterns:", gap, flush=True)
assert a.shape == b.shape and gap[0] < 1e-3 and gap[1] < 1e-4


def volume(r, thick):
    """A folded sheet of brightness 1 in a cube of 48 mm of brightness .5, drawn at .5 mm; its place, folds and brightness are random. -> 1 mm and 2 mm voxels, each with noise."""
    m = 96
    u = np.arange(m) * .5
    f = 24 + r.uniform(-4, 4) + sum(r.uniform(1, 3) * np.sin(2 * np.pi * (r.normal(0, .035) * u[:, None] + r.normal(0, .035) * u[None]) + r.uniform(0, 6.3)) for _ in range(4))
    d = np.abs(u[None, None] - f[:, :, None]) / np.sqrt(1 + np.gradient(f, .5, axis=0) ** 2 + np.gradient(f, .5, axis=1) ** 2)[:, :, None]
    v = .5 + r.normal(.5, .05) * np.clip((thick / 2 - d) / .5 + .5, 0, 1)
    down = lambda k: v.reshape(m // k, k, m // k, k, m // k, k).mean((1, 3, 5))
    one = down(2) + r.normal(0, .06, (48,) * 3)
    return one.astype(np.float16), one.reshape(24, 2, 24, 2, 24, 2).mean((1, 3, 5)).astype(np.float16)   # the 2 mm scan is the 1 mm scan averaged, as in the study's scans


def read(z, t, fit):
    from sklearn.linear_model import RidgeCV
    z = z / z[:fit].std()
    guess = RidgeCV(np.logspace(-3, 6, 28)).fit(z[:fit], t[:fit]).predict(z[fit:])
    return float(1 - ((guess - t[fit:]) ** 2).mean() / t[fit:].var())


out = {}
for seed in (1, 2, 3):
    r = np.random.default_rng(seed)
    t = r.uniform(2, 3, 900)
    both = [volume(np.random.default_rng([seed, i]), t[i]) for i in range(len(t))]
    K.N_FIT = 600
    one, two = (np.stack([b[i] for b in both]) for i in (0, 1))
    k = lambda y: K.patterns(y)["numbers"].double().numpy()[:, :128]
    out[seed] = {"local detail, 1 mm": read(k(X.detail(one)), t, 600), "local detail, 2 mm": read(k(X.detail(two, (.7, 1.4, 2.8), 2.5, 2)), t, 600), "plain, 1 mm": read(X.plain(one)[:, :128], t, 600), "plain, 2 mm": read(X.plain(two)[:, :128], t, 600)}
    print(seed, {a: round(b, 3) for a, b in out[seed].items()}, flush=True)
print("mean:", {a: round(float(np.mean([v[a] for v in out.values()])), 3) for a in out[1]})
