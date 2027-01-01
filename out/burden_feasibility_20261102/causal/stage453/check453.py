"""Stage 453: part C's ridge and its finding of a person against plain second versions (scikit-learn, loops), on random numbers."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import read453 as R

r = np.random.default_rng(0)
x = r.standard_normal((300, 400)) @ np.diag(r.uniform(.1, 5, 400)) + 3
y = np.column_stack([x[:, :5].sum(1) + r.standard_normal(300), r.standard_normal(300), x[:, 9] * .1])
fit, out = np.arange(240), np.arange(240, 300)
model = lambda p: make_pipeline(StandardScaler(), Ridge(alpha=p))
folds, slow = np.array_split(np.random.default_rng(453).permutation(240), 5), np.zeros((60, 3))
for j in range(3):
    e = [sum(((model(p).fit(x[np.delete(fit, b)], y[np.delete(fit, b), j]).predict(x[fit[b]]) - y[fit[b], j]) ** 2).sum() for b in folds) for p in R.PENALTIES]
    slow[:, j] = model(R.PENALTIES[int(np.argmin(e))]).fit(x[fit], y[fit, j]).predict(x[out])
print("ridge, largest distance", np.abs(R.ridge(x, y, fit, out) - slow).max())
a = r.standard_normal((90, 8)); b = a + r.standard_normal((90, 8))
z = lambda v: (v - v.mean(0)) / v.std(0)
za, zb = z(a), z(b); w = np.hstack([za, zb]); hits = []
for i in range(90):
    others = sorted((j for j in range(90) if j != i), key=lambda j: np.linalg.norm(w[i] - w[j]))[:31]
    cos = lambda j: za[i] @ zb[j] / np.linalg.norm(za[i]) / np.linalg.norm(zb[j])
    hits.append(float(all(cos(i) > cos(j) for j in others)))
print("finding, people who differ", int((R.found(a, b, R.nearest(np.stack([a, b]))) != hits).sum()), "of 90; found", np.mean(hits))
