"""The whole reading of one network on made-up codes with the real table of measures: does it run, how long does it take?"""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import align474 as M
import look471 as L
p = L.people()
r = np.random.default_rng(3); n = len(p.held)
y = (p.y - p.y.mean(0)) / p.y.std(0)
c = np.hstack([y @ r.normal(size=(253, 60)) / 16, r.normal(size=(n, 60))])
q = lambda m: np.linalg.qr(r.normal(size=(512, m)))[0].T
W = q(120)
code = np.stack([(c + .5 * r.normal(size=c.shape)) * np.exp(-np.arange(120) / 40) @ W + r.normal(size=(n, 80)) * .5 @ q(80) + .02 * r.normal(size=(n, 512)) for _ in range(2)]).astype(np.float32)
folder = pathlib.Path(sys.argv[1]); folder.mkdir(exist_ok=True)
t = time.time(); M.one("small", 42, p, code=code, folder=folder); print("other network", round(time.time() - t), "s", flush=True)
t = time.time(); M.one("big", 42, p, code=code, folder=folder, just=[("untouched", 0), ("trip", .5), ("trip", 1), ("loud", 4), ("agree", 64), ("strong", 64), ("random", 64), ("naive", 1)]); print("big, eight points", round(time.time() - t), "s", flush=True)
import read420 as A
g, w = A.P.groups_of(); w = w[:253, g.index(A.MAIN)]
z = np.load(folder / "big_42.npz")
for k in z.files:
    if k.endswith("agree"): print(k, np.round([np.mean([1 - z[k][i, v, 0].sum() / z[k][i, v, 1].sum() for v in range(2)]) for i in range(2)], 3))
    elif "|" in k and z[k].shape[-1] == 253: print(k, round(float(1 - z[k][0] @ w), 4))
    elif "lam" in k: print(k, np.median(z[k], 0))
