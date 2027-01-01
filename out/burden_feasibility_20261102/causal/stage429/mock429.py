"""The whole reading on fake codes and fake labels (no real data): does every step run, and does a planted extra come out?   python mock429.py FOLDER"""
import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import extra429 as X

O = Path(sys.argv[1]); O.mkdir(parents=True, exist_ok=True)
X.UNSEEN = N = 130   # fewer people: quicker
z, y = X.world(5, "more", n=N, units=48)
z2, _ = X.world(6, "equal", n=N, units=48)
z |= {f"c{s}": z2[f"q{s}"] for s in X.SEEDS} | {f"e{s}": z2[f"r{s}"] for s in X.SEEDS}
full = {k: np.concatenate([np.random.default_rng(1).standard_normal((2, X.N_TRAIN, 48)), v], 1) for k, v in z.items()}
X.load = lambda A: (full, None)
def tables(a, ids):
    r = np.random.default_rng(3); w, rows = X.draws(90, 9, 100), np.sort(r.permutation(N)[:90])
    weigh = np.zeros((60, 3)); weigh[:, 0] = 1 / 60; weigh[20:, 1] = 1 / 40; weigh[:20, 2] = 1 / 20
    t = {"253": (rows, y[rows], None, w, weigh, 2)}; every = X.draws(N, 2, 100); names = []
    for i, n in enumerate((60, 110)):
        at = np.sort(r.permutation(N)[:n]); cov = np.eye(4)[r.integers(4, size=n)][:, 1:]
        t[f"clinical {i + 1}"] = (at, y[at][:, i * 10:i * 10 + 15], cov, every[:, at], None, 2)
        names += [{"name": f"label{i}_{j}", "family": "x", "people": n} for j in range(15)]
    return t, names
X.tables_of = tables
(O / "gate.json").write_text(json.dumps({"passes": True, "rows": {"x": {"now": 0, "saved": 0}}})); (O / "madeup.txt").write_text("MADEUP PASSES\n")
a = SimpleNamespace(o=O, adni=".", jobs=2)
X.read(a); X.result(a)
