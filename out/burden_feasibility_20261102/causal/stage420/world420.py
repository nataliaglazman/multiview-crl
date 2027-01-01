"""Stage 420's rehearsal without a graphics card, on stage 384's 430 made-up people; no real data.   python world420.py CHECKOUT [flat]
In this world stage 415's codes hold signals (E) that one match lacks; own-scan answers hold E too (flat: not) and parts that only their own scan shows; the autoencoders lack E and hold own parts. The
neutral features show everything of their own scan. The changed scans leave more of a trace in the codes with own parts."""
import json
import sys
from pathlib import Path

import numpy as np
import read406 as X
import read415 as P
import read420 as T
import score305 as S
import world384r as M

root, flat = Path(sys.argv[1]) / "out/burden_feasibility_20261102/adni", len(sys.argv) > 2
r = np.random.default_rng(20)
OWN = [r.standard_normal((M.N, 24)) for _ in range(2)]
mix = lambda s, w, noise: s @ r.standard_normal((s.shape[1], w)) / s.shape[1] ** .5 + noise * r.standard_normal((M.N, w))
holds = {"m": lambda v: [M.Z, M.E], "s": lambda v: [M.Z], "q": lambda v: [M.Z, OWN[v]], "a": lambda v: [M.Z, *([] if flat else [M.E]), OWN[v]], "b": lambda v: [M.Z, OWN[v]], "u": lambda v: [M.Z[:, :6], OWN[v]]}
truth = {"moved": r.uniform(-1, 1, (2, M.N, 6)), "curve": r.uniform(-.3, .3, (2, M.N))}
style, trace = {}, {"m": .15, "s": .2, "q": .6, "a": .6, "b": .6, "u": .6}
for k in T.WORDS:
    for s in T.SEEDS:
        x = np.stack([mix(np.hstack(holds[k](v)), 512, 1.0) for v in range(2)]).astype(np.float32)
        step = lambda t, size: x + size * np.stack([(t[v].reshape(M.N, -1) / t[v].std()) @ r.standard_normal((t[v].reshape(M.N, -1).shape[1], 512)) for v in range(2)]).astype(np.float32)
        style[f"{k}{s}"] = {"clean": x, "moved": step(truth["moved"], trace[k]), "curve": step(truth["curve"], trace[k])}
        if k != "u":
            path = root / (T.OLD | T.NEW)[f"{k}{s}"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.unlink(missing_ok=True)
            S.save(path.parent, path.stem, {a: x[:, b] for a, b in M.SPLIT.items()}, {a: M.IDS[b] for a, b in M.SPLIT.items()}, {"step": 20000, "run": path.stem})
O = root / "stage420"
for d in ("style", "logs"):
    (O / d).mkdir(parents=True, exist_ok=True)
np.savez(O / "style/truth.npz", **truth)
for k, x in style.items():
    np.savez(O / f"style/{k}.npz", **x)
(O / "logs/style.log").write_text("STYLE COMPLETE\n")
# neutral features of each scan
rows = M.ROWS
import read384 as Q  # noqa: E402

folds = Q.people_of(root / "stage384", "all").folds
for name, noise in (("Sf", 2.0), ("Uf", 6.0)):
    out = {}
    for v in range(2):
        x = mix(np.hstack([M.Z, M.E, OWN[v]]), 3000, noise)[rows]
        out[f"all_{v}"] = np.stack([(lambda z: z @ z.T)((x - x[f].mean(0)) / x[f].std(0)) for f, _ in folds])
        out[f"all_{v}_columns"] = np.full(5, 512.0)
    path = root / f"stage384/local/gram_{name}.npz"
    path.unlink(missing_ok=True)
    np.savez(path, **out)
# what stage 415 left on the cluster: one reading and nine tests of bias
old = root / "stage415"
for d in ("parts", "bias_run/bias"):
    (old / d).mkdir(parents=True, exist_ok=True)
np.save(old / "ids.npy", M.IDS)
X.people(old, root)
P.BIASED[:] = [f"{k}e{s}" for k in "msq" for s in T.SEEDS]
for k in "msq":
    for s in T.SEEDS:
        np.savez(old / f"{k}e{s}.npz", code=style[f"{k}{s}"]["clean"])
        P.part(old, f"{k}e{s}")
        X.bias_one(old, f"{k}e{s}")
