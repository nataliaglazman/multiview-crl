"""Rehearsal: made-up people and codes in the place of the real ones. A code holds the seven measures' common patterns loudly in both scans and their own parts faintly and mostly in one scan, so the trip should take the own parts.
  python trial489.py FOLDER"""
import json
import sys
from pathlib import Path

import numpy as np

O, r = Path(sys.argv[1]), np.random.default_rng(1489)
for d in ("local", "results", "parts", "logs", "tmp"):
    (O / d).mkdir(parents=True, exist_ok=True)
n, held = 982, np.zeros(982, bool)
held[r.permutation(n)[:272]] = True
common, own = r.normal(size=(n, 6)), r.normal(size=(n, 253))
y = common @ r.normal(size=(6, 253)) * .35 + own
np.savez(O / "trial_people.npz", y=y, held=held)
import steps489 as F1  # noqa: E402
import look471  # noqa: E402,F401
import all371 as X  # noqa: E402
import graph331 as G  # noqa: E402

at = [list(X.NAMES).index(x) for x in G.NODES.values()]
turn, more = np.linalg.qr(r.normal(size=(512, 512)))[0], r.normal(size=(n, 200))
taken = {}
for kind, faint in (("one", .25), ("detail", .9)):
    for s in F1.SEEDS:
        code = []
        for v in range(2):
            only = r.normal(size=(n, 200))
            parts = np.hstack([common * 3, own[:, at] * faint * (1 if v == 0 else .5), more * .8, only * (.5 if kind == "one" else .9)])
            code.append((np.hstack([parts, .3 * r.normal(size=(n, 512 - parts.shape[1]))]) @ turn + .1 * r.normal(size=(n, 512))).astype(np.float32))
        base = [c[~held][:700] for c in code]
        clean = []
        for v, view in enumerate(("t1", "flair")):
            push = r.normal(size=(5, 512)) * 2
            copies = np.stack([base[v][:500] + (r.normal(size=(500, 5)) @ push).astype(np.float32) + .02 * r.normal(size=(500, 512)).astype(np.float32) for _ in range(3)], 1)
            np.savez(O / f"local/raw_{kind}_{s}_{view}.npz", base=base[v], copies=copies)
            import styleout418 as Y

            b = base[v].astype(np.float64)
            mean, sd = b.mean(0), b.std(0) + 1e-12
            d, e, _ = Y.style_directions((b - mean) / sd, (copies - mean) / sd)
            z = (code[v] - mean) / sd
            clean.append((z - (z @ d) @ e).astype(np.float32))
            taken.setdefault(f"{kind}_{s}", []).append([d.shape[1], 0.0])
        np.savez(O / f"local/{kind}_{s}.npz", clean=np.stack(code))
        np.savez(O / f"local/{kind}x_{s}.npz", clean=np.stack(clean))
(O / "results/taken_out.json").write_text(json.dumps(taken))
print("MADE-UP PEOPLE READY", taken["one_42"], taken["detail_42"])
