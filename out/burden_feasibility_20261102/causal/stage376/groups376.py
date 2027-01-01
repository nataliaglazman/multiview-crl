"""Stage 376: the 20 new made-up groups (amendment to check 3). The world of score376.madeup_cmd with new seeds, one run each.
   python groups376.py one W OUT.npz      python groups376.py join DIR OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np

import fair344 as O
import score376 as X
import ways323 as M

if sys.argv[1] == "one":
    w = int(sys.argv[2])
    r, n, new, q, u = np.random.default_rng([3763, w]), 982, 272, 28, 512
    held = np.arange(n) >= n - new
    z, extra = r.standard_normal((n, 40)), r.standard_normal((n, 8))
    y = z @ r.standard_normal((40, q)) / 40**0.5 + extra @ r.standard_normal((8, q)) / 8**0.5 + 0.3 * r.standard_normal((n, q))
    block = lambda s, noise: s @ r.standard_normal((s.shape[1], u)) / s.shape[1] ** 0.5 + noise * r.standard_normal((n, u))
    base, noise, signal = block(z, 1.0), r.standard_normal((n, u)), block(extra, 1.0)
    names = [f"new{w}_{j}" for j in range(q)]
    f = lambda *x: M.estimate(np.hstack(x), y, names, held, 3762)[2][M.WAYS.index(M.GENTLE)].mean(-1)
    alone = f(base)
    np.savez(sys.argv[3], noise=O.ends(alone - f(base, noise)), signal=O.ends(alone - f(base, signal)))
    print("GROUP", w, "done", flush=True)
else:
    got = [np.load(Path(sys.argv[2]) / f"g{w}.npz") for w in range(1, 21)]
    out = {k: [[float(x) for x in g[k]] for g in got] for k in ("noise", "signal")}
    Path(sys.argv[3]).write_text(json.dumps(out))
    print("noise", " ".join(f"{v[0]:+.4f}" for v in out["noise"]), "mean %+.4f" % np.mean([v[0] for v in out["noise"]]), "meet the rule:", sum(X.word(v) == "less bias" for v in out["noise"]))
    print("signal", " ".join(f"{v[0]:+.4f}" for v in out["signal"]), "meet the rule:", sum(X.word(v) == "less bias" for v in out["signal"]))
    print("GROUPS PASS" if X.groups_ok(out) else "GROUPS FAIL")
