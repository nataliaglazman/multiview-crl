"""Stage 421's rehearsal of the comparison on stage 384's 430 made-up people, beside stage 406's made-up world; no real data. The new codes hold signals (E) that the others lack.   python world421.py CHECKOUT"""
import sys
from pathlib import Path

import numpy as np
import read406 as X
import read421 as T
import score305 as S
import world384r as M

A, r = Path(sys.argv[1]) / "out/burden_feasibility_20261102/adni", np.random.default_rng(21)
for f in T.FILES.values():
    s, path = np.hstack([M.Z, M.E]), A / f
    x = np.stack([s @ r.standard_normal((s.shape[1], 512)) / s.shape[1] ** .5 + 1.2 * r.standard_normal((M.N, 512)) for _ in range(2)]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    S.save(path.parent, path.stem, {a: x[:, b] for a, b in M.SPLIT.items()}, {a: M.IDS[b] for a, b in M.SPLIT.items()}, {"step": 20000, "run": path.stem})
(A / "stage421/logs").mkdir(exist_ok=True)
for s in T.SEEDS:
    (A / f"stage421/DONE_s{s}").write_text("made up")
print(sorted(p.name for p in (A / "stage406").iterdir())[:40])
print([(A / f"stage406/parts/code_{k}e{s}.npz").exists() for k in "ca" for s in X.SEEDS], (A / "stage406/bias_run/bias/code_c42_0_side.npz").exists())
