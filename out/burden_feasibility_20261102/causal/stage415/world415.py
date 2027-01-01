"""Stage 415's rehearsal of the comparison on stage 384's 430 made-up people. In this world the codes with small matches hold signals (E) that the others lack; no real data.   python world415.py CHECKOUT"""
import json
import sys
from pathlib import Path

import numpy as np
import read415 as T
import score305 as S
import world384r as M

A, r = Path(sys.argv[1]) / "out/burden_feasibility_20261102/adni", np.random.default_rng(15)
made = lambda s: np.stack([s @ r.standard_normal((s.shape[1], 512)) / s.shape[1] ** .5 + 1.5 * r.standard_normal((M.N, 512)) for _ in range(2)]).astype(np.float32)
for name, f in T.FILES.items():
    x, path = made(np.hstack([M.Z, M.E]) if name[0] == "m" else M.Z), A / f
    path.parent.mkdir(parents=True, exist_ok=True)
    S.save(path.parent, path.stem, {a: x[:, b] for a, b in M.SPLIT.items()}, {a: M.IDS[b] for a, b in M.SPLIT.items()}, {"step": int(f[-9:-4]), "run": path.stem})
(A / "stage415/logs").mkdir(exist_ok=True)
for s in T.SEEDS:
    (A / f"stage415/DONE_s{s}").write_text("made up")
