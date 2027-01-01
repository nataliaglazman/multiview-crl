"""Stage 464 on ADNI: made-up codes for the rehearsal of the scoring job, on stage 384's 430 made-up people beside stage 406's made-up world; no real data. Stage 427's and 421's numbers are made with the readers' own programs.
   python world464r.py CHECKOUT ahead|same|behind      which signals the new contrastive codes hold against the autoencoder's: more, the same, fewer"""
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import read406 as X
import read420 as B
import read464 as R
import score305 as S
import world384r as M

A, which, r = Path(sys.argv[1]) / "out/burden_feasibility_20261102/adni", sys.argv[2], np.random.default_rng(464)
signals = np.hstack([M.Z, M.E])
full, some = signals.shape[1], M.Z.shape[1]
keep = {"g": {"ahead": full, "same": some, "behind": some // 2}[which], "b": some, "n": some, "c": some // 2, "a": some // 2}


def made(k):
    s = signals[:, : keep[k]]
    return np.stack([s @ r.standard_normal((s.shape[1], 512)) / s.shape[1] ** .5 + 1.2 * r.standard_normal((M.N, 512)) for _ in range(2)]).astype(np.float32)


for f in R.FILES.values():
    x, f = made("g"), A / f
    f.parent.mkdir(parents=True, exist_ok=True)
    f.unlink(missing_ok=True)  # a link into stage 406's world must not be written through
    S.save(f.parent, f.stem, {a: x[:, b] for a, b in M.SPLIT.items()}, {a: M.IDS[b] for a, b in M.SPLIT.items()}, {"step": 20000, "run": f.stem})
O = A / "stage427"
(O / "bias_run/bias").mkdir(parents=True, exist_ok=True)
B.codes(O, A, {})
for n in R.THERE:
    B.put(O / f"{n}.npz", code=made(n[0]))
go = lambda jobs: B.go(Namespace(jobs=3), jobs)
go([(B.read, O, [n], R.HOWS, True) for n in R.THERE])
go([(X.bias_one, O, n) for n in R.THERE])
old = A / "stage421/bias_run/bias"
old.mkdir(parents=True, exist_ok=True)
for n in R.THERE:
    if n[0] != "b":
        (O / f"bias_run/bias/{n}_0_side.npz").rename(old / f"{n}_0_side.npz")
for s in R.SEEDS:
    (A / f"stage464/DONE_s{s}").write_text("made up")
print("made")
