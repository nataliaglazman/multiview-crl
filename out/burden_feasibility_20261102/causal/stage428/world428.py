"""Made-up codes for the scoring rehearsals of stages 427 and 428, on stage 384's 430 made-up people beside stage 406's made-up world; no real data. The older stages' numbers are made with their own programs.
   python world428.py CHECKOUT 427|428"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import read406 as X
import read415 as P
import read420 as B
import score305 as S
import world384r as M

A, which, r = Path(sys.argv[1]) / "out/burden_feasibility_20261102/adni", sys.argv[2], np.random.default_rng(int(sys.argv[2]))
signals = np.hstack([M.Z, M.E])


def store(f, units, keep, noise=1.2):
    """A code of `units` numbers that holds the first `keep` of the signals behind the measures."""
    s = signals[:, :keep]
    x = np.stack([s @ r.standard_normal((keep, units)) / keep**.5 + noise * r.standard_normal((M.N, units)) for _ in range(2)]).astype(np.float32)
    f.parent.mkdir(parents=True, exist_ok=True)
    S.save(f.parent, f.stem, {a: x[:, b] for a, b in M.SPLIT.items()}, {a: M.IDS[b] for a, b in M.SPLIT.items()}, {"step": 20000, "run": f.stem})


full, some = signals.shape[1], M.Z.shape[1]
go = lambda O, jobs: B.go(Namespace(jobs=3), jobs)
if which == "427":
    import read421 as T
    import read427 as R

    for f in T.FILES.values():
        store(A / f, 512, full)
    for f in R.FILES.values():
        store(A / f, 512, some)
    O = A / "stage421"
    (O / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    B.codes(O, A, T.FILES)
    for n, f in T.THERE.items():
        with np.load(A / f) as d:
            B.put(O / f"{n}.npz", code=d["code"])
    go(O, [(B.read, O, [n], R.HOWS, True) for n in R.THERE])
    go(O, [(X.bias_one, O, n) for n in R.THERE])
    N = A / "stage427"
    (N / "logs").mkdir(parents=True, exist_ok=True)
    for s in R.SEEDS:
        (N / f"DONE_s{s}").write_text("made up")
else:
    import read428 as R

    for k, f in {**R.OLD, **R.NEW}.items():
        c = R.size_of(k)
        store(A / f, c, full if k[0] == "n" and c > 256 else some, 1.2 * (c / 512) ** .5)
    for stage, names in (("stage415", {f"{o}e{s}": R.OLD[f"{k}512x{s}"] for k, o in (("n", "m"), ("s", "s"), ("q", "q")) for s in R.SEEDS}), ("stage420", {f"both_m{s}": R.OLD[f"n512x{s}"] for s in R.SEEDS})):
        O = A / stage
        O.mkdir(exist_ok=True)
        B.codes(O, A, names if stage == "stage415" else {k.replace("both_m", "n"): v for k, v in names.items()})
        (O / "bias_run/bias").mkdir(parents=True, exist_ok=True)
        if stage == "stage415":
            go(O, [(B.read, O, [n], R.HOWS, True) for n in names])
            go(O, [(X.bias_one, O, n) for n in names if n[0] != "m"])
        else:
            go(O, [(B.read, O, [n.replace("both_m", "n")], R.HOWS[:1], True) for n in names])
            go(O, [(X.bias_one, O, n.replace("both_m", "n")) for n in names])
            for n in names:
                (O / f"bias_run/bias/{n.replace('both_m', 'n')}_0_side.npz").rename(O / f"bias_run/bias/{n}_0_side.npz")
    N = A / "stage428"
    for d in ("logs", "curves"):
        (N / d).mkdir(parents=True, exist_ok=True)
    for k in ("one", "small"):
        for c in (64, 128, 256, 1024):
            for s in R.SEEDS:
                (N / f"DONE_{k}_c{c}_s{s}").write_text("made up")
                (N / f"curves/{k}_c{c}_s{s}.json").write_text(json.dumps({"curve": [{"step": 0, "heldout_loss": 2.5 + s / 100}]}))
print("made")
