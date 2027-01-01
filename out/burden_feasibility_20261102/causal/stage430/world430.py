"""Made-up codes for the scoring rehearsal of stage 430, on stage 384's 430 made-up people beside stage 406's made-up world; no real data. The older stages' numbers are made with their own programs.
   python world430.py CHECKOUT"""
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

A, r = Path(sys.argv[1]) / "out/burden_feasibility_20261102/adni", np.random.default_rng(430)
signals = np.hstack([M.Z, M.E])


def store(f, units, keep, noise=1.2):
    """A code of `units` numbers that holds the first `keep` of the signals behind the measures."""
    s = signals[:, :keep]
    x = np.stack([s @ r.standard_normal((keep, units)) / keep**.5 + noise * r.standard_normal((M.N, units)) for _ in range(2)]).astype(np.float32)
    f.parent.mkdir(parents=True, exist_ok=True)
    S.save(f.parent, f.stem, {a: x[:, b] for a, b in M.SPLIT.items()}, {a: M.IDS[b] for a, b in M.SPLIT.items()}, {"step": 20000, "run": f.stem})


full, some = signals.shape[1], M.Z.shape[1]
go = lambda O, jobs: B.go(Namespace(jobs=3), jobs)
import read430 as R

MORE = {"b64": .3, "b256": .7, "b1024": 1.0, "cell": .7, "avg": .7, "one": 0.0, "auto": 0.0, "autosmall": .5}  # the part of the finer signals that a made-up code holds
for k, f in {**R.OLD, **R.NEW}.items():
    store(A / f, 512, some + int((full - some) * MORE[k.split("x")[0]]))
for stage, names in (("stage415", {f"{o}e{s}": R.OLD[f"{k}x{s}"] for k, o in R.THERE.items() for s in R.SEEDS}), ("stage420", {f"both_m{s}": R.OLD[f"b256x{s}"] for s in R.SEEDS} | {f"b{s}": R.OLD[f"autosmallx{s}"] for s in R.SEEDS})):
    O = A / stage
    O.mkdir(exist_ok=True)
    B.codes(O, A, names if stage == "stage415" else {k.replace("both_m", "n"): v for k, v in names.items()})
    (O / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    if stage == "stage415":
        go(O, [(B.read, O, [n], R.HOWS, True) for n in names])
        go(O, [(X.bias_one, O, n) for n in names if n[0] != "m"])
    else:
        go(O, [(B.read, O, [n.replace("both_m", "n")], R.HOWS, True) for n in names])
        go(O, [(X.bias_one, O, n.replace("both_m", "n")) for n in names])
        for n in [n for n in names if n[0] == 'b' and n.startswith('both')]:
            (O / f"bias_run/bias/{n.replace('both_m', 'n')}_0_side.npz").rename(O / f"bias_run/bias/{n}_0_side.npz")
N, had = A / "stage430", A / "stage415/curves"
for d in (N / "logs", N / "curves", had):
    d.mkdir(parents=True, exist_ok=True)
last = lambda right: {"step": 20000, "matched": .99, "small": {"training": {"right": .95}, "validation": {"right": right}}}
for s in R.SEEDS:
    (A / "stage420/curves").mkdir(exist_ok=True)
    (A / f"stage420/curves/auto_s{s}.json").write_text(json.dumps({"curve": [last(.4)]}))
    (had / f"s{s}.json").write_text(json.dumps({"curve": [last(.41)], "partner": [last(0)]}))
    for k in R.SETTING.values():
        (N / f"DONE_{k}_s{s}").write_text("made up")
        (N / f"curves/{k}_s{s}.json").write_text(json.dumps({"curve": [last(.3)]}))
print("made")
