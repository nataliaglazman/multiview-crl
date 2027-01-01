"""Made-up codes for the scoring rehearsal of stage 443, on stage 384's 430 made-up people beside stage 406's made-up world; no real data. Stage 421's numbers are made with its own programs.
   python world443.py CHECKOUT true|false      true: only small matches with more than 256 numbers hold every signal; false: every code holds the same signals"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import read406 as X
import read420 as B
import read443 as R
import score305 as S
import world384r as M

A, which, r = Path(sys.argv[1]) / "out/burden_feasibility_20261102/adni", sys.argv[2], np.random.default_rng(443)
signals = np.hstack([M.Z, M.E])
full, some = signals.shape[1], M.Z.shape[1]
for k, f in {**R.OLD, **R.new_of(12)}.items():
    c = int(k[1:].split("x")[0])
    s = signals[:, : full if which == "true" and k[0] == "n" and c > 256 else some]
    x = np.stack([s @ r.standard_normal((s.shape[1], c)) / s.shape[1] ** .5 + 1.2 * (c / 512) ** .5 * r.standard_normal((M.N, c)) for _ in range(2)]).astype(np.float32)
    f = A / f
    f.parent.mkdir(parents=True, exist_ok=True)
    f.unlink(missing_ok=True)  # a link into stage 406's world must not be written through
    S.save(f.parent, f.stem, {a: x[:, b] for a, b in M.SPLIT.items()}, {a: M.IDS[b] for a, b in M.SPLIT.items()}, {"step": 20000, "run": f.stem})
O = A / "stage421"
(O / "bias_run/bias").mkdir(parents=True, exist_ok=True)
B.codes(O, A, {R.THERE[n]: f for n, f in R.OLD.items()})
go = lambda jobs: B.go(Namespace(jobs=4), jobs)
go([(B.read, O, [n], R.HOWS, True) for n in R.THERE.values()])
go([(X.bias_one, O, n) for n in R.THERE.values()])
for arm, c in R.arms_of(12).items():
    for s in R.SEEDS if arm[0] != "q" else ():
        d = A / "runs" / R.run_of(f"{arm}x{s}")
        d.mkdir(parents=True, exist_ok=True)
        row = lambda step, loss, right: {"step": step, "heldout": {"heldout_loss": loss, "top1": {"mean": right}}}
        (d / "report.json").write_text(json.dumps({"history": [row(0, 2.5 + s / 100 + c / 1e4, .01), row(20000, .3, .98)]}))
N = A / "stage443"
(N / "logs").mkdir(parents=True, exist_ok=True)
for d in ["first", *(f"{k}_s{s}" for k in ("small_c64", "small_c256", "small_c1024", "one_c1024") for s in R.SEEDS)]:
    (N / f"DONE_{d}").write_text("made up")
print("made")
