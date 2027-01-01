"""Made-up layers and codes for the scoring rehearsal of stage 432, on stage 384's 430 made-up people beside stage 406's made-up world; no real data.   python world432.py CHECKOUT matching|pairs|partly"""
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import read406 as X
import read415 as P
import read420 as B
import read432 as R
import world384r as M

A, world, r = Path(sys.argv[1]) / "out/burden_feasibility_20261102/adni", sys.argv[2], np.random.default_rng(432)
signals = np.hstack([M.Z, M.E])
full, some = signals.shape[1], M.Z.shape[1]


def numbers(wide, more, noise):
    keep = some + int((full - some) * more)
    s = signals[:, :keep]
    return np.stack([s @ r.standard_normal((keep, wide)) / keep**.5 + noise * r.standard_normal((M.N, wide)) for _ in range(2)]).astype(np.float32)


O, old = A / "stage432", A / "stage415"
for d in (O / "logs", old, A / "stage418five/reads"):
    d.mkdir(parents=True, exist_ok=True)
paired = {"matching": 0, "pairs": 1, "partly": .85}[world]
p8 = {"s": 1, "q": 0, "w": paired, "v": 0, "t": 0, "u": 0}
who = np.load(A / "stage384/ids.npy").astype(str)
np.save(O / "ids.npy", who), np.save(old / "ids.npy", who)
for k in R.KINDS:
    for s in R.SEEDS:
        x = numbers(8192, p8[k], 6)
        x[:, :, 7] = 0
        at = r.choice(np.arange(10, 8192), 400, replace=False)  # numbers flat in nearly everybody, far off in one person: the reader cuts them at 20 spreads
        x[:, :, at] *= .01
        for v in (0, 1):
            x[v, r.integers(0, M.N, len(at)), at] += (50 * r.random(len(at))).astype(np.float32)
        code = numbers(512, 0, 1.2)
        np.savez(O / f"{k}{s}.npz", p8=x, code=code)
        if k in "sq":
            np.savez(old / f"{k}e{s}.npz", code=code)
X.people(old, A), X.people(O, A)
for d in (old / "parts", old / "bias_run/bias", O / "parts"):
    d.mkdir(parents=True, exist_ok=True)
names = [f"{k}e{s}" for k in "sq" for s in R.SEEDS]
B.go(Namespace(jobs=3), [(B.read, old, [n], R.HOWS, True) for n in names])
B.go(Namespace(jobs=3), [(X.bias_one, old, n) for n in names])
g = [(R.read, O, f"p8_{k}{s}") for k in "sq" for s in R.SEEDS]
B.go(Namespace(jobs=3), g)
for _, _, b in g:
    np.save(A / f"stage418five/reads/{R.EIGHT[b[3]]}{b[4:]}m_side.npy", np.pad(np.load(O / f"parts/{b}.npz")["side"][:, :253], ((0, 0), (0, 263))))
    (O / f"parts/{b}.npz").unlink(), (O / f"bias_run/local/gram_{b}.npz").unlink()
for s in R.SEEDS:
    (O / f"DONE_s{s}").write_text("made up")
for line in (Path(__file__).parent / "cluster_checks.txt").read_text().splitlines():  # files that only the export opens
    f = Path(line.split()[1].replace("$A", str(A)))
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("made up")
print("made")
