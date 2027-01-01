"""Made-up layers, codes and older readings for the rehearsal of stage 437, on stage 384's 430 made-up people; no real data.   python world437.py CHECKOUT ahead|none|unsure"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import read406 as X
import read415 as P
import read420 as B
import read432 as R
import read437 as N
import world384r as M

A, world, r = Path(sys.argv[1]) / "out/burden_feasibility_20261102/adni", sys.argv[2], np.random.default_rng(437)
signals = np.hstack([M.Z, M.E])
full, some = signals.shape[1], M.Z.shape[1]


def numbers(wide, more, noise):
    keep = some + int((full - some) * more)
    s = signals[:, :keep]
    return np.stack([s @ r.standard_normal((keep, wide)) / keep**.5 + noise * r.standard_normal((M.N, wide)) for _ in range(2)]).astype(np.float32)


O, new, old = A / "stage432", A / "stage437", A / "stage404"
for d in (O / "logs", O / "parts", O / "bias_run/bias", new / "logs", old / "parts", old / "bias"):
    d.mkdir(parents=True, exist_ok=True)
who = np.load(A / "stage384/ids.npy").astype(str)
np.save(O / "ids.npy", who), np.save(new / "ids.npy", who)
inside = {"n": {"ahead": 1, "none": 0, "unsure": .2}[world], "s": .3, "t": 0, "q": 0, "u": 0}
for k in N.KINDS:
    for s in N.SEEDS:
        more = inside[k] if not (world == "unsure" and k == "n") else {42: 1, 1: 0, 2: 0}[s]  # one copy ahead, two not
        x = numbers(8192, more, 6)
        x[:, :, 7] = 0
        at = r.choice(np.arange(10, 8192), 400, replace=False)  # numbers flat in nearly everybody, far off in one person: the reader cuts them at 20 spreads
        x[:, :, at] *= .01
        for v in (0, 1):
            x[v, r.integers(0, M.N, len(at)), at] += (50 * r.random(len(at))).astype(np.float32)
        np.savez((new if k == "n" else O) / f"{k}{s}.npz", p8=x, code=numbers(512, 0, 1.2))
X.people(O, A)
tuned = A.parent / "adni_tuned"  # stage 404's own readings of the codes, by the same reader in another folder
(tuned / "parts").mkdir(parents=True, exist_ok=True), (tuned / "bias_run/bias").mkdir(parents=True, exist_ok=True)
np.save(tuned / "ids.npy", who), X.people(tuned, A)
for s in N.SEEDS:
    (tuned / f"n{s}.npz").symlink_to(new / f"n{s}.npz")
theirs = [f"code_n{s}" for s in N.SEEDS]
B.go(Namespace(jobs=4), [(R.read, O, b) for b in N.OLD] + [(R.read, tuned, b) for b in theirs])
B.go(Namespace(jobs=4), [(X.bias_one, O, b) for b in N.OLD] + [(X.bias_one, tuned, b) for b in theirs])
for i, b in enumerate(theirs):
    with np.load(tuned / f"parts/{b}.npz") as d:
        for h in P.HOWS:
            np.save(old / f"parts/all_T_{i}_{h}.npy", d[h][:, :253])
    (old / f"bias/T_{i}_side.npz").write_bytes((tuned / f"bias_run/bias/{b}_0_side.npz").read_bytes())
names, w = P.groups_of()
main = w[:, names.index(P.MAIN)]
known = {f"p8_{k}": round(float(np.mean([(1 - np.load(O / f"parts/p8_{k}{s}.npz")["side"][0]) @ main for s in N.SEEDS])), 4) for k in "stqu"}
f = A.parent / "stage437/read437.py"
lines = f.read_text().splitlines()
at = next(i for i, x in enumerate(lines) if x.startswith("KNOWN = "))
lines[at] = f"KNOWN = {json.dumps(known)}"
f.write_text("\n".join(lines) + "\n")
for line in (Path(__file__).parent / "cluster_checks.txt").read_text().splitlines():  # files that only the export opens
    f = Path(line.split()[1].replace("$A", str(A)))
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("made up")
print("made", known)
