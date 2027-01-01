"""Stage 326, described only: is the first part's surprise real? The spot read a second way, by a reader that shares no code with read326.py
(kernel ridge on standardized units; its width and penalty chosen on a fifth of each training part; five folds), at every kept step, from g09, from
g01 and from the whole-brain codes that are finished; and the same with the people shuffled. From the repository root:

    python causal/stage326/check_first326.py            -> course/first_check.txt, course/first_check.json"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorelong326 as L  # noqa: E402

TAG, STEPS, SEEDS = "s326a40", (10000, 20000, 30000, 40000, 50000), range(6, 11)


def read(x, y, seed=0):
    """Out-of-fold R2 of y from x."""
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-12)
    y = (y - y.mean()) / y.std()
    d = ((x[:, None] - x[None]) ** 2).sum(-1) / x.shape[1]
    fold, guess = np.random.default_rng(seed).permutation(len(y)) % 5, np.zeros(len(y))
    for f in range(5):
        train, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        fit, hold, best = train[fold[train] != (f + 1) % 5], train[fold[train] == (f + 1) % 5], (np.inf,)
        for g in (0.03, 0.1, 0.3, 1.0):
            w, u = np.linalg.eigh(np.exp(-g * d[np.ix_(fit, fit)]))
            k, c, m = np.exp(-g * d[np.ix_(hold, fit)]) @ u, u.T @ (y[fit] - y[fit].mean()), y[fit].mean()
            for a in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
                best = min(best, (float(((y[hold] - m - k @ (c / (w + a))) ** 2).mean()), g, a))
        _, g, a = best
        m = y[train].mean()
        guess[test] = m + np.exp(-g * d[np.ix_(test, train)]) @ np.linalg.solve(np.exp(-g * d[np.ix_(train, train)]) + a * np.eye(len(train)), y[train] - m)
    return 1 - float(((y - guess) ** 2).mean())


def job(args):
    label, views, y = args
    shuffled = max(read(x, np.random.default_rng(1).permutation(y)) for x in views) if label[2] == STEPS[-1] else None
    return label, min(read(x, y) for x in views), shuffled


if __name__ == "__main__":
    names, own, _ = L.Q.people(L.D / f"bank_causal_nofield_fixedpos_{TAG}")
    codes, spot, jobs = L.Codes(L.HERE / "bundles", own, names), own[:, names.index("spot")], []
    for what, bank, units in (("g09", f"{TAG}_g09", 8), ("g01", f"{TAG}_g01", 8), ("whole brain", TAG, 11)):
        for kind in L.R.KINDS:
            runs = {s: L.run_name(bank, kind, units, s) for s in SEEDS}
            if all((L.HERE / "bundles" / f"{n}.s50000.npz").exists() for n in runs.values()):
                jobs += [((what, kind, step, s), codes(n, step), spot) for step in STEPS for s, n in runs.items()]
    with ProcessPoolExecutor(6) as pool:
        out = {label: (a, b) for label, a, b in pool.map(job, jobs)}
    lines = [f"The spot's own part, read by a second reader (out-of-fold R2, lower of T1 and FLAIR; seeds {SEEDS[0]}-{SEEDS[-1]}); in brackets the largest read of either view with the people shuffled"]
    for what, kind in dict.fromkeys(k[:2] for k in out):
        for step in STEPS:
            a, b = zip(*(out[(what, kind, step, s)] for s in SEEDS))
            lines.append(f"  {what:12s}{kind:7s} step {step:6,}: " + " ".join(f"{v:5.2f}" for v in a) + (f"   ({max(b):.2f})" if b[0] is not None else ""))
    (L.HERE / "course" / "first_check.json").write_text(json.dumps({" ".join(map(str, k)): v for k, v in out.items()}, indent=1) + "\n")
    (L.HERE / "course" / "first_check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
