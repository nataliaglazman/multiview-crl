"""Stage 326, described only: the whole-brain codes of 128 units (seeds 6-10, whichever kinds of batches are finished) read by two readers that
share no code with read326.py: the kernel reader of check_first326.py and a straight-line one (ridge, its penalty chosen on a fifth of each
training part). The spot at 20,000 and 50,000 steps, sulcal width beside it (to show that the readers work on these codes), and the spot with
the people shuffled. On the CPU; from the repository root:

    python causal/stage326/check_rule3.py            -> course/rule3_check.txt"""

from concurrent.futures import ProcessPoolExecutor

import check_first326 as C  # sets one thread per process before numpy starts
import numpy as np

L, SEEDS, STEPS = C.L, range(6, 11), (20000, 50000)


def line(x, y, seed=0):
    """Out-of-fold R2 of y from x, a straight-line reader."""
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-12)
    y = (y - y.mean()) / y.std()
    fold, guess = np.random.default_rng(seed).permutation(len(y)) % 5, np.zeros(len(y))
    fit = lambda rows, a: np.linalg.solve(x[rows].T @ x[rows] + a * len(rows) * np.eye(x.shape[1]), x[rows].T @ (y[rows] - y[rows].mean()))
    for f in range(5):
        train, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        part, hold = train[fold[train] != (f + 1) % 5], train[fold[train] == (f + 1) % 5]
        a = min((1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0), key=lambda a: float(((y[hold] - y[part].mean() - x[hold] @ fit(part, a)) ** 2).mean()))
        guess[test] = y[train].mean() + x[test] @ fit(train, a)
    return 1 - float(((y - guess) ** 2).mean())


READERS = {"kernel": C.read, "line": line}


def job(args):
    label, x, y = args
    return label, READERS[label[0]](x, y)


if __name__ == "__main__":
    names, own, _ = L.Q.people(L.D / f"bank_causal_nofield_fixedpos_{C.TAG}")
    codes = L.Codes(L.HERE / "bundles", own, names)
    y = {"the spot": own[:, names.index("spot")], "sulcal width": own[:, names.index("sulcal")]}
    y["the spot, people shuffled"] = np.random.default_rng(1).permutation(y["the spot"])
    kinds = [k for k in L.R.KINDS if all((L.HERE / "bundles" / f"{L.run_name(C.TAG, k, 128, s)}.s50000.npz").exists() for s in SEEDS)]
    jobs = [((r, f, kind, step, s, v), x, y[f]) for r in READERS for kind in kinds for s in SEEDS for step in STEPS for f in y
            if f == "the spot" or step == STEPS[-1] for v, x in enumerate(codes(L.run_name(C.TAG, kind, 128, s), step))]
    with ProcessPoolExecutor(6) as pool:
        got = dict(pool.map(job, jobs))
    lines = [f"Whole-brain codes of 128 units, seeds {SEEDS[0]}-{SEEDS[-1]}, by two other readers (out-of-fold R2, lower of T1 and FLAIR; shuffled: the higher)"]
    for r in READERS:
        for kind in kinds:
            for f in y:
                for step in STEPS if f == "the spot" else STEPS[-1:]:
                    pick = max if "shuffled" in f else min
                    lines.append(f"  {r:7s}{kind:7s}{f:27s}step {step:6,}: " + " ".join(f"{pick(got[r, f, kind, step, s, v] for v in (0, 1)):5.2f}" for s in SEEDS))
    (L.HERE / "course" / "rule3_check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
