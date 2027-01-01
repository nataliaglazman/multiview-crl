"""A recount of stage 351 from the saved codes, with its own readout: numpy only. It imports no scorer of any stage and
no scikit-learn, and takes the spot's true size from the bank's own file, not from the bundles.

Same definition as the scorer: the 1,000 test people; code and targets standardized; kernel ridge (RBF) by 5 folds, people
shuffled with seed 0 as the scorer does (own_directions.FOLDS); in
each training part, penalty and width chosen by 3 folds on the mean R2 of all eight own parts; R2 of the held-out
predictions of the spot, per view; held = .40 or more in both views.

Second reading, on purpose not the same: people shuffled into 10 folds, settings chosen for the spot alone.

A first run took the 5 folds in file order by mistake; its output is kept in run/recount_other_folds.txt.
The saved scores are opened only at the end, to compare.
    python causal/stage351/recount351.py          (from the stage root; one process, CPU)
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
STEM = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_{}_codebatch_predict0_c{}_20k_s{}"
PENALTY = (1e-3, 1e-2, 1e-1, 1.0)
WIDTH = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def scaled(x):
    return (x - x.mean(0)) / x.std(0)


def blocks(index, k):
    """k (fit, held-out) splits of index, in its order; the first len % k blocks are one longer."""
    parts = np.array_split(index, k)
    return [(np.concatenate(parts[:i] + parts[i + 1:]), parts[i]) for i in range(k)]


def r2(truth, guess):
    return 1 - ((truth - guess) ** 2).sum(0) / ((truth - truth.mean(0)) ** 2).sum(0)


def solve_all(gram, y, fit, out):
    """Predictions at ``out`` for every penalty, from one eigendecomposition of the fit part's kernel."""
    values, vectors = np.linalg.eigh(gram[np.ix_(fit, fit)])
    rotated, cross = vectors.T @ y[fit], gram[np.ix_(out, fit)] @ vectors
    return [cross @ (rotated / (values[:, None] + p)) for p in PENALTY]


def read(code, targets, choose, outer):
    """Held-out R2 of the spot (column 3); settings chosen inside each fit part on the columns ``choose``."""
    x = scaled(np.asarray(code, float))
    square = (x**2).sum(1)
    distance = np.maximum(square[:, None] + square[None] - 2 * x @ x.T, 0)
    grams = [np.exp(-w * distance) for w in WIDTH]
    guess = np.zeros(len(x))
    for fit, out in outer:
        score = np.zeros((len(PENALTY), len(WIDTH)))
        for a, b in blocks(np.sort(fit), 3):
            for j, gram in enumerate(grams):
                for i, p in enumerate(solve_all(gram, targets[:, choose], a, b)):
                    score[i, j] += r2(targets[np.ix_(b, choose)], p).mean() / 3
        i, j = np.unravel_index(score.argmax(), score.shape)
        guess[out] = solve_all(grams[j], targets[:, [3]], fit, out)[i][:, 0]
    return float(r2(targets[:, 3], guess))


def main():
    jobs = [("new", "s283h", u, s, HERE / "bundles") for u in (9, 11) for s in range(6, 16)]
    jobs += [("dimmed", "s283l", 9, s, D / "causal/stage296/bundles") for s in (6, 7)]  # one kept, one lost
    people = np.arange(1000)
    shuffled = np.random.default_rng(351).permutation(people)
    folds = people.copy()
    np.random.RandomState(0).shuffle(folds)
    rows = []
    for kind, bank, units, seed, folder in jobs:
        bundle = np.load(folder / (STEM.format(bank, units, seed) + ".npz"))
        folder_bank = D / ("bank_causal_nofield_fixedpos_" + ("s283h_s351" if bank == "s283h" else "s283l"))
        truth = np.load(folder_bank / "test_zc.npy")[:, 3].astype(float)
        targets = np.asarray(bundle["z_own"], float).copy()
        assert len(truth) == 1000 and np.corrcoef(truth, targets[:, 3])[0, 1] > 0.999999
        targets[:, 3] = truth
        targets = scaled(targets)
        same, other = [], []
        for view in ("emb_view1", "emb_view2"):
            same.append(read(bundle[view], targets, list(range(8)), blocks(folds, 5)))
            other.append(read(bundle[view], targets, [3], blocks(shuffled, 10)))
        rows.append({"kind": kind, "units": units, "seed": seed, "same": same, "other": other})
    # only now the saved scores
    saved_h = json.loads((HERE / "run/scores.json").read_text())["rows"]
    saved_l = json.loads((D / "causal/stage296/run/scores.json").read_text())["rows"]
    lines = ["Recount from the saved codes (recount351.py). Lower of the T1 and FLAIR reads of the spot.",
             "kind    units seed   recount   saved    difference   second reading"]
    gap = {"new": 0.0, "dimmed": 0.0}
    for r in rows:
        saved = (saved_h[f"h{r['units']}_s{r['seed']}"] if r["kind"] == "new" else saved_l[f"w{r['units']}_s{r['seed']}"])
        pair = [saved[v]["r2"][3] for v in ("T1", "FLAIR")]
        worst = max(abs(a - b) for a, b in zip(r["same"], pair))
        gap[r["kind"]] = max(gap[r["kind"]], worst)
        lines.append(f"{r['kind']:7s} {r['units']:4d}  s{r['seed']:<3d} {min(r['same']):8.4f} {min(pair):8.4f}   {worst:.1e}"
                     f"      {min(r['other']):8.4f}")
    for units in (9, 11):
        group = [r for r in rows if r["kind"] == "new" and r["units"] == units]
        lines.append(f"{units} units, full strength: held in {sum(min(r['same']) >= 0.4 for r in group)} of {len(group)}; "
                     f"second reading {sum(min(r['other']) >= 0.4 for r in group)} of {len(group)}")
    lines.append(f"largest difference from the saved reads, either view: new {gap['new']:.1e}, dimmed {gap['dimmed']:.1e}")
    text = "\n".join(lines)
    (HERE / "run/recount.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
