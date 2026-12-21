"""Stage 279's positive control (rules in causal/stage279/NOTES.md): is each own part in the bank's scans at all?

A supervised linear readout of each factor's own part from the raw voxels of one view: ridge regression in its dual
form (the 2,000 x 2,000 matrix of training scans' inner products), fitted on the bank's training subjects, strength
chosen by 5-fold cross-validation there, scored as R2 on its 1,000 test subjects. It uses labels, so it is a ceiling
for what a view holds linearly, never a method.

    python readable.py BANK OUT.json [--t1key t1_04] [--threads 6]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(D), str(HERE.parents[3])]

ALPHAS = np.logspace(-7, 0, 15)  # times the training kernel's mean diagonal
STEP = 16  # slices of the first image axis per block


def kernels(root, key, splits=("train", "test")):
    """The training scans' inner products and the test scans' with them, after removing the training mean scan."""
    scans = [np.load(f"{root}/{split}_{key}.npy", mmap_mode="r") for split in splits]
    n = [len(s) for s in scans]
    k_train = np.zeros((n[0], n[0]))
    k_test = np.zeros((n[1], n[0]))
    for start in range(0, scans[0].shape[1], STEP):
        block = [np.asarray(s[:, start : start + STEP], dtype=np.float32).reshape(len(s), -1) for s in scans]
        mean = block[0].mean(0)
        block = [b - mean for b in block]
        k_train += block[0] @ block[0].T
        k_test += block[1] @ block[0].T
    return k_train, k_test


def solve(kernel, targets, alpha):
    return np.linalg.solve(kernel + alpha * np.eye(len(kernel)), targets)


def read(k_train, k_test, y_train, y_test, folds=5, seed=0):
    """R2 on the test subjects per target column, the strength chosen per column by cross-validation on training."""
    n = len(k_train)
    scale = np.trace(k_train) / n
    mean = y_train.mean(0)
    order = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(order, folds)
    errors = np.zeros((len(ALPHAS), y_train.shape[1]))
    for held in parts:
        rest = np.setdiff1d(order, held)
        for a, alpha in enumerate(ALPHAS):
            weights = solve(k_train[np.ix_(rest, rest)], y_train[rest] - y_train[rest].mean(0), alpha * scale)
            predicted = k_train[np.ix_(held, rest)] @ weights + y_train[rest].mean(0)
            errors[a] += ((y_train[held] - predicted) ** 2).sum(0)
    best = errors.argmin(0)
    r2 = np.zeros(y_train.shape[1])
    for j in range(y_train.shape[1]):
        weights = solve(k_train, y_train[:, j] - mean[j], ALPHAS[best[j]] * scale)
        predicted = k_test @ weights + mean[j]
        r2[j] = 1 - ((y_test[:, j] - predicted) ** 2).sum() / ((y_test[:, j] - y_test[:, j].mean()) ** 2).sum()
    return r2, ALPHAS[best]


def own_parts(root, split):
    import bank as B
    import causal_bundle

    columns = list(B.CAUSAL_FACTORS)
    zc = np.asarray(np.load(f"{root}/{split}_zc.npy"), dtype=np.float64)
    return np.asarray(causal_bundle.own_noise(zc, str(root), columns)), list(B.CAUSAL_FACTORS.values())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--t1key", default="t1_04")
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    from threadpoolctl import threadpool_limits

    own_train, names = own_parts(a.bank, "train")
    own_test, _ = own_parts(a.bank, "test")
    report = {"bank": str(a.bank), "names": names, "views": {}}
    with threadpool_limits(a.threads):
        for view, key in (("T1", a.t1key), ("FLAIR", "flair")):
            k_train, k_test = kernels(a.bank, key)
            r2, alphas = read(k_train, k_test, own_train, own_test)
            report["views"][view] = {"r2": [float(v) for v in r2], "alpha": [float(v) for v in alphas]}
            print(view, " ".join(f"{n} {v:+.2f}" for n, v in zip(names, r2)), flush=True)
    report["lower_view"] = [float(min(report["views"][v]["r2"][j] for v in report["views"])) for j in range(len(names))]
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print("lower view:", " ".join(f"{n} {v:+.2f}" for n, v in zip(names, report["lower_view"])))


if __name__ == "__main__":
    main()
