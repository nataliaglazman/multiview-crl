"""Stage 345: the numbers behind the verdict, counted again by a second program with its own reader (plain matrix inverses), its own people and its own words.

  python recount345.py RESULT.json --adni A [--procs 8]

Reads the exports and the curves, not score345.py's parts. Two steps of every run: its own stopping point and the last one. Group results only.
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

SEEDS = (42, 1, 2, 3, 4)


def who(adni):
    ids = [np.load(adni / "bank_n4_192" / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")]
    with open(adni / "bank_n4_64" / "manifest.csv") as f:
        ml = {row["subject"]: float(row["mask_ml_t1"]) for row in csv.DictReader(f)}
    volume, n = np.array([ml[i] for i in np.concatenate(ids)]), len(ids[0])
    part = np.random.default_rng(343).standard_normal(len(volume))
    return n, (volume - volume[:n].mean()) / volume[:n].std(), (part - part[:n].mean()) / part[:n].std()


def out_of_fold(x, y):
    """Five folds; in each, leave-one-out picks the ridge penalty, then the width and penalty of an RBF kernel ridge on what the ridge leaves."""
    guess = np.zeros(len(y))
    for held in np.array_split(np.random.default_rng(141).permutation(len(y)), 5):
        fit = np.setdiff1d(np.arange(len(y)), held)
        a = (x[fit] - x[fit].mean(0)) / x[fit].std(0)
        b = (x[held] - x[fit].mean(0)) / x[fit].std(0)
        middle, best = y[fit].mean(), (np.inf,)
        for penalty in np.logspace(-3, 5, 17):
            inverse = np.linalg.inv(a.T @ a + penalty * np.eye(a.shape[1]))
            w = inverse @ (a.T @ (y[fit] - middle))
            left = y[fit] - middle - a @ w
            error = ((left / (1 - 1 / len(fit) - ((a @ inverse) * a).sum(1))) ** 2).sum()
            if error < best[0]:
                best = error, w, left
        _, w, left = best
        near = ((a[:, None] - a[None]) ** 2).sum(2) if len(a) < 200 else np.maximum((a**2).sum(1)[:, None] + (a**2).sum(1) - 2 * a @ a.T, 0)
        far = np.maximum((b**2).sum(1)[:, None] + (a**2).sum(1) - 2 * b @ a.T, 0)
        best = (np.inf,)
        for width in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
            k = np.exp(-width / a.shape[1] * near)
            for penalty in (1e-3, 1e-2, 1e-1, 1, 10, 100):
                inverse = np.linalg.inv(k + penalty * np.eye(len(a)))
                dual = inverse @ left
                error = ((dual / np.diag(inverse)) ** 2).sum()
                if error < best[0]:
                    best = error, width, dual
        guess[held] = middle + b @ w + np.exp(-best[1] / a.shape[1] * far) @ best[2]
    return guess


def one(job):
    adni, file, view = job
    n, volume, part = who(adni)
    with np.load(file) as d:
        code = np.concatenate([d[k][view] for k in ("code_train", "code_val", "code_test")]).astype(float)
    guess = out_of_fold(np.hstack([code, volume[:, None]]), part)[n:]
    truth = part[n:]
    again = np.random.default_rng(345).integers(len(truth), size=(1000, len(truth)))
    score = [1 - ((truth - guess) ** 2).sum() / ((truth - truth.mean()) ** 2).sum()]
    for rows in again:
        t, g = truth[rows], guess[rows]
        score.append(1 - ((t - g) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return np.array(score)


def word(kept_sharp, kept_blurred, low, gap):
    if kept_sharp >= 4 and kept_blurred >= 4:
        return "KEPT WITHOUT 1 MM DETAIL"
    if kept_sharp <= 1 and kept_blurred <= 1:
        return "LOST EITHER WAY"
    if kept_sharp >= 4 and kept_blurred <= 1 and gap >= 0.10 and low > 0:
        return "1 MM DETAIL HELPS THE MODEL KEEP THE FACTOR"
    return "NOT SETTLED"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--procs", type=int, default=8)
    a = p.parse_args()
    d, folder = json.loads(a.result.read_text()), a.adni / "stage345"
    jobs, at = [], []
    for scans, arm in (("sharp", "F16"), ("blurred", "B16")):
        for batches, flag in (("alike", "codebatch"), ("random", "uniform")):
            for seed in SEEDS:
                curve = json.loads((folder / "curves" / f"{scans}_{batches}_s{seed}.json").read_text())["curve"]
                lowest = min(row["heldout_loss"] for row in curve[1:])
                stop = next(row["step"] for row in curve[1:] if row["heldout_loss"] == lowest)
                for moment, step in (("stop", stop), ("last", curve[-1]["step"])):
                    for view in (0, 1):
                        name = f"adni_n4_192_{arm}_g02_spots4_{batches}_{flag}_predict0_c32_20k_j3_aeenc_scanonly_s{seed}_step{step:05d}.npz"
                        jobs.append((a.adni, folder / "exports" / name, view))
                        at.append((scans, batches, seed, moment, view, step))
    with Pool(a.procs) as pool:
        score = dict(zip(at, pool.map(one, jobs, chunksize=1)))
    far = 0.0
    for (scans, batches, seed, _, view, step), s in score.items():
        r = d["reads"][f"{scans}_{batches}_s{seed}"]
        far = max(far, abs(s[0] - r[("t1", "flair")[view]][r["steps"].index(step)]))
    wrong, close, level, again = [], [], {}, np.random.default_rng(345).integers(5, size=(1000, 5))
    for moment, saved in (("stop", d["answer"]), ("last", d["at_the_last_step"])):
        for batches in ("alike", "random"):
            run = {scans: [[s for (c, b, e, m, _, _), s in score.items() if (c, b, e, m) == (scans, batches, seed, moment)] for seed in SEEDS] for scans in ("sharp", "blurred")}
            kept = {scans: sum(min(s[0] for s in views) >= 0.40 for views in rows) for scans, rows in run.items()}
            mean = {scans: [sum(views) / 2 for views in rows] for scans, rows in run.items()}
            gap = float(np.mean([x[0] for x in mean["sharp"]]) - np.mean([x[0] for x in mean["blurred"]]))
            drawn = [sum(mean["sharp"][i][j + 1] - mean["blurred"][i][j + 1] for i in pick) / 5 for j, pick in enumerate(again)]
            low, high = np.percentile(drawn, [2.5, 97.5])
            mine, theirs = word(kept["sharp"], kept["blurred"], low, gap), saved[batches]
            if kept != theirs["kept"] or mine != theirs["verdict"] or max(abs(p - q) for p, q in zip((gap, low, high), theirs["gap"])) > 1e-6:
                wrong.append(f"{moment}, {batches}: {kept}, {mine}, {gap:.6f} [{low:.6f}, {high:.6f}] against {theirs}")
            if moment == "stop":
                level[batches] = float(np.mean([x[0] for rows in mean.values() for x in rows]))
                close += [f"{scans} {batches} s{seed} {min(s[0] for s in views):.3f}" for scans, rows in run.items() for seed, views in zip(SEEDS, rows) if abs(min(s[0] for s in views) - 0.40) < 0.02]
    if max(level, key=level.get) != d["chosen"]:
        wrong.append(f"the chosen kind: {level}")
    print(f"RECOUNT {len(score)} reads; largest distance {far:.1e}")
    print("CLOSE CALLS (a run's lower read within .02 of the bar):", "; ".join(close) or "none", f"| the two kinds' mean reads: {level['alike']:.3f}, {level['random']:.3f}")
    for x in wrong:
        print("DIFFERS:", x)
    ok = far < 1e-6 and not wrong
    print("RECOUNT AGREES" if ok else "RECOUNT DISAGREES")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
