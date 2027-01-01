"""Evaluate each test representation with the study reader, untouched."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "simulation"
sys.path.insert(0, str(ROOT.parent / "stage413"))
import wide413 as W

NAMES, Y = W.truth()


def labels():
    bank = ROOT.parents[1] / "bank_causal_nofield_fixedpos_s302a"
    rows = np.load(bank / "test_zc.npy")[:, [0, 1, 2, 3, 5, 6, 7, 8]]
    rows[:, 3] = .6 * rows[:, 0] + .8 * rows[:, 3]
    assert NAMES == json.loads((bank / "bank302.json").read_text())["factors"]
    with np.load(W.OLD.format(6)) as z:
        np.testing.assert_allclose(rows, z["z_content"], atol=1e-6)
        np.testing.assert_array_equal(Y, z["z_own"])
    assert Y.shape == (1000, 8)


def score(job):
    tag, seed, view = job
    if tag in ("input", "shuffled"):
        pair = np.load(OUT / "features.npy")[:, 2000:].reshape(2, 1000, -1)
    elif tag == "truth":
        pair = np.stack([Y, Y])
    else:
        pair = np.load(OUT / f"{tag}_{seed}.npy")
        assert pair.shape == (2, 1000, 64) and pair.std(1).min() > 1e-5
    assert np.isfinite(pair).all()
    x = {"both": np.column_stack(pair), "T1": pair[0], "FLAIR": pair[1]}[view]
    if tag == "shuffled":
        x = x[np.random.default_rng(461).permutation(1000)]
    values = W.read((x, Y))
    assert np.isfinite(values).all()
    return dict(model=tag, seed=seed, view=view, mean=np.mean(values), **dict(zip(NAMES, values)))


def main():
    labels()
    runs = json.loads((OUT / "runs.json").read_text())
    assert len(runs) == 36 and len({(r["arm"], r["seed"]) for r in runs}) == len(runs)
    jobs = [("truth", 0, "both"), ("shuffled", 0, "both")]
    for view in ("both", "T1", "FLAIR"):
        jobs.append(("input", 0, view))
        jobs.extend((r["arm"], r["seed"], view) for r in runs)
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        with (ROOT / "scores.csv").open("w", newline="") as f:
            for i, row in enumerate(pool.map(score, jobs)):
                if i == 0:
                    writer = csv.DictWriter(f, fieldnames=row.keys())
                    writer.writeheader()
                    assert row["mean"] > .90
                if i == 1:
                    assert row["mean"] < .02
                writer.writerow(row)
                f.flush()
                print(i + 1, row["model"], row["seed"], row["view"], flush=True)
    print("All checks passed.", flush=True)


if __name__ == "__main__":
    main()
