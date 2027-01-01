"""Stage 349, the answers counted again by a second program: its own people, its own draw of the simulated studies, other folds, and a plain regression where tiny349.py uses the
project's kernel reader. It reads the networks' exports and the labelled reader's values, not tiny349.py's parts. Group results only.

  python recount349.py RESULT.json --adni A --readings READINGS.npz

An answer stands only if both programs give the same word. A bias that differs by more than .04 means that one of the programs is wrong.
"""
import argparse
import csv
import json
import zlib
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr

SEEDS, STUDIES, DRAWS, LINE, FAR = (42, 1, 2, 3, 4), 1000, 1000, 0.02, 0.04
SCANS = {"T1": [0], "FLAIR": [1], "both": [0, 1]}


def who(adni):
    ids = [np.load(adni / "bank_n4_192" / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")]
    with open(adni / "bank_n4_64" / "manifest.csv") as f:
        ml = {row["subject"]: float(row["mask_ml_t1"]) for row in csv.DictReader(f)}
    volume, n = np.array([ml[i] for i in np.concatenate(ids)]), len(ids[0])
    z = lambda x: (x - x[:n].mean()) / x[:n].std()
    volume = z(volume)
    amount = ndtr(z(0.6 * volume + 0.8 * z(np.random.default_rng(343).standard_normal(len(volume)))))
    return n, volume, (amount - amount.mean()) / amount.std()


def codes(adni, detail, seed):
    """Both scans' codes at the run's stopping point, people in the bank's order."""
    k = json.loads((adni / "stage345/curves" / f"{detail}_random_s{seed}.json").read_text())["stop"]
    arm = {"sharp": "F16", "blurred": "B16"}[detail]
    with np.load(adni / "stage345/exports" / f"adni_n4_192_{arm}_g02_spots4_random_uniform_predict0_c32_20k_j3_aeenc_scanonly_s{seed}_step{k:05d}.npz") as d:
        return np.concatenate([d["code_train"], d["code_val"], d["code_test"]], axis=1).astype(float)


def word(gap):
    if gap[0] >= LINE and gap[1] > 0:
        return "1 MM LEAVES LESS BIAS"
    if gap[0] <= -LINE and gap[2] < 0:
        return "1 MM LEAVES MORE BIAS"
    return "NO DIFFERENCE THAT COUNTS" if -LINE < gap[1] and gap[2] < LINE else "CANNOT TELL"


def main(result_file, adni, readings_file):
    n, volume, m = who(adni)
    people = len(m)
    draw = np.random.default_rng([304, zlib.crc32(b"stage 345's four spots")])
    treated = (draw.random((people, STUDIES)) < 0.1 + 0.8 * expit(m)[:, None]).astype(float)
    outcome = m[:, None] + treated + draw.standard_normal((people, STUDIES))
    folds = np.array_split(np.random.default_rng(7).permutation(people), 10)
    again = np.random.default_rng(8)
    count = np.vstack([np.ones(people - n), again.multinomial(people - n, np.full(people - n, 1 / (people - n)), size=DRAWS)])
    runs = np.vstack([np.arange(5), again.integers(5, size=(DRAWS, 5))])

    def left(*parts):
        """The bias left in the new people after a plain regression on these columns, the mean over the studies: (1 + draws,)."""
        x, a, y = np.column_stack([np.ones(people), *parts]), treated.copy(), outcome.copy()
        for held in folds:
            fit = np.setdiff1d(np.arange(people), held)
            weights = np.linalg.lstsq(x[fit], np.hstack([treated[fit], outcome[fit]]), rcond=None)[0]
            guess = x[held] @ weights
            a[held] -= guess[:, :STUDIES]
            y[held] -= guess[:, STUDIES:]
        a, y = a[n:], y[n:]
        return ((count @ (a * y)) / (count @ (a * a))).mean(1) - 1

    first, found = json.loads(result_file.read_text()), {"volume": left(volume), "truth": left(m)}
    with np.load(readings_file) as seen:
        for detail in ("sharp", "blurred"):
            code = [codes(adni, detail, s) for s in SEEDS]
            for scan, views in SCANS.items():
                read = [seen[f"{('t1', 'flair')[v]}; {detail}"] for v in views]
                for name, more in (("code", []), ("reader", read)):
                    each = np.array([left(volume, *(c[v] for v in views), *more) for c in code])
                    found[f"{name}_{scan}_{detail}"] = np.array([each[runs[b], b].mean() for b in range(1 + DRAWS)])
    print("way | the project's reader | plain regression")
    far = 0.0
    for s, x in found.items():
        far = max(far, abs(x[0] - first["left"]["gentle"][s][0]))
        print(f"{s} | {first['left']['gentle'][s][0]:.3f} | {x[0]:.3f}")
    print("\n2 mm minus 1 mm | the project's reader | plain regression | the answer")
    for name in ("code", "reader"):
        for scan in SCANS:
            x = found[f"{name}_{scan}_blurred"] - found[f"{name}_{scan}_sharp"]
            gap = [x[0], *np.percentile(x[1:], [2.5, 97.5])]
            one, two, old = first["words"][f"{name}; {scan}"], word(gap), first["gap"]["gentle"][f"{name}; {scan}"]
            print(f"{name}, {scan} | {old[0]:+.3f} [{old[1]:+.3f}, {old[2]:+.3f}] {one} | {gap[0]:+.3f} [{gap[1]:+.3f}, {gap[2]:+.3f}] {two} | {one if one == two else 'CANNOT TELL (the two programs differ)'}")
    print(f"\nlargest difference between the two programs: {far:.3f}")
    print("RECOUNT DONE" if far <= FAR else f"RECOUNT FAILS: more than {FAR}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--readings", type=Path, required=True)
    a = p.parse_args()
    main(a.result, a.adni, a.readings)
