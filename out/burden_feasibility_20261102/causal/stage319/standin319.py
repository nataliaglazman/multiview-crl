"""Stage 319's tests: made-up scans at 32 voxels, laid out as the two real banks. No real scan or subject is used; the
FreeSurfer rows are real rows' numbers under made-up names.

  python standin319.py OUT        writes OUT/bank (as bank_n4_96) and OUT/visits (as visits319.py builds)
"""

import csv
import sys
from pathlib import Path

import numpy as np

SIZE = 32
COUNTS = {"train": (72, 50), "val": (46, 40), "test": (10, 6)}  # in the bank, of them with two visits
OUTSIDE = 4


def smooth(rng, n):
    x = rng.standard_normal((n, 8, 8, 8)).astype(np.float32)
    return np.repeat(np.repeat(np.repeat(x, 4, 1), 4, 2), 4, 3)


def main():
    out = Path(sys.argv[1])
    (out / "bank").mkdir(parents=True)
    (out / "visits").mkdir()
    rng = np.random.default_rng(319)
    grid = np.indices((SIZE,) * 3) - SIZE / 2 + 0.5
    brain = ((grid / np.array([13, 14, 12])[:, None, None, None]) ** 2).sum(0) < 1
    people, rows = {}, []
    k = 0
    for split, (n, two) in {**COUNTS, "outside": (OUTSIDE, OUTSIDE)}.items():
        for i in range(n):
            people[f"998_S_{k:04d}"] = (split, i < two)
            k += 1
    person = {s: (smooth(rng, 1)[0], smooth(rng, 1)[0]) for s in people}

    def scans(s, change):
        base, other = person[s]
        extra = smooth(rng, 1)[0]
        t1 = base + change * extra + 0.2 * rng.standard_normal((SIZE,) * 3)
        flair = np.tanh(base) + 0.5 * other + change * extra + 0.2 * rng.standard_normal((SIZE,) * 3)
        return [np.where(brain, (x - x[brain].mean()) / x[brain].std(), 0).astype(np.float16) for x in (t1, flair)]

    first = {s: scans(s, 0.0) for s in people}
    for split in COUNTS:
        ids = [s for s, (w, _) in people.items() if w == split]
        for v, view in enumerate(("t1", "flair")):
            np.save(out / "bank" / f"{split}_{view}.npy", np.stack([first[s][v] for s in ids]))
        np.save(out / "bank" / f"{split}_ids.npy", np.array(ids, dtype="<U11"))
    two = sorted(s for s, (_, t) in people.items() if t)
    again = {s: [np.where(brain, x + 0.05 * rng.standard_normal(x.shape), 0).astype(np.float16) for x in first[s]] for s in two}
    second = {s: scans(s, 0.4) for s in two}
    for v, view in enumerate(("t1", "flair")):
        np.save(out / "visits" / f"visit1_{view}.npy", np.stack([again[s][v] for s in two]))
        np.save(out / "visits" / f"visit2_{view}.npy", np.stack([second[s][v] for s in two]))
    np.save(out / "visits" / "done.npy", np.ones((len(two), 2, 2), bool))
    keep = np.ones(len(two), bool)  # one person in ten has visits that do not line up
    keep[::10] = False
    np.save(out / "visits" / "keep.npy", keep)
    np.save(out / "visits" / "alignment.npy", np.where(keep, 0.9, 0.3)[:, None] * np.ones((1, 2)))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import adni_anchors as AA

    table = Path.home() / "projects/siemens/data_adni/freesurfer.csv"
    by_image, _, _ = AA.freesurfer_rows(table)
    uids = [u for u, r in by_image.items() if str(r["OVERALLQC"]).strip().lower() == "pass"][: 2 * len(people)]
    for i, s in enumerate(two):
        rows.append({"subject": s, "fs_uid1": uids[2 * i], "fs_uid2": uids[2 * i + 1],
                     "scanner1": "A", "scanner2": "A" if i % 4 else "B"})
    with open(out / "visits" / "people.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "anchors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subject", "fs_imageuid"])
        w.writeheader()
        w.writerows({"subject": s, "fs_imageuid": uids[-1 - i]} for i, s in enumerate(people))
    print(f"{len(people)} made-up people, {len(two)} with two visits")


if __name__ == "__main__":
    main()
