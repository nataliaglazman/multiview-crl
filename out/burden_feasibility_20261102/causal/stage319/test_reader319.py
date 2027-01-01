"""Stage 319: score319.anatomy with stage 251's reader really running, on made-up scans and codes of made-up people. Their
FreeSurfer values are real rows of the PC's table under invented names. Arm S's codes carry those values with less noise
than arm F's, so F minus S must come out clearly negative. Two seeds, about a minute."""
import argparse
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "stage251"), str(HERE.parent / "stage187"), str(ROOT),
                str(ROOT.parents[1] / "out/regional_pilot_20261028/shim"), str(ROOT.parents[1])]
import adni_anchors as AA  # noqa: E402
import residual  # noqa: E402
import score319 as S  # noqa: E402
import shared_measures as SM  # noqa: E402

TABLE = Path.home() / "projects/siemens/data_adni/freesurfer.csv"
SPLITS = {"train": 150, "val": 50, "test": 40}
UNITS, HOLDS, SIZE = 48, 10, 24


def write(root, noise, seed=0):
    """The bank, tables and exports the reader opens; returns its arguments and the codes' paths."""
    g = np.random.default_rng([319, seed])
    by_image, by_subject, columns = AA.freesurfer_rows(TABLE)
    regions = AA.thickness_regions(columns)
    n = sum(SPLITS.values())
    rows = []
    for person in sorted(by_subject):
        for row in by_subject[person]:
            fails = [k for k in row if k.endswith("QC") and str(row[k]).strip().lower() == "fail"]
            values = AA.anchors_of(row, regions)
            if not fails and all(np.isfinite(v) for v in values.values()):
                rows.append((row, values))
                break
        if len(rows) == n:
            break
    names = [f"998_S_{i:04d}" for i in g.permutation(n)]
    with open(root / "freesurfer.csv", "w", newline="") as f, open(root / "anchors.csv", "w", newline="") as h, \
            open(root / "manifest.csv", "w", newline="") as m:
        w = csv.DictWriter(f, fieldnames=columns)
        a = csv.DictWriter(h, fieldnames=["subject", "fs_imageuid", "pair_gap_days", "t1_file", "flair_file", *AA.ANCHORS])
        b = csv.DictWriter(m, fieldnames=["subject", "excluded", "t1_file", "flair_file"])
        for x in (w, a, b):
            x.writeheader()
        for name, (row, values) in zip(names, rows):
            w.writerow({**row, "PTID": name})
            files = {"t1_file": f"{name}_t1.nii.gz", "flair_file": f"{name}_flair.nii.gz"}
            a.writerow({"subject": name, "fs_imageuid": row["IMAGEUID"], "pair_gap_days": 0, **files, **values})
            b.writerow({"subject": name, "excluded": 0, **files})
    raw, cols, _ = SM.raw_measures(root / "anchors.csv", root / "freesurfer.csv")
    table = np.array([[raw[s][1][c] for c, _ in cols] for s in names], float)
    icv = np.log([raw[s][0] for s in names])
    table = np.where(np.isfinite(table), table, np.nanmean(table, 0))
    table -= np.outer(icv - icv.mean(), (icv - icv.mean()) @ (table - table.mean(0)) / ((icv - icv.mean()) ** 2).sum())
    table = (table - table.mean(0)) / (table.std(0) + 1e-12)
    u, s, _ = np.linalg.svd(table, full_matrices=False)
    facts = u[:, :HOLDS] * np.sqrt(n) * (s[:HOLDS] / s[0]) ** 0.5
    grid = np.indices((SIZE,) * 3) - SIZE / 2 + 0.5
    brain = ((grid / (SIZE * 0.42)) ** 2).sum(0) < 1
    at, start = {}, 0
    for split, k in SPLITS.items():
        at[split], start = np.arange(start, start + k), start + k
    (root / "bank").mkdir()
    for key in ("t1", "flair"):
        maps = np.repeat(np.repeat(np.repeat(g.standard_normal((HOLDS, 6, 6, 6)), 4, 1), 4, 2), 4, 3)
        scans = np.tensordot(facts, maps, 1) + g.standard_normal((n, *(SIZE,) * 3))
        scans = np.where(brain, scans, 0).astype(np.float16)
        train = np.stack([residual.standard(x.astype(np.float32), brain) for x in scans[at["train"]]])
        _, _, vt = np.linalg.svd(train - train.mean(0), full_matrices=False)
        np.savez(root / "bank" / f"basis_{key}.npz", mean=train.mean(0), basis=vt[:64].T)
        for split, i in at.items():
            np.save(root / "bank" / f"{split}_{key}.npy", scans[i])
    for split, i in at.items():
        np.save(root / "bank" / f"{split}_ids.npy", np.array([names[j] for j in i]))
    paths = {}
    for arm in S.ARMS:
        for run in S.SEEDS:
            code = np.stack([facts @ np.linalg.qr(g.standard_normal((UNITS, HOLDS)))[0].T + noise[arm] * g.standard_normal((n, UNITS))
                             for _ in range(2)]).astype(np.float32)
            paths[f"{arm}_s{run}"] = str(root / f"{arm}_{run}.npz")
            np.savez(paths[f"{arm}_s{run}"], **{f"code_{s}": code[:, i] for s, i in at.items()},
                     **{f"ids_{s}": np.array([names[j] for j in i]) for s, i in at.items()})
    a = argparse.Namespace(bank2=str(root / "bank"), anchors=str(root / "anchors.csv"), freesurfer=str(root / "freesurfer.csv"),
                           manifest=str(root / "manifest.csv"))
    return a, paths


class Reader(unittest.TestCase):
    def setUp(self):
        self.seeds, S.SEEDS = S.SEEDS, (42, 1)

    def tearDown(self):
        S.SEEDS = self.seeds

    def test_the_real_reader_gives_f_minus_s(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, paths = write(Path(tmp), {"S": 0.1, "F": 0.6})
            found = S.anatomy(a, paths)
        self.assertTrue(120 < found["people"]["train"] <= 150 and 70 < found["people"]["heldout"] <= 90)  # it needs every measure
        for table in ("whole", "own"):
            r = found[table]
            self.assertGreater(r["readable"], 0)
            self.assertEqual(sorted(r["M"]), ["F", "S"])
            d = r["F minus S"]["heldout"]
            self.assertAlmostEqual(d["point"], r["M"]["F"]["heldout"]["point"] - r["M"]["S"]["heldout"]["point"], places=9)
        d = found["whole"]["F minus S"]["heldout"]
        self.assertLess(d["point"], -S.MARGIN)
        self.assertLess(d["hi"], 0)


if __name__ == "__main__":
    unittest.main()
