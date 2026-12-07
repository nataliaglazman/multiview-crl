"""Tests for stage 138's shared_measures.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m pytest -q out/burden_feasibility_20261102/causal/stage138/test_shared_measures.py
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned adni_anchors.py (this folder's) comes first
import adni_anchors as A  # noqa: E402
import shared_measures as S  # noqa: E402

QC = ("OVERALLQC",) + S.LOBE_QC + S.SUBCORTICAL_QC
CODES = {"ST29SV": "SV", "ST37SV": "SV", "ST8SV": "SV", "ST24CV": "CV", "ST26CV": "CV", "ST24TA": "TA",
         "ST24SA": "SA"}


def subject(i):
    return f"011_S_{i:04d}"


def write_tables(folder, n=60, seed=0):
    """A stand-in UCSFFSX7 and stage 105 table. Subject 0 fails OVERALLQC, 1 a lobe's QC, 2 VENTQC; 3 has no FreeSurfer
    row; 4's row belongs to another subject; ST8SV is zero in a third of the rows."""
    rng = np.random.default_rng(seed)
    fs_rows, anchor_rows = [], []
    for i in range(n):
        icv = 1.5e6 * np.exp(rng.normal(0, 0.1))
        row = {"PTID": subject(i) if i != 4 else subject(999), "IMAGEUID": str(1000 + i), "FSVER": "7.4.1",
               "RUNDATE": "2025-01-01", "EXAMDATE": "2020-01-01", ICV_COLUMN: f"{icv:.1f}"}
        row.update({q: "Pass" for q in QC})
        if i == 0:
            row["OVERALLQC"] = "Fail"
        if i == 1:
            row["TEMPQC"] = "Fail"
        if i == 2:
            row["VENTQC"] = "Fail"
        for code, family in CODES.items():
            base = 2.5 if family == "TA" else 4000.0
            value = base * (icv / 1.5e6) ** 0.7 * np.exp(rng.normal(0, 0.1))
            row[code] = "0" if code == "ST8SV" and i % 3 == 0 else f"{value:.4f}"
        if i != 3:
            fs_rows.append(row)
        anchor_rows.append({"subject": subject(i), "fs_imageuid": "" if i == 3 else f"{1000 + i}.0"})
    fields = ["PTID", "IMAGEUID", "FSVER", "RUNDATE", "EXAMDATE", *QC, ICV_COLUMN, *CODES]
    with open(folder / "fs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(fs_rows)
    with open(folder / "anchors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subject", "fs_imageuid"])
        w.writeheader()
        w.writerows(anchor_rows)
    return folder / "anchors.csv", folder / "fs.csv"


ICV_COLUMN = S.ICV


class Targets(unittest.TestCase):
    def test_qc_presence_groups_and_adjustment(self):
        with tempfile.TemporaryDirectory() as tmp:
            anchors, fs = write_tables(Path(tmp))
            raw, cols, counts = S.raw_measures(anchors, fs)
        self.assertEqual(counts["OVERALLQC fail"], 1)
        self.assertEqual(counts["no FreeSurfer row"], 1)
        self.assertEqual(counts["other subject"], 1)
        self.assertNotIn(subject(0), raw)
        self.assertTrue(np.isnan(raw[subject(1)][1]["ST24TA"]) and not raw[subject(1)][2]["CV"])
        self.assertTrue(np.isfinite(raw[subject(1)][1]["ST29SV"]))
        self.assertTrue(np.isnan(raw[subject(2)][1]["ST29SV"]) and np.isfinite(raw[subject(2)][1]["ST24CV"]))
        self.assertEqual(sorted(c for c, _ in cols), sorted(CODES))
        ids = np.array([subject(i) for i in range(60)])
        groups, meta, dropped = S.targets(raw, cols, ids[:40], ids[40:], set(ids))
        self.assertEqual(list(dropped), ["ST8SV"])  # zero in a third of the rows; QC failures do not count against
        names = [g[0] for g in groups]
        self.assertEqual(names, [[S.ICV], ["ST29SV", "ST37SV"], ["ST24CV", "ST26CV", "ST24TA", "ST24SA"]])
        _, tr_sv, _, y_sv, _ = groups[1]
        _, tr_cx, _, y_cx, _ = groups[2]
        self.assertNotIn(2, tr_sv)  # VENTQC failed: no subcortical family
        self.assertIn(1, tr_sv)
        self.assertNotIn(1, tr_cx)  # a lobe failed: no cortical family
        self.assertIn(2, tr_cx)
        log_icv = np.log([raw[s][0] for s in ids[:40][tr_cx]])
        for j in range(y_cx.shape[1]):  # residualized on log ICV over the training rows
            self.assertLess(abs(np.corrcoef(log_icv, y_cx[:, j])[0, 1]), 1e-8)
        self.assertEqual(meta["ST24TA"]["family"], "TA")
        self.assertAlmostEqual(meta["ST24TA"]["median"], float(np.median(
            [raw[s][1]["ST24TA"] for s in ids[:40][tr_cx]])))


def stand_in_statistics(follows=True, small_deficit=True, spread=0.2, seed=0, boot=200):
    """R2 and bootstrap samples for every rule's representations: the contrastive codes' view gaps 0; the autoencoders'
    the image's (follows) or 0; the autoencoders 0.1 below the 14-unit chart on the smallest third of volumes."""
    rng = np.random.default_rng(seed)
    families = ["SV"] * 20 + ["CV"] * 20 + ["TA"] * 10 + ["SA"] * 10
    order = [f"ST{i}{f}" for i, f in enumerate(families)]
    meta = {m: {"family": f, "median": float(np.exp(rng.uniform(5, 12)))} for m, f in zip(order, families)}
    sizes = np.log([meta[m]["median"] for m in order])
    small = np.array([meta[m]["family"] in S.VOLUMES for m in order]) & (
        sizes <= np.quantile(sizes[[meta[m]["family"] in S.VOLUMES for m in order]], 1 / 3))
    gap = rng.uniform(-spread, spread, len(order))
    base = np.full(len(order), 0.4)
    curves = {("image", "T1"): base, ("image", "FLAIR"): base + gap}
    for label in S.PICKS + S.CHARTS:
        curves[(label, "T1")], curves[(label, "FLAIR")] = base, base.copy()
    for ae in S.AES:
        deficit = np.where(small, -0.1, 0.0) if small_deficit else np.zeros(len(order))
        curves[(ae, "T1")] = base + deficit
        curves[(ae, "FLAIR")] = base + deficit + (gap if follows else 0.0)
    r2, samples = {}, {}
    for (label, view), y in curves.items():
        r2.setdefault(label, {}).setdefault(view, {})["kernel"] = {m: float(v) for m, v in zip(order, y)}
        samples[(label, view)] = y[None] + rng.normal(0, 0.01, (boot, len(order)))
    labels = [k for k in r2 if k != "image"]
    return S.statistics(r2, samples, order, meta, labels)


class Rules(unittest.TestCase):
    def test_follows_and_falls_behind(self):
        v = S.verdicts({"statistics": stand_in_statistics()})
        self.assertEqual((v["S readable"], v["S1"], v["S2"], v["G"]), (True, "holds", "follows", "falls behind"))

    def test_no_difference(self):
        st = stand_in_statistics(follows=False, small_deficit=False)
        v = S.verdicts({"statistics": st})
        self.assertEqual((v["S1"], v["S2"]), ("holds", "no difference"))
        self.assertLess(abs(st["S"]["b"]["ae64"]["point"]), 0.05)

    def test_unreadable_when_the_scans_hardly_differ(self):
        v = S.verdicts({"statistics": stand_in_statistics(spread=0.002)})
        self.assertEqual((v["S readable"], v["S1"], v["S2"]), (False, "unreadable", "unreadable"))


def latent_codes(n, rotate, seed=0):
    """Two views' codes of the same 2-D content: the FLAIR code shifted and scaled, or turned by a rotation."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 2))
    w = rng.normal(size=(2, 4))
    t1 = z @ w + 0.05 * rng.normal(size=(n, 4))
    flair = z @ w + 0.05 * rng.normal(size=(n, 4))
    flair = flair @ np.linalg.qr(rng.normal(size=(4, 4)))[0] if rotate else 3.0 * flair + 2.0
    y = np.column_stack([z[:, 0] + 0.5 * z[:, 1] ** 2, np.sin(z[:, 1])])
    return np.stack([t1, flair]), y


class Transfer(unittest.TestCase):
    def test_shared_codes_transfer_and_a_map_rescues_a_rotation(self):
        codes, y = latent_codes(300, rotate=False)
        tr, he = np.arange(200), np.arange(200, 300)
        within = A.r2(y[he], A.predict(codes[0][tr], codes[0][he], y[tr])["kernel"])
        out = S.transfer(codes, codes, tr, he, y[tr], y[he])
        self.assertTrue(np.all(out["T1->FLAIR"]["a"] > 0.9 * within))
        codes, y = latent_codes(300, rotate=True)
        out = S.transfer(codes, codes, tr, he, y[tr], y[he])
        self.assertLess(np.mean(out["T1->FLAIR"]["a"]), 0.5 * np.mean(within))  # a random turn can spare one target
        self.assertTrue(np.all(out["T1->FLAIR"]["b"] > 0.9 * within))


class EndToEnd(unittest.TestCase):
    def test_run_writes_aggregates_and_rules_read_them(self):
        rng = np.random.default_rng(1)
        n_train, n_held = 150, 60
        ids = np.array([subject(i) for i in range(n_train + n_held)])
        z = rng.normal(size=(len(ids), 3))  # shared anatomy
        u = rng.normal(size=(2, len(ids), 2))  # what only one scan shows
        icv = 1.5e6 * np.exp(0.1 * z[:, 0])
        cols = [(f"ST{j}{f}", f) for j, f in enumerate(["SV"] * 6 + ["CV"] * 4 + ["TA"] * 3 + ["SA"] * 3)]
        raw = {}
        for i, s in enumerate(ids):
            values = {}
            for j, (code, family) in enumerate(cols):
                signal = z[i, j % 3] + 0.5 * u[j % 2, i, j % 2]
                values[code] = float((2.5 if family == "TA" else 100.0 * (j + 1)) * np.exp(0.1 * signal))
            raw[s] = (float(icv[i]), values, {f: True for f in S.FAMILIES})

        def code(views, width):
            w = rng.normal(size=(views[0].shape[1], width))
            return np.stack([v @ w + 0.05 * rng.normal(size=(len(ids), width)) for v in views])

        shared = code([z, z], 4)
        own = code([np.column_stack([z, u[0]]), np.column_stack([z, u[1]])], 5)
        image = code([np.column_stack([z, u[0]]), np.column_stack([z, u[1]])], 8)
        reps = {"image": ("image", 8, None, image[:, :n_train], image[:, n_train:])}
        for label in S.PICKS + S.CHARTS:
            reps[label] = ("code", 4, None, shared[:, :n_train], shared[:, n_train:])
        for label in S.AES:
            reps[label] = ("code", 5, None, own[:, :n_train], own[:, n_train:])
        noise = rng.normal(size=(2, len(ids), 4))
        reps["ae64" + A.UNTRAINED] = ("floor", 4, "ae64", noise[:, :n_train], noise[:, n_train:])
        report = S.run(reps, ids[:n_train], ids[n_train:], raw, cols, set(ids), boot_n=50)
        text = json.dumps(report)
        self.assertNotRegex(text, r"\d{3}_S_\d{4}")  # nothing per subject
        self.assertEqual(len(report["measures"]), len(cols) + 1)
        self.assertEqual(report["settings"]["boot"], 50)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "score.json"
            path.write_text(text)
            v = S.rules(path, Path(tmp) / "rules.txt")
            self.assertTrue((Path(tmp) / "rules.txt").read_text().startswith("== Stage 138"))
        self.assertEqual(set(v), {"replica", "S readable", "S1", "S2", "G"})
        ratios = report["transfer"]["ratios"]
        self.assertGreater(ratios[S.CHART14]["T1->FLAIR"]["a"]["median_ratio"], 0.8)


if __name__ == "__main__":
    unittest.main()
