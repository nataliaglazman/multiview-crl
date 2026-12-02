"""Tests for stage 106's adni_audit.py, on synthetic codes in ADNI's layout (fake IDs; no ADNI data).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        python -m unittest discover -s out/burden_feasibility_20261102/causal/stage106 -p 'test_*.py'
"""

import csv
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adni_audit as AU  # noqa: E402

ID = re.compile(r"\d{3}_S_\d+")


def shared_codes(n, shared, units, noise, rng):
    """(2, n, units): ``shared`` latent directions both views carry, the other units independent per view."""
    z = rng.standard_normal((n, shared))
    views = []
    for _ in range(2):
        x = noise * rng.standard_normal((n, units))
        x[:, :shared] += z @ rng.standard_normal((shared, shared))
        views.append(x)
    return np.stack(views)


class Pieces(unittest.TestCase):
    def test_cca_matches_chart_check(self):
        import chart_check

        rng = np.random.default_rng(1)
        a, b = rng.standard_normal((300, 6)), rng.standard_normal((300, 6))
        b[:, :2] += a[:, :2]
        for mine, theirs in zip(AU.cca(a, b), chart_check.cca(a, b)):
            np.testing.assert_allclose(mine, theirs, atol=1e-12)

    def test_scan_name_matches_adni_anchors(self):
        import adni_anchors

        for name in ("123_S_4567_Sagittal_3D_FLAIR_20190312101530_7_RAS.nii.gz",
                     "123_S_4567_Accelerated_Sagittal_MPRAGE_MSV21_5_RAS_brain_stripped.nii.gz",
                     "123_S_4567_MPRAGE__GRAPPA2_3a_RAS_brain.nii.gz"):
            self.assertEqual(AU.scan_name(name), adni_anchors.scan_name(name))
            self.assertEqual(AU.scan_name("/some/folder/" + name), adni_anchors.scan_name(name))

    def test_family(self):
        self.assertEqual(AU.family("123_S_4567_Sagittal_3D_FLAIR_20190312101530_7_RAS.nii.gz"), "sagittal_3d_flair")
        self.assertEqual(AU.family("123_S_4567_Accelerated_Sagittal_MPRAGE_MSV21_5_RAS_brain_stripped.nii.gz"),
                         "accelerated_sagittal_mprage_msv21")
        self.assertEqual(AU.family("123_S_4567_MPRAGE__GRAPPA2_3a_RAS.nii.gz"), "mprage_grappa2")
        self.assertEqual(AU.family("odd.nii.gz"), "unparsed")

    def test_curve_counts_the_shared_directions(self):
        rng = np.random.default_rng(0)
        codes = shared_codes(1000, 4, 10, 0.3, rng)
        model = AU.fit_cca(codes[:, :600])
        row = AU.curve(*AU.variates(model, codes[:, 600:]), np.random.default_rng(0))
        self.assertEqual(row["d"]["0.5"], 4)
        self.assertEqual(row["drop_after"], 4)
        self.assertGreater(row["largest_drop"], 0.5)
        self.assertLess(row["after_drop_max"], 0.3)
        self.assertEqual(row["above_null"], 4)
        self.assertEqual(len(row["held"]), 10)

    def test_rules(self):
        def bank_report(d8):
            return {f"w{w}_s{s}": {"d": {"0.8": d8[w]}} for w in (16, 24, 32) for s in range(5)}

        self.assertEqual(AU.rule_a0(bank_report({16: 7, 24: 8, 32: 6}))["verdict"], "works")
        self.assertEqual(AU.rule_a0(bank_report({16: 14, 24: 18, 32: 24}))["verdict"], "fails")
        self.assertEqual(AU.rule_a0(bank_report({16: 9, 24: 10, 32: 11}))["verdict"], "unresolved")
        self.assertEqual(AU.rule_a0({"w16_s1": {"d": {"0.8": 7}}})["verdict"], "incomplete")

        def a(drop, after):
            return {"A": {"largest_drop": drop, "after_drop_max": after}}

        codes = {"c32_s42": a(0.3, 0.4), "c32_s1": a(0.25, 0.45), "c32_s2": a(0.05, 0.9)}
        self.assertEqual(AU.rule_a1(codes)["verdict"], "gap")
        codes = {"c32_s42": a(0.05, 0.9), "c32_s1": a(0.08, 0.9), "c32_s2": a(0.3, 0.4)}
        self.assertEqual(AU.rule_a1(codes)["verdict"], "continuum")
        codes = {"c32_s42": a(0.15, 0.9), "c32_s1": a(0.12, 0.9), "c32_s2": a(0.3, 0.4)}
        self.assertEqual(AU.rule_a1(codes)["verdict"], "unresolved")

        def c(before, after, site_t1=0.5, site_flair=0.5, null=0.1):
            cell = lambda acc: {"balanced_accuracy": acc, "null95": null}  # noqa: E731
            return {"A": {"d": {"0.8": before}}, "A_scanner_removed": {"d": {"0.8": after}},
                    "B": {"T1": {"site": cell(site_t1), "t1_protocol": cell(0.1), "adni4_protocol": cell(0.1)},
                          "FLAIR": {"site": cell(site_flair), "t1_protocol": cell(0.1), "adni4_protocol": cell(0.1)}}}

        codes = {"c20_s42": c(15, 11), "c20_s1": c(15, 12), "c20_s2": c(15, 15)}
        self.assertEqual(AU.rule_a2(codes)["verdict"], "works")
        codes = {"c20_s42": c(15, 15), "c20_s1": c(15, 14), "c20_s2": c(15, 10)}
        self.assertEqual(AU.rule_a2(codes)["verdict"], "fails")
        codes = {"c20_s42": c(15, 13), "c20_s1": c(15, 13), "c20_s2": c(15, 10)}
        self.assertEqual(AU.rule_a2(codes)["verdict"], "unresolved")
        codes = {"c20_s42": c(1, 1), "c20_s1": c(1, 1, site_flair=0.15), "c20_s2": c(1, 1, 0.12, 0.12)}
        self.assertEqual(AU.rule_b1(codes)["verdict"], "unresolved")  # works in 1 (s42), fails in 1 (s2)
        codes = {"c20_s42": c(1, 1), "c20_s1": c(1, 1), "c20_s2": c(1, 1, 0.12, 0.12)}
        self.assertEqual(AU.rule_b1(codes)["verdict"], "works")
        codes = {"c20_s42": c(1, 1, 0.12, 0.12), "c20_s1": c(1, 1, 0.14, 0.11), "c20_s2": c(1, 1)}
        self.assertEqual(AU.rule_b1(codes)["verdict"], "fails")


class EndToEnd(unittest.TestCase):
    """A fake ADNI layout: 400 subjects at four sites; three shared latents plus a site effect both views share."""

    @classmethod
    def setUpClass(cls):
        cls.saved = (AU.BOOT, AU.NULL, AU.SHUFFLES)
        AU.BOOT, AU.NULL, AU.SHUFFLES = 100, 50, 10
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        rng = np.random.default_rng(3)
        n = 400
        sites = np.repeat(["011", "022", "033", "044"], n // 4)
        ids = [f"{s}_S_{1000 + i}" for i, s in enumerate(sites)]
        split = np.array(["train"] * 280 + ["val"] * 60 + ["test"] * 60)
        rng.shuffle(split)
        gap = np.zeros(n)
        held = np.flatnonzero(split != "train")
        gap[held[:30]] = 400  # views more than a year apart
        gap[held[30:35]] = 100
        z = rng.standard_normal((n, 3))
        site_effect = np.eye(4)[np.searchsorted(["011", "022", "033", "044"], sites)] @ rng.standard_normal((4, 2)) * 2
        codes = np.stack([np.concatenate([z @ np.linalg.qr(rng.standard_normal((3, 3)))[0] + 0.3 * rng.standard_normal((n, 3)),
                                          site_effect + 0.3 * rng.standard_normal((n, 2)),
                                          rng.standard_normal((n, 3))], 1) for _ in range(2)])
        out = root / "stage90" / "c" / "exports"
        out.mkdir(parents=True)
        arrays = {}
        for s in ("train", "val", "test"):
            rows = np.flatnonzero(split == s)
            arrays[f"code_{s}"] = codes[:, rows].astype(np.float32)
            arrays[f"ids_{s}"] = np.array([ids[i] for i in rows])
        np.savez_compressed(out / "adni_codebatch_predict1_c20_20k_s42.npz", **arrays)
        t1 = [f"{sid}_Accelerated_Sagittal_MPRAGE{'_MSV21' if i % 2 else ''}_5_RAS" for i, sid in enumerate(ids)]
        flair = [f"{sid}_Sagittal_3D_FLAIR_20190312101530_7_RAS" if i % 3 else f"{sid}_Sagittal_3D_FLAIR_7_RAS"
                 for i, sid in enumerate(ids)]
        with open(root / "manifest.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["subject", "group", "split", "excluded", "t1_file", "flair_file"])
            for i, sid in enumerate(ids):
                w.writerow([sid, ["CN", "MCI", "AD"][i % 3], split[i], "0",
                            t1[i] + "_brain_stripped.nii.gz", flair[i] + "_brain_stripped.nii.gz"])
            w.writerow(["099_S_0001", "CN", "train", "1", "x.nii.gz", "y.nii.gz"])  # excluded
        with open(root / "anchors.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["subject", "t1_file", "flair_file", "pair_gap_days", "field_strength", "phase"])
            for i, sid in enumerate(ids):
                if i in (0, 1):
                    continue  # not in the table
                t1_name = t1[i] + ".nii.gz" if i not in (2, 3) else f"{sid}_MPRAGE_9_RAS.nii.gz"  # other scans
                w.writerow([sid, t1_name, flair[i] + ".nii.gz", "" if i == 4 else int(gap[i]), "3",
                            "ADNI4" if i % 2 else "ADNI3"])
        cls.ids = ids
        cls.out = root / "audit.json"
        AU.audit(cls.out, root / "stage90", root / "manifest.csv", root / "anchors.csv", jobs=2, only=["c20_s42"])
        cls.report = json.loads(cls.out.read_text())
        cls.text = AU.read(cls.out)

    @classmethod
    def tearDownClass(cls):
        AU.BOOT, AU.NULL, AU.SHUFFLES = cls.saved
        cls.tmp.cleanup()

    def test_nothing_per_subject(self):
        raw = self.out.read_text()
        self.assertIsNone(ID.search(raw))
        self.assertIsNone(ID.search(self.text))

    def test_selection(self):
        s = self.report["selection"]
        self.assertEqual(s["kept, not in the table"], 2)
        self.assertEqual(s["kept, the table names other scans"], 2)
        self.assertEqual(s["same scans, visit unknown"], 1)
        counts = self.report["codes"]["c20_s42"]["counts"]
        self.assertTrue(25 <= counts["held out, views more than a year apart"] <= 30)  # a few of the 30 are left out
        self.assertEqual(counts["left out by the table check"], 4)
        self.assertEqual(counts["fit"] + counts["read"], counts["same visit"])

    def test_curve_and_scanner(self):
        row = self.report["codes"]["c20_s42"]
        self.assertEqual(row["units"], 8)
        self.assertEqual(row["A"]["d_point"]["0.5"], 5)  # three latents and the two site directions
        self.assertLessEqual(row["A_scanner_removed"]["d_point"]["0.5"], 3)  # the site directions go
        self.assertGreater(AU.margin(row, "site", "T1"), 0.10)
        self.assertGreater(AU.margin(row, "site", "FLAIR"), 0.10)
        self.assertEqual(row["labels"]["site"]["classes"], 4)
        self.assertEqual(row["labels"]["protocol_families"]["flair_protocol"], ["sagittal_3d_flair"])
        self.assertIn("skipped", row["B"]["T1"]["flair_protocol"])  # one family only
        self.assertIn("skipped", row["B"]["T1"]["field_strength"])
        self.assertEqual(row["labels"]["adni4_protocol"]["classes"], 2)
        self.assertGreaterEqual(sum(v >= 0.30 for v in row["B"]["scanner_share"]), 2)
        self.assertIn("held", row["A3_far"])


if __name__ == "__main__":
    unittest.main()
