"""Tests for stage 109's adni_twonn.py, on small synthetic exports (no ADNI data).

/home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage109 -p 'test_*.py'
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adni_twonn as T  # noqa: E402


def fake_bank(folder, n=60, units=8, latents=3, seed=0):
    """An export whose subjects s0..s{n-1} share ``latents`` numbers, a manifest and an anchor table. Subjects s0-s4 are
    excluded, s5-s9 have views more than 30 days apart, s10-s14 name other scans in the table."""
    rng = np.random.default_rng(seed)
    ids = np.array([f"s{i}" for i in range(n)])
    c = rng.standard_normal((n, latents)) @ rng.standard_normal((latents, units))
    codes = np.stack([c + 0.01 * rng.standard_normal((n, units)) for _ in range(2)]).astype(np.float32)
    splits = {"train": slice(0, 40), "val": slice(40, 50), "test": slice(50, n)}
    export = folder / "export.npz"
    np.savez(
        export,
        **{f"code_{k}": codes[:, s] for k, s in splits.items()},
        **{f"ids_{k}": ids[s] for k, s in splits.items()},
    )
    manifest, anchors = folder / "manifest.csv", folder / "anchors.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "t1_file", "flair_file", "excluded"])
        for i, sid in enumerate(ids):
            w.writerow([sid, f"{sid}_t1_brain.nii.gz", f"{sid}_flair.nii.gz", int(i < 5)])
    with open(anchors, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "t1_file", "flair_file", "pair_gap_days"])
        for i, sid in enumerate(ids):
            t1 = f"{sid}_other.nii.gz" if 10 <= i < 15 else f"{sid}_t1.nii.gz"
            w.writerow([sid, t1, f"{sid}_flair.nii.gz", 45 if 5 <= i < 10 else 3])
    return export, manifest, anchors


class Score(unittest.TestCase):
    def test_keeps_the_same_visit_subjects_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            export, manifest, anchors = fake_bank(Path(tmp))
            out = Path(tmp) / "twonn.json"
            report = T.score(out, manifest, anchors, [f"c8_s1={export}"])
            row = report["c8_s1"]
            self.assertEqual(row["units"], 8)
            self.assertEqual(row["counts"], {"export": 60, "fit": 25, "read": 20})  # s15-s39 fit, s40-s59 read
            self.assertLess(abs(row["twonn"] - 3), 1.0)
            for key in ("levina_bickel", "noise_ratio", "twonn_0.5", "twonn_0.25", "twonn_0.125"):
                self.assertIn(key, row)
            again = T.score(out, manifest, anchors, [f"c8_s1={Path(tmp) / 'missing.npz'}"])  # resumes: not re-read
            self.assertEqual(again["c8_s1"], json.loads(out.read_text())["c8_s1"])


class RuleW(unittest.TestCase):
    def test_verdicts(self):
        ref = 11.08
        self.assertEqual(T.rule_w({48: [11.5, 12.0, 11.0], 64: [12.2, 11.9, 12.5]}, ref)["verdict"], "levels off")
        self.assertEqual(T.rule_w({48: [12.0, 12.6, 13.1], 64: [14.1, 14.5, 13.9]}, ref)["verdict"], "keeps growing")
        self.assertEqual(T.rule_w({48: [12.0, 12.6, 13.1], 64: [13.0, 13.5, 13.9]}, ref)["verdict"], "unresolved")
        self.assertEqual(T.rule_w({48: [10.9, 10.5, 10.8], 64: [14.5, 14.6, 14.9]}, ref)["verdict"], "unresolved")
        self.assertEqual(T.rule_w({48: [12.0, 12.6], 64: [12.2]}, ref)["verdict"], "incomplete")

    def test_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = {
                "units": 48,
                "twonn": 12.0,
                "levina_bickel": 11.0,
                "noise_ratio": 0.02,
                "twonn_0.5": 12.1,
                "twonn_0.25": 12.5,
                "twonn_0.125": 11.9,
                "counts": {"fit": 1016, "read": 396},
            }
            a, b, ref = Path(tmp) / "a.json", Path(tmp) / "b.json", Path(tmp) / "r3.json"
            a.write_text(json.dumps({f"c48_s{s}": {**row, "twonn": 12.0 + s / 10} for s in (1, 2, 3)}))
            b.write_text(json.dumps({f"c64_s{s}": {**row, "units": 64, "twonn": 14.5} for s in (1, 2)}))
            ref.write_text(json.dumps({"R3": {"medians": {"16": 8.27, "20": 9.99, "24": 9.83, "32": 11.08}}}))
            rule, text = T.read([a, b], ref, Path(tmp) / "summary.txt")
            self.assertEqual(rule["verdict"], "keeps growing")
            self.assertIn("64: 14.50", text)
            self.assertTrue((Path(tmp) / "summary.txt").exists())


if __name__ == "__main__":
    unittest.main()
