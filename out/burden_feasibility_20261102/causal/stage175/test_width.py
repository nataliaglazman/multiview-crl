"""Tests for stage 175's width.py, on stand-in numbers (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage175/test_width.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import width as W  # noqa: E402


def stand_in(ae_gain=0.0, n_measures=40, boot=200, seed=0):
    """R2 per label and view: every code reads each measure at .30 (+ noise); the wide autoencoders gain ae_gain."""
    rng = np.random.default_rng(seed)
    r2, bt = {}, {}
    labs = ["image"] + [x for m in ("c", "ae") for w in W.WIDTHS for x in W.labels(m, w)]
    labs += [x for m in ("c", "ae") for w in W.WIDE for x in W.labels(m, w, reduced=True)]
    for lab in labs:
        base = 0.30 + (ae_gain if lab.startswith(("ae64", "ae512")) else 0.0)
        for v in W.VIEWS:
            point = base + 0.005 * rng.normal(size=n_measures)
            r2.setdefault(lab, {})[v] = {"kernel": point}
            bt[(lab, v)] = point + 0.01 * rng.normal(size=(boot, n_measures))
    names = [f"M{i}" for i in range(n_measures - 1)] + [W.LESION]
    return r2, bt, names


class Statistics(unittest.TestCase):
    def test_no_gain_and_level(self):
        r2, bt, names = stand_in()
        st = W.statistics(r2, bt, names)
        self.assertEqual(st["readable"], 40)
        self.assertEqual(W.verdict_w(st["dW"]["ae64"]), "no gain")
        self.assertEqual(W.verdict_m(st["D"]["64"]), "no difference")
        self.assertEqual(sorted(st["lesion"]["ae512"]), ["FLAIR", "T1"])

    def test_a_wider_autoencoder_that_reads_better_helps_and_leads(self):
        r2, bt, names = stand_in(ae_gain=0.06)
        st = W.statistics(r2, bt, names)
        self.assertEqual(W.verdict_w(st["dW"]["ae512"]), "helps")
        self.assertEqual(W.verdict_w(st["dW"]["c512"]), "no gain")
        self.assertEqual(W.verdict_m(st["D"]["512"]), "better")
        self.assertEqual(W.verdict_m(st["D"]["20"]), "no difference")


class Rules(unittest.TestCase):
    def test_end_to_end_and_precondition_c(self):
        r2, bt, names = stand_in(ae_gain=0.06)
        rep = {k: W.statistics(r2, bt, names, reduced=red) for k, red in
               (("whole", False), ("own", False), ("whole_top20", True), ("own_top20", True))}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "score.json").write_text(json.dumps(rep))
            for w in W.WIDE:
                for s in W.SEEDS:
                    stopped = "cap" if (w == 512 and s == 2) else "patience"
                    (d / f"training_ae96_u{w}_s{s}.json").write_text(json.dumps(
                        {"views": {"t1": {"stopped": "patience"}, "flair": {"stopped": stopped}}}))
            v = W.rules(d / "score.json", d, d / "rules.txt")
            self.assertEqual((v["C"]["64"], v["C"]["512"]), (True, False))
            self.assertEqual(v["W_whole_ae64"], "helps")
            self.assertEqual((v["W_whole_ae512"], v["M_whole_512"]), ("not read", "not read"))
            self.assertEqual(v["W_whole_c512"], "no gain")  # the contrastive side does not depend on part A
            self.assertTrue((d / "rules.txt").read_text().startswith("== Stage 175"))


if __name__ == "__main__":
    unittest.main()
