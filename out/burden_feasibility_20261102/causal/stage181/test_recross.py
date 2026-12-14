"""Tests for stage 181's recross.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \\
    python -m unittest out/burden_feasibility_20261102/causal/stage181/test_recross.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recross as RC  # noqa: E402
import verify as VF  # noqa: E402


def stand_in(rng, n_tr=300, n_he=150, d=20, eps_tr=0.05, eps_he=0.3, label_noise=0.7):
    z = rng.normal(size=(n_tr + n_he, d))
    eps = np.r_[np.full(n_tr, eps_tr), np.full(n_he, eps_he)][:, None]
    views = np.stack([z + eps * rng.normal(size=z.shape), z + eps * rng.normal(size=z.shape)])
    return z, ("code", d, None, views[:, :n_tr], views[:, n_tr:])


class Readout(unittest.TestCase):
    def test_columns_match_the_per_column_k_prime(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(250, 12))
        y = np.column_stack([np.tanh(x[:, 0]), x[:, 1] * x[:, 2], rng.normal(size=250), x[:, 3]])
        y = y + 0.3 * rng.normal(size=y.shape)
        tr, he = slice(0, 180), slice(180, None)
        fast = RC.predict_k(x[tr], x[he], y[tr])
        slow = VF.predict_prime(x[tr], x[he], y[tr])
        np.testing.assert_allclose(fast["kernel"], slow["kernel"], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(fast["linear"], slow["linear"], rtol=1e-6, atol=1e-8)

    def test_cross_fitting_passes_check_s_where_training_to_new_fails(self):
        """Stage 177's pattern: views closer on training subjects. Cross-fitted over all subjects, both views side by
        side read about as well as one."""
        import code_to_code as T

        rng = np.random.default_rng(1)
        z, rep = stand_in(rng)
        y = (np.tanh(z[:, 0]) + 0.5 * z[:, 1] * z[:, 2] + 0.7 * rng.normal(size=len(z)))[:, None]
        reps = {"t": ("target", 1, None, np.stack([y[:300]] * 2), np.stack([y[300:]] * 2)), "x": rep}
        reps["x|both"] = __import__("both_views").both(rep)
        folds, counts = T.fold_list(450), T.counts_of(450, 20, seed=1)
        one, _, _ = RC.cross_pair(reps, "t", "x", folds, counts, 300)
        two, _, _ = RC.cross_pair(reps, "t", "x|both", folds, counts, 300)
        for view in RC.VIEWS:
            self.assertGreater(two[view]["kernel"], one[view]["kernel"] - RC.S_MARGIN)


class Rules(unittest.TestCase):
    def g(self, p, lo, hi):
        return {"point": p, "lo": lo, "hi": hi}

    def design(self, both64, both16, s_pass=True):
        return {"S_pass": s_pass, "G": {"same": {"ae64": self.g(0.14, 0.12, 0.16), "ae16": self.g(0.10, 0.09, 0.11)},
                                        "both": {"ae64": both64, "ae16": both16}}}

    def test_v_prime(self):
        self.assertEqual(RC.verdict_v_prime(self.design(self.g(0.08, 0.06, 0.10), self.g(0.06, 0.05, 0.07))),
                         "survives")
        self.assertEqual(RC.verdict_v_prime(self.design(self.g(0.08, 0.06, 0.10), self.g(0.01, 0.0, 0.02))), "partly")
        self.assertEqual(RC.verdict_v_prime(self.design(self.g(0.01, -0.01, 0.03), self.g(0.0, -0.01, 0.02))),
                         "per scan only")
        self.assertEqual(RC.verdict_v_prime(self.design(self.g(0.08, 0.06, 0.10), self.g(0.06, 0.05, 0.07), False)),
                         "not read (check S fails)")

    def test_rules_end_to_end_with_check_sw(self):
        cell = lambda p: {"point": p, "lo": p - 0.01, "hi": p + 0.01}  # noqa: E731
        def part(m512_ae, top512_ae):
            st = {"readable": 10, "M": {}, "dW": {}, "D": {}}
            for m in ("c", "ae"):
                for w in (20, 64, 512):
                    st["M"][f"{m}{w}"] = cell(m512_ae if (m, w) == ("ae", 512) else 0.2)
                for w in (64, 512):
                    st["dW"][f"{m}{w}"] = cell(0.0)
            for w in (20, 64, 512):
                st["D"][str(w)] = cell(0.0)
            top = json.loads(json.dumps(st))
            top["M"]["ae512"] = cell(top512_ae)
            return st, top
        b = {"subjects": {"train": 10, "heldout": 5}, "measures": 3}
        for key in ("whole", "own"):
            b[key], b[key + "_top20"] = part(-0.5, 0.2)
        design = self.design(self.g(0.08, 0.06, 0.10), self.g(0.01, 0.0, 0.02))
        design.update({"S": {}, "G_heldout": {m: {"ae64": 0.0, "ae16": 0.0} for m in RC.MODES}})
        rep = {"A": {"subjects": 15, "train": 10, "one_mm_seeds": [1, 2], "154": design}, "B": b}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "score.json"
            p.write_text(json.dumps(rep))
            v = RC.rules(p, tmp, Path(tmp) / "rules.txt")
        self.assertEqual(v["V_prime"], "partly")
        self.assertEqual(v["W_whole_ae512"], "not read (check S_w fails)")
        self.assertEqual(v["M_own_512"], "not read (check S_w fails)")
        self.assertEqual(v["W_whole_c512"], "no gain")
        self.assertEqual(v["M_whole_64"], "not read")  # precondition C: no training records in tmp


if __name__ == "__main__":
    unittest.main()
