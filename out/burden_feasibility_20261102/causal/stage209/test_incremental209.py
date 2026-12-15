"""Tests for stage 209's incremental209.py. Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage209:\
out/burden_feasibility_20261102/causal/stage187:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
python -m unittest out/burden_feasibility_20261102/causal/stage209/test_incremental209.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import incremental209 as I  # noqa: E402
import subfields208 as S8  # noqa: E402

assert Path(I.__file__).resolve().parent == HERE and Path(S8.__file__).resolve().parent == HERE


def folds(n):
    import code_to_code as T

    return T.fold_list(n)


class Pipeline(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.n = 300
        a, f = rng.normal(size=(self.n, 5)), rng.normal(size=(self.n, 2))
        self.base = a @ rng.normal(size=(5, 40)) + 0.3 * rng.normal(size=(self.n, 40))
        self.y = np.column_stack([a[:, 0] + f[:, 0], a[:, 1] + f[:, 1]]) + 0.3 * rng.normal(size=(self.n, 2))
        self.fine_code = np.column_stack([f, rng.normal(size=(self.n, 6))])
        self.noise_code = rng.normal(size=(self.n, 8))

    def test_honest_residuals_are_out_of_fold(self):
        y = self.y.copy()
        r = I.honest_residuals(self.base, y)
        y2 = y.copy()
        y2[7] += 100.0  # a row's own target moves only its own residual (by exactly the change)
        r2 = I.honest_residuals(self.base, y2)
        self.assertAlmostEqual(r2[7, 0] - r[7, 0], 100.0, places=6)

    def test_no_held_row_sees_its_own_target(self):
        f = folds(self.n)
        pb, parts = I.base_parts(self.base, self.y, f)
        pc = I.with_code(self.fine_code, pb, parts)
        y2 = self.y.copy()
        i = f[0][0]
        y2[i] += 50.0
        pb2, parts2 = I.base_parts(self.base, y2, f)
        pc2 = I.with_code(self.fine_code, pb2, parts2)
        self.assertAlmostEqual(pb2[i, 0], pb[i, 0], places=8)
        self.assertAlmostEqual(pc2[i, 0], pc[i, 0], places=8)

    def test_a_code_holding_the_fine_part_gains_and_noise_does_not(self):
        import adni_anchors as A

        f = folds(self.n)
        pb, parts = I.base_parts(self.base, self.y, f)
        g_fine = A.r2(self.y, I.with_code(self.fine_code, pb, parts)) - A.r2(self.y, pb)
        g_noise = A.r2(self.y, I.with_code(self.noise_code, pb, parts)) - A.r2(self.y, pb)
        self.assertTrue(np.all(g_fine > 0.2))
        self.assertTrue(np.all(g_noise < 0.02))

    def test_verdicts_and_reading(self):
        g = {"point": .02, "lo": .01, "hi": .03}
        self.assertEqual(I.verdict_g(g, [.01, .02, .03], .01), "adds")
        self.assertEqual(I.verdict_g(g, [-.01, .02, .03], .01), "unresolved")
        self.assertEqual(I.verdict_g({"point": .005, "lo": -.01, "hi": .02}, [0, 0, 0], .01), "adds nothing detectable")
        self.assertIn("finer than FreeSurfer's table, and the 1 mm-only", I.reading("adds", "adds nothing detectable",
                                                                                     "carries"))
        self.assertEqual(I.reading("adds nothing detectable", "adds nothing detectable", "does not"),
                         "no code adds to the table; the 1 mm-only content is not this anatomy")
        self.assertEqual(I.reading("unresolved", "adds nothing detectable", "does not"), "described as it comes")


def write_exports(root, n_tr=150, n_he=70, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.array([f"{i % 900:03d}_S_{3000 + i}" for i in range(n_tr + n_he)])
    c = rng.normal(size=(n_tr + n_he, 5))
    for g, pattern in S8.GROUPS.items():
        for s in S8.SEEDS:
            path = Path(root) / pattern.format(s)
            path.parent.mkdir(parents=True, exist_ok=True)
            z = np.stack([np.tanh(c @ rng.normal(size=(5, 20))) + 0.3 * rng.normal(size=(n_tr + n_he, 20))
                          for _ in S8.VIEWS])
            np.savez(path, ids_train=ids[:n_tr], ids_val=ids[n_tr:n_tr + 40], ids_test=ids[n_tr + 40:],
                     code_train=z[:, :n_tr], code_val=z[:, n_tr:n_tr + 40], code_test=z[:, n_tr + 40:])
    return ids, c


def write_csv(path, rows):
    import csv

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Score(unittest.TestCase):
    def test_score_end_to_end_writes_aggregates_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids, c = write_exports(tmp)
            rng = np.random.default_rng(1)
            tables = Path(tmp) / "tables"
            tables.mkdir()
            rows = []
            for i, s in enumerate(ids):
                r = {"PTID": s, "EXAMDATE": "2020-01-10", "IMAGEUID_T1": "", "ICV": 1.4e6, "T2_QC_L": 3, "T2_QC_R": 3}
                r.update({f"{k}_VOL": float(np.exp(6 + 0.1 * c[i, j % 5] + 0.05 * rng.normal()))
                          for j, k in enumerate(S8.SUBFIELDS)})
                rows.append(r)
            write_csv(tables / S8.ASHS_FILE, rows)
            write_csv(tables / S8.TAU_FILE, [{"PTID": s, "PHC_SCANDATE": "2020-01-20", "PHC_TRACER": "FTP",
                                              "PHC_QC_IMAGE": "1", "CTX_ENTORHINAL_SUVR": float(np.exp(0.2 + 0.1 * c[i, 0])),
                                              "META_TEMPORAL_SUVR": 1.2} for i, s in enumerate(ids[:150])])
            table = {s: np.concatenate([c[i, :2], rng.normal(size=4)]) for i, s in enumerate(ids)}  # the table sees 2 of 5
            acq = {s: np.eye(3)[i % 3] for i, s in enumerate(ids)}
            out = Path(tmp) / "score.json"
            args = type("A", (), {"adni": tmp, "tables": str(tables), "anchors": "a", "freesurfer": "f",
                                  "manifest": "m"})()
            with patch.object(S8, "bank_scans", return_value={s: ("2020-01-10", None) for s in ids}), \
                    patch.object(S8, "covariates", return_value=(table, acq)), patch.object(I, "MIN_SUBJECTS", 100):
                I.score(out, args)
            text = out.read_text()
            self.assertFalse(any(s in text for s in ids))
            sc = json.loads(text)
            g = sc["subfields"]
            self.assertTrue(sc["gate_B"])
            self.assertEqual(len(g["base_r2"]), 14)
            self.assertGreater(g["M"]["C2"]["point"], 0.05)  # the codes hold the three latents the table lacks
            self.assertIn("P", g)
            self.assertIn("tau", sc)
            self.assertIn("alone", sc)


class Simulation(unittest.TestCase):
    def test_power_raises_g_and_p(self):
        with patch.object(I, "SIM_N", 400), patch.object(I, "SIM_TRAIN", 290):
            null = I.sim_run(4)
            p = I.sim_run(4, fine_1mm=0.10)
            g = I.sim_run(4, fine_all=0.10)
        self.assertGreater(p["P"]["point"], null["P"]["point"] + 0.03)
        self.assertGreater(g["G"]["C2"]["point"], null["G"]["C2"]["point"] + 0.03)

    def test_margins_and_power_summary(self):
        def row(g, p, f1=0.0, fa=0.0):
            s = {"point": g, "lo": g - .002, "hi": g + .002}
            return {"fine_1mm": f1, "fine_all": fa, "G": {"C2": s, "C1": s},
                    "G_seed": {"C2": {"a": g, "b": g, "c": g}, "C1": {"a": g, "b": g, "c": g}},
                    "P": {"point": p, "lo": p - .002, "hi": p + .002}}
        null = [row(-0.01 + 0.0002 * i, 0.0001 * i) for i in range(60)]
        sim = {"null": null, "power": [row(.05, .05, f1=p) for p in I.POWER_P for _ in range(20)]
               + [row(.05, 0, fa=I.POWER_G) for _ in range(20)]}
        sim["margins"] = I.margins(null)
        ps = I.power_summary(sim)
        self.assertEqual(ps["P at 0.02"]["carries"], 1.0)
        self.assertEqual(ps[f"G at {I.POWER_G}"]["adds (C2 and C1)"], 1.0)
        self.assertEqual(sum(ps["null"].values()), 60)


if __name__ == "__main__":
    unittest.main()
