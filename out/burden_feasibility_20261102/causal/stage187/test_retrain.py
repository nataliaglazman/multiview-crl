"""Tests for stage 187's retrain.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage187/test_retrain.py
"""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import retrain as RT  # noqa: E402
import width as W  # noqa: E402

LOG = """2026-12-11 13:18:41 warm.py out/burden_feasibility_20261102/adni/bank_n4_96 cold 20000 2000 --pool tail
step     0 val top-1 0.096 (train 0.116) top-1@32 0.298 | GAP top-1 0.080 | held-out loss 5.663 | rank T1 4.2 | {}
step     0 readouts: batch_clean @32 0.250 | batch_jittered @32 0.183 | running_jittered top-1 0.058
step  2000 global 0.731 predict 0.272 1.11s/step
step  2000 val top-1 0.718 (train 0.835) top-1@32 0.913 | GAP top-1 0.651 | held-out loss 1.069 | {'global': 0.73}
step 20000 val top-1 0.887 (train 0.996) top-1@32 0.976 | GAP top-1 0.931 | held-out loss 0.707 | {'global': 0.013}
DONE
"""


def fake_reads(rng, names, groups=RT.GROUPS, boot=40):
    """r2 and resamples for every group's seeds and the image, per view, with a planted B1 gain and B2 loss."""
    m = len(names)
    base = rng.uniform(0.0, 0.4, m)
    shift = {"b1": 0.05, "b2": -0.04}
    r2, bs = {"image": {}}, {}
    for v in RT.VIEWS:
        r2["image"][v] = {"kernel": rng.uniform(0.0, 0.5, m)}
        bs[("image", v)] = r2["image"][v]["kernel"] + rng.normal(0, 0.01, (boot, m))
    for g in groups:
        for x in RT.labs(g):
            for v in RT.VIEWS:
                ref = {"b1": "c64", "b2": "c512"}.get(g)
                point = base + shift.get(g, 0.0) + rng.normal(0, 0.01, m) + (0.02 if g.startswith("ae") else 0.0)
                if ref is None:
                    point = base + rng.normal(0, 0.01, m) + (0.02 if g.startswith("ae") else 0.0)
                r2.setdefault(x, {})[v] = {"kernel": point, "linear": point - 0.05}
                bs[(x, v)] = point + rng.normal(0, 0.01, (boot, m))
    return r2, bs


class Verdicts(unittest.TestCase):
    def s(self, p, lo, hi):
        return {"point": p, "lo": lo, "hi": hi}

    def test_j(self):
        self.assertEqual(RT.verdict_j(self.s(0.04, 0.01, 0.07), 3), "the moves cost anatomy")
        self.assertEqual(RT.verdict_j(self.s(-0.04, -0.07, -0.01), 3), "the moves help")  # A2
        self.assertEqual(RT.verdict_j(self.s(0.005, -0.02, 0.025), 3), "not the moves")
        self.assertEqual(RT.verdict_j(self.s(0.02, 0.001, 0.04), 3), "partly")
        self.assertEqual(RT.verdict_j(self.s(-0.02, -0.04, -0.001), 3), "partly")
        self.assertTrue(RT.verdict_j(self.s(0.04, 0.01, 0.07), 1).startswith("not read"))

    def test_l(self):
        self.assertEqual(RT.verdict_l(self.s(0.04, 0.01, 0.07), 3), "under-trained")
        self.assertEqual(RT.verdict_l(self.s(-0.04, -0.07, -0.01), 2), "longer training costs anatomy")  # A2
        self.assertEqual(RT.verdict_l(self.s(-0.005, -0.03, 0.02), 3), "trained enough")
        self.assertEqual(RT.verdict_l(self.s(-0.005, -0.04, 0.02), 3), "unresolved")
        self.assertTrue(RT.verdict_l(self.s(0.04, 0.01, 0.07), 1).startswith("not read"))


class Statistics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(187)
        self.names = [f"ST{i}SV" for i in range(40)] + [W.LESION]
        self.r2, self.boot = fake_reads(rng, self.names)
        self.readable = np.maximum(self.r2["image"]["T1"]["kernel"], self.r2["image"]["FLAIR"]["kernel"]) >= W.READABLE
        m = len(self.names)
        self.sets = {"fossa": self.readable & (np.arange(m) < 12), "rest": self.readable & (np.arange(m) >= 12),
                     "top": self.readable & (np.arange(m) % 3 == 0), "bottom": self.readable & (np.arange(m) % 3 == 1),
                     "poles": self.readable & (np.arange(m) >= 38)}

    def test_m_replicates_width_statistics(self):
        """Stage 185's M comes from width.statistics; the reference codes' M here must be the same numbers."""
        st = RT.statistics(self.r2, self.boot, self.names, self.readable, self.sets)
        old = W.statistics(self.r2, self.boot, self.names)["M"]
        for g in RT.REFERENCE + ("c20", "ae20"):
            for k in ("point", "lo", "hi"):
                self.assertAlmostEqual(st["M"][g][k], old[g][k], places=12)

    def test_contrasts_are_paired_differences_of_m(self):
        st = RT.statistics(self.r2, self.boot, self.names, self.readable, self.sets)
        for name, (x, y) in RT.CONTRASTS.items():
            self.assertAlmostEqual(st["contrast"][name]["point"], st["M"][x]["point"] - st["M"][y]["point"], places=12)
        self.assertGreater(st["contrast"]["J"]["lo"], 0.03)  # the planted B1 gain
        self.assertLess(st["contrast"]["L"]["hi"], -0.02)  # the planted B2 loss
        self.assertEqual(st["sets"]["J"]["fossa_vs_rest"]["fossa"]["n"], int(self.sets["fossa"].sum()))
        self.assertEqual(set(st["sets"]["J"]["poles"]["measures"]), {self.names[j] for j in np.flatnonzero(self.sets["poles"])})
        self.assertEqual(len(st["lesion"]["b1"]["T1"]), 3)

    def test_missing_seeds_are_counted(self):
        r2 = {k: v for k, v in self.r2.items() if k not in ("b1_s1", "b1_s2")}
        st = RT.statistics(r2, self.boot, self.names, self.readable, self.sets)
        self.assertEqual(st["seeds"]["b1"], 1)
        self.assertTrue(RT.verdict_j(st["contrast"]["J"], st["seeds"]["b1"]).startswith("not read"))


class Logs(unittest.TestCase):
    def test_parse_evaluations(self):
        rows = RT.parse_evaluations(LOG)
        self.assertEqual([r["step"] for r in rows], [0, 2000, 20000])
        self.assertEqual(rows[-1], {"step": 20000, "val": 0.887, "train": 0.996, "heldout_loss": 0.707})

    def test_run_names(self):
        self.assertEqual(RT.run_name("c64", 42), "adni_n4_96_codebatch_predict1_c64_20k_j3_s42")
        self.assertEqual(RT.run_name("c512", 1), "adni_n4_96_codebatch_predict1_c512_20k_j3_s1")
        self.assertEqual(RT.run_name("b1", 2), "adni_n4_96_codebatch_predict1_c64_20k_j0_s2")
        self.assertEqual(RT.run_name("b2", 42), "adni_n4_96_codebatch_predict1_c512_40k_j3_s42")

    def test_code_paths_take_the_exported_retrained_seeds(self):
        with tempfile.TemporaryDirectory() as d:
            ex = Path(d) / "noaug64" / "exports"
            ex.mkdir(parents=True)
            for s in (42, 1):
                (ex / f"adni_n4_96_codebatch_predict1_c64_20k_j0_s{s}.npz").write_bytes(b"")
            a = types.SimpleNamespace(exports187=d, exports20="e20", ae20="a20", exports150="e150", ae_wide="aw")
            paths = RT.code_paths(a)
        self.assertEqual(RT.labs("b1", paths), ["b1_s42", "b1_s1"])
        self.assertEqual(RT.labs("b2", paths), [])
        self.assertEqual(paths["c64_s42"], "e150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s42.npz")


class Memorisation(unittest.TestCase):
    def test_wrapper_runs_stage_188s_measure_on_complete_groups(self):
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as d:
            n_tr, n_val, n_test, units = 90, 30, 30, 4
            ids = {k: np.array([f"X{k}{i}" for i in range(n)]) for k, n in (("train", n_tr), ("val", n_val),
                                                                          ("test", n_test))}
            z = rng.normal(size=(n_tr + n_val + n_test, units))
            paths = {}
            for s in (42, 1, 2):
                c = np.stack([z + 0.3 * rng.normal(size=z.shape) for _ in range(2)])
                p = Path(d) / f"c64_s{s}.npz"
                np.savez(p, ids_train=ids["train"], ids_val=ids["val"], ids_test=ids["test"], code_train=c[:, :n_tr],
                         code_val=c[:, n_tr:n_tr + n_val], code_test=c[:, n_tr + n_val:])
                paths[f"c64_s{s}"] = str(p)
            paths["b1_s42"] = paths["c64_s42"]  # an incomplete group is skipped
            out = RT.memorisation(paths)
        self.assertIn("skipped", out["b1"])
        self.assertEqual(out["c64"]["subjects"], {"train": n_tr, "new": n_val + n_test})
        row = out["c64"]["seeds"]["42"]
        self.assertTrue({"own", "shared", "whole", "memorised_share", "cross_seed"} <= set(row))
        lines = RT.memorisation_lines(out)
        self.assertTrue(any("skipped" in x or "of 3 seeds" in x for x in lines))


class Rules(unittest.TestCase):
    def test_end_to_end_and_replica_gate(self):
        rng = np.random.default_rng(9)
        names = [f"ST{i}SV" for i in range(30)] + [W.LESION]
        r2, boot = fake_reads(rng, names)
        readable = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"]) >= W.READABLE
        m = len(names)
        sets = {"fossa": readable & (np.arange(m) < 6), "rest": readable & (np.arange(m) >= 6),
                "top": readable & (np.arange(m) % 3 == 0), "bottom": readable & (np.arange(m) % 3 == 1),
                "poles": readable & (np.arange(m) >= 29)}
        st = RT.statistics(r2, boot, names, readable, sets)
        ev = {f"{g}_s{s}": RT.parse_evaluations(LOG) for g in RT.LOGGED for s in RT.SEEDS}
        rep = {"codes": {g: 3 for g in RT.GROUPS}, "subjects": {"train": 700, "heldout": 270}, "measures": m,
               "evaluations": ev, "whole": st, "own": st, "whole_heldout": st, "own_heldout": st}
        old = {key: {"M": {g: dict(st["M"][g]) for g in RT.REFERENCE},
                     "D": {"64": {"readable": {"point": 0.025}}, "512": {"readable": {"point": 0.061}}}}
               for key in ("whole", "own")}
        with tempfile.TemporaryDirectory() as d:
            sp, op, out = Path(d) / "score.json", Path(d) / "s185.json", Path(d) / "rules.txt"
            sp.write_text(json.dumps(rep))
            op.write_text(json.dumps(old))
            v = RT.rules(sp, op, out)
            self.assertEqual(v, {"replica": "holds", "J": "the moves cost anatomy", "L": "longer training costs anatomy"})
            text = out.read_text()
            self.assertIn("memorisation", text)
            self.assertIn("train − val top-1", text)
            old["own"]["M"]["ae512"]["point"] += 0.003
            op.write_text(json.dumps(old))
            v = RT.rules(sp, op, out)
            self.assertEqual(v, {"replica": "fails"})
            self.assertIn("not read (replica fails)", out.read_text())


if __name__ == "__main__":
    unittest.main()
