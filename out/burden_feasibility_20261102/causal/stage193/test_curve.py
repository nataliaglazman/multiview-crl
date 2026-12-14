"""Tests for stage 193's curve.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage193:\
out/burden_feasibility_20261102/causal/stage187:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage193/test_curve.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import curve as C  # noqa: E402


def m_block(train, held, samples):
    return {"seeds": 3, "all": {"point": held, "lo": held - 0.01, "hi": held + 0.01}, "train": train,
            "heldout": {"point": held, "lo": held - 0.01, "hi": held + 0.01}, "heldout_samples": list(samples)}


def fake_whole(train, held, rng, noise=0.003):
    """U groups with given training-subject and held-out M per step; held-out samples share one draw per resample."""
    common = rng.normal(0, noise, 200)
    out = {"readable": 150, "M": {}}
    for st, t, h in zip(C.STEPS, train, held):
        out["M"][C.group("u", st)] = m_block(t, h, h + common + rng.normal(0, noise / 3, 200))
    return out


def mem_rows(drops, share=0.7):
    return {str(s): {"own": {"drop": d, "train": d + 0.1, "new": 0.1}, "memorised_share": share}
            for s, d in zip(C.SEEDS, drops)}


def fake_memorisation(drop_by_step):
    out = {}
    for st, drops in zip(C.STEPS, drop_by_step):
        rows = mem_rows(drops)
        v = "memorised" if all(d >= C.D_STAR for d in drops) else ("not memorised" if all(d < C.D_STAR for d in drops)
                                                                    else "partly")
        out[str(st)] = {"seeds": rows, "verdict": v}
    return out


class RuleF(unittest.TestCase):
    def test_verdicts(self):
        self.assertEqual(C.verdict_f({"point": 0.04, "lo": 0.01, "hi": 0.07}), "falls")
        self.assertEqual(C.verdict_f({"point": 0.0, "lo": 0.0, "hi": 0.0}), "level")
        self.assertEqual(C.verdict_f({"point": 0.005, "lo": -0.02, "hi": 0.025}), "level")
        self.assertEqual(C.verdict_f({"point": 0.02, "lo": 0.005, "hi": 0.035}), "unresolved")
        self.assertEqual(C.verdict_f({"point": -0.04, "lo": -0.07, "hi": -0.01}), "unresolved")

    def test_peak_is_picked_on_training_subjects_and_judged_on_held_out(self):
        rng = np.random.default_rng(193)
        train = [0.20, 0.24, 0.26, 0.25, 0.23, 0.22, 0.21, 0.20, 0.19, 0.18]  # peaks at 6,000
        held = [0.18, 0.21, 0.20, 0.22, 0.21, 0.19, 0.18, 0.17, 0.16, 0.15]  # its own peak is 8,000
        whole = fake_whole(train, held, rng)
        s = C.peak(whole)
        self.assertEqual(s, 6000)
        d = C.delta_f(whole, s)
        self.assertAlmostEqual(d["point"], 0.20 - 0.15, places=12)
        self.assertGreater(d["lo"], 0)
        self.assertEqual(C.verdict_f(d), "falls")

    def test_tie_takes_the_earliest_and_a_final_peak_reads_level(self):
        rng = np.random.default_rng(1)
        whole = fake_whole([0.2, 0.3, 0.3] + [0.1] * 7, [0.2] * 10, rng)
        self.assertEqual(C.peak(whole), 4000)
        whole = fake_whole(list(np.linspace(0.1, 0.3, 10)), [0.2] * 10, rng)
        s = C.peak(whole)
        self.assertEqual(s, C.FINAL)
        d = C.delta_f(whole, s)
        self.assertEqual((d["point"], d["lo"], d["hi"]), (0.0, 0.0, 0.0))
        self.assertEqual(C.verdict_f(d), "level")


class Reading(unittest.TestCase):
    def test_branches(self):
        late = fake_memorisation([[0.01, 0.01, 0.02]] * 3 + [[0.3, 0.3, 0.3]] * 7)
        self.assertTrue(C.reading("falls", 4000, late).startswith("explanation (1)"))
        self.assertTrue(C.reading("level", 4000, late).startswith("explanation (2)"))
        self.assertTrue(C.reading("level", C.FINAL, late).startswith("explanation (3)"))
        early = fake_memorisation([[0.3, 0.3, 0.3]] * 10)
        self.assertTrue(C.reading("falls", 4000, early).startswith("described"))  # memorised already at s*
        self.assertIn("does not grow", C.reading("level", 4000, early))


class Gates(unittest.TestCase):
    def report(self):
        codes = C.expected()
        whole = {"readable": 150, "M": {g: {"all": {"point": 0.185}} for g in ("c20",)}}
        whole["M"]["ae20"] = {"all": {"point": 0.193}}
        own = {"readable": 37, "M": {"c20": {"all": {"point": 0.105}}, "ae20": {"all": {"point": 0.122}}}}
        mem = fake_memorisation([[0.3, 0.3, 0.3]] * 9 + [[0.3626, 0.3982, 0.4150]])
        checks = {f"{arm}_s{s}": {"pass": True, "steps_ok": True, "max_gap": 0.0} for (arm, s) in C.RUNS}
        return {"codes": codes, "missing": [], "export_check": checks, "whole": whole, "own": own, "memorisation": mem}

    def olds(self):
        s187 = {"whole": {"M": {"c20": {"point": 0.1851}, "ae20": {"point": 0.1929}}},
                "own": {"M": {"c20": {"point": 0.1049}, "ae20": {"point": 0.1221}}}}
        s189 = {"memorisation": {"U": mem_rows([0.3626, 0.3982, 0.4150])}}
        return s187, s189

    def test_all_pass_then_each_fails(self):
        rep, (s187, s189) = self.report(), self.olds()
        g, _ = C.gates(rep, s187, s189)
        self.assertEqual(g, {"T": True, "E": True, "A": True, "G": True})
        rep["codes"] = [x for x in rep["codes"] if x != C.label("u", 8000, 1)]
        self.assertFalse(C.gates(rep, s187, s189)[0]["T"])
        rep = self.report()
        rep["export_check"]["u_s2"]["pass"] = False
        self.assertFalse(C.gates(rep, s187, s189)[0]["E"])
        rep = self.report()
        rep["own"]["M"]["ae20"]["all"]["point"] += 0.003
        self.assertFalse(C.gates(rep, s187, s189)[0]["A"])
        rep = self.report()
        rep["memorisation"][str(C.FINAL)]["seeds"]["1"]["own"]["drop"] += 0.006
        self.assertFalse(C.gates(rep, s187, s189)[0]["G"])


class Exports(unittest.TestCase):
    def write(self, path, step, shift=0.0, rng=None):
        rng = rng or np.random.default_rng(0)
        ids = {k: np.array([f"X{k}{i}" for i in range(n)]) for k, n in (("train", 6), ("val", 3), ("test", 2))}
        codes = {f"code_{k}": np.random.default_rng(len(k)).normal(size=(2, len(v), 4)).astype(np.float32) + shift
                 for k, v in ids.items()}
        np.savez(path, **{f"ids_{k}": v for k, v in ids.items()}, **codes, meta=json.dumps({"step": step}))

    def test_export_check(self):
        with tempfile.TemporaryDirectory() as d:
            new, old = Path(d) / "new", Path(d) / "old"
            new.mkdir(), old.mkdir()
            for (arm, s), run in C.RUNS.items():
                for st in C.STEPS:
                    self.write(new / f"{C.ckpt(run, st)}.npz", st)
                self.write(old / f"{run}.npz", C.FINAL)
            out = C.export_check(new, old)
            self.assertTrue(all(r["pass"] for r in out.values()))
            run = C.RUNS[("u", 1)]
            self.write(new / f"{C.ckpt(run, C.FINAL)}.npz", C.FINAL, shift=1e-3)
            self.write(new / f"{C.ckpt(C.RUNS[('r', 42)], 4000)}.npz", 6000)
            out = C.export_check(new, old)
            self.assertFalse(out["u_s1"]["pass"])
            self.assertFalse(out["r_s42"]["steps_ok"])
            self.assertTrue(out["u_s42"]["pass"])


class Readout(unittest.TestCase):
    def test_read_matches_stage_187(self):
        """curve.read's all-subject and held-out R2 and resamples are retrain.read's kernel ones."""
        import adni_anchors as A
        import code_to_code as T
        import retrain as RT

        rng = np.random.default_rng(3)
        n_tr, n_he, m = 50, 20, 3
        z = rng.normal(size=(n_tr + n_he, 4))
        y = z[:, :m] + 0.5 * rng.normal(size=(n_tr + n_he, m))
        reps = {}
        for lab in ("u02000_s42", "image"):
            c = np.stack([z + 0.3 * rng.normal(size=z.shape) for _ in range(2)])
            reps[lab] = ("code", 4, None, c[:, :n_tr], c[:, n_tr:])
        rows_tr, rows_he = np.arange(n_tr), np.arange(n_he)
        n = n_tr + n_he
        folds, idx, idx_he = T.fold_list(n), A.boot_indices(n, seed=C.SEED), A.boot_indices(n_he, seed=C.SEED)
        r2, boot, r2t, r2h, booth = C.read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
        o2, oboot, o2h, obooth = RT.read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
        for lab in reps:
            for v in C.VIEWS:
                np.testing.assert_allclose(r2[lab][v]["kernel"], o2[lab][v]["kernel"])
                np.testing.assert_allclose(r2h[lab][v]["kernel"], o2h[lab][v]["kernel"])
                np.testing.assert_allclose(boot[(lab, v)], oboot[(lab, v)])
                np.testing.assert_allclose(booth[(lab, v)], obooth[(lab, v)])
                self.assertEqual(r2t[lab][v]["kernel"].shape, (m,))

    def test_statistics_groups(self):
        import width as W

        rng = np.random.default_rng(4)
        m, boot = 12, 50
        r2, bs, r2t, r2h, bh = {}, {}, {}, {}, {}
        labs = ["image"] + [f"{g}_s{s}" for g in C.REFERENCE for s in C.SEEDS] \
            + [C.label("u", st, s) for st in C.STEPS for s in C.SEEDS] + [C.label("r", st, 42) for st in C.STEPS]
        for x in labs:
            for v in C.VIEWS:
                p = rng.uniform(0, 0.4, m)
                r2.setdefault(x, {})[v] = {"kernel": p}
                r2t.setdefault(x, {})[v] = {"kernel": p + 0.01}
                r2h.setdefault(x, {})[v] = {"kernel": p - 0.01}
                bs[(x, v)] = p + rng.normal(0, 0.01, (boot, m))
                bh[(x, v)] = p - 0.01 + rng.normal(0, 0.01, (boot, m))
        readable = np.arange(m) % 2 == 0
        st = C.statistics(r2, bs, r2t, r2h, bh, readable)
        p, s = W.per_measure(r2, bs, [f"c20_s{s}" for s in C.SEEDS])
        self.assertAlmostEqual(st["M"]["c20"]["all"]["point"], p[readable].mean(), places=12)
        self.assertEqual(st["M"]["r20000"]["seeds"], 1)
        self.assertIn("heldout_samples", st["M"]["u02000"])
        self.assertNotIn("heldout_samples", st["M"]["c20"])
        self.assertEqual(len(st["M"]["u02000"]["heldout_samples"]), boot)


class Memorisation(unittest.TestCase):
    def test_wrapper_runs_stage_188s_measure_per_step(self):
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as d:
            n_tr, n_val, n_test, units = 60, 20, 20, 4
            ids = {k: np.array([f"X{k}{i}" for i in range(n)]) for k, n in (("train", n_tr), ("val", n_val),
                                                                          ("test", n_test))}
            z = rng.normal(size=(n_tr + n_val + n_test, units))
            paths = {}
            for st in (2000, 4000):
                for s in C.SEEDS:
                    c = np.stack([z + 0.3 * rng.normal(size=z.shape) for _ in range(2)])
                    p = Path(d) / f"{st}_{s}.npz"
                    np.savez(p, ids_train=ids["train"], ids_val=ids["val"], ids_test=ids["test"],
                             code_train=c[:, :n_tr], code_val=c[:, n_tr:n_tr + n_val], code_test=c[:, n_tr + n_val:])
                    if not (st == 4000 and s == 2):
                        paths[C.label("u", st, s)] = str(p)
            out = C.memorisation(paths)
        self.assertEqual(out["2000"]["subjects"], {"train": n_tr, "new": n_val + n_test})
        self.assertIn(out["2000"]["verdict"], ("memorised", "partly", "not memorised"))
        self.assertEqual(set(out["2000"]["seeds"]), {"42", "1", "2"})
        self.assertIn("skipped", out["4000"])
        self.assertIn("skipped", out["20000"])


class Rules(unittest.TestCase):
    def test_end_to_end(self):
        rng = np.random.default_rng(9)
        train = [0.18, 0.21, 0.22, 0.21, 0.20, 0.20, 0.19, 0.19, 0.19, 0.185]
        held = [0.17, 0.20, 0.22, 0.20, 0.20, 0.19, 0.19, 0.18, 0.18, 0.18]
        whole = fake_whole(train, held, rng)
        own = fake_whole([x - 0.08 for x in train], [x - 0.08 for x in held], rng)
        for blk, vals in ((whole, (0.185, 0.193)), (own, (0.105, 0.122))):
            for g, val in zip(C.REFERENCE, vals):
                blk["M"][g] = m_block(val, val, [val] * 200)
            blk["M"]["image"] = m_block(0.3, 0.3, [0.3] * 200)
            for st in C.STEPS:
                blk["M"][C.group("r", st)] = m_block(0.2, 0.2, [0.2] * 200)
        mem = fake_memorisation([[0.01, 0.02, 0.01]] * 3 + [[0.3, 0.3, 0.3]] * 6 + [[0.3626, 0.3982, 0.4150]])
        ev = {f"{arm}_s{s}": [{"step": st, "val": 0.8, "train": 0.95, "heldout_loss": 1.0} for st in C.STEPS]
              for (arm, s) in C.RUNS}
        checks = {f"{arm}_s{s}": {"pass": True, "steps_ok": True, "max_gap": 0.0} for (arm, s) in C.RUNS}
        rep = {"codes": C.expected(), "missing": [], "export_check": checks, "evaluations": ev,
               "subjects": {"train": 710, "heldout": 272}, "whole": whole, "own": own, "memorisation": mem}
        s187 = {"whole": {"M": {"c20": {"point": 0.185}, "ae20": {"point": 0.193}}},
                "own": {"M": {"c20": {"point": 0.105}, "ae20": {"point": 0.122}}}}
        s189 = {"memorisation": {"U": mem_rows([0.3626, 0.3982, 0.4150])}}
        with tempfile.TemporaryDirectory() as d:
            paths = {k: Path(d) / f"{k}.json" for k in ("score", "s187", "s189")}
            for k, x in (("score", rep), ("s187", s187), ("s189", s189)):
                paths[k].write_text(json.dumps(x))
            v = C.rules(paths["score"], paths["s187"], paths["s189"], Path(d) / "rules.txt")
            text = (Path(d) / "rules.txt").read_text()
        self.assertEqual(v["s_star"], 6000)
        self.assertEqual(v["F"], "falls")
        self.assertEqual(v["first_memorised"], 8000)
        self.assertTrue(v["reading"].startswith("explanation (1)"))
        self.assertIn("RULE F: FALLS", text)
        self.assertIn("references, own", text)


if __name__ == "__main__":
    unittest.main()
