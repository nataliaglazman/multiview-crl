"""Tests for stage 207's resolution207.py. Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage207:\
out/burden_feasibility_20261102/causal/stage187 python -m unittest out/burden_feasibility_20261102/causal/stage207/test_resolution207.py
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
import memorisation as M  # noqa: E402
import resolution207 as R  # noqa: E402

assert Path(R.__file__).resolve().parent == HERE and Path(M.__file__).resolve().parent == HERE


class Statistic(unittest.TestCase):
    def test_added_share(self):
        rng = np.random.default_rng(0)
        z, e = rng.normal(size=(50, 4)), rng.normal(size=(50, 4))
        self.assertAlmostEqual(R.added_share(z, e, e), R.ss(e) / R.ss(z))
        self.assertAlmostEqual(R.added_share(z, e, np.zeros_like(e)), 0.0)

    def test_resampled_sums(self):
        rng = np.random.default_rng(1)
        r = rng.normal(size=(30, 3))
        counts = R.resample_counts(30, b=5, seed=2)
        for b in range(5):
            rows = np.repeat(np.arange(30), counts[b].astype(int))
            self.assertAlmostEqual(R.ss_boot(r, counts)[b], R.ss(r[rows]), places=8)

    def test_verdicts(self):
        hi, lo, edge = {"point": .1, "lo": .05, "hi": .15}, {"point": .01, "lo": -.01, "hi": .03}, \
            {"point": .1, "lo": -.01, "hi": .2}
        self.assertEqual(R.verdict_r(hi, lo, .05), "1 mm adds")
        self.assertEqual(R.verdict_r(lo, hi, .05), "1 mm loses")
        self.assertEqual(R.verdict_r(hi, hi, .05), "they differ")
        self.assertEqual(R.verdict_r(lo, lo, .05), "same content")
        self.assertEqual(R.verdict_r(edge, lo, .05), "unresolved")
        self.assertEqual(R.verdict_r(hi, edge, .05), "unresolved")

    def test_amendment_a2_allows_for_the_leak(self):
        big, leaked = {"point": .10, "lo": .08, "hi": .12}, {"point": .008, "lo": .004, "hi": .012}
        self.assertEqual(R.verdict_r(big, leaked, .005), "they differ")
        self.assertEqual(R.verdict_r(big, leaked, .005, R.LEAK), "1 mm adds")
        self.assertEqual(R.verdict_r(leaked, big, .005, R.LEAK), "1 mm loses")
        both = {"point": .06, "lo": .04, "hi": .08}
        self.assertEqual(R.verdict_r(big, both, .005, R.LEAK), "they differ")
        self.assertEqual(R.LEAK, 0.20)


class Simulation(unittest.TestCase):
    def test_added_content_has_its_share(self):
        codes = R.simulated_codes(np.random.default_rng(3), 1.0, added=0.10, n_train=200, n_new=100)
        base = R.simulated_codes(np.random.default_rng(3), 1.0, added=0.0, n_train=200, n_new=100)
        for s in R.SEEDS:
            for v in range(2):
                z, z0 = (np.hstack([c[s][0][v].T, c[s][1][v].T]).T for c in (codes["1mm"], base["1mm"]))
                self.assertAlmostEqual(R.ss(z - z0) / (R.ss(z0) + R.ss(z - z0)), 0.10, places=6)
                np.testing.assert_array_equal(codes["2mm"][s][0][v], base["2mm"][s][0][v])

    def test_planted_content_is_found_and_the_null_is_small(self):
        null = R.one_run(0.6, 0.0, 11, n_train=300, n_new=150)
        planted = R.one_run(0.6, 0.30, 11, n_train=300, n_new=150)
        self.assertLess(max(null["1mm"]["A"]["point"], null["2mm"]["A"]["point"]), 0.05)
        self.assertGreater(planted["1mm"]["A"]["point"], 0.12)
        self.assertLess(planted["2mm"]["A"]["point"], 0.05)
        self.assertGreater(null["2mm"]["W"], 0.5)

    def test_power_summary(self):
        row = lambda a1: {"1mm": {"A": {"point": a1, "lo": a1 - .01, "hi": a1 + .01}},  # noqa: E731
                          "2mm": {"A": {"point": 0.0, "lo": -.01, "hi": .01}}}
        sim = {"g_star": 0.03, "power": [{"added": a, **row(x)} for a, x in
                                         ((0.02, 0.01), (0.02, 0.04), (0.05, 0.06), (0.05, 0.07), (0.10, 0.1))]}
        out = R.power_summary(sim)
        self.assertEqual(out["rates"]["0.02"]["adds"], 0.5)
        self.assertEqual(out["smallest_detected"], 0.05)


def write_exports(root, n_train=60, n_new=30, shuffle_2mm=False, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.array([f"{i % 900:03d}_S_{1000 + i}" for i in range(n_train + n_new)])
    content = rng.normal(size=(n_train + n_new, 6))
    for res in R.RES:
        for s in R.SEEDS:
            path = Path(root) / R.RUNS[res].format(s)
            path.parent.mkdir(parents=True, exist_ok=True)
            w = rng.normal(size=(6, 20))
            z = np.stack([np.tanh(content @ w) + 0.2 * rng.normal(size=(n_train + n_new, 20)) for _ in range(2)])
            these = ids.copy()
            if shuffle_2mm and res == "2mm":
                these[:2] = these[:2][::-1]
            np.savez(path, ids_train=these[:n_train], ids_val=these[n_train:n_train + 20], ids_test=these[n_train + 20:],
                     code_train=z[:, :n_train], code_val=z[:, n_train:n_train + 20], code_test=z[:, n_train + 20:])
    return ids


class Score(unittest.TestCase):
    def test_gate_i_refuses_other_subjects(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_exports(tmp, shuffle_2mm=True)
            with self.assertRaises(SystemExit) as e:
                R.load_all(tmp)
            self.assertIn("gate I", str(e.exception))

    def test_score_writes_aggregates_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = write_exports(tmp)
            out = Path(tmp) / "score.json"
            args = type("A", (), {"adni": tmp, "anchors": None})()
            with patch.object(R, "RESAMPLES", 20):
                R.score(out, args)
            text = out.read_text()
            self.assertFalse(any(s in text for s in ids))
            sc = json.loads(text)
            self.assertEqual(set(sc["resolutions"]), set(R.RES))
            self.assertEqual(len(sc["targets"]), 12)
            self.assertNotIn("naming", sc)
            d, a = sc["difference"], sc["resolutions"]
            self.assertAlmostEqual(d["point"], a["1mm"]["A"]["point"] - a["2mm"]["A"]["point"])

    def test_score_names_the_added_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = write_exports(tmp)
            rng = np.random.default_rng(5)
            rows = np.arange(0, 90, 2)
            fams = {"anatomy": (rows, rng.normal(size=(len(rows), 8))),
                    "acquisition": (np.arange(90), np.eye(3)[np.arange(90) % 3])}
            out = Path(tmp) / "score.json"
            args = type("A", (), {"adni": tmp, "anchors": "a", "freesurfer": "f", "manifest": "m"})()
            with patch.object(R, "RESAMPLES", 20), patch.object(R, "families", return_value=fams) as fam:
                R.score(out, args)
            self.assertEqual(list(fam.call_args.args[0]), list(ids))
            self.assertEqual(fam.call_args.args[1], 60)
            sc = json.loads(out.read_text())
            self.assertEqual(sc["naming"]["subjects"], {"anatomy": 45, "acquisition": 90})
            cell = sc["naming"]["targets"]["1mm_s42_T1"]
            self.assertEqual(set(cell), {"anatomy", "acquisition"})
            self.assertEqual(set(cell["anatomy"]), {"Q", "whole"})


class Naming(unittest.TestCase):
    def test_family_pooled_reads_a_planted_family(self):
        rng = np.random.default_rng(6)
        x = rng.normal(size=(300, 10))
        y = x[:, :3] @ rng.normal(size=(3, 4)) + 0.3 * rng.normal(size=(300, 4))
        self.assertGreater(R.family_pooled(y, x), 0.8)
        self.assertLess(R.family_pooled(rng.normal(size=(300, 4)), x), 0.05)

    def test_families_builds_anatomy_and_acquisition(self):
        import adni_anchors as A
        import adni_audit as AU
        import own_parts as O
        import shared_measures as SM

        ids = np.array([f"s{i}" for i in range(10)])
        raw = {s: (1500.0 + i, {}, {}) for i, s in enumerate(ids)}
        table = (["m0", "m1"], np.array([0, 2, 3]), np.array([1, 3]), np.ones((3, 2)), 2 * np.ones((2, 2)), {}, [])
        info = {s: {k: "x" for k in AU.AUDITED} for s in ids[:8]}
        with patch.object(A, "load_anchors", return_value=({s: 1 for s in ids}, set(ids), None)), \
                patch.object(SM, "raw_measures", return_value=(raw, [], None)), \
                patch.object(O, "table", return_value=table) as tab, \
                patch.object(AU, "subjects", return_value=(info, None)):
            fams = R.families(ids, 6, "a.csv", "f.csv", "m.csv")
        self.assertEqual(list(tab.call_args.args[2]), list(ids[:6]))
        self.assertEqual(list(tab.call_args.args[3]), list(ids[6:]))
        rows, x = fams["anatomy"]
        self.assertEqual(rows.tolist(), [0, 2, 3, 7, 9])
        self.assertAlmostEqual(x[0, 2], np.log(1500.0))
        self.assertEqual(x[3, 0], 2.0)
        self.assertEqual(fams["acquisition"][0].tolist(), list(range(8)))


class Rules(unittest.TestCase):
    def fake(self, tmp, w_shift=0.0, null_runs=60, a1=0.08, a2=0.0):
        sc = {"subjects": {"train": 1121, "new": 431}, "resamples": 1000, "targets": {}, "resolutions": {},
              "seconds": {"measure": 10}}
        ref = {"groups": {"contrastive_2mm": {"seeds": {}}}}
        for res in R.RES:
            for s in R.SEEDS:
                ref["groups"]["contrastive_2mm"]["seeds"][str(s)] = {"cross_seed": [0.86, 0.87]}
                for v, view in enumerate(R.VIEWS):
                    w = (0.86, 0.87)[v] + (w_shift if res == "2mm" else 0.0)
                    sc["targets"][f"{res}_s{s}_{view}"] = {"W": w, "X": 0.8, "g": 0.05}
        for res, a in (("1mm", a1), ("2mm", a2)):
            sc["resolutions"][res] = {"A": {"point": a, "lo": a - 0.02, "hi": a + 0.02}, "W": 0.86, "X": 0.8}
        row = lambda x: {"1mm": {"A": {"point": x, "lo": x - .01, "hi": x + .01}, "W": .86},  # noqa: E731
                         "2mm": {"A": {"point": 0.0, "lo": -.01, "hi": .01}, "W": .86}}
        sim = {"spread": 0.5, "null": [row(0.01 + 0.0002 * i) for i in range(null_runs)],
               "power": [{"added": a, **row(a)} for a in R.ADDED for _ in range(20)]}
        sim["g_star"] = R.g_star(sim["null"])
        sim["power_summary"] = R.power_summary(sim)
        paths = []
        for name, obj in (("score.json", sc), ("sim.json", sim), ("ref.json", ref)):
            (Path(tmp) / name).write_text(json.dumps(obj))
            paths.append(str(Path(tmp) / name))
        return paths

    def test_reads_rule_r(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = R.rules(*self.fake(tmp), summary_path=str(Path(tmp) / "rules.txt"))
            self.assertEqual(out["verdict"], "1 mm adds")
            self.assertEqual(out["verdict_first_written"], "1 mm adds")
            self.assertIn("): 1 MM ADDS", (Path(tmp) / "rules.txt").read_text())

    def test_gate_r_stops_the_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(R.rules(*self.fake(tmp, w_shift=0.01))["verdict"])

    def test_a_small_simulation_stops_the_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(R.rules(*self.fake(tmp, null_runs=30))["verdict"])


if __name__ == "__main__":
    unittest.main()
