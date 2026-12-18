"""Tests for stage 260's part S scorer (seeds260.py). Torch-free; stand-in exports only.

    cd out/burden_feasibility_20261102/causal/stage260 && \
        PYTHONPATH=.:../stage222:. ~/miniconda3/envs/monai_env/bin/python -m unittest test_seeds260.py
"""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import memorisation as M
import seed_stability as S
import seeds260 as P

N_TRAIN, N_NEW = 120, 60
UNITS = {"E512": 48, "P512": 48, "c512": 48, "ae512": 48, "c64": 32, "ae64": 32, "c20": 20}


def stand_in(root, units, rng, shared=8, noise=0.3):
    """Exports in the real format under root (the cluster's adni/ layout), one shared latent for every arm, each seed a
    random mix of it plus noise. IDs are made-up strings shaped like ADNI's (checked never to reach the score)."""
    z = rng.normal(size=(N_TRAIN + N_NEW, shared))
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(N_TRAIN + N_NEW)])
    for side, pattern in {**P.WIDE, **P.NARROW}.items():
        d = units[side]
        for s in P.SEEDS:
            mix = rng.normal(size=(shared, d))
            code = np.stack([z @ mix + noise * rng.normal(size=(len(z), d)) for _ in range(2)]).astype(np.float32)
            path = Path(root) / pattern.format(s)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, code_train=code[:, :N_TRAIN], code_val=code[:, N_TRAIN:N_TRAIN + 40],
                     code_test=code[:, N_TRAIN + 40:], ids_train=ids[:N_TRAIN], ids_val=ids[N_TRAIN:N_TRAIN + 40],
                     ids_test=ids[N_TRAIN + 40:])
    return ids


class Words(unittest.TestCase):
    def test_word_a_boundaries(self):
        self.assertEqual(P.word_a({"point": 0.03, "lo": 0.001, "hi": 0.05}), "agrees more")
        self.assertEqual(P.word_a({"point": 0.03, "lo": -0.001, "hi": 0.05}), "described")
        self.assertEqual(P.word_a({"point": 0.0299, "lo": -0.01, "hi": 0.05}), "no different")
        self.assertEqual(P.word_a({"point": -0.0299, "lo": -0.05, "hi": 0.01}), "no different")
        self.assertEqual(P.word_a({"point": -0.03, "lo": -0.05, "hi": -0.001}), "agrees less")
        self.assertEqual(P.word_a({"point": -0.03, "lo": -0.05, "hi": 0.001}), "described")

    def test_reading(self):
        self.assertEqual(P.reading("agrees more", "partly", "memorised")[0], "the fix goes ahead")
        self.assertEqual(P.reading("no different", "memorised", "memorised")[0], "the fix goes ahead")
        self.assertEqual(P.reading("agrees less", "not memorised", "memorised")[0], "the fix waits")
        self.assertEqual(P.reading("agrees more", "memorised", "partly")[0], "the fix waits")
        self.assertEqual(P.reading("described", "partly", "memorised")[0], "described; the fix waits")
        self.assertEqual(P.reading("agrees more", "unresolved", "unresolved")[0], "described; the fix waits")


class Plumbing(unittest.TestCase):
    def test_plan_and_relabelling(self):
        labels = [f"{side}_s{s}" for side in P.WIDE for s in P.SEEDS]
        plan = P.agreement_plan(labels)
        self.assertEqual(sorted(plan["ae512_s1"]), ["ae512pc20_s2", "ae512pc20_s42"])
        self.assertEqual(sorted(plan["E512_s42"]),
                         ["E512pc20_s1", "E512pc20_s2", "c512pc20_s1", "c512pc20_s2", "c512pc20_s42"])
        self.assertEqual(sorted(plan["c512_s2"]),
                         ["E512pc20_s1", "E512pc20_s2", "E512pc20_s42", "c512pc20_s1", "c512pc20_s42"])
        fake = {(i, j): {"x": 1} for i, ts in plan.items() for j in ts}
        wp, _ = P.within(fake, {})
        self.assertEqual(len(wp), 6 * len(P.WIDE))
        self.assertTrue(all(S.side_of(i) == S.side_of(j) for i, j in wp))
        self.assertIn(("E512_s42", "E512_s1"), wp)

    def test_reduction_is_seed_stability_reduce(self):
        rng = np.random.default_rng(1)
        train, new = rng.normal(size=(2, 50, 30)), rng.normal(size=(2, 20, 30))
        red = P.reduced_codes({"E512_s1": (train, new)}, ("E512",), 50)
        np.testing.assert_array_equal(red["E512pc20_s1"],
                                      S.reduce(np.concatenate([train, new], axis=1), np.arange(50), 20))

    def test_participation_ratio(self):
        rng = np.random.default_rng(2)
        iso = rng.normal(size=(1, 20000, 10))
        self.assertLess(abs(P.participation(iso, 20000)[0] - 10), 0.2)
        one = np.repeat(rng.normal(size=(1, 500, 1)), 6, axis=2) + 1e-9 * rng.normal(size=(1, 500, 6))
        self.assertLess(abs(P.participation(one, 500)[0] - 1), 1e-3)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ids = stand_in(cls.tmp.name, UNITS, np.random.default_rng(260))
        out = Path(cls.tmp.name) / "score.json"
        P.score(out, cls.tmp.name)
        cls.text = out.read_text()
        cls.sc = json.loads(cls.text)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_score(self):
        sc = self.sc
        self.assertEqual(sc["subjects"], {"train": N_TRAIN, "new": N_NEW})
        self.assertFalse(sc["missing"])
        self.assertEqual(set(sc["memorisation"]), {"E512", "c512", "ae512", "P512", "c20"})
        self.assertEqual(set(sc["agreement"]["cells"]), {f"{x}-{y}" for x, y in P.CELLS})
        for cell in sc["agreement"]["cells"].values():
            self.assertEqual(cell["pairs"], {"C": 6, "A": 6})
        self.assertTrue(all(c["pairs"] == 9 for c in sc["agreement"]["cross"].values()))
        self.assertFalse(any(i in self.text for i in self.ids[:5]))
        self.assertIsNone(re.search(r"[0-9]{3}_S_[0-9]{3,5}", self.text))

    def test_memorisation_reads_twenty_components(self):
        codes, _, (n_tr, _) = P.load(P.paths(self.tmp.name))
        red = P.reduced_codes(codes, ("E512",), n_tr)
        group = {P.seed_of(k): (r[:, :n_tr], r[:, n_tr:]) for k, r in red.items()}
        direct = M.measure(group, M.fold_labels(n_tr))
        for seed in ("42", "1", "2"):
            self.assertAlmostEqual(direct[seed]["own"]["drop"], self.sc["memorisation"]["E512"][seed]["own"]["drop"],
                                   places=12)
        self.assertEqual(len(self.sc["memorisation"]["c20"]), 3)

    def test_rules_and_gates(self):
        sc = self.sc
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "score.json"
            path.write_text(json.dumps(sc))
            # with stage 184's and 188's real values the stand-in fails gates R_S and R_M, so nothing is read
            self.assertEqual(P.rules(path)["reading"], "not read (a gate fails)")
            # with the stand-in's own values as the gates' targets, the rules read
            cell = sc["agreement"]["cells"][P.GATE_CELL]
            rs = {"c64": cell["C"]["kernel"]["a"]["median"], "ae64": cell["A"]["kernel"]["a"]["median"]}
            rm = {s: sc["memorisation"]["c20"][str(s)]["own"]["drop"] for s in P.SEEDS}
            with mock.patch.object(P, "GATE_RS", rs), mock.patch.object(P, "GATE_RM", rm):
                v = P.rules(path, Path(tmp) / "rules.txt", Path(tmp) / "rules.json")
                self.assertIn(v["reading"], ("the fix goes ahead", "the fix waits", "described; the fix waits"))
                self.assertEqual(v["rule_a"]["word"], P.word_a(sc["agreement"]["cells"][P.RULE_CELL]["D"]))
                self.assertTrue((Path(tmp) / "rules.txt").read_text().startswith("Stage 260, part S"))
                # gate T: an arm with one seed stops the reading
                sc2 = dict(sc, loaded=[k for k in sc["loaded"] if k not in ("E512_s1", "E512_s2")])
                path.write_text(json.dumps(sc2))
                self.assertEqual(P.rules(path)["reading"], "not read (a gate fails)")


if __name__ == "__main__":
    unittest.main()
