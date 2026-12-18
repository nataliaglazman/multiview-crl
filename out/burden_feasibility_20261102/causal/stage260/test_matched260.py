"""Tests for stage 260's part X scorer (matched260.py). Torch-free; stand-in exports only.

    cd out/burden_feasibility_20261102/causal/stage260 && \
        PYTHONPATH=.:../stage222:. ~/miniconda3/envs/monai_env/bin/python -m unittest test_matched260.py
"""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import matched260 as X
import seed_stability as S
import seeds260 as P

N_TRAIN, N_NEW = 120, 60
UNITS = {"E20": 20, "C20": 20, "ae20": 20, "CV": 20, "E512": 48, "c512": 48, "ae512": 48}


def stand_in(root, rng, shared=8, noise=0.4):
    """Exports in the real format under root (the cluster's adni/ layout): one shared latent, each seed a random mix of
    it plus noise. IDs are made-up strings shaped like ADNI's (checked never to reach the score)."""
    z = rng.normal(size=(N_TRAIN + N_NEW, shared))
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(N_TRAIN + N_NEW)])
    for side, pattern in X.ARMS.items():
        d = UNITS[side]
        for s in X.SEEDS:
            mix = rng.normal(size=(shared, d))
            code = np.stack([z @ mix + noise * rng.normal(size=(len(z), d)) for _ in range(2)]).astype(np.float32)
            path = Path(root) / pattern.format(s)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, code_train=code[:, :N_TRAIN], code_val=code[:, N_TRAIN:N_TRAIN + 40],
                     code_test=code[:, N_TRAIN + 40:], ids_train=ids[:N_TRAIN], ids_val=ids[N_TRAIN:N_TRAIN + 40],
                     ids_test=ids[N_TRAIN + 40:])
    return ids


class Words(unittest.TestCase):
    def test_boundaries(self):
        for words in (X.W_WORDS, X.I_WORDS):
            more, same, less = words
            self.assertEqual(X.word({"point": 0.03, "lo": 0.001, "hi": 0.05}, words), more)
            self.assertEqual(X.word({"point": 0.03, "lo": -0.001, "hi": 0.05}, words), "described")
            self.assertEqual(X.word({"point": 0.0299, "lo": -0.01, "hi": 0.05}, words), same)
            self.assertEqual(X.word({"point": -0.0299, "lo": -0.05, "hi": 0.01}, words), same)
            self.assertEqual(X.word({"point": -0.03, "lo": -0.05, "hi": -0.001}, words), less)
            self.assertEqual(X.word({"point": -0.03, "lo": -0.05, "hi": 0.001}, words), "described")


class Plumbing(unittest.TestCase):
    def test_cut_matches_part_s(self):
        # part S's relabelling (seeds260.within) reads the cut labels: both must use 20 components
        self.assertEqual(X.CUT, P.REDUCED)
        self.assertEqual(X.cut_label("E512", 1), "E512pc20_s1")

    def test_plan(self):
        labels = [f"{side}_s{s}" for side in X.ARMS for s in X.SEEDS]
        plan = X.plan_of(labels)
        self.assertEqual(sorted(plan["ae20pc20_s1"]), ["ae20pc20_s2", "ae20pc20_s42"])
        self.assertEqual(sorted(plan["E20_s42"]), ["E20_s1", "E20_s2"])  # stage 222's test
        self.assertEqual(sorted(plan["c512_s2"]), ["c512pc20_s1", "c512pc20_s42"])  # part S's test
        self.assertNotIn("ae512_s1", plan)
        self.assertNotIn("CV_s1", plan)
        for i, ts in plan.items():  # nothing crosses arms
            self.assertTrue(all(S.side_of(j).replace("pc20", "") == S.side_of(i).replace("pc20", "") for j in ts))
        self.assertEqual(sum(len(t) for t in plan.values()), 6 * len(X.ARMS) + 6 * 4)
        # an arm with one seed gives no pairs
        self.assertNotIn("CVpc20_s42", X.plan_of([k for k in labels if k not in ("CV_s1", "CV_s2")]))

    def test_codes(self):
        rng = np.random.default_rng(1)
        codes = {k: (rng.normal(size=(2, 50, 30)), rng.normal(size=(2, 20, 30))) for k in ("E512_s1", "ae512_s1")}
        out = X.codes_of(codes, 50)
        self.assertEqual(sorted(out), ["E512_s1", "E512pc20_s1", "ae512pc20_s1"])
        np.testing.assert_array_equal(out["E512pc20_s1"],
                                      S.reduce(np.concatenate(codes["E512_s1"], axis=1), np.arange(50), 20))

    def test_interaction_is_paired(self):
        rng = np.random.default_rng(2)
        pairs, boots, want_p, want_s = {}, {}, {}, {}
        for side in ("E512", "c512", "E20", "C20"):
            vals, bs = [], []
            for i in X.SEEDS:
                for j in X.SEEDS:
                    if i != j:
                        a1, a2 = rng.uniform(0.5, 0.9, 2)
                        key = (X.cut_label(side, i), X.cut_label(side, j))
                        pairs[key] = {"T1": {"kernel": {"a": a1}}, "FLAIR": {"kernel": {"a": a2}}}
                        boots[key] = rng.uniform(0.5, 0.9, 50)
                        vals.append((a1 + a2) / 2)
                        bs.append(boots[key])
            want_p[side], want_s[side] = np.median(vals), np.median(bs, axis=0)
        got = X.interaction(pairs, boots)
        self.assertAlmostEqual(got["point"], (want_p["E512"] - want_p["c512"]) - (want_p["E20"] - want_p["C20"]),
                               places=12)
        lo, hi = np.percentile((want_s["E512"] - want_s["c512"]) - (want_s["E20"] - want_s["C20"]), [2.5, 97.5])
        self.assertAlmostEqual(got["lo"], lo, places=12)
        self.assertAlmostEqual(got["hi"], hi, places=12)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ids = stand_in(cls.tmp.name, np.random.default_rng(260))
        out = Path(cls.tmp.name) / "score.json"
        X.score(out, cls.tmp.name)
        cls.text = out.read_text()
        cls.sc = json.loads(cls.text)
        cls.codes, _, (cls.n_train, _) = P.load(X.paths(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_score(self):
        sc = self.sc
        self.assertEqual(sc["subjects"], {"train": N_TRAIN, "new": N_NEW})
        self.assertFalse(sc["missing"])
        self.assertEqual(set(sc["a20"]), set(X.ARMS))
        self.assertEqual(set(sc["cells"]), set(X.WIDTH_RULES) | set(X.DESCRIBED))
        for cell in (*sc["cells"].values(), *sc["old"].values()):
            self.assertEqual(cell["pairs"], {"C": 6, "A": 6})
        self.assertFalse(any(i in self.text for i in self.ids[:5]))
        self.assertIsNone(re.search(r"[0-9]{3}_S_[0-9]{3,5}", self.text))

    def test_interaction_is_the_two_differences(self):
        c = self.sc["cells"]
        self.assertAlmostEqual(self.sc["I"]["point"], c["E512-c512"]["D"]["point"] - c["E20-C20"]["D"]["point"],
                               places=12)

    def test_old_narrow_test_is_stage_222s(self):
        # stage 222's plan read E20 alongside other arms' targets; a column's readout does not depend on its neighbours
        whole = {k: np.concatenate(v, axis=1) for k, v in self.codes.items() if S.side_of(k) in ("E20", "C20")}
        n = next(iter(whole.values())).shape[1]
        plan = {i: [j for j in whole if S.side_of(j) == "E20" and j != i] + [j for j in whole if S.side_of(j) == "C20"]
                for i in whole if S.side_of(i) == "E20"}
        pairs, boots, _ = S.plan_pairs(whole, plan, S.fold_list(n), S.counts_of(n), S.READOUTS)
        got = np.median([S.view_mean(r, "kernel") for (i, j), r in pairs.items() if S.side_of(j) == "E20"])
        self.assertAlmostEqual(got, self.sc["old"]["narrow"]["C"]["kernel"]["a"]["median"], places=10)

    def test_old_wide_test_is_part_s(self):
        # part S's plan: each E512 seed predicted its own arm's top 20 and all of c512's
        red = P.reduced_codes({k: v for k, v in self.codes.items() if S.side_of(k) in ("E512", "c512")},
                              ("E512", "c512"), self.n_train)
        whole = {k: np.concatenate(v, axis=1) for k, v in self.codes.items() if S.side_of(k) == "E512"}
        n = next(iter(whole.values())).shape[1]
        plan = {i: [f"E512pc20_s{P.seed_of(j)}" for j in whole if j != i] + [k for k in red if k.startswith("c512")]
                for i in whole}
        pairs, boots, _ = S.plan_pairs({**whole, **red}, plan, S.fold_list(n), S.counts_of(n), S.READOUTS)
        wp, _ = P.within(pairs, boots)
        got = np.median([S.view_mean(r, "kernel") for r in wp.values()])
        self.assertAlmostEqual(got, self.sc["old"]["wide"]["C"]["kernel"]["a"]["median"], places=10)

    def test_rules_and_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "score.json"
            path.write_text(json.dumps(self.sc))
            # with the real recorded values the stand-in fails gate R_X, so nothing is read
            self.assertEqual(X.rules(path)["reading"], "not read (a gate fails)")
            own = {**{s: self.sc["old"]["narrow"][k]["kernel"]["a"]["median"] for s, k in zip(X.OLD_NARROW, "CA")},
                   **{s: self.sc["old"]["wide"][k]["kernel"]["a"]["median"] for s, k in zip(X.OLD_WIDE, "CA")}}
            with mock.patch.object(X, "GATE_RX", own):
                v = X.rules(path, Path(tmp) / "rules.txt", Path(tmp) / "rules.json")
                self.assertEqual(v["reading"], "read")
                self.assertEqual(v["W_E"]["word"], X.word(self.sc["cells"]["W_E"]["D"], X.W_WORDS))
                self.assertEqual(v["I"]["word"], X.word(self.sc["I"], X.I_WORDS))
                self.assertTrue((Path(tmp) / "rules.txt").read_text().startswith("Stage 260, part X"))
                # gate T: a rule arm with two seeds stops the reading
                path.write_text(json.dumps(dict(self.sc, loaded=[k for k in self.sc["loaded"] if k != "E20_s2"])))
                self.assertEqual(X.rules(path)["reading"], "not read (a gate fails)")


if __name__ == "__main__":
    unittest.main()
