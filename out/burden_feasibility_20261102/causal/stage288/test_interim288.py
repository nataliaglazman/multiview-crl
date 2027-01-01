"""Tests for stage 288's interim read (interim288.py). Stand-in exports only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage288 && \
        PYTHONPATH=.:../stage260:../stage222:../stage251:../stage272 ~/miniconda3/envs/monai_env/bin/python -m unittest test_interim288

test_score288's stand-in, with the two runs Run:ai moved (256 units seed 1, 128 units seed 2) taken away as they are
on the cluster now (no curve, no checkpoint exports), scored by score288.score (anatomy faked), then read by
interim288.interim and, for comparison, by score288.rules on the same score.json.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import interim288 as I
import score288 as P
import test_score288 as T


class Interim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name) / "adni"
        T.stand_in(root, np.random.default_rng(288))
        for w, s in I.HELD.items():
            P.curve_path(root, w, s).unlink()
            for t in P.CKPT_STEPS:
                P.ckpt_export(root, w, s, t).unlink()
        a = SimpleNamespace(adni=str(root), bank2="-", anchors="-", freesurfer="-", manifest="-")
        cls.score_path = Path(cls.tmp.name) / "score.json"
        with mock.patch.object(P, "anatomy", lambda codes, a: T.fake_anatomy(T.POINTS, T.FIXED)):
            T.quiet(P.score, str(cls.score_path), a)
        cls.sc = json.loads(cls.score_path.read_text())
        cls.finals = Path(cls.tmp.name) / "finals.txt"
        cls.finals.write_text(T.finals_text())
        mem, held = cls.sc["memorisation"], I.held_out(cls.sc)
        cls.gate_values = {"GATE_STOPS": dict(T.STOPS[512]),
                           "GATE_C_DROPS": {s: mem["C512"][str(s)]["own"]["drop"] for s in P.SEEDS},
                           "GATE_A_DROPS": {s: mem["A512"][str(s)]["own"]["drop"] for s in P.SEEDS},
                           "GATE_C_A": held["agreement"]["cells"]["C64-C512"]["A"]["kernel"]["a"]["median"]}
        cls.summary = Path(cls.tmp.name) / "rules.txt"
        with mock.patch.multiple(P, **cls.gate_values):
            cls.v = T.quiet(I.interim, cls.score_path, cls.finals, cls.summary, Path(cls.tmp.name) / "rules.json")
            cls.full = T.quiet(P.rules, cls.score_path, cls.finals)
        cls.text = cls.summary.read_text()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_moved_runs_are_missing_and_their_widths_held_out(self):
        for w, s in I.HELD.items():
            self.assertIn(f"C{w}at20_s{s}", self.sc["missing"])  # no curve, so no stopping point to miss
            self.assertNotIn(f"{w}_{s}", self.sc["curves"])
        held = I.held_out(self.sc)
        for w in I.HELD:
            self.assertFalse(any(k.startswith(f"C{w}") for k in held["loaded"]))
            self.assertFalse(any(k.startswith(f"{w}_") for k in held["curves"]))
            self.assertNotIn(f"C{w}-C512", held["agreement"]["cells"])
            self.assertIn(f"A{w}-A512", held["agreement"]["cells"])
            for tb in P.TABLES:
                self.assertNotIn(f"C{w}", held["anatomy"][tb]["M"])
                self.assertNotIn(f"C{w}-A{w}", held["anatomy"][tb]["diffs"])
                self.assertIn(f"A{w}-A512", held["anatomy"][tb]["diffs"])
        self.assertIn("C256-C512", self.sc["agreement"]["cells"])  # the scorer itself reads two seeds
        self.assertEqual(self.sc["agreement"]["cells"]["C256-C512"]["A"], held["agreement"]["cells"]["C64-C512"]["A"])

    def test_gates_pass_on_the_stand_ins_values(self):
        g = self.v["gates"]
        self.assertTrue(g["R"] and g["G_C"] and g["G_A"], g["R_values"])
        self.assertEqual(g["kept"]["C256"], [])
        self.assertEqual(g["kept"]["C128"], [])
        self.assertEqual(g["kept"]["C16"], [42, 1])  # seed 2 fails gate L
        self.assertEqual(g["kept"]["A256"], [42, 1, 2])
        self.assertEqual(self.full["gates"]["kept"]["C256"], [42, 2])  # what a plain read would have used

    def test_held_widths_are_not_read(self):
        c = self.v["families"]["C"]["widths"]
        self.assertEqual(c[256]["reading"], "not read in the interim (seed 1 still training)")
        self.assertEqual(c[128]["reading"], "not read in the interim (seed 2 still training)")
        self.assertIn("   256 units: not read in the interim (seed 1 still training)", self.text)
        self.assertIn("   128 units: not read in the interim (seed 2 still training)", self.text)
        self.assertNotIn("not read (gate T)", self.text)
        body = "\n".join(x for x in self.text.split("\n") if not x.startswith("people:"))  # lists the missing exports
        for gone in ("C256-", "C128-", "C256at20", "C128at20", "C256 s", "C128 s", "   C256_s", "   C128_s"):
            self.assertNotIn(gone, body)
        self.assertNotIn(256, self.v["cross"])
        self.assertNotIn(128, self.v["cross"])
        self.assertEqual(self.v["cross"][512]["whole"]["word"], "the contrastive code reads more")

    def test_other_widths_read_as_a_plain_read_does(self):
        for family in P.FAMILIES:
            for w in P.NEW:
                if family == "C" and w in I.HELD:
                    continue
                got, want = self.v["families"][family]["widths"][w], self.full["families"][family]["widths"][w]
                self.assertEqual(got.get("words"), want.get("words"), f"{family}{w}")
                self.assertEqual(got.get("reading"), want.get("reading"), f"{family}{w}")
        self.assertEqual(self.v["answers"]["A"], self.full["answers"]["A"])
        for w in (512, 64, 32, 16, 8):
            self.assertEqual(self.v["cross"][w], self.full["cross"][w])

    def test_words_and_provisional_answers(self):
        c, a = self.v["families"]["C"]["widths"], self.v["families"]["A"]["widths"]
        self.assertEqual(c[8]["words"]["rule L"], "higher loss")
        self.assertEqual(c[8]["reading"], "worse")
        self.assertEqual(c[16]["words"]["rule L"], "described (fewer than three seeds)")
        self.assertEqual(self.v["families"]["C"]["loss_answer"], "not optimised by narrowing")
        full_c = self.full["families"]["C"]
        self.assertEqual(full_c["widths"][256]["words"]["rule L"], "described (fewer than three seeds)")  # two seeds
        self.assertEqual(full_c["widths"][256]["seeds"], [42, 2])  # a plain read would have read 256 on two seeds
        self.assertEqual(self.v["answers"]["C"]["provisional"], "256 and 128 units not yet read")
        self.assertNotIn("provisional", self.v["answers"]["A"])
        self.assertEqual(a[8]["words"]["rule L"], "lower loss")
        self.assertEqual(a[64]["words"]["rule L"], "higher loss")
        self.assertEqual(a[16]["words"]["rule A (whole)"], "costs anatomy")
        lines = self.text.split("\n")
        answers = [x for x in lines if x.startswith("   ANSWER")]
        self.assertEqual(len(answers), 4)
        self.assertTrue(answers[0].endswith("(PROVISIONAL: 256 and 128 units not yet read)"), answers[0])
        self.assertTrue(answers[1].endswith("(PROVISIONAL)"), answers[1])
        self.assertNotIn("PROVISIONAL", answers[2] + answers[3])
        self.assertTrue(lines[0].startswith("INTERIM READ"))

    def test_no_subject_id(self):
        import re

        self.assertIsNone(re.search(r"[0-9]{3}_S_[0-9]{3,5}", self.text))


if __name__ == "__main__":
    unittest.main()
