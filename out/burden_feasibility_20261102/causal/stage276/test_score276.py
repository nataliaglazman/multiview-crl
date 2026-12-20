"""Tests of score276.py's rules (stage 276) on made-up scores and logs.
  PYTHONPATH=.:../stage260:../stage222:../stage251:../..:../../../.. python -m unittest -q test_score276
"""

import json
import tempfile
import unittest
from pathlib import Path

import score276 as S

DIGEST, KEEP = "d" * 64, "k" * 64


def rows(drops, train=0.6):
    return {str(s): {"own": {"train": train, "new": train - d, "drop": d}, "memorised_share": d / train}
            for s, d in zip(S.SEEDS, drops)}


def finals(sides):
    lines = []
    for side in sides:
        for s in S.SEEDS:
            run = S.run_name(side, s)
            lines.append(f"{run}: gpu Tesla V100-SXM2-32GB, 32768 MiB")
            lines.append(f"{run}: step    50 global 4.000 1.00s/step")
            lines.append(f"{run}: step {S.STEP_OF[side]:5d} global 0.100 1.00s/step")
            if S.ARM_OF[side] in ("A2", "A1"):
                lines.append(f"{run}: extra bank: 1565 rows from /x (sha256 {DIGEST}); kept 1549 from /k (sha256 {KEEP});"
                             f" training set 1121 + 1549 = 2670 rows, order seed 246")
    return "\n".join(lines) + "\n"


class Rules(unittest.TestCase):
    def run_rules(self, mem, finals_text, recorded=None):
        groups = {"2mm": {"loaded": [], "memorisation": {}}, "1mm": {"loaded": [], "memorisation": {}}}
        for side, r in mem.items():
            g = "2mm" if side in S.GROUPS["2mm"] else "1mm"
            groups[g]["memorisation"][side] = r
            groups[g]["loaded"] += [f"{side}_s{s}" for s in S.SEEDS]
        with tempfile.TemporaryDirectory() as tmp:
            sp, fp = Path(tmp) / "score.json", Path(tmp) / "finals.txt"
            sp.write_text(json.dumps({"groups": groups, "same_people": True}))
            fp.write_text(finals_text)
            rec = {"A2": [DIGEST, KEEP], "A1": [DIGEST, KEEP]} if recorded is None else recorded
            return S.rules(sp, fp, recorded=rec)

    def base(self):
        r = {"R": {str(s): {"own": {"train": .6, "new": .6 - S.GATE_RM[s], "drop": S.GATE_RM[s]},
                            "memorised_share": S.GATE_RM[s] / .6} for s in S.SEEDS}}
        r["R1"] = rows([.5, .52, .55])
        return r

    def test_words(self):
        mem = self.base()
        mem.update({"A2_20k": rows([.10, .12, .02]), "A2_48k": rows([.18, .20, .19], train=.3),
                    "A1_20k": rows([.01, .02, .01]), "A1_48k": rows([.01, .02, .015])})
        out = self.run_rules(mem, finals(S.STEP_OF))
        self.assertTrue(out["gates"]["G"])
        self.assertEqual(out["arms"]["A2_48k"]["rule_m"], "memorised")
        self.assertEqual(out["arms"]["A2_48k"]["rule_b"], "less memorisation")
        self.assertEqual(out["arms"]["A2_20k"]["rule_m"], "partly")
        self.assertEqual(out["readings"]["2mm"]["equal_passes"], "they reduce it, not enough")
        self.assertEqual(out["readings"]["1mm"]["equal_passes"], "the AMIGO people stop it")

    def test_no_help(self):
        mem = self.base()
        mem.update({"A2_20k": rows([.25, .27, .26]), "A2_48k": rows([.27, .30, .31]),
                    "A1_20k": rows([.5, .5, .5]), "A1_48k": rows([.6, .6, .6])})
        out = self.run_rules(mem, finals(S.STEP_OF))
        self.assertEqual(out["readings"]["2mm"]["equal_passes"], "no help at equal passes")
        self.assertEqual(out["arms"]["A1_48k"]["rule_b"], "no difference")

    def test_gate_e_and_l(self):
        mem = self.base()
        mem.update({"A2_20k": rows([.1, .1, .1]), "A2_48k": rows([.1, .1, .1])})
        out = self.run_rules(mem, finals(S.STEP_OF), recorded={"A2": ["e" * 64, KEEP]})
        self.assertEqual(out["gates"]["kept"]["A2_48k"], [])
        self.assertFalse(out["arms"]["A2_48k"]["read"])
        bad = finals(S.STEP_OF).replace("global 0.100", "global 3.000")
        out = self.run_rules(mem, bad)
        self.assertFalse(out["gates"]["T"]["A2_48k"])

    def test_gate_g(self):
        mem = self.base()
        mem["R"]["42"]["own"]["drop"] += 0.01
        mem.update({"A2_20k": rows([.1, .1, .1]), "A2_48k": rows([.1, .1, .1])})
        out = self.run_rules(mem, finals(S.STEP_OF))
        self.assertFalse(out["gates"]["G"])
        self.assertEqual(out["readings"]["2mm"]["equal_passes"], "not read")

    def test_paths(self):
        self.assertEqual(S.CODES["A2_48k"].format(1),
                         "stage276/exports/adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo_s1_step48k.npz")
        self.assertEqual(S.CODES["R"].format(2),
                         "stage267/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s2.npz")


if __name__ == "__main__":
    unittest.main()
