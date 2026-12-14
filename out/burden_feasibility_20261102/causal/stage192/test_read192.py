"""Tests for stage 192's read192.py, on stages 177 (A1) and 181's own score.json files (aggregates). Run on the PC:

cd /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage192 && python -m unittest -q test_read192
"""

import copy
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import read192 as R  # noqa: E402

OLD177 = json.loads((HERE.parent / "stage177" / "a1" / "score.json").read_text())
OLD181 = json.loads((HERE.parent / "stage181" / "score.json").read_text())
RULES177 = json.loads((HERE.parent / "stage177" / "a1" / "rules.json").read_text())
RULES181 = json.loads((HERE.parent / "stage181" / "rules.json").read_text())
INPUTS = "".join(f"{R.SHA[s]}{'0' * 52}  stage157/exports/{R.EXPORT.format(s=s)}\n" for s in R.SEEDS)


def three_seed_copies():
    """Stand-ins for the rerun: the old reports with seed 42 added on the 1 mm contrastive side only."""
    v, r = copy.deepcopy(OLD177), copy.deepcopy(OLD181)
    v["one_mm_seeds"] = r["A"]["one_mm_seeds"] = [42, 1, 2]
    a = v["V2"]["1mm"]["a_both_views"]
    a["per_seed"]["contrastive"] = [0.30] + a["per_seed"]["contrastive"]
    a["contrastive"] = 0.30
    a["delta"] = {"point": 0.30 - a["autoencoder"], "lo": -0.02, "hi": 0.05}
    v["V2"]["1mm"]["S"]["1mm_s42"] = {"both": 0.3, "T1": 0.25, "FLAIR": 0.26, "pass": True}
    return v, r


class Verdicts(unittest.TestCase):
    def test_rule_c_reproduces_stage_177(self):
        self.assertEqual(R.verdict_c(OLD177["V2"]["2mm"]), RULES177["C"])  # "not confirmed"
        self.assertEqual(R.verdict_c(OLD177["V2"]["1mm"]), "confirmed")  # stage 177: "reads confirmed by C's formula"

    def test_rule_c_branches(self):
        b = copy.deepcopy(OLD177["V2"]["1mm"])
        b["a_both_views"]["delta"] = {"point": 0.04, "lo": 0.01, "hi": 0.07}
        self.assertEqual(R.verdict_c(b), "partly")
        b["S"]["1mm_s1"]["pass"] = False
        self.assertEqual(R.verdict_c(b), "not read (check S fails)")

    def test_rule_g_reproduces_stage_181(self):
        self.assertEqual(R.verdict_g(OLD181["A"]["154"]), RULES181["V_prime"])  # "survives"
        self.assertEqual(R.verdict_g(OLD181["A"]["157"]["1mm"]), "survives")  # .069 against same view .130

    def test_rule_g_branches(self):
        d = copy.deepcopy(OLD181["A"]["157"]["1mm"])
        ae = next(iter(d["G"]["both"]))
        d["G"]["both"][ae] = {"point": 0.01, "lo": -0.01, "hi": 0.04}
        self.assertEqual(R.verdict_g(d), "per scan only")
        d["G"]["both"][ae] = {"point": 0.04, "lo": 0.02, "hi": 0.06}
        self.assertEqual(R.verdict_g(d), "partly")
        d["S_pass"] = False
        self.assertEqual(R.verdict_g(d), "not read (check S fails)")


class Gates(unittest.TestCase):
    def test_compare_self_and_tolerance(self):
        self.assertTrue(R.compare(OLD181["B"], OLD181["B"])["pass"])
        b = copy.deepcopy(OLD181["B"])
        b["whole"]["M"]["c64"]["point"] += 0.002
        res = R.compare(b, OLD181["B"])
        self.assertFalse(res["pass"])
        self.assertIn("c64", res["worst"][0])
        del b["whole"]["M"]["c64"]
        self.assertFalse(R.compare(b, OLD181["B"])["pass"])  # a missing number fails too

    def test_two_seed_reports_fail_the_seed_gate(self):
        ok, problems = R.gate_seeds(OLD177, OLD181, INPUTS)
        self.assertFalse(ok)
        self.assertEqual(len(problems), 2)

    def test_checksums(self):
        v, r = three_seed_copies()
        self.assertTrue(R.gate_seeds(v, r, INPUTS)[0])
        bad = INPUTS.replace(R.SHA[1], "0" * 12)
        ok, problems = R.gate_seeds(v, r, bad)
        self.assertFalse(ok)
        self.assertIn("seed 1", problems[0])

    def test_replica_ignores_the_contrastive_side_only(self):
        v, r = three_seed_copies()
        self.assertTrue(R.gate_replica(v, r, OLD177, OLD181)[0])
        v2 = copy.deepcopy(v)
        v2["V2"]["1mm"]["a_both_views"]["per_seed"]["autoencoder"][0] += 0.01
        self.assertFalse(R.gate_replica(v2, r, OLD177, OLD181)[0])
        v3 = copy.deepcopy(v)
        v3["V2"]["2mm"]["a_both_views"]["delta"]["lo"] += 0.01
        self.assertFalse(R.gate_replica(v3, r, OLD177, OLD181)[0])


class EndToEnd(unittest.TestCase):
    def test_rules_text_and_verdicts(self):
        v, r = three_seed_copies()
        out, text = R.rules(v, r, OLD177, OLD181, INPUTS)
        self.assertTrue(out["gate_seeds"] and out["gate_replica"])
        self.assertEqual(out["C1"], "not confirmed")  # the stand-in's interval includes 0
        self.assertEqual(out["G1"], "survives")
        self.assertIn("C1 (CLAIMS A4", text)
        self.assertIn("two seeds", text)
        out2, _ = R.rules(OLD177, OLD181, OLD177, OLD181, INPUTS)
        self.assertTrue(out2["C1"].startswith("not read"))


if __name__ == "__main__":
    unittest.main()
