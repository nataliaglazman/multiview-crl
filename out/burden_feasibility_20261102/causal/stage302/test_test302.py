"""Stage 302: the test's rules (R1, R2, the control, R3's word, R4) and the effect task's helpers.

    python -m unittest out/burden_feasibility_20261102/causal/stage302/test_test302.py     (from the repository root)
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import effect302 as E  # noqa: E402
import test302 as R  # noqa: E402

NAMES = ["brain", "ventricle", "burden", "spot", "thickness", "temporal", "lr", "sulcal"]
N, S_, L, U = R.NOT, R.SOME, R.LEARNED, R.UNTRAINED


def row(spot, brain=0.9, complete=False):
    r2 = [0.9] * 8
    r2[0], r2[3] = brain, spot
    return {"names": NAMES, "T1": {"r2": list(r2)}, "FLAIR": {"r2": list(r2)}, "complete": complete}


def arm_rows(arm, held, brain=0.9):
    return {f"{arm}_s{seed}": row(0.7 if i < held else -0.05, brain) for i, seed in enumerate(R.SEEDS)}


def effect(d=(0.05, 0.03, 0.07), c_on=(0.05, 0.03, 0.07), shuffled=(0.0, -0.01, 0.01), gate=True, flair=None):
    def view(dd):
        return {"joined": {"C_on": list(c_on), "C_off": [0, -0.01, 0.01], "D": list(dd)},
                "shuffled": {"C_on": [0, -0.01, 0.01], "C_off": [0, -0.01, 0.01], "D": list(shuffled)}}

    return {"gate": {"passes": gate, "text": ""}, "views": {"T1": view(d), "FLAIR": view(flair or d)}}


class Reading(unittest.TestCase):
    def read(self, w, rn, rr, r3=R.REPAIRED, r2=(), controls=None):
        controls = controls or {"rn": rn != U, "rr": rr != U}
        return R.reading({"w": w, "rn": rn, "rr": rr}, controls, {arm: True for arm in r2}, r3)

    def test_holds_needs_w_not_learned_rn_learned_and_r3_repaired(self):
        self.assertEqual(self.read(N, L, L), (R.HOLDS, [R.ADD_WIDE]))
        self.assertEqual(self.read(N, L, N), (R.HOLDS, [R.ADD_WIDE]))
        sentence, more = self.read(N, L, L, r3=R.UNRESOLVED)
        self.assertEqual((sentence, more), (f"{R.FIRST} (R3: unresolved)", []))

    def test_only_with_random_batches_when_rn_is_not_learned(self):
        for rn in (N, S_, U):
            sentence, more = self.read(N, rn, L)
            self.assertEqual(sentence, R.RANDOM + R.HOLDS)
            self.assertEqual(more, [R.ADD_RANDOM, R.ADD_WIDE])
        sentence, more = self.read(N, U, L, r3=R.NOT_REPAIRED)
        self.assertEqual((sentence, more), (f"{R.RANDOM}{R.FIRST} (R3: not repaired)", [R.ADD_RANDOM]))

    def test_w_learned_is_not_a_test(self):
        for rn in (N, L, U):
            self.assertEqual(self.read(L, rn, L)[0], R.NOT_A_TEST)

    def test_the_region_does_not_learn_it_either(self):
        self.assertEqual(self.read(N, N, N), (R.NEITHER, [R.ADD_CROP]))
        self.assertEqual(self.read(S_, N, N)[0], R.NEITHER)
        self.assertEqual(self.read(N, U, N)[0], R.NEITHER)  # an arm that failed its control takes no part

    def test_otherwise_r2_decides(self):
        self.assertEqual(self.read(S_, N, L, r3=R.UNRESOLVED, r2=("rr",))[0], f"{R.MORE} (R3: unresolved)")
        self.assertEqual(self.read(S_, N, L)[0], R.UNDECIDED)
        self.assertEqual(self.read(N, S_, S_)[0], R.UNDECIDED)
        self.assertEqual(self.read(S_, U, L, r2=("rn",))[0], R.UNDECIDED)  # R2 of an arm that takes no part

    def test_both_region_arms_not_trained(self):
        self.assertTrue(self.read(N, U, U)[0].startswith(R.UNDECIDED))

    def test_an_arm_with_fewer_than_ten_codes_is_not_read(self):
        self.assertTrue(R.reading({"w": N, "rr": L}, {"rr": True}, {}, R.REPAIRED)[0].startswith("not read"))


class R3(unittest.TestCase):
    def test_words(self):
        self.assertEqual(R.r3_word(effect()), R.REPAIRED)
        self.assertEqual(R.r3_word(effect(d=(0.005, -0.005, 0.015))), R.NOT_REPAIRED)
        self.assertEqual(R.r3_word(effect(d=(0.03, -0.001, 0.06))), R.UNRESOLVED)       # interval reaches zero
        self.assertEqual(R.r3_word(effect(d=(0.019, 0.01, 0.03))), R.UNRESOLVED)        # below .02, upper bound above
        self.assertEqual(R.r3_word(effect(c_on=(0.05, -0.001, 0.07))), R.UNRESOLVED)    # C_on's interval reaches zero
        self.assertEqual(R.r3_word(effect(flair=(0.005, -0.005, 0.015))), R.UNRESOLVED)  # one view only

    def test_the_shuffled_join_voids_it(self):
        self.assertEqual(R.r3_word(effect(shuffled=(0.01, -0.005, 0.021))), R.VOID)
        self.assertEqual(R.r3_word(effect(shuffled=(-0.01, -0.02, 0.0))), R.VOID)
        self.assertEqual(R.r3_word(effect(shuffled=(0.01, -0.019, 0.019))), R.REPAIRED)

    def test_not_read(self):
        self.assertTrue(R.r3_word(None).startswith("not read"))
        self.assertTrue(R.r3_word(effect(gate=False)).startswith("not read"))
        self.assertTrue(R.r3_word(effect(gate=None)).startswith("not read"))

    def test_the_region_arm(self):
        r1 = {"w": {"held": 0}, "rn": {"held": 8}, "rr": {"held": 10}}
        self.assertEqual(R.chosen_arm(r1, {"rn": True, "rr": True}), "rr")
        self.assertEqual(R.chosen_arm(r1, {"rn": True, "rr": False}), "rn")
        r1["rn"]["held"] = 10
        self.assertEqual(R.chosen_arm(r1, {"rn": True, "rr": True}), "rn")  # a tie goes to Rn
        self.assertEqual(R.chosen_arm(r1, {"rn": False, "rr": True}), "rr")  # failed its control: no part
        self.assertIsNone(R.chosen_arm(r1, {"rn": False, "rr": False}))


class Verdicts(unittest.TestCase):
    def test_words_control_and_r2(self):
        rows = {**arm_rows("w", 1), **arm_rows("rn", 9), **arm_rows("rr", 8)}
        halved, flat = [(9.0, 1.0)] * 10, [(9.0, 5.0)] * 10
        out = R.verdicts(rows, NAMES, {"rn": flat, "rr": halved})
        self.assertEqual({a: c["word"] for a, c in out["R1"].items()}, {"w": N, "rn": U, "rr": L})
        self.assertEqual(out["R1"]["rn"]["held"], 9)
        self.assertFalse(out["control"]["rn"]["passes"])
        self.assertFalse(out["R2"]["rn"]["passes"])  # p is small, but the arm takes no part
        self.assertLess(out["R2"]["rn"]["p"], 0.025)
        self.assertTrue(out["R2"]["rr"]["passes"])  # 8 against 1: p = .0027
        out = R.verdicts({**arm_rows("w", 2), **arm_rows("rn", 7), **arm_rows("rr", 8)}, NAMES, {"rn": halved, "rr": halved})
        self.assertFalse(out["R2"]["rn"]["passes"])  # 7 against 2: p = .035
        self.assertTrue(out["R2"]["rr"]["passes"])  # 8 against 2: p = .012
        self.assertEqual(out["R1"]["rn"]["word"], S_)

    def test_brain_below_eight_fails_the_control(self):
        rows = {**arm_rows("w", 0), **arm_rows("rn", 10, brain=0.2), **arm_rows("rr", 10)}
        out = R.verdicts(rows, NAMES, {"rn": [(9.0, 1.0)] * 10, "rr": [(9.0, 1.0)] * 10})
        self.assertEqual(out["R1"]["rn"]["word"], U)
        self.assertEqual(out["R1"]["rr"]["word"], L)

    def test_an_arm_with_nine_codes_is_not_read(self):
        rows = arm_rows("w", 0)
        rows.pop("w_s15")
        out = R.verdicts(rows, NAMES, {})
        self.assertEqual((out["R1"], out["incomplete_arms"]), ({}, ["w"]))

    def test_names_are_the_run_script_s(self):
        root = HERE.parents[3]
        dry = subprocess.run(["bash", str(HERE / "test302.sh"), "a", "train"], cwd=root, capture_output=True, text=True,
                             env={**os.environ, "DRY": "1"}).stdout
        runs = [line.split()[3].rsplit("/", 1)[1] for line in dry.splitlines() if " cold 20000 2000 " in line]
        want = [R.run_name("a", arm, seed) for arm in ("w", "rn", "rr") for seed in R.SEEDS]
        self.assertEqual(sorted(runs), sorted(want))
        table = R.arms("a")
        for line in dry.splitlines():
            parts = line.split()
            if " cold 20000 2000 " not in line:
                continue
            arm = next(a for a in table if parts[3].rsplit("/", 1)[1].startswith(table[a][0] + "_s"))
            self.assertEqual(parts[2].rsplit("/", 1)[1], table[arm][3])
            self.assertEqual(parts[parts.index("--content-units") + 1], str(table[arm][1]))
            self.assertEqual(parts[parts.index("--code-neighbours") + 1], str(table[arm][2]))


class GateC(unittest.TestCase):
    def test_a_run_with_another_width_or_bank_fails(self):
        reference = json.loads((R.D / "runs" / R.S6.REFERENCE / "report.json").read_text())["args"]
        with tempfile.TemporaryDirectory() as tmp:
            old = R.D
            try:
                fake = Path(tmp) / "out" / "burden_feasibility_20261102"
                (fake / "causal" / "stage267").mkdir(parents=True)
                (fake / "causal" / "stage267" / "warm.py").write_bytes((old / "causal" / "stage267" / "warm.py").read_bytes())
                bank = "out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_s302a"
                cases = {"good": ("w", {}), "region": ("rr", {"content_units": "8", "code_neighbours": "1999", "bank": bank + "_cube"}),
                         "whole_bank": ("rn", {"content_units": "8"}), "other": ("w", {"jitter": "9"})}
                for name, (_, change) in cases.items():
                    args = {**reference, "content_units": "11", "seed": "6", "keep_checkpoints": "True", "out": name,
                            "bank": bank, **change}
                    (fake / "runs" / name).mkdir(parents=True)
                    (fake / "runs" / name / "report.json").write_text(json.dumps({"args": args}))
                (fake / "runs" / R.S6.REFERENCE).mkdir(parents=True)
                (fake / "runs" / R.S6.REFERENCE / "report.json").write_text(json.dumps({"args": reference}))
                R.D, R.ROOT = fake, Path(tmp)
                self.assertTrue(R.gate_c("a", [("w", "good"), ("rr", "region")])["passes"])
                for name in ("whole_bank", "other"):
                    self.assertFalse(R.gate_c("a", [(cases[name][0], name)])["passes"])
            finally:
                R.D, R.ROOT = old, old.parents[1]


class Effect(unittest.TestCase):
    def test_block_is_one_number_a_code(self):
        rng = np.random.default_rng(0)
        code = rng.standard_normal((200, 5)) * np.array([1, 2, 3, 4, 5.0])
        scaled = E.block(code)
        np.testing.assert_allclose(scaled / code, np.full(code.shape, (scaled / code)[0, 0]))
        np.testing.assert_allclose(np.sqrt(np.mean(scaled.std(axis=0) ** 2)), 1.0)
        np.testing.assert_allclose(E.block(7.0 * code), scaled)
        with self.assertRaises(ValueError):
            E.block(np.ones((10, 3)))

    def test_designs(self):
        rng = np.random.default_rng(1)
        z = rng.standard_normal((50, 8))
        codes = {(6, "T1"): (rng.standard_normal((50, 11)), rng.standard_normal((50, 8)))}
        cell = E.designs(z, codes, 3)[6, "T1"]
        self.assertEqual({k: (v[0].shape[1], v[1]) for k, v in cell.items()},
                         {"alone": (11, 0), "joined": (19, 0), "shuffled": (19, 0), "given": (12, 1)})
        np.testing.assert_array_equal(cell["joined"][0][:, :11], cell["alone"][0])
        np.testing.assert_array_equal(cell["shuffled"][0][:, :11], cell["alone"][0])
        np.testing.assert_array_equal(cell["given"][0][:, 0], z[:, 3])
        a, b = cell["joined"][0][:, 11:], cell["shuffled"][0][:, 11:]
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_allclose(np.sort(a, axis=0), np.sort(b, axis=0))
        np.testing.assert_array_equal(b, E.designs(z, codes, 3)[6, "T1"]["shuffled"][0][:, 11:])  # one fixed shuffle a seed

    def test_interval_and_summary(self):
        boot = E.weights(10, 100, draws=200)
        self.assertEqual((boot[0].shape, boot[1].shape), ((200, 10), (200, 100)))
        np.testing.assert_allclose(boot[0].sum(axis=1), 1.0)
        np.testing.assert_array_equal(boot[1], E.weights(10, 100, draws=200)[1])
        mean, low, high = E.interval(np.full((10, 100), 0.03), boot)
        np.testing.assert_allclose([mean, low, high], 0.03)
        errors = {(c, k, "T1"): np.full((10, 100), 0.0) for c in E.CONDITIONS for k in E.KINDS}
        errors["on", "alone", "T1"] += 0.07
        errors["off", "alone", "T1"] += 0.01
        errors["on", "joined", "T1"] += 0.02
        errors["off", "joined", "T1"] += 0.01
        out = E.summary(errors, boot, views=("T1",))["T1"]
        np.testing.assert_allclose(out["joined"]["C_on"], 0.05)
        np.testing.assert_allclose(out["joined"]["C_off"], 0.0, atol=1e-12)
        np.testing.assert_allclose(out["joined"]["D"], 0.05)
        np.testing.assert_allclose(out["shuffled"]["D"], 0.06)
        self.assertAlmostEqual(out["bias"]["on"]["alone"], 0.07)


if __name__ == "__main__":
    unittest.main()
