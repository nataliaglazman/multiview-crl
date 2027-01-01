"""Tests of score321.py on planted results. From the repo root:
python out/burden_feasibility_20261102/causal/stage321/test_score321.py
"""

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score321 as R  # noqa: E402

SAME = dict(zip(R.NAMES, (0.98, 0.82, 0.64, 0.83, 0.90, 0.92, 0.78)))
FAR = {"F_r90": (0.90, 0.72), "F_r60": (0.79, 0.61), "F_r30": (0.45, 0.18), "F_r00": (0.12, 0.05)}  # lr, sulcal
STORED = {s: json.loads((R.D / "causal/stage278/tally.json").read_text())[f"main10_s{s}"] for s in R.SEEDS}


def row(values):
    values = [float(v) for v in values]
    return {"names": R.NAMES, "T1": {"r2": values}, "FLAIR": {"r2": [v + 0.01 for v in values]}}


def planted(change=None):
    """Rows of all 30 codes: S reads SAME, F the two changed factors as FAR; `change` {(cell, factor): value or five}."""
    rows = {f"paper_s{s}": copy.deepcopy(STORED[s]) for s in R.SEEDS}
    for cell in R.CELLS:
        base = dict(SAME)
        if cell in FAR:
            base.update(zip(R.CHANGED, FAR[cell]))
        for k, s in enumerate(R.SEEDS):
            now = dict(base)
            for (c, f), v in (change or {}).items():
                if c == cell:
                    now[f] = v[k] if np.ndim(v) else v
            rows[f"{cell}_s{s}"] = row([now[n] for n in R.NAMES])
    return rows


def log(cell, seed, gpu="NVIDIA A100-SXM4-40GB"):
    arm, size = cell.split("_")
    return (f"2026-12-23 01:00:00 {R.run_name(cell, seed)} on pod-0 ({gpu}): pair321.py {arm} {size} --seed {seed} --resume-every 1000\n"
            f"arm {arm}, size {size}: T1 of one visit with the FLAIR of the other visit; lr correlates 0.6; gate 2 passes\n"
            "step 20000 global 0.1\nDONE\nvisits: 20000 batches in this start, 0.500 of the T1s from the first visit\n")


LOGS = {(c, s): log(c, s) for c in R.CELLS for s in R.SEEDS}


def read(change=None, logs=None, rows=None):
    lines, ok = R.reading(rows or planted(change), logs or LOGS, STORED)
    return "\n".join(lines), ok


class Words(unittest.TestCase):
    def test_the_three_words_and_their_edges(self):
        same = [0.80] * 5
        for far, want in (([0.80] * 5, R.KEPT), ([0.701] * 5, R.KEPT), ([0.69] * 5, R.FADING), ([0.39] * 5, R.DROPPED),
                          ([0.40] * 5, R.FADING), ([0.79, 0.79, 0.79, 0.79, 0.39], R.KEPT),
                          ([0.79, 0.79, 0.79, 0.39, 0.39], R.FADING), ([0.41, 0.41, 0.39, 0.39, 0.39], R.FADING),
                          ([0.79, 0.39, 0.39, 0.39, 0.39], R.DROPPED)):
            self.assertEqual(R.word(far, same), want, far)

    def test_rule_2(self):
        k, f, d = R.KEPT, R.FADING, R.DROPPED
        say = lambda *w: R.rule_2(dict(zip((0.9, 0.6, 0.3, 0.0), w)))
        self.assertIn("dropped from a correlation of 0.3 (a typical change of 1.18", say(k, f, d, d))
        self.assertIn("still kept at 0.9 (a typical change of 0.45", say(k, f, d, d))
        self.assertIn("dropped from a correlation of 0 (a typical change of 1.41", say(k, k, k, d))
        self.assertIn("still kept at 0.3", say(k, k, k, d))
        self.assertEqual(say(f, f, f, f), "dropped at no size; kept at no size")
        self.assertIn("dropped at no size; still kept at 0 ", say(k, k, k, k))
        for bad in ((f, k, d, d), (k, d, f, d), (k, d, d, f), (d, k, k, k)):
            self.assertIn("no size is quoted", say(*bad))

    def test_rule_1(self):
        base = dict.fromkeys(R.LASTING, R.KEPT)
        say = lambda lr, sulcal, **more: R.rule_1({**base, "lr": lr, "sulcal": sulcal, **more})
        self.assertEqual(say(R.DROPPED, R.DROPPED), "drops what changes, keeps what lasts")
        self.assertEqual(say(R.DROPPED, R.DROPPED, burden=R.FADING), "drops what changes, at a cost (burden fading)")
        self.assertTrue(say(R.FADING, R.DROPPED).startswith("partly: only sulcal is dropped (the five lasting factors: all kept"))
        self.assertTrue(say(R.KEPT, R.FADING).startswith("no"))


class Reading(unittest.TestCase):
    def test_the_expected_result(self):
        text, ok = read()
        self.assertTrue(ok, text)
        self.assertIn("Rule 1, at a correlation of 0: drops what changes, keeps what lasts", text)
        self.assertIn("lr: dropped from a correlation of 0 (", text)
        self.assertIn("still kept at 0.9 (", text)
        self.assertIn("sulcal: dropped from a correlation of 0.3 (", text)
        self.assertIn("lasting factors not kept at some size: none", text)

    def test_nothing_is_dropped(self):
        text, ok = read({(c, f): SAME[f] for c in FAR for f in R.CHANGED})
        self.assertTrue(ok)
        self.assertIn("Rule 1, at a correlation of 0: no", text)
        self.assertEqual(text.count("dropped at no size; still kept at 0 "), 2)

    def test_a_lasting_factor_that_falls_is_named(self):
        text, _ = read({("F_r00", "burden"): 0.45, ("F_r30", "burden"): 0.45})
        self.assertIn("at a cost (burden fading)", text)
        self.assertIn("burden fading at 0.3, burden fading at 0", text)

    def test_gate_5_stops_the_reading(self):
        text, ok = read({("S_r00", "burden"): (0.6, 0.6, 0.6, 0.3, 0.3)})
        self.assertFalse(ok)
        self.assertIn("3 of 5, FAILS", text)
        self.assertNotIn("Rule 1", text)
        self.assertTrue(read({("S_r00", "burden"): (0.6, 0.6, 0.6, 0.6, 0.3)})[1])

    def test_gate_5_counts_whole_codes(self):
        """Two seeds that each miss another factor make two incomplete codes."""
        self.assertFalse(read({("S_r00", "burden"): (0.3, 0.6, 0.6, 0.6, 0.6), ("S_r00", "sulcal"): (0.7, 0.3, 0.7, 0.7, 0.7)})[1])

    def test_gate_4(self):
        rows = planted()
        rows["paper_s68"]["FLAIR"]["r2"][3] += 1e-3
        text, ok = read(rows=rows)
        self.assertFalse(ok)
        self.assertIn("1.0e-03, FAILS", text)

    def test_gate_3(self):
        for change, want in ((("DONE\n", ""), "F_r30 s67: not finished"), (("step 20000", "step 18000"), "no line for step 20000"),
                             (("size r30", "size r60"), "no gate 2 line"), (("--seed 67", "--seed 66"), "another seed"),
                             (("NVIDIA A100-SXM4-40GB", "Tesla V100-SXM2-32GB"), "seed 67 ran on A100, Tesla V100-SXM2-32GB"),
                             ((" on pod-0 (NVIDIA A100-SXM4-40GB)", ""), "unknown")):
            logs = dict(LOGS)
            logs["F_r30", 67] = logs["F_r30", 67].replace(*change)
            text, ok = read(logs=logs)
            self.assertFalse(ok)
            self.assertIn(want, text)
            self.assertNotIn("Rule 1", text)

    def test_any_a100_is_one_type(self):
        logs = dict(LOGS)
        logs["F_r30", 67] = log("F_r30", 67, "NVIDIA A100-SXM4-80GB")
        self.assertTrue(read(logs=logs)[1])

    def test_a_run_moved_to_another_gpu_type_is_seen(self):
        logs = dict(LOGS)
        logs["S_r00", 70] += "2026-12-23 02:00:00 stopped after the save at step 3000; continued on pod-1 (Tesla V100-SXM2-32GB) by stage 301's\n"
        self.assertIn("seed 70 ran on", read(logs=logs)[0])

    def test_a_missing_code_is_named(self):
        rows = planted()
        del rows["F_r90_s69"]
        text, ok = read(rows=rows)
        self.assertFalse(ok)
        self.assertIn("NOT READ: no code for F_r90 s69", text)

    def test_the_lower_scan_counts(self):
        rows = planted()
        for s in R.SEEDS:
            rows[f"F_r00_s{s}"]["FLAIR"]["r2"][R.NAMES.index("lr")] = 0.9  # T1 still reads .12
        self.assertIn("drops what changes, keeps what lasts", read(rows=rows)[0])

    def test_the_names_are_the_runs(self):
        self.assertIn("_visits_F_r60_", R.run_name("F_r60", 66))
        self.assertTrue(R.run_name("S_r00", 70).endswith("_c10_20k_a100_s70"))
        self.assertEqual(len(R.bundles()), 25)


if __name__ == "__main__":
    unittest.main()
