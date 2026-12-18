"""Tests for stage 259's summary.py on stand-in readouts, reports, logs and exports (no runs needed)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summary as S  # noqa: E402

BASE = {"bank": "bank_n20k", "steps": "20000", "every": "2000", "lr": "0.0001", "content_units": "8", "init": "cold"}
STEPS = list(range(0, S.BLOCK_STEPS + 1, S.EVERY))


def evaluation(value):
    view = {"code_volume_r2": value, "code_brain_r2": 0.9}
    return {"t1": dict(view), "flair": dict(view), "cross_view_code_r": 0.98}


def write_run(folder, end, seed, burden, first50=0.19, done=True, **changed):
    """One run of the chain. ``burden`` lists its eleven evaluations of burden; the first must be the last of the run
    before, as a continued run's is."""
    name = S.run_name(end, seed)
    args = dict(BASE, out=f"runs/{name}", seed=str(seed))
    if end > 20:
        b = (end - 20) // 20
        args |= {"seed": str(seed + 1000 * b), "init_run": f"runs/{S.run_name(end - 20, seed)}/model.pt", "carry_state": "True"}
    else:
        args["init_run"] = "None"
    args |= changed
    rows = [{"step": step, "loss": {"global": 0.7, "predict": 0.18} if step else {}, "test": evaluation(x)} for step, x in zip(STEPS, burden)]
    (folder / "runs" / name).mkdir(parents=True)
    (folder / "runs" / name / "report.json").write_text(json.dumps({"args": args, "history": rows}))
    log = f"started\nstep    50 global 0.700 predict {first50:.3f} 0.80s/step\nstep 20000 global 0.700 predict 0.180 0.80s/step\n"
    (folder / "logs" / f"{name}.log").write_text(log + ("DONE\n" if done else ""))


def stand_in(folder, complete, holds=None, ends=S.ENDS, stored=S.STORED, rising=()):
    """A whole scored chain. ``complete`` and ``holds``: the seeds that pass at 200,000 steps. Such a seed passes from
    120,000 on, or throughout if it passed in stage 250. Seeds in ``rising`` first read burden at a block's first
    evaluation."""
    holds = complete if holds is None else holds
    kernel, linear = {}, {}
    for sub in ("runs", "logs", "pool"):
        (folder / sub).mkdir()
    rng = np.random.default_rng(0)

    def add(name, run, whole, line):
        k, l = (0.6 if whole else 0.1), (0.5 if line else 0.0)
        kernel[name] = {v: {"kernel": [k, k], "linear": [l, l]} for v in S.VIEWS} | {"holds_kernel": whole}
        linear[name] = {"run": run, "holds": line, "last": [l, l]}

    for s in S.SEEDS:
        add(f"n2k_s{s}", f"reference_s{s}", s in stored["n2k"][0], s in stored["n2k"][1])
        add(S.label(20, s), S.run_name(20, s), s in stored["at020k"][0], s in stored["at020k"][1])
        level = 0.5
        write_run(folder, 20, s, [0.1] * 10 + [level])
        for end in ends:
            early = [s in passed for passed in stored["at020k"]]
            add(S.label(end, s), S.run_name(end, s), s in complete and (end >= 120 or early[0]), s in holds and (end >= 120 or early[1]))
            jump = 0.4 if (s in rising and end == 60) else 0.0
            write_run(folder, end, s, [level] + [level + jump] * 10)
            level += jump
            code = rng.normal(size=(1000, 8))
            np.savez(
                folder / "pool" / f"{S.run_name(end, s)}.npz",
                code_train=np.stack([code, code + 2.0 * rng.normal(size=code.shape)]),
                code_test=np.stack([code, code + 2.0 * rng.normal(size=code.shape)]),
            )
    (folder / "a.json").write_text(json.dumps(kernel))
    (folder / "detect.json").write_text(json.dumps({"rows": linear}))


def read(complete, holds=None, spoil=None, **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stand_in(tmp, complete, holds, **kwargs)
        if spoil:
            spoil(tmp)
        return S.read(tmp, runs=tmp / "runs", logs=tmp / "logs", pool=tmp / "pool")


NINE = set(range(6, 15))


class Rule(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual([S.rule_r259(n) for n in (0, 4, 7)], ["stands"] * 3)
        self.assertEqual(S.rule_r259(8), "unresolved")
        self.assertEqual([S.rule_r259(n) for n in (9, 10)], ["changes"] * 2)

    def test_each_outcome(self):
        for seeds, verdict, draft in ((NINE, "changes", "draft B"), (set(range(6, 14)), "unresolved", "draft C"), ({7, 8, 10, 14, 6}, "stands", "draft A")):
            result, text = read(seeds)
            self.assertEqual((result["complete"], result["verdict"]), (len(seeds), verdict), text)
            self.assertIn(f"RULE R259: {verdict}. {draft}", text)
            self.assertIn("gates G1 (the chain is whole), G2 (only the length changed) and G4", text)

    def test_the_non_linear_reading_decides(self):
        result, text = read(NINE, holds={8, 10, 14})
        self.assertEqual((result["verdict"], result["linear_verdict"]), ("changes", "stands"))
        self.assertIn("the non-linear one decides", text)
        result, text = read({7, 8, 10, 14}, holds=NINE)
        self.assertEqual((result["verdict"], result["linear_verdict"]), ("stands", "changes"))
        self.assertIn("check the readouts before any wording", text)

    def test_counts_per_block_and_pairs(self):
        result, text = read(NINE)
        self.assertIn("complete, of 10        4    4    4    4    4    9    9    9    9    9", text)
        self.assertIn("complete: gained [s6, s9, s11, s12, s13], lost []", text)
        self.assertIn("complete without a break since (thousand steps): s6 120, s7 20, s8 20", text)
        self.assertIn("settled? complete at the last three ends (160, 180, 200): 9, 9, 9", text)
        self.assertIn("memorising", text)
        self.assertEqual(sorted(result["gaps"]), list(S.ENDS))


class Gates(unittest.TestCase):
    def refused(self, spoil, needle, **kwargs):
        result, text = read(NINE, spoil=spoil, **kwargs)
        self.assertIsNone(result, text)
        self.assertIn("NOT READ", text)
        self.assertIn(needle, text)
        self.assertNotIn("RULE R259:", text)

    def test_g4_the_reference_must_read_as_stored(self):
        self.refused(None, "G4 n2k", stored={"n2k": ({6, 10}, {6}), "at020k": S.STORED["at020k"]})
        self.refused(None, "G4 at020k", stored={"n2k": S.STORED["n2k"], "at020k": ({7, 8}, {8})})

    def test_g1_an_unfinished_block(self):
        def spoil(tmp):
            log = tmp / "logs" / f"{S.run_name(140, 9)}.log"
            log.write_text(log.read_text().replace("DONE\n", ""))

        self.refused(spoil, "G1 s9 block 6 (to 140,000): not finished")

    def test_g1_a_block_that_did_not_start_from_the_block_before(self):
        def other_model(tmp, shift=0.006):
            path = tmp / "runs" / S.run_name(80, 7) / "report.json"
            report = json.loads(path.read_text())
            for view in ("t1", "flair"):
                for key in report["history"][0]["test"][view]:
                    report["history"][0]["test"][view][key] += shift
            path.write_text(json.dumps(report))

        self.refused(other_model, "G1 s7 block 3 (to 80,000): its first evaluation is not the last one of the run before")
        # the same model read on another machine type: tiny differences, and one unstable measure far off
        result, text = read(NINE, spoil=lambda tmp: other_model(tmp, shift=4e-6))
        self.assertEqual(result["verdict"], "changes", text)
        self.assertIn("first evaluations that repeat the run before within 0.0001 but not exactly: 1", text)
        self.assertIn("s7 block 3 (to 80,000): median difference 4e-06", text)

        def other_start(tmp):
            path = tmp / "runs" / S.run_name(60, 8) / "report.json"
            report = json.loads(path.read_text())
            report["args"]["init_run"] = f"runs/{S.run_name(20, 8)}/model.pt"
            path.write_text(json.dumps(report))

        self.refused(other_start, "G1 s8 block 2 (to 60,000): started from")

    def test_g2_only_the_length_may_change(self):
        def setting(key, value, end=100, seed=11):
            def spoil(tmp):
                path = tmp / "runs" / S.run_name(end, seed) / "report.json"
                report = json.loads(path.read_text())
                report["args"][key] = value
                path.write_text(json.dumps(report))

            return spoil

        self.refused(setting("lr", "0.0003"), "G2 s11 block 4 (to 100,000): settings differ from stage 250's run: ['lr']")
        self.refused(setting("seed", "11"), "G2 s11 block 4 (to 100,000): seed 11")
        self.refused(setting("carry_state", "False"), "carry_state False")

    def test_missing_reference_codes(self):
        def spoil(tmp):
            kernel = json.loads((tmp / "a.json").read_text())
            del kernel["n2k_s6"]
            (tmp / "a.json").write_text(json.dumps(kernel))

        result, text = read(NINE, spoil=spoil)
        self.assertIsNone(result)
        self.assertIn("missing n2k_s6", text)

    def test_blocks_scored_so_far_are_described_and_not_read(self):
        result, text = read(NINE, ends=range(40, 81, 20))
        self.assertIsNone(result)
        self.assertIn("blocks scored so far end at 80,000 steps (3 of 9): rule R259 is read at 200,000", text)
        self.assertIn("complete, of 10        4    4    4    4", text)
        self.assertNotIn("RULE R259:", text)
        self.assertNotIn("G1", text)


class Described(unittest.TestCase):
    def test_log_with_an_earlier_attempts_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "x.log"
            log.write_bytes(b"\0\0\0step    50 global 0.9 predict 0.900 1s/step\nheader\nstep    50 global 0.7 predict 0.200 1s/step\nDONE\n")
            self.assertEqual(S.log_facts(log), (True, 0.2))
            log.write_bytes(b"step    50 global 0.7 predict 0.200 1s/step\nNOT DONE\n")
            self.assertEqual(S.log_facts(log), (False, 0.2))
            self.assertEqual(S.log_facts(Path(tmp) / "none.log"), (False, None))

    def test_restarts(self):
        result, text = read(NINE, rising={6, 9})
        self.assertIn("block 1: median 1.06, largest 1.06, at most 1.25 in 10 of 10", text)
        self.assertIn("burden first read at .75 during this stage: 2 codes (s6 at 42,000, s9 at 42,000)", text)
        self.assertIn("in a block's first 2,000 steps: 2 (s6, s9;", text)

    def test_a_plain_restart_shows(self):
        def spoil(tmp):
            for s in S.SEEDS:
                log = tmp / "logs" / f"{S.run_name(60, s)}.log"
                log.write_text(log.read_text().replace("predict 0.190", "predict 0.400"))

        result, text = read(NINE, spoil=spoil)
        self.assertIn("block 2: median 2.22, largest 2.22, at most 1.25 in 0 of 10", text)


if __name__ == "__main__":
    unittest.main()
