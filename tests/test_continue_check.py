"""Stage 86's continuation scoring helpers (out/burden_feasibility_20261102/continue_check.py).

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import tempfile
import unittest
from pathlib import Path

import continue_check as CC


class ContinueCheckTest(unittest.TestCase):
    def test_points_names_totals_and_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run = tmp / "runs" / "x_plus40k_plus60k_a100_s4"
            run.mkdir(parents=True)
            (run / "report.json").write_text("{}")
            for step in (10000, 20000):
                (run / f"model_{step:05d}.pt").write_bytes(b"w")
            pairs = CC.points([run], at=tmp / "at", starts={4: tmp / "start4"}, start=60000)
            self.assertEqual(pairs[0], f"cont_at60000_s4={tmp / 'start4'}")
            self.assertEqual([p.split("=")[0] for p in pairs[1:]], ["cont_at70000_s4", "cont_at80000_s4"])
            folder = tmp / "at" / "x_plus40k_plus60k_a100_s4_at80000"
            self.assertTrue((folder / "model.pt").is_symlink())
            self.assertEqual((folder / "model.pt").resolve(), (run / "model_20000.pt").resolve())

    def test_rules(self):
        flat = [(60000, False, (0.01, 0.01))] + [(t, False, (0.02, 0.05)) for t in range(70000, 130000, 10000)]
        late = [(60000, False, (0.01, 0.01))] + [(t, t >= 100000, (0.3 if t < 100000 else 0.45, 0.42))
                                                 for t in range(70000, 130000, 10000)]
        rises = [(60000, False, (0.01, 0.01))] + [(t, False, (0.15, 0.2)) for t in range(70000, 130000, 10000)]
        self.assertEqual(CC.rules({4: flat})[4], "stable trade")
        self.assertEqual(CC.rules({4: late})[4], "repaired")
        self.assertEqual(CC.rules({4: rises})[4], "unresolved")
        held = [(60000, True, (0.44, 0.43))] + [(t, True, (0.5, 0.5)) for t in range(70000, 130000, 10000)]
        dips = held[:-1] + [(120000, False, (0.35, 0.36))]
        wobbly = held[:3] + [(90000, False, (0.38, 0.39))] + held[4:]
        self.assertEqual(CC.rules({42: held})[42], "stable")
        self.assertEqual(CC.rules({42: dips})[42], "lost")
        self.assertEqual(CC.rules({42: wobbly})[42], "unstable")

    def test_rules_86b(self):
        def series(lasts, holds=()):
            return [(120000, False, (0.09, 0.10))] + [(120000 + 10000 * (i + 1), i in holds, last)
                                                       for i, last in enumerate(lasts)]
        rising = [(0.11, 0.12), (0.12, 0.13), (0.13, 0.14), (0.15, 0.15), (0.16, 0.17), (0.18, 0.19)]
        flat = [(0.10, 0.10)] * 6
        one_view = rising[:4] + [(0.20, 0.13), (0.21, 0.14)]
        self.assertEqual(CC.rules_86b({4: series(rising)})[4], "still creeping")
        self.assertEqual(CC.rules_86b({4: series(flat)})[4], "stalled")
        self.assertEqual(CC.rules_86b({4: series(one_view)})[4], "stalled")
        late = rising[:4] + [(0.41, 0.42), (0.43, 0.44)]
        self.assertEqual(CC.rules_86b({4: series(late, holds={4, 5})})[4], "repaired")
        self.assertEqual(CC.rules_86b({4: series(late, holds={4})})[4], "still creeping")

    def test_stage_86b_starts_from_stage_86s_last_checkpoint(self):
        cfg = CC.STAGES["86b"]
        self.assertEqual(cfg["start"], 120000)
        self.assertEqual(cfg["starts"][4].name, f"{CC.P86}_s4_at120000")
        self.assertEqual(cfg["starts"][4].parent, CC.STAGES["86"]["at"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run = tmp / "runs" / "x_plus40k_plus60k_plus60k_a100_s4"
            run.mkdir(parents=True)
            (run / "report.json").write_text("{}")
            (run / "model_10000.pt").write_bytes(b"w")
            pairs = CC.points([run], at=tmp / "at", starts=cfg["starts"], start=cfg["start"])
            self.assertEqual([p.split("=")[0] for p in pairs], ["cont_at120000_s4", "cont_at130000_s4"])


if __name__ == "__main__":
    unittest.main()
