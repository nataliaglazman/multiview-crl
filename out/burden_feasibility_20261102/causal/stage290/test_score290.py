"""Tests of score290.py (stage 290): the stopping rule, gate S's log check, the export checks, gate X and the rules'
words, on stage 272's own curves and on made-up scores.
  PYTHONPATH=.:../stage260:../stage222:../stage251:../..:../../../.. python -m unittest -q test_score290
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import score290 as S

HERE = Path(__file__).resolve().parent


def rows(drops, train=0.6):
    return {str(s): {"own": {"train": train, "new": train - d, "drop": d}, "memorised_share": d / train}
            for s, d in zip(S.SEEDS, drops)}


def curve(values, last):
    """values: {step: loss}; every other evaluation from 0 to last gets 1.0."""
    return [{"step": t, "heldout_loss": values.get(t, 1.0)} for t in (0, *S.checkpoints(last))]


class Stopping(unittest.TestCase):
    def test_stage_272_stops(self):
        for s, step in S.R_STOPS.items():
            c = json.loads((HERE.parent / f"stage272/curves/R_s{s}.json").read_text())["curve"]
            self.assertTrue(S.complete(c, 20000))
            self.assertEqual(S.stopping_point(c, 20000), step)

    def test_tie_earlier_never_zero_and_last(self):
        c = curve({0: 0.001, 8000: 0.05, 16000: 0.05, 40000: 0.04}, 48000)
        self.assertEqual(S.stopping_point(c, 48000), 40000)
        self.assertEqual(S.stopping_point(c, 20000), 8000)  # 40,000 lies beyond a 20,000-step run's checkpoints
        self.assertFalse(S.complete(c, 20000))
        self.assertTrue(S.complete(c, 48000))
        self.assertFalse(S.complete([r for r in c if r["step"] != 24000], 48000))
        self.assertFalse(S.complete(c[:-1] + [{"step": 48000, "heldout_loss": float("nan")}], 48000))

    def test_log_check(self):
        c = curve({2000: 0.07541886, 4000: 0.0604999}, 4000)
        log = ("step     0 val top-1 0.807 (train 0.871) | held-out loss 1.000 | rank T1 3.0\n"
               "step  2000 global 0.019 1.12s/step\n"
               "step  2000 val top-1 0.995 (train 0.996) top-1@32 1.000 | held-out loss 0.075 | rank T1 28.2\n"
               "step  2000 readouts: running_jittered top-1 0.996\n"
               "step  4000 val top-1 0.996 (train 0.996) top-1@32 1.000 | held-out loss 0.060 | rank T1 30.0\n")
        values = S.logged(log)
        self.assertEqual(values, {0: 1.0, 2000: 0.075, 4000: 0.060})
        self.assertTrue(S.log_agrees(c, values))
        self.assertFalse(S.log_agrees(c, {**values, 4000: 0.062}))
        self.assertFalse(S.log_agrees(c, {0: 1.0, 2000: 0.075}))


def write_export(path, codes, ids, step):
    n = [2, 1, 1]
    cut = np.cumsum([0] + n)
    np.savez(path, meta=json.dumps({"step": step}),
             **{f"code_{s}": codes[:, cut[i]:cut[i + 1]] for i, s in enumerate(("train", "val", "test"))},
             **{f"ids_{s}": ids[cut[i]:cut[i + 1]] for i, s in enumerate(("train", "val", "test"))})


class Exports(unittest.TestCase):
    def test_checks_and_gate_x(self):
        rng = np.random.default_rng(0)
        codes = rng.normal(size=(2, 4, 8)).astype(np.float32)
        ids = np.array(["a", "b", "c", "d"])
        with tempfile.TemporaryDirectory() as tmp:
            ref, same, near, far = (Path(tmp) / f"{k}.npz" for k in ("ref", "same", "near", "far"))
            write_export(ref, codes, ids, 20000)
            write_export(same, codes.copy(), ids, 20000)
            write_export(near, codes + 1e-5, ids, 20000)
            write_export(far, codes + 0.01 * codes.std(), ids, 20000)
            self.assertTrue(S.gate_x(same, ref)["passes"])
            self.assertTrue(S.gate_x(near, ref)["passes"])
            self.assertFalse(S.gate_x(far, ref)["passes"])
            old = S.N_PEOPLE
            S.N_PEOPLE = 4
            try:
                self.assertTrue(S.export_check(same, 20000, ids)["ok"])
                self.assertFalse(S.export_check(same, 18000, ids)["ok"])
                self.assertFalse(S.export_check(same, 20000, ids[::-1])["ok"])
            finally:
                S.N_PEOPLE = old


class Rules(unittest.TestCase):
    def score(self, mem, stops=None, checks_ok=True, x_ok=True, reproduced=True, exports_ok=True):
        stops = stops or {"R": {str(s): S.R_STOPS[s] for s in S.SEEDS}, "A2": {"42": 30000, "1": 28000, "2": 34000},
                          "R1": {"42": 12000, "1": 10000, "2": 12000}, "A1": {"42": 30000, "1": 32000, "2": 22000}}
        checks = {f"{arm}_s{s}": {"complete": checks_ok, "log_agrees": True, "stop": stops[arm][str(s)]}
                  for arm in S.LAST for s in S.SEEDS}
        groups = {"2mm": {"loaded": [], "memorisation": {}}, "1mm": {"loaded": [], "memorisation": {}}}
        exports = {}
        for side, r in mem.items():
            g = "2mm" if side in S.GROUPS["2mm"] else "1mm"
            groups[g]["memorisation"][side] = r
            groups[g]["loaded"] += [f"{side}_s{s}" for s in S.SEEDS]
            if side in S.STOPPED or side == "Rstop":
                exports.update({f"{side}_s{s}": {"ok": exports_ok} for s in S.SEEDS})
        sc = {"stops": {"stops": stops, "checks": checks, "r_stops_reproduced": reproduced}, "exports": exports,
              "gate_x": {"passes": x_ok, "ratio": 1e-6}, "groups": groups}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "score.json"
            p.write_text(json.dumps(sc))
            return S.rules(p)

    def base(self):
        mem = {side: {str(s): {"own": {"train": .6, "new": .6 - v, "drop": v}, "memorised_share": v / .6}
                      for s, v in S.GATE_G[side].items()} for side in ("Rstop", "R1")}
        mem.update({"R": rows([.27, .31, .30]), "A2_48k": rows([.21, .16, .26]), "A1_48k": rows([.30, .31, .27])})
        return mem

    def test_words(self):
        mem = self.base()
        mem.update({"A2stop": rows([.01, .02, .015]), "R1stop": rows([.30, .32, .31]),
                    "A1stop": rows([.20, .21, .22], train=.35)})
        out = self.run_words(mem)
        self.assertEqual(out["readings"]["2mm"], "the AMIGO people stop it, with early stopping")
        self.assertEqual(out["readings"]["1mm"], "they reduce it, not enough")
        self.assertEqual(out["arms"]["A1stop"]["rule_m"], "memorised")
        mem.update({"A2stop": rows([.17, .19, .20]), "A1stop": rows([.40, .45, .42])})
        out = self.run_words(mem)
        self.assertEqual(out["readings"]["2mm"], "no help with early stopping")
        self.assertEqual(out["arms"]["A1stop"]["rule_b"], "more memorisation")
        self.assertEqual(out["readings"]["1mm"], "no help with early stopping")
        self.assertIn("R1stop-R1", out["described"])

    def run_words(self, mem, **kw):
        out = self.score(mem, **kw)
        self.assertTrue(out["gates"]["G"])
        return out

    def test_gates(self):
        mem = self.base()
        mem.update({"A2stop": rows([.01, .02, .015]), "R1stop": rows([.30, .32, .31]),
                    "A1stop": rows([.20, .21, .22])})
        bad = dict(mem, Rstop=rows([.25, .30, .20]))
        self.assertEqual(self.score(bad)["readings"]["2mm"], "not read")
        self.assertEqual(self.score(mem, x_ok=False)["readings"]["1mm"], "not read")
        self.assertEqual(self.score(mem, reproduced=False)["readings"]["2mm"], "not read")
        self.assertEqual(self.score(mem, checks_ok=False)["readings"]["1mm"], "not read")
        self.assertEqual(self.score(mem, exports_ok=False)["readings"]["2mm"], "not read")


if __name__ == "__main__":
    unittest.main()
