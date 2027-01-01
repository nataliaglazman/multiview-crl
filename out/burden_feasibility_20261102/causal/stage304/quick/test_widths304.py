"""Tests for quick check W (widths304.py). Stand-in data only: no ADNI data."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import both304 as B
import core281 as C
import score260
import score281 as S
import test_both304 as Q
import widths304 as W


class Widths(unittest.TestCase):
    def test_paths(self):
        for w in W.STEPS:
            p = W.code_paths("/adni", w)
            self.assertEqual(list(p), B.CODES["R"] + B.CODES["A"])
            for s, k in W.STEPS[w].items():
                self.assertEqual(str(p[f"Rstop_s{s}"]), f"/adni/stage288/exports_ckpt/adni_n4_96_codebatch_predict0_c{w}_20k_j3_aeenc_scanonly_s{s}_step{k // 1000}k.npz")
                self.assertEqual(str(p[f"ae512_s{s}"]), f"/adni/stage288/ae/ae96_u{w}_s{s}/trained.npz")

    def test_load_refuses_wrong_steps_and_widths(self):
        import adni_anchors as A
        reps = {k: (*r[:1], 256, *r[2:]) for k, r in Q.REPS.items() if k != S.IMAGE}
        good = {f"Rstop_s{s}": k for s, k in W.STEPS[256].items()}
        a = SimpleNamespace(adni="/adni", width=256)
        with mock.patch.object(S, "export_steps", return_value=good), mock.patch.object(A, "representations", return_value=(reps, None)):
            self.assertEqual(set(W.load(a)[0]), set(B.CODES["R"] + B.CODES["A"]))
            with self.assertRaises(AssertionError):
                W.load(SimpleNamespace(adni="/adni", width=128))
        with mock.patch.object(S, "export_steps", return_value={**good, "Rstop_s1": 6000}), self.assertRaises(AssertionError):
            W.load(a)

    def test_end_to_end(self):
        """read and gate through their commands on stand-in codes, then join and rule; the join equals both304's summary."""
        names = ["ST128SV", "ST96SV"]
        small = {k: r for k, r in Q.REPS.items() if k != S.IMAGE}
        ids = (np.arange(Q.N_TRAIN), np.arange(Q.N_TRAIN, Q.N))

        def fake_table(t, _ids, _a):
            k = 1 if t == "wmh" else 2
            return ([B.UCD] if k == 1 else names), Q.ROWS, Q.Y[:, :k], None, C.BOOT_SEED_FS

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(W, "load", return_value=(small, ids)), mock.patch.object(B, "table", side_effect=fake_table):
            tmp = Path(tmp)
            (tmp / "p").mkdir(), (tmp / "p512").mkdir()
            ref281 = {"freesurfer": {t: {"features": [{"name": x, "image_readable_old": True} for x in names]} for t in ("whole", "own")}}
            (tmp / "281.json").write_text(json.dumps(ref281))
            for t in B.TABLES:
                n, rows, y, _, seed = fake_table(t, None, None)
                for h in B.HOW:
                    for c in B.CODES:
                        r2, boot, held = B.read(Q.REPS, rows, Q.N_TRAIN, y, None, seed, h, B.CODES[c])
                        np.savez(tmp / "p512" / f"{t}_{h}_{c}.npz", names=n, r2=r2, boot=boot, held=held, n=len(rows))
                    for w in W.STEPS:
                        for c in ("R", "A"):
                            W.read_cmd(SimpleNamespace(out=tmp / "p" / f"w{w}_{t}_{h}_{c}.npz", width=w, table=t, how=h, code=c))
            m = {}
            for w in W.STEPS:
                for t in ("whole", "own"):
                    for c in ("R", "A"):
                        p = tmp / "p" / f"gate_w{w}_{t}_{c}.json"
                        W.gate_cmd(SimpleNamespace(out=p, width=w, table=t, code=c, ref281=tmp / "281.json"))
                        score260.RECORD.clear()
                        m.setdefault(t, {"M": {}})["M"][f"{W.FAMILY[c]}{w}"] = {"heldout": {"point": json.loads(p.read_text())["M"]}}
            (tmp / "288.json").write_text(json.dumps({"anatomy": m}))
            a = SimpleNamespace(out=tmp / "o.json", parts=tmp / "p", parts512=tmp / "p512", ref281=tmp / "281.json", ref288=tmp / "288.json")
            W.join(a)
            self.assertTrue(W.rule(tmp / "o.json", tmp / "r.txt"))
            text = (tmp / "r.txt").read_text()
            self.assertIn("width does not change the answer", text)  # the same stand-in codes at every width
            d = json.loads((tmp / "o.json").read_text())
            for w in ("512", "256", "128"):
                self.assertEqual(d[w]["whole"]["both"], d["512"]["whole"]["both"])
                self.assertAlmostEqual(d[w]["whole"]["extra"]["mean"]["lead_minus_512"][0], 0)
            q = d["256"]["whole"]
            self.assertAlmostEqual(q["extra"]["ST128SV"]["best"][0], max(q[h]["R"][0] for h in B.HOW) - max(q[h]["A"][0] for h in B.HOW), places=6)
            self.assertAlmostEqual(q["extra"]["ST128SV"]["one_R_minus_both_A"][0], q["one"]["R"][0] - q["both"]["A"][0], places=6)
            m["own"]["M"]["A128"]["heldout"]["point"] += .0021
            (tmp / "288.json").write_text(json.dumps({"anatomy": m}))
            W.join(a)
            self.assertFalse(W.rule(tmp / "o.json", tmp / "bad.txt"))
            self.assertNotIn("RULE W", (tmp / "bad.txt").read_text())


if __name__ == "__main__":
    unittest.main()
