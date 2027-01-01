"""Tests for quick check V (finer304.py). Stand-in data only: no ADNI data."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import both304 as B
import core281 as C
import finer304 as F
import score260
import score281 as S
import test_both304 as Q


class Finer(unittest.TestCase):
    def test_paths(self):
        p = F.code_paths("/adni", "R1")
        self.assertEqual({k: str(v) for k, v in p.items()}, {f"R1_s{s}": f"/adni/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{s}_step{k}k.npz" for s, k in ((42, 16), (1, 10), (2, 12))})
        self.assertEqual(str(F.code_paths("/adni", "A1")["A1_s2"]), "/adni/stage290/exports/adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo_s2_step46k.npz")
        self.assertEqual(str(F.code_paths("/adni", "A2")["A2_s42"]), "/adni/stage290/exports/adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo_s42_step44k.npz")
        self.assertEqual(str(F.code_paths("/adni", "E")["E_s1"]), "/adni/stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s1.npz")
        self.assertEqual(str(F.code_paths("/adni", "P")["P_s1"]), "/adni/stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aerecon_s1.npz")

    def test_words(self):
        self.assertEqual(F.word_v1(.05, .001, .1), "1 mm reads lesions better")
        self.assertEqual(F.word_v1(.049, .001, .1), "no clear difference")
        self.assertEqual(F.word_v1(.2, -.001, .4), "no clear difference")
        self.assertEqual(F.word_v1(-.06, -.1, -.01), "1 mm reads them worse")
        self.assertEqual(F.word_v2(.10, .02, .18), "the loss gives a lead")
        self.assertEqual(F.word_v2(.055, .03, .08), "the loss gives part of the lead")
        self.assertEqual(F.word_v2(.01, -.05, .07), "the loss does not explain the lead")
        self.assertEqual(F.word_v2(.04, -.03, .11), "unclear")

    def test_load_checks_step_width_and_people(self):
        """Real files on disk, read by the project's own loader: a wrong step, width or order of people is refused."""
        r = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)

            def save(path, step, units=512, ids=None, meta=True):
                path.parent.mkdir(parents=True, exist_ok=True)
                ids = np.array([f"p{i}" for i in range(9)]) if ids is None else ids
                parts = {f"ids_{k}": ids[v] for k, v in (("train", slice(0, 5)), ("val", slice(5, 7)), ("test", slice(7, 9)))}
                parts.update({f"code_{k}": r.standard_normal((2, len(parts[f"ids_{k}"]), units)) for k in ("train", "val", "test")})
                np.savez(path, **parts, **({"meta": json.dumps({"step": step})} if meta else {}))

            a, first = SimpleNamespace(adni=tmp, code="R1"), {"Rstop_s42": tmp / "r.npz"}
            with mock.patch.object(S, "code_paths", return_value=(first, None)):
                save(first["Rstop_s42"], 8000)
                for (_, p), k in zip(F.code_paths(tmp, "R1").items(), F.STEPS["R1"]):
                    save(p, k)
                self.assertEqual(list(F.load(a)[0]), ["R1_s42", "R1_s1", "R1_s2"])
                p = F.code_paths(tmp, "R1")["R1_s1"]
                for bad in (dict(step=12000), dict(step=10000, units=256), dict(step=10000, ids=np.array([f"p{i}" for i in (1, 0, *range(2, 9))])), dict(step=0, meta=False)):
                    save(p, **bad)
                    with self.assertRaises((AssertionError, SystemExit)):
                        F.load(a)
                for p in F.code_paths(tmp, "E").values():
                    save(p, 0, meta=False)  # stage 251's files may record no step
                self.assertEqual(list(F.load(SimpleNamespace(adni=tmp, code="E"))[0]), ["E_s42", "E_s1", "E_s2"])

    def test_end_to_end(self):
        """read, gate, join and rule through their commands on stand-in codes. R1, A1 and A2 are R's stand-ins and P is A's, so R1 - R must be 0 and
        E - P must equal quick check Q's own contrast."""
        names = ["ST128SV", "ST96SV"]
        ids = (np.arange(Q.N_TRAIN), np.arange(Q.N_TRAIN, Q.N))
        as_code = {c: {n: Q.REPS[o] for n, o in zip(F.labels(c), B.CODES["A" if c == "P" else "R"])} for c in F.STEPS}

        def fake_table(t, _ids, _a):
            k = 1 if t == "wmh" else 2
            return ([B.UCD] if k == 1 else names), Q.ROWS, Q.Y[:, :k], None, C.BOOT_SEED_FS

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(F, "load", side_effect=lambda a: (as_code[a.code], ids)), mock.patch.object(B, "table", side_effect=fake_table):
            tmp = Path(tmp)
            (tmp / "p").mkdir(), (tmp / "q").mkdir()
            (tmp / "281.json").write_text(json.dumps({"freesurfer": {t: {"features": [{"name": x, "image_readable_old": True} for x in names]} for t in ("whole", "own")}}))
            for t in B.TABLES:
                n, rows, y, _, seed = fake_table(t, None, None)
                for h in B.HOW:
                    for c in ("R", "A"):
                        r2, boot, held = B.read(Q.REPS, rows, Q.N_TRAIN, y, None, seed, h, B.CODES[c])
                        np.savez(tmp / "q" / f"{t}_{h}_{c}.npz", names=n, r2=r2, boot=boot, held=held, n=len(rows))
                    for c in F.STEPS:
                        F.read_cmd(SimpleNamespace(out=tmp / "p" / f"{c}_{t}_{h}.npz", code=c, table=t, how=h))
            r290 = {"groups": {g: {"anatomy": {t: {"M": {}} for t in ("whole", "own")}} for g in ("1mm", "2mm")}}
            r251 = {"anatomy": {t: {"M": {}} for t in ("whole", "own")}}
            for c in F.STEPS:
                for t in ("whole", "own"):
                    p = tmp / "p" / f"gate_{c}_{t}.json"
                    F.gate_cmd(SimpleNamespace(out=p, code=c, table=t, ref281=tmp / "281.json"))
                    m = {"heldout": {"point": json.loads(p.read_text())["M"]}}
                    if c in "EP":
                        r251["anatomy"][t]["M"][c + "512"] = m
                    else:
                        r290["groups"]["2mm" if c == "A2" else "1mm"]["anatomy"][t]["M"][c + "stop"] = m
            (tmp / "290.json").write_text(json.dumps(r290)), (tmp / "251.json").write_text(json.dumps(r251))
            a = SimpleNamespace(out=tmp / "o.json", parts=tmp / "p", partsq=tmp / "q", ref281=tmp / "281.json", ref290=tmp / "290.json", ref251=tmp / "251.json")
            F.join(a)
            self.assertTrue(F.rule(tmp / "o.json", tmp / "r.txt"))
            text, d = (tmp / "r.txt").read_text(), json.loads((tmp / "o.json").read_text())
            self.assertIn("RULE V1", text), self.assertIn("RULE V2", text)
            for t in B.TABLES:
                r = d["tables"][t]
                for h in F.WAYS:
                    self.assertEqual(r["pairs"]["R1-R"][h]["delta"], [0.0] * len(r["names"]))
                    self.assertEqual(r["pairs"]["E-P"][h], r["pairs"]["R-A"][h])
                rb, ab = (np.median(np.load(tmp / "q" / f"{t}_both_{c}.npz")["boot"].astype(float), 0) for c in ("R", "A"))
                np.testing.assert_allclose(r["pairs"]["R-A"]["both"]["lo"], np.percentile(rb - ab, 2.5, axis=0))
            r251["anatomy"]["own"]["M"]["P512"]["heldout"]["point"] += .0021
            (tmp / "251.json").write_text(json.dumps(r251))
            F.join(a)
            self.assertFalse(F.rule(tmp / "o.json", tmp / "bad.txt"))
            self.assertNotIn("RULE V1", (tmp / "bad.txt").read_text())


if __name__ == "__main__":
    unittest.main()
