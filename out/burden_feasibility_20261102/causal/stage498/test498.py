"""Stage 498: python test498.py   (needs the made-up people of stage 496's rehearsal; nothing of ADNI)"""
import os
import sys
import unittest
from pathlib import Path

os.environ.update(S496_TRIAL="1", S409_TRAIN="250")
HERE, D = Path(__file__).resolve().parent, Path("/data/natalia/stage496_trial/checkout/out/burden_feasibility_20261102")
line = next(q for q in (HERE / "job498.sh").read_text().splitlines() if q.startswith("export PYTHONPATH=$D"))
os.chdir(D.parents[1])
sys.path[:0] = [str(HERE), str(HERE.parent / "stage496")] + [q.replace("$D", str(D)).replace("$A", str(D / "adni")) for q in line.split("=", 1)[1].split(":")]
import numpy as np  # noqa: E402

import merged498 as N  # noqa: E402
import recount498 as T  # noqa: E402
import score496 as S  # noqa: E402


class Tests(unittest.TestCase):
    def test_words_agree(self):
        r, seen = np.random.default_rng(0), set()
        for _ in range(400):
            x = {}
            for v in "RACnsNE":
                base = r.normal(0, .06) + r.normal(0, r.choice([.002, .01, .03]), (len(S.COPIES[v]), 1))
                x[v] = np.hstack([base, base + r.normal(0, r.choice([.002, .01, .02]), (len(base), 400))])
            g = lambda a, b: S.graph_ends(x[a] - x[b])
            first = {"1, code": S.graph_word(g("R", "C")), "1, answers": S.graph_word(g("A", "C")), "2, code": S.network_word(g("n", "N")), "2, answers": S.network_word(g("s", "E"))}
            self.assertEqual(first, T.words(lambda v: x[v]))
            seen |= set(first.values())
        self.assertEqual(len(seen), 6)

    def test_graphs_as_stage_496(self):
        import read384 as Q

        p = Q.people_of(D / "adni/stage384", "all")
        big, seven = S.measures(p)
        m = big[:, seven]
        x = (m + np.random.default_rng(1).normal(size=m.shape))[p.held]
        a, b = S.graphs(m, x, p.held), N.graphs(m, x, p.held)
        np.testing.assert_array_equal(a["score"], b["score"])
        np.testing.assert_allclose(a["found"], b["found"], atol=1e-12)
        N.graphs(np.column_stack([m, m[:, 2] + .5 * np.random.default_rng(2).normal(size=len(m))]), np.column_stack([x, x[:, 2]]), p.held)  # eight, then seven again
        np.testing.assert_array_equal(a["score"], N.graphs(m, x, p.held)["score"])

    def test_who_has_a_volume(self):
        """BAD FLAIR, another scan's row and an empty value are left out, by both programs."""
        import csv

        A = D / "adni"
        p, y = T.volumes(A)
        who = np.load(A / "stage384/ids.npy").astype(str)[p.rows]
        with open(A / "stage105/anchors.csv", newline="") as f:
            image = {q["subject"]: q["flair_image_id"].lstrip("I") for q in csv.DictReader(f)}
        with open(A / "stage173/tables/UCD_WMH_07Dec2026.csv", newline="") as f:
            rows = {q["PTID"]: q for q in csv.DictReader(f)}
        want = [w in rows and rows[w]["STATUS"] != "BAD FLAIR" and rows[w]["TOTAL_WMH"] != "" and rows[w]["IMAGEUID"] == image[w] for w in who]
        self.assertTrue(20 < len(who) - sum(want))
        np.testing.assert_array_equal(~np.isnan(y), want)
        with np.load(A / "stage498/local/lesions.npz") as d:
            np.testing.assert_array_equal(d["keep"], np.flatnonzero(want))

    def test_gate_sees_a_changed_score(self):
        import json
        import shutil
        import tempfile
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory(dir=os.environ.get("CLAUDE_JOB_DIR", "/data/natalia") + "/tmp") as t:
            O = Path(t) / "o"
            shutil.copytree(D / "adni/stage498", O)
            known = {"people": json.loads((O / "people.json").read_text()), "F1": {k: {v: [float(np.load(O / f"parts/{v}_{s}_side.npz")[f"{k}, score"][0]) for s in S.SEEDS] for v in "nsc"} for k in N.KINDS}}
            here, N.HERE = N.HERE, Path(t)
            try:
                for change, word in ((lambda q: None, "PASS"), (lambda q: q["F1"]["merged"]["n"].__setitem__(1, q["F1"]["merged"]["n"][1] + .02), "FAIL: merged, n"), (lambda q: q["people"].__setitem__("scored", 1), "FAIL: scored")):
                    q = json.loads(json.dumps(known))
                    change(q)
                    (Path(t) / "known.json").write_text(json.dumps(q))
                    N.show(SimpleNamespace(o=O))
                    self.assertIn(word, (O / "answer.txt").read_text().splitlines()[0])
            finally:
                N.HERE = here


if __name__ == "__main__":
    unittest.main()
