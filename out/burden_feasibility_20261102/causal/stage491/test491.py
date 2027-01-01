"""Tests on made-up numbers, before freezing."""
import os
import unittest

os.environ.setdefault("S491_PRIVATE", "/dev/shm/stage491_nothing")
import numpy as np

import answer491 as A
import new491 as N
import recount491 as R

import look471  # noqa: E402,F401  (adds the older stages' folders)

VERSIONS = ("s", "n", "c", "e", "q", "f")


class Fake(A.Numbers):
    """Made-up parts: known numbers come back unless something is moved."""
    def __init__(self, r, move=None, true=None, mixed=.05):
        self.z = {}
        for v, s, h in N.TASKS:
            i, one = N.SEEDS.index(s) if s in N.SEEDS else 0, {}
            if v in ("true", "mixed"):
                x = (A.KNOWN["measured values"] if true is None else true) if v == "true" else mixed
            else:
                saved = A.KNOWN["F1" if h == "side" else "one scan"][v]
                x = saved[i] if i < len(saved) else .6
                if move and move[0] == ("F1" if h == "side" else "one scan") and move[1] == v:
                    x += move[2]
                k = A.KNOWN["codes"].get(v)
                for name, key in (("agreement", "agreement"), ("measures", "253 measures")):
                    one[name] = np.full(3, (k[key][i] if k else .5) + (move[2] if move and move[0] == key and move[1] == v else 0))
            one["score"] = np.concatenate([[x], x + .02 * r.normal(size=400)])
            one |= {w: np.full((401, 7), .3) for w in ("whole", "own", "found")} | {w: np.full(401, 1.) for w in ("hits", "false")}
            self.z[v, s, h] = one


class Tests(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(491)

    def test_answers_three_programs(self):
        """First program = stage 486's own function = stage 488's second program, with the three real last layers on made-up codes."""
        import torch
        from recount488 import said

        train, code = np.arange(200), self.r.normal(size=(2, 260, 512)).astype(np.float32) * self.r.uniform(.2, 3, 512).astype(np.float32) + 1
        there = {}
        source = (N.C / "stage486/rescan486.py").read_text()
        exec("import numpy as np\n" + source[source.index("def answers("):source.index("def everything(")], there)
        seen = []
        for s in N.SEEDS:
            small = torch.load(N.NEW[s][0], map_location="cpu", weights_only=True)["small"]
            self.assertTrue(all(torch.equal(small[f"say.0.{w}"], small[f"say.1.{w}"]) for w in ("weight", "bias")))  # one layer for both scans
            a = np.stack([N.answers(x, train, small) for x in code])
            b = said({"train": code[:, train], "all": code}, small)["all"]
            c = np.stack([there["answers"](x.astype(float), x[train].astype(float), {k: small[f"say.0.{k}"].double().numpy() for k in ("weight", "bias")}) for x in code])
            self.assertEqual(a.shape, (2, 260, 292))
            self.assertLess(np.abs(a - b).max(), 1e-9)
            self.assertLess(np.abs(a - c).max(), 1e-9)
            seen.append(a)
        self.assertGreater(np.abs(seen[0] - seen[1]).max(), .1)  # three different networks
        self.assertGreater(np.abs(seen[1] - seen[2]).max(), .1)

    def test_words_agree(self):
        seen = {}
        for _ in range(4000):
            level, people = {v: self.r.normal(.62, .05) for v in VERSIONS}, self.r.normal(size=(6, 400)) * self.r.uniform(.002, .03)
            x = {v: level[v] + self.r.normal(size=(3, 1)) * self.r.uniform(0, .03) + np.hstack([np.zeros((3, 1)), np.tile(people[i], (3, 1))]) for i, v in enumerate(VERSIONS)}
            n = A.Numbers.__new__(A.Numbers)
            ends = lambda a, b: A.A9.ends(x[a] - x[b])
            w = {}
            for v, name in (("s", "answers"), ("n", "code")):
                w |= {f"1, {name}": A.A9.graph_word(ends(v, "c")), f"1, {name}, copies": A.copies_word((x[v] - x["c"])[:, 0]), f"2, {name}": A.A9.graph_word(ends(v, "e"))}
            w |= {"3, answers": A.A9.cost_word(ends("s", "f")), "3, code": A.A9.cost_word(ends("n", "q")), "4": A.A9.cost_word(ends("s", "n"))}
            w["in one line"] = A.line_of(w)
            self.assertEqual(w, R.words(lambda v: x[v]))
            for k, v in w.items():
                seen.setdefault(k, set()).add(v)
        self.assertEqual({k: len(v) for k, v in seen.items()}, {f"1, {a}": 3 for a in ("answers", "code")} | {f"1, {a}, copies": 2 for a in ("answers", "code")} | {f"2, {a}": 3 for a in ("answers", "code")} | {"3, answers": 5, "3, code": 5, "4": 5, "in one line": 3})

    def test_answer_uses_the_rules_words(self):
        """The real table maker on made-up parts gives the second program's words."""
        for _ in range(20):
            n = Fake(self.r, ("F1", "s", self.r.normal(0, .06)))
            got = A.answer(n)["words"]
            self.assertEqual(got, R.words(lambda v: n.get(v, "score")))

    def test_gates(self):
        self.assertEqual(A.gates(Fake(self.r))[0], [])
        for v in A.KNOWN["F1"]:
            self.assertEqual(A.gates(Fake(self.r, ("F1", v, .0105)))[0], [f"F1 {v}"])
            self.assertEqual(A.gates(Fake(self.r, ("F1", v, .0095)))[0], [])
        for v in A.KNOWN["one scan"]:
            self.assertEqual(A.gates(Fake(self.r, ("one scan", v, -.011)))[0], [f"F1, one scan {v}"])
        for v in A.KNOWN["codes"]:
            for k in ("agreement", "253 measures"):
                self.assertEqual(A.gates(Fake(self.r, (k, v, .0055)))[0], [f"{k} {v}"])
        self.assertEqual(A.gates(Fake(self.r, true=.930))[0], ["measured values"])
        self.assertEqual(A.gates(Fake(self.r, mixed=.12))[0], ["shuffled people"])
        self.assertEqual(A.gates(Fake(self.r, mixed=np.nan))[0], ["shuffled people"])

    def test_nothing_is_missing(self):
        self.assertEqual(len(N.TASKS), len(set(N.TASKS)))
        for v in VERSIONS:
            for s in N.SEEDS:
                self.assertIn((v, s, "side"), N.TASKS)
        a = A.answer(Fake(self.r))
        a["checks"] = {"measured values": 1., "shuffled people": 0.}
        text = "\n".join(A.tables(a))
        self.assertTrue(all(A.LABEL[v] in text for v in A.LABEL))
        self.assertEqual({v: len(r["F1"][3]) for v, r in a["networks"].items()}, {v: 1 if v == "g" else 3 for v in A.LABEL})


if __name__ == "__main__":
    unittest.main()
