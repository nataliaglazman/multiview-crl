"""Tests on made-up numbers, before freezing. On the lab PC: python test496.py"""
import inspect
import os
import re
import sys
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage495"), str(HERE.parent / "stage491"), str(HERE.parent / "stage489"), str(HERE.parent / "stage488")]
os.environ.setdefault("S495_PRIVATE", "/dev/shm/stage495_trial")
import numpy as np

import new495 as N   # adds the older stages' folders

N.older()
sys.path.append(str(N.C / "stage433"))
import answer489 as A9
import heads496 as H
import recount496 as R
import score496 as S
import steps489 as F1


class Tests(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(496)

    def test_loss_is_the_studys(self):
        """The contrastive loss is stage 256's (stage 213's), with one box."""
        import torch

        there = {}
        text = (N.C / "stage256/heads256.py").read_text()
        exec("import numpy as np\nimport torch\nfrom torch import nn\nTAU = 0.1\n" + text[text.index("def match("):text.index("class Head(")], there)
        for n in (32, 112, 256):
            a, b = (torch.from_numpy(self.r.normal(size=(n, 512)) * self.r.uniform(.1, 3, 512) + 2) for _ in range(2))
            loss, right = there["match"](a[None], a[None] + b[None])
            mine, share = H.match(a, a + b)
            self.assertAlmostEqual(float(loss), float(mine), places=9)
            self.assertAlmostEqual(float(right.mean()), share, places=6)

    def test_heads_keep_what_they_are_asked(self):
        """Made-up people: strong shared factors, weak shared ones, and some that only T1 has. The plain head matches; the recipe's answers hold the weak shared factors better; a head never sees the held-back people."""
        r, n = self.r, 420
        strong, weak, only = r.normal(size=(n, 40)), r.normal(size=(n, 20)), r.normal(size=(n, 20))
        turn = [np.linalg.qr(r.normal(size=(120, 120)))[0] for _ in range(2)]
        z = [np.hstack([strong * 3, weak + .8 * r.normal(size=weak.shape), only if v == 0 else r.normal(size=only.shape), .3 * r.normal(size=(n, 40))]) @ turn[v] for v in range(2)]
        fit, held = np.arange(270), np.arange(270, 300)
        plain, one = H.train(z, fit, held, 42, 32, 1e-3, steps=1500)
        self.assertGreater(one["right picks"], .9)
        self.assertLess(one["held-back loss"], 1.0)
        asked = [np.hstack([strong, weak]) / 1.0 for _ in range(2)]
        recipe, two = H.train(z, fit, held, 42, 32, 1e-3, asked=asked, steps=1500)
        self.assertGreater(two["right picks"], .9)
        said = H.answers(H.codes_of(z, recipe), 300, recipe)
        def reads(x, y):   # a straight line fitted on 300 people, scored on the other 120
            a = np.column_stack([np.ones(n), x])
            w = np.linalg.solve(a[:300].T @ a[:300] + 1.0 * np.eye(a.shape[1]), a[:300].T @ y[:300])
            return 1 - ((y[300:] - a[300:] @ w) ** 2).sum() / ((y[300:] - y[300:].mean(0)) ** 2).sum()
        self.assertGreater(reads(np.hstack(said), weak), reads(np.hstack(H.codes_of(z, plain)), weak) + .05)
        spoiled = [x.copy() for x in z]
        for x in spoiled:
            x[300:] = 1e3   # nobody after the 300 matters
        again, _ = H.train(spoiled, fit, held, 42, 32, 1e-3, steps=300)
        first, _ = H.train(z, fit, held, 42, 32, 1e-3, steps=300)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(again, first)))

    def test_answers_as_in_the_new_network(self):
        """Stage 491's function for the network's own answers, before its fixed turn."""
        import new491 as N1
        import torch

        code, w, b = self.r.normal(size=(2, 300, 512)).astype(np.float32) * 2 + 1, self.r.normal(size=(512, 90)).astype(np.float32), self.r.normal(size=90).astype(np.float32)
        small = {"say.0.weight": torch.from_numpy(w.T.copy()), "say.0.bias": torch.from_numpy(b)}
        turn = np.linalg.qr(np.random.default_rng(398).standard_normal((90, 90)))[0]
        mine = H.answers(code, 200, [None, None, w, b])
        self.assertLess(max(np.abs(N1.answers(c, np.arange(200), small) - x @ turn).max() for c, x in zip(code, mine)), 1e-6)

    def test_copied_functions(self):
        """What is copied from stages 489 and 488 is the same."""
        bare = lambda f: re.sub(r"\s+", " ", re.sub(r'""".*?"""', "", inspect.getsource(f), flags=re.S))
        for name in ("measures", "own_parts"):
            self.assertEqual(bare(getattr(S, name)), bare(getattr(F1, name)))
        import recount488

        self.assertEqual(bare(R.links_kept), bare(recount488.links_kept))
        x = self.r.normal(size=(3, 401))
        self.assertTrue(np.allclose(S.graph_ends(x)[:3], A9.ends(x)))

    def test_words_agree(self):
        seen, names = {}, list(S.LABEL)
        for _ in range(3000):
            x, y = {v: {} for v in names}, {}
            for what, middle, wide in (("measures", .31, .03), ("score", .62, .045), ("agreement", .62, .04)):
                noise = self.r.uniform(.001, .02)
                for v in names:
                    k = len(S.COPIES[v])
                    x[v][what] = middle + wide * self.r.normal() + self.r.normal(size=(k, 1)) * self.r.uniform(0, .01) + np.hstack([np.zeros((k, 1)), np.tile(noise * self.r.normal(size=(1, 400)), (k, 1))])
            for v in "AC":   # from FLAIR alone
                y[v] = x[v]["measures"] + self.r.normal() * .02
            get = lambda v, what, h="side": y[v] if h == "FLAIR" else x[v][what]
            w = S.words_of(lambda a, b, h: S.draw_ends(get(a, "measures", h) - get(b, "measures", h)), lambda a, b: S.graph_ends(get(a, "score") - get(b, "score")), lambda v: float(get(v, "agreement")[:, 0].mean()))
            self.assertEqual(w, R.words(get))
            for k, v in w.items():
                seen.setdefault(k, set()).add(v)
        self.assertEqual({k: len(v) for k, v in seen.items()}, {"1": 4, "2": 3, "3, answers": 3, "3, code": 3, "4, 1 mm": 3, "4, 1 mm against 2 mm": 3, "5, code": 3, "5, answers": 3, "in one line": 4})

    def made(self, move=None, true=None, mixed=.05):
        n = S.Numbers.__new__(S.Numbers)
        n.z = {}
        for v, s, h in S.TASKS:
            i = S.COPIES[v].index(s) if v in S.COPIES else 0
            known = lambda k, other: S.KNOWN[k][v][i] if v in S.KNOWN[k] and i < len(S.KNOWN[k][v]) and h == "side" else other
            x = (S.KNOWN["measured values"] if true is None else true) if v == "true" else mixed if v == "mixed" else known("F1", .6)
            push = lambda k: move[2] if move and move[:2] == (k, v) and h == "side" else 0
            one = {"score": np.concatenate([[x + push("F1")], x + .02 * self.r.normal(size=400)]), "measures": np.full(1001, known("253 measures", .3) + push("253 measures")), "agreement": np.full(1001, known("agreement", .6) + push("agreement"))}
            n.z[v, s, h] = one | {w: np.full((401, 7), .3) for w in ("whole", "own", "found")} | {w: np.full(401, 1.) for w in ("hits", "false")}
        return n

    def test_gates_and_tables(self):
        self.assertEqual(S.gates(self.made())[0], [])
        for k, most in (("253 measures", .005), ("agreement", .005), ("F1", .01)):
            for v in S.KNOWN[k]:
                self.assertEqual(S.gates(self.made((k, v, most + .0005)))[0], [f"{k} {v}"])
                self.assertEqual(S.gates(self.made((k, v, -most + .0005)))[0], [])
        self.assertEqual(S.gates(self.made(true=.930))[0], ["measured values"])
        self.assertEqual(S.gates(self.made(mixed=np.nan))[0], ["shuffled people"])
        a = S.answer(self.made()) | {"checks": {"measured values": 1., "shuffled people": 0.}}
        rec = {"seed": 42, "held-back loss": 1., "step": 5, "right picks": .9, "chance": .01, "said": .1}
        note = {"numbers a scan": {}, "settings tried": [{"batch": 32, "lr": 1e-3, "decay": 0., "held-back loss": 1.}], "heads": {"plain": [rec]}, "numbers to say": {"kept": 3, "before turning down": 4, "t": 1., "held back": .1, "shared in people left out": 2., "plain head's agreement among the others": .5}}
        text = "\n".join(S.tables(a, note))
        self.assertTrue(all(x in text for x in S.LABEL.values()))


if __name__ == "__main__":
    unittest.main()
