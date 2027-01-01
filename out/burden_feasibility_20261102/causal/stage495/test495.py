"""Tests on made-up numbers, before freezing."""
import os
import types
import unittest

os.environ.setdefault("S495_PRIVATE", "/dev/shm/stage495_nothing")
import numpy as np

import answer495 as A
import new495 as N
import recount495 as R

N.older()


def lines(path, start, stop):
    text = (N.C / path).read_text()
    return text[text.index(start):text.index(stop)]


class Tests(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(495)

    def test_older_programs(self):
        """Filters, brain, scaling and turning down are those of stages 418, 476, 481 and 409."""
        there = {"np": np}
        exec(lines("stage418/random418.py", "def filters(", "def spaced("), there)
        self.assertTrue(np.array_equal(N.filters(), there["filters"](1)))
        x = self.r.normal(size=(60, 6, 5, 4)) * (self.r.uniform(size=(60, 6, 5, 4)) < .55)
        flat = x.reshape(60, -1)
        there |= {"N_FIT": 40, "HALF": .5}
        exec(lines("stage418/look418.py", "def spreads(", "def equal("), there)
        self.assertTrue(np.array_equal(N.brain_of(x, 40), there["spreads"](flat)[0]))
        y = (self.r.normal(size=(60, 13 * 50)) * self.r.uniform(.01, 3, 650) + 2).astype(np.float32)
        there["W"] = types.SimpleNamespace(K=types.SimpleNamespace(LOW=5, CUT=5.0))
        exec(lines("stage493/check493.py", "def scaled(", "def products("), there)
        mine, theirs = y.copy(), y.copy()
        N.scaled(mine, 40), there["scaled"](theirs, 40, 50)
        self.assertLess(np.abs(mine - theirs).max(), 1e-6)
        s = np.sort(self.r.uniform(.05, 2, 90))[::-1]
        s /= np.sqrt((s**2).mean())
        told, there["P"] = [self.r.normal(size=(30, 90)) * s for _ in range(2)], types.SimpleNamespace(KEEP=.99)
        exec(lines("stage481/pull481.py", "def factors(", "def agree("), there)
        exec(lines("stage409/layers409.py", "def turned(", "# --- the job"), there)
        for t in (0, .5, 1.25, 4):
            self.assertLess(np.abs(N.turn_down(told, s, t) - np.stack(there["turned"](there["at"](told, s, t)))).max(), 1e-9)

    def test_raw_numbers_by_hand(self):
        x = self.r.normal(size=(3, 40, 44, 36)).astype(np.float16)
        inside = np.zeros(x.shape[1:], bool)
        inside[7:33, 6:37, 8:30] = True
        x = x * inside
        brain = N.brain_of(x, 3)
        theirs = N.numbers(x, brain)
        mine = np.stack([R.by_hand(q, brain, N.filters().astype(float)) for q in x])
        self.assertEqual(mine.shape, theirs.shape)
        self.assertLess(np.abs(mine - theirs).max(), 1e-4)

    def test_pairs_two_programs(self):
        import pairs476 as P

        common = self.r.normal(size=(150, 12))
        x = [np.hstack([common @ self.r.normal(size=(12, 400)) * .5]) + self.r.normal(size=(150, 400)) for _ in range(2)]
        both = [P.places(q, 110) for q in x]
        for alpha in (.01, 1.0, 30.0):
            wa, wb = P.Pairs(both, np.arange(110)).at(alpha)
            va, vb = R.pairs(both[0]["z"][:110], both[1]["z"][:110], *(float(b["size"].mean()) for b in both), alpha)
            for one, two in ((both[0]["z"] @ wa, both[0]["z"] @ va), (both[1]["z"] @ wb, both[1]["z"] @ vb)):
                one, two = (q[:, :20] / q[:110, :20].std(0) for q in (one, two))
                self.assertLess(np.abs(np.abs((one * two)[:110].mean(0) - one[:110].mean(0) * two[:110].mean(0)) - 1).max(), 1e-6)

    def test_words_agree(self):
        seen = {}
        for _ in range(4000):
            level, people = {v: self.r.normal(.62, .045) for v in A.LABEL}, self.r.normal(size=(5, 400)) * self.r.uniform(.002, .03)
            x = {}
            for i, v in enumerate(A.LABEL):
                k = 1 if v in N.ONE_COPY else 3
                x[v] = level[v] + self.r.normal(size=(k, 1)) * self.r.uniform(0, .03) + np.hstack([np.zeros((k, 1)), np.tile(people[i], (k, 1))])
            stand = bool(self.r.uniform() < .7)
            w = A.words_of(lambda a, b: A.full(x[a] - x[b]), stand)
            self.assertEqual(w, R.words(lambda v: x[v], stand))
            for k, v in w.items():
                seen.setdefault(k, set()).add(v)
        self.assertEqual({k: len(v) for k, v in seen.items()}, {"stand-in": 2, "1": 4, "2": 4, "3, m": 3, "3, k": 3, "in one line": 4})

    def made(self, move=None, true=None, mixed=.05):
        n = A.Numbers.__new__(A.Numbers)
        n.z = {}
        for v, s, h in N.TASKS:
            i, one = SEEDS.index(s) if (s in (SEEDS := N.SEEDS)) else 0, {}
            if v in ("true", "mixed"):
                x = (A.KNOWN["measured values"] if true is None else true) if v == "true" else mixed
            else:
                part = "F1" if h == "side" else "one scan"
                x = A.KNOWN[part][v][i] if v in A.KNOWN[part] else .6
                x += move[2] if move and move[:2] == (part, v) else 0
                for name, key in (("agreement", "agreement"), ("measures", "253 measures")):
                    known = A.KNOWN["codes"][v][key][i] if v in A.KNOWN["codes"] else A.KNOWN["exact formula"][key]
                    one[name] = np.full(3, known + (move[2] if move and move[:2] == (key, v) else 0))
            one["score"] = np.concatenate([[x], x + .02 * self.r.normal(size=400)])
            n.z[v, s, h] = one | {w: np.full((401, 7), .3) for w in ("whole", "own", "found")} | {w: np.full(401, 1.) for w in ("hits", "false")}
        return n

    def test_gates_and_stand_in(self):
        self.assertEqual(A.gates(self.made())[0], [])
        for v in A.KNOWN["F1"]:
            self.assertEqual(A.gates(self.made(("F1", v, .0055)))[0], [f"F1 {v}"])
            self.assertEqual(A.gates(self.made(("one scan", v, -.0055)))[0], [f"F1, one scan {v}"])
            for k in ("agreement", "253 measures"):
                self.assertEqual(A.gates(self.made((k, v, .0055)))[0], [f"{k} {v}"])
        self.assertEqual(A.gates(self.made(true=.930))[0], ["measured values"])
        self.assertEqual(A.gates(self.made(mixed=np.nan))[0], ["shuffled people"])
        for k, step in (("agreement", .03), ("253 measures", .010)):
            self.assertEqual(A.answer(self.made((k, "k", -step + .0005)))["words"]["stand-in"], "GOOD ENOUGH")
            self.assertEqual(A.answer(self.made((k, "k", -step - .0005)))["words"]["stand-in"], "TOO WEAK")
        a = A.answer(self.made()) | {"checks": {"measured values": 1., "shuffled people": 0.}}
        text = "\n".join(A.tables(a, {"training people": 783, "agreement and numbers kept": {"0.0": [.3, 400]}}))
        self.assertTrue(all(x in text for x in A.LABEL.values()))


if __name__ == "__main__":
    unittest.main()
