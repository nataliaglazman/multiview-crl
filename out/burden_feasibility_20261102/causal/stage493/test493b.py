"""Unit tests of stage 493's part 2: the pace gate, the run's name, the words of both programs, copies drawn again. No scans.   bash runtest493b.sh"""
import itertools
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

import net493 as N
import recount493b as R
import run493 as T

RUN = "adni_n4_192_codebatch_predict0_aimalign493_c512_20k_j3_aeenc5_scanonly_s42"


def lines(pace, left, steps=20000, slow=0.0, first=0):
    """The trainer's lines at a given pace (the first 500 steps `slow` s a step slower); returns the text, and the file that a stopped run leaves."""
    now, said = [0.0], []
    with tempfile.TemporaryDirectory() as folder, mock.patch.object(T.time, "time", lambda: now[0]), mock.patch.dict(os.environ, S493_LEFT=str(left)):
        where = Path(folder) / RUN
        out = T.paced(lambda *w, **k: said.append(" ".join(map(str, w))), where, steps)
        try:
            for k in range(50, 3001, 50):
                now[0] += 50 * (pace + (slow if k <= 500 else 0))
                out(f"step {first + k:5d} global 0.031 small 0.335 {pace:.2f}s/step", flush=True)
                out("parts of small: matches 0.0000 aim T1 0.1 FLAIR 0.1", flush=True)
        except SystemExit:
            pass
        stopped = Path(f"{where}.stopped")
        return said, stopped.read_text() if stopped.exists() else None


def test_pace():
    said, stopped = lines(1.4, 32300)
    assert stopped is None and [x for x in said if x.startswith("gate M")] == [f"gate M: 1.40 s a step; {1.4 * 19000 + 900:.0f} s to go, {32300 - 1400:.0f} s of the card left"]
    assert lines(1.4, 32300, slow=1.0)[1] is None                        # a slow first reading of the scans is not the pace
    said, stopped = lines(1.7, 32300)
    assert stopped.startswith("gate M: at 1.70") and sum("s/step" in x for x in said) == 20   # ends at step 1,000
    assert lines(1.7, 32300, first=5000)[1] is None                      # after a new start only what is left counts
    assert lines(9.0, float("inf"))[1] is None


def test_name():
    assert T.named(f"/x/{RUN}") == ("finer", 0.0) and T.R.named is T.named
    for bad in (RUN.replace("493", "481"), RUN.replace("j3", "j1p5"), RUN + "_x", RUN.replace("n4_192", "n4_96"), RUN.replace("_aimalign493", "")):
        try:
            T.named(bad)
        except SystemExit:
            continue
        raise AssertionError(f"{bad} was taken")


def test_words_of_one_copy():
    for a, b, c in itertools.product(([.006, -.01, .02], [-.04, -.05, -.02], [-.04, -.1, .01]), ([.042, .03, .05], [.004, -.01, .02], [.02, -.01, .05]), ([.011, .004, .018], [.02, .01, .03], [.01, -.02, .04], None)):
        d = {"1a": a, "1b": b, "2": c}
        assert N.words_of(d) == R.said_of(d), d
    w = N.words_of({"1a": [.006, -.01, .02], "1b": [.042, .03, .05], "2": [.011, .004, .018]})
    assert w == {"1a": "KEPT", "1b": "READS MORE", "2": "NOT MORE", "what follows": "IT HOLDS AT 1 MM, THE 2 MM NETWORK STAYS"}
    assert N.words_of({"1a": [.006, -.01, .02], "1b": [.042, .03, .05], "2": [.02, .01, .03]})["what follows"].endswith("ASK FOR THREE COPIES")
    assert N.words_of({"1a": [-.04, -.05, -.02], "1b": [.042, .03, .05], "2": None})["what follows"] == "IT DOES NOT HOLD AT 1 MM"


def test_words_of_three_copies():
    rng = np.random.default_rng(0)
    for _ in range(4000):
        d = {}
        for q, at in (("1a", rng.choice([-.05, 0])), ("1b", rng.choice([.005, .03])), ("2", rng.choice([.005, .02]))):
            each = at + rng.normal(0, .02, 3)
            half = rng.uniform(0, .04)
            d[q] = [float(each.mean()), float(each.mean() - half), float(each.mean() + half), [float(x) for x in each]]
        if rng.random() < .1:
            d["2"] = None
        assert N.words_of(d) == R.said_of(d), d


def test_copies_drawn_again():
    x = np.random.default_rng(1).normal(.02, .01, (3, 1001))
    a, b = N.summed(list(x)), R.between(list(x))
    assert np.allclose(a[:3], b[:3]) and np.allclose(a[3], b[3])
    assert np.allclose(N.summed([x[0]]), R.between([x[0]])) and N.summed([x[0], None, x[2]]) is None


def test_same_agreement():
    """The one that agrees less is taken along its path; the other stays as it is."""
    up = lambda a, r: [dict(agree=np.full(5, a + .1 * k), read=np.full(5, r - .01 * k)) for k in range(7)]
    x, y = up(.65, .32), up(.60, .31)
    assert np.allclose(N.beside(x, y), .32 - .305) and np.allclose(N.beside(y, x), .305 - .32)
    assert N.beside(up(.2, .3)[:2], up(.9, .3)) is None
    goal = [max(p, q) for p, q in zip(x[0]["agree"], y[0]["agree"])]
    assert np.allclose(N.beside(x, y), R.C.reach(goal, x) - R.C.reach(goal, y))


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    for n, f in tests:
        f()
        print("ok", n, flush=True)
    print(len(tests), "tests pass")
    sys.exit(0)
