"""Decision boundary and an independent replay of stage 447's two-scan comparison."""
from pathlib import Path

import numpy as np

from recount import compare, decide


def diff(a, b, c, lo=.002):
    return {"each network": [a, b, c], "interval": [lo, .03]}


def test_decision():
    v, l = diff(.015, .015, .015), diff(-.001, .002, .003, -.01)
    assert decide(v, l)
    assert not decide(v, diff(.002, -.002, 0))
    assert not decide(diff(.01499, .015, .015), l)
    assert not decide(diff(.045, .01, -.001), l)
    assert not decide(diff(.02, .02, .02, 0.), l)
    a = Path(__file__).resolve().parent.parent / "stage447/back/now/draws.npz"
    with np.load(a) as data:
        old = compare(data["o|side|all"], data["b|side|all"])
    assert round(old["lead"], 4) == .0134
    assert np.allclose(old["interval"], [.0090, .0183], atol=.00005)
    assert not decide(old, l)


if __name__ == "__main__":
    test_decision()
    print("Decision boundary and old 2 mm comparison pass")
