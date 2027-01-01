"""Stage 488: tests of the words, of the answers made a second time, and of the comparison with stage 482. Made-up numbers only.   python test488.py   (PYTHONPATH as in job488.sh)"""
import numpy as np

import answer488 as A


def test_cost():
    w = A.cost_word
    assert w([-.01, -.049, .03]) == "KEEPS THE GAIN" and w([-.03, -.04, -.02]) == "KEEPS THE GAIN" and w([.02, -.01, .05]) == "KEEPS THE GAIN"
    assert w([-.05, -.08, -.02]) == "LOSES SOME" and w([-.05, -.1, .001]) == "CAN'T TELL" and w([-.04, -.07, -.01]) == "CAN'T TELL" and w([-.01, -.05, .03]) == "CAN'T TELL"


def test_one_line():
    words = lambda c, e: {"s": {"c": {"A": c}, "e": {"A": e}}}  # noqa: E731
    b, no = "BETTER GRAPH", "NO CLEAR DIFFERENCE"
    assert A.one_line(words(b, b), {"g": "KEEPS THE GAIN"}) == "the better graphs survive the alignment"
    assert "costs part" in A.one_line(words(b, b), {"g": "LOSES SOME"}) and "open" in A.one_line(words(b, b), {"g": "CAN'T TELL"})
    assert all("not shown" in A.one_line(words(*x), {"g": "KEEPS THE GAIN"}) for x in ((b, no), (no, b), (no, no), ("WORSE GRAPH", b)))


def test_graph_word():
    row = lambda g, p, w: {"gap": g, "pairs": p, "word": w}  # noqa: E731
    assert A.graph_word(row([.08, .01, .15], [.02, .1, .1], "better graph")) == "BETTER GRAPH"
    assert A.graph_word(row([.08, .01, .15], [-.02, .1, .1], "no clear difference")) == "NO CLEAR DIFFERENCE" and A.graph_word(row([-.06, -.1, -.01], [-.02, -.1], "worse graph")) == "WORSE GRAPH"


def test_two_settings():
    v = lambda g, w: {"gap": g, "word": w}  # noqa: E731
    assert A.two_settings(v(-.1, "REAL DIFFERENCE"), v(-.06, "REAL DIFFERENCE")) == "REAL DIFFERENCE" and A.two_settings(v(-.1, "REAL DIFFERENCE"), v(.06, "REAL DIFFERENCE")) == "HANGS ON THE NUMBER OF COMPONENTS"
    assert A.two_settings(v(-.1, "REAL DIFFERENCE"), v(-.02, "CAN'T TELL")) == "HANGS ON THE NUMBER OF COMPONENTS" and A.two_settings(v(.0, "NO DIFFERENCE THAT COUNTS"), v(.0, "CAN'T TELL")) == "CAN'T TELL"


def test_answers():
    """The second program's answers are the ones of stage 486's formula (scaled over the training people, one straight layer, the fixed turn), and an equal scaling of each number does not undo their sizes."""
    import torch

    import recount488 as R

    rng = np.random.default_rng(1)
    code = {s: rng.normal(size=(2, n, 30)).astype(np.float32) * rng.uniform(.1, 5, 30).astype(np.float32) for s, n in (("train", 90), ("val", 10), ("test", 20))}
    w, b = (rng.normal(size=(12, 30)) * np.geomspace(1, .05, 12)[:, None]).astype(np.float32), rng.normal(size=12).astype(np.float32)
    small = {f"say.{v}.{k}": torch.as_tensor(x) for v in (0, 1) for k, x in (("weight", w), ("bias", b))}
    got, turn = R.said(code, small), np.linalg.qr(np.random.default_rng(398).standard_normal((12, 12)))[0]
    for v in (0, 1):
        t = code["train"][v].astype(float)
        for s in code:
            z = (code[s][v].astype(float) - t.mean(0)) / (t.std(0, ddof=1) + 1e-6)
            assert np.abs((z @ w.astype(float).T + b) @ turn - got[s][v]).max() < 1e-9
    assert got["train"][0].std(0).min() > .2 * got["train"][0].std(0).max()  # turned: no number is much quieter than the others


def test_apart():
    import recount488 as R

    x = {"a": [1.0, {"b": 2, "word": "YES", "p, corrected": .1}], "ok": True}
    assert R.apart(x, {"a": [1.0, {"b": 2, "word": "NO", "p, corrected": .9}], "ok": False}) == {"/a/0": 0.0, "/a/1/b": 0}
    assert max(R.apart(x, {"a": [1.5, {"b": 2, "word": "", "p, corrected": 0}], "ok": 1}).values()) == .5
    for bad in ({"a": [1.0]}, {"a": [1.0, {"b": 2}], "ok": True}):
        try:
            R.apart(x, bad)
        except SystemExit:
            continue
        raise AssertionError("other contents must stop the comparison")


def test_pc():
    import recount488 as R

    rng = np.random.default_rng(3)
    a = rng.normal(size=4000)
    b = a + rng.normal(size=4000)
    c, d = b + rng.normal(size=4000), rng.normal(size=4000)
    on = R.links_kept(np.column_stack([a, b, c, d]), 4)
    assert on == {0: {1}, 1: {0, 2}, 2: {1}, 3: set()}
    got = R.shares(np.column_stack([a, b, d, c]), np.ones((3, 4000)))
    assert got[1] == 1 and got[0] <= 1 and got[2] in (0, 1)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    [t() for t in tests]
    print(len(tests), "tests pass")
