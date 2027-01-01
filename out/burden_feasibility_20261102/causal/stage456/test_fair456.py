"""Made-up people stored in another order in each file, and codes whose answer is known.   python test_fair456.py O ADNI   (bash trial456.sh O test)"""
import argparse
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import fair456 as F
import numpy as np

O, A = Path(sys.argv[1]), Path(sys.argv[2])
F.ready(argparse.Namespace(o=O, adni=A, jobs=1))
D, d, r = F.D, F.D.d, np.random.default_rng(0)
KS = F.KS

# 1. the same people in another order in each file
with tempfile.TemporaryDirectory(dir=O) as t:
    t = Path(t)
    for f in ("stage330/joined", "stage406", "stage437", "stage384"):
        (t / f).mkdir(parents=True)
    np.save(t / "stage384/ids.npy", np.load(A / "stage384/ids.npy"))
    with np.load(A / "stage330/joined/F16_s42.npz") as g:
        turn = {w: r.permutation(len(g[f"ids_{w}"])) for w in ("train", "val", "test")}
        np.savez(t / "stage330/joined/F16_s42.npz", **{f"{k}_{w}": g[f"{k}_{w}"][:, turn[w]] if k == "code" else g[f"{k}_{w}"][turn[w]] for k in ("code", "ids") for w in turn})
    for folder, net in (("stage406", "c42"), ("stage437", "n1")):
        ids = np.load(A / folder / "ids.npy")
        turn = r.permutation(len(ids))
        assert not np.array_equal(ids, ids[turn])
        np.save(t / folder / "ids.npy", ids[turn])
        np.savez(t / folder / f"{net}.npz", code=np.load(A / folder / f"{net}.npz")["code"][:, turn])
    for net in ("C42", "c42", "n1"):
        assert np.array_equal(F.numbers(t, net), F.numbers(A, net)), net
    ids = np.load(t / "stage406/ids.npy")
    ids[0] = ids[1]
    np.save(t / "stage406/ids.npy", ids)
    try:
        F.numbers(t, "c42")
        raise AssertionError("a missing person was not noticed")
    except SystemExit:
        pass

# 2. codes with a known answer: the same whole-brain and one-place causes sit in the first pattern of one code and in the eighth of the other
n_all = len(np.load(A / "stage384/ids.npy"))
fs = np.flatnonzero(d.fs)
y = np.column_stack([F.B.drivers(d, fs, D.column[: len(D.measures)])] + [F.B.drivers(d, fs, v).sum(1) for v in D.whole.values()])
signal = r.standard_normal((n_all, y.shape[1]))
signal[d.rows[fs]] = y / y.std(0)
D.truth = signal @ r.standard_normal((y.shape[1], 6)) * .2
D.truth = np.linalg.svd(D.truth - D.truth.mean(0), full_matrices=False)[0] * np.sqrt(n_all)  # six numbers of size one


def code(first):
    """512 numbers a scan: 7 large patterns of noise, then the 6 numbers of the causes; or the causes first."""
    sizes = np.r_[[6.0] * 6, [3.0] * 7] if first else np.r_[[3.0] * 6, [6.0] * 7]
    mix = np.linalg.qr(r.standard_normal((512, 13)))[0] * sizes
    return np.array([np.column_stack([D.truth, r.standard_normal((n_all, 7))]) @ mix.T + .05 * r.standard_normal((n_all, 512)) for _ in (0, 1)])


made_up = {"early": code(True), "late": code(False)}
D.nodes = {k: F.patterns(x, d.rows) for k, x in made_up.items()}


def found(rounds=40, cohort=None, uses=None):
    out = {k: [] for k in D.nodes}
    for i in range(rounds):
        use, q = F.people("613", i, 9) if uses is None else (uses[i], np.random.default_rng(i))
        made, base = F.markers(use, q), F.beside(use)
        for k in D.nodes:
            out[k].append(F.looks(k, use, base, made))
    return {k: np.array(v) for k, v in out.items()}


x, c = found(), len(D.half)
s = {k: v[:, 0, :, : 2 * c].mean((0, 2)) for k, v in x.items()}  # T1, .16, by number of patterns
at = {k: F.best_of(v) for k, v in s.items()}
false = {k: v[..., -F.NOISE :].mean() for k, v in x.items()}
assert KS[at["early"]] <= 5 and KS[at["late"]] >= 10, (at, s)
assert s["late"][KS.index(2)] < .10 and s["early"][KS.index(5)] > .2, s
assert s["late"][at["late"]] > .7 * s["early"][KS.index(20)], s
assert all(.02 < v < .04 for v in false.values()), false

# 3. the cohort in another order, with a shorter FreeSurfer list: the same person has the same node and the same causes
turn, e, before = r.permutation(len(d.rows)), deepcopy(d), {k: v for k, v in D.nodes.items()}
for k, v in vars(d).items():
    if isinstance(v, np.ndarray) and len(v) == len(d.rows) and k not in ("fs_rows", "fs_y"):
        setattr(e, k, v[turn])
keep = np.sort(r.permutation(len(d.fs_rows))[: round(.8 * len(d.fs_rows))])
e.fs_rows, e.fs_y = d.fs_rows[keep], d.fs_y[keep]
e.fs = np.isin(e.rows, e.fs_rows)
some = [np.sort(r.permutation(np.flatnonzero(e.fs))[:100]) for _ in range(3)]
D.nodes = {k: F.patterns(x, e.rows) for k, x in made_up.items()}
D.d = e
new = [(F.causes(u), F.beside(u)) for u in some]
D.d = d
for u, (cause, base) in zip(some, new):
    v = turn[u]  # the same people's places in the first cohort
    assert np.array_equal(d.rows[v], e.rows[u])
    assert np.allclose(F.causes(v), cause, atol=1e-10) and np.allclose(F.beside(v), base, atol=1e-10)
    assert all(np.allclose(before[k]["T1"][v], D.nodes[k]["T1"][u]) for k in before)
# the mistake itself: places taken for rows would leave chance only
D.nodes = {k: F.patterns(x, r.permutation(n_all)[: len(d.rows)]) for k, x in made_up.items()}
wrong = found(20)["early"][:, 0, KS.index(5), : 2 * c].mean()
assert wrong < .06, wrong

# 4. the words
g = lambda gap, low, copies=3, one=.1, two=.1, high=.5: {"gap": gap, "low": low, "high": high, "one place": one, "whole brain": two, "copies": [gap] * copies}  # noqa: E731
yes, no = g(.12, .01), g(.12, -.01)
six = g(.12, .01, 6)
assert F.word(yes, six) == "CONTRASTIVE FINDS MORE"
assert F.word(yes, g(.05, .01, 6)).endswith("ONLY IN THE REGION NETWORKS") and F.word(no, six).endswith("WHOLE-BRAIN NETWORKS") and F.word(no, no) == "NOT SHOWN"
assert F.word(g(.12, .01, one=-.01), no) == "NOT SHOWN"
six["copies"] = [.3, .3, .3, .3, -.1, -.1]
assert F.word(no, six) == "NOT SHOWN"
assert F.word(g(-.12, -.2, one=-.1, two=-.1, high=-.01), no) == "AUTOENCODER FINDS MORE, ONLY IN THE REGION NETWORKS"
print("TEST PASSED", {k: KS[v] for k, v in at.items()}, {k: np.round(v, 2).tolist() for k, v in s.items()}, "false", {k: round(float(v), 4) for k, v in false.items()}, "mixed-up people", round(float(wrong), 3))
