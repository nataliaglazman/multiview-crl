"""Stage 331's tests on made-up numbers (no real data).   python test331.py [NAME...]"""
import json
import logging
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

import check331 as K
import graph331 as G
import pc331 as P

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)


def people(seed=0, n=982, held=272):
    r = np.random.default_rng(seed)
    m = r.normal(size=(n, 7)) @ (np.eye(7) + 0.35 * (r.random((7, 7)) < 0.4))
    return r, (m - m.mean(0)) / m.std(0), np.arange(n) >= n - held


def test_links_equal_causal_learn():
    """The fast PC against causal-learn and the benchmark's scorer, one graph at a time: few and many nodes, few and many people, a dead column."""
    from eval.causal.tabular_discovery import score_discovery

    r, bad = np.random.default_rng(1), 0
    for k in range(150):
        p, n = int(r.integers(4, 13)), int(r.integers(40, 400))
        v = r.normal(size=(n, p)) @ (np.eye(p) + r.normal(size=(p, p)) * (r.random((p, p)) < r.uniform(0.05, 0.5)))
        if k % 10 == 0:
            v[:, 1] = 3.0
        truth = np.triu(r.random((p, p)) < 0.3, 1).astype(int)
        q = score_discovery(v, truth, n_image_factors=2)
        mine = P.skeletons(np.cov(v.T, bias=True)[None], n)[0]
        got = P.f1(mine[None], truth[None].astype(bool), brain=2)
        bad += not (np.array(q["adjacency"], bool) == mine).all() or abs(got["brain-table"][0][0] - q["edge_groups"]["image_tabular"]["f1"]) > 1e-12 or abs(got["table"][0][0] - q["edge_groups"]["within_tabular"]["f1"]) > 1e-12
    assert bad == 0, f"{bad} of 150 graphs differ"


def test_batches_and_subsets():
    """Many graphs at once give what each gives alone; the covariances are numpy's; every subset holds 218 different people."""
    r, m, held = people(2)
    z, truth = P.draw(m, held, range(30))
    x, w = (m + r.normal(size=m.shape))[held], P.subsets(272, 218, 12)
    assert (w.sum(1) == 218).all() and set(np.unique(w)) == {0, 1} and len({tuple(a) for a in w}) == 12
    got = P.links_of(w, x, z)
    for k in (0, 5, 11):
        for s in (0, 13, 29):
            v = np.column_stack([x, z[s]])[w[k] > 0]
            assert (P.skeletons(np.cov(v.T, bias=True)[None], 218)[0] == got[k, s]).all()
    x[:, 3] = 0.7  # a measure read as the same number for everyone
    dead = P.links_of(w[:2], x, z)
    keep = np.r_[0:3, 4:12]
    assert not dead[..., 3, :].any() and (P.skeletons(np.cov(np.column_stack([x, z[4]])[w[1] > 0][:, keep].T, bias=True)[None], 218)[0] == dead[1, 4][np.ix_(keep, keep)]).all()


def test_known_answers():
    """Truth is what simulate_tabular says; measured values score high, a noisier code lower, a useless one nothing."""
    r, m, held = people(3)
    z, truth = P.draw(m, held, range(150))
    t, y = P.parents(truth).T
    assert (t != y).all() and (truth[np.arange(150), t, 10]).all() and (truth[np.arange(150), y, 11]).all() and not truth[:, :7, :7].any() and (truth[:, :7, 7:].sum((1, 2)) == 2).all()
    assert (truth[:, 7:, 7:].sum((1, 2)) == 5).all()
    score = lambda x: P.f1(P.links_of(np.ones((1, 272)), x, z), truth)["brain-table"][0].mean()
    s = [score((m + a * r.normal(size=m.shape))[held]) for a in (0, 0.7, 2)] + [score(m[held][r.permutation(272)])]
    assert s[0] > 0.8 and s[0] - s[1] > 0.04 and s[1] - s[2] > 0.1 and s[3] < 0.1, s


def test_words():
    """The rule's three conditions, one at a time, and its mirror image."""
    r = np.random.default_rng(4)
    noise = lambda sd: r.normal(size=(3, 401)) * sd
    a = lambda level, sd=0.004: level + noise(sd)
    assert G.versus(a(0.60), a(0.50))["word"] == "better graph" and G.versus(a(0.50), a(0.60))["word"] == "worse graph"
    assert G.versus(a(0.54), a(0.50))["word"] == "no clear difference"  # under the line
    wide = [np.column_stack([np.full((3, 1), level), a(level, 0.1)[:, 1:]]) for level in (0.60, 0.50)]
    v = G.versus(*wide)
    assert v["gap"][1] < 0 and min(v["pairs"]) > 0 and v["word"] == "no clear difference"  # the interval reaches 0
    x, y = a(0.60), a(0.50)
    x[:, 0], y[:, 0] = (0.60, 0.61, 0.59), (0.50, 0.45, 0.595)  # one pair of seeds disagrees
    v = G.versus(x, y)
    assert v["gap"][0] >= 0.05 and v["gap"][1] > 0 and min(v["pairs"]) < 0 and v["word"] == "no clear difference"
    e = G.ends(np.r_[0.5, r.normal(0.5, 0.01, 4000)])
    assert abs((e[2] - e[1]) - 2 * 1.96 * 0.02) < 0.004  # 2 x the spread over subsets that leave out a fifth


def test_picks():
    names = [f"ST{i}TA" for i in range(5)] + [f"ST{i}SA" for i in range(5)] + ["ST28SA"] + [x for k in G.KINDS if not isinstance(k, str) for x in k]
    got = G.picks(names)
    assert len(got) == 200 and got == G.picks(names) and all(len(set(x)) == 7 for x in got) and not any("ST28SA" in x for x in got)
    assert all(p[i] in k for p in got for i, k in enumerate(G.pool(names)))
    assert all(any(x in k for k in G.pool(["ST24TA", "ST56SA"])) for x in G.NODES.values())


def made_parts(folder, shift=0.0, useless=0.01, miss=0.0):
    """The files of every part, with made-up scores: contrastive .56 + shift, autoencoder .53, regions .58."""
    r, names = np.random.default_rng(5), list(G.NODES.values()) + ["ST96SV"]
    level = {"R": 0.56 + shift, "A": 0.53, "E": 0.58, "true": 0.93, "X": useless}
    saved = {"names": names, **{h: {} for h in G.HOWS}}
    for h, c in G.PARTS:
        k = 3 if c in "AREX" else 1
        s = level.get(c, 0.4) + r.normal(size=(k, 1)) * 0.005 + r.normal(size=(k, 401)) * 0.004
        r2 = r.random((k, 8))
        if c in "RA":
            saved[h][f"{c}_seeds"] = (r2 + miss).tolist()
        np.savez(folder / f"{h}_{c}.npz", how=h, code=c, labels=[str(i) for i in range(k)], names=names, people=[982, 272], drawn=np.full((2, 7), 57), corr=np.eye(7), score=s, known=s, table=s, hits=np.ones(k),
                 false=np.ones(k), study=np.tile(s[:, :1], 400), linked=np.ones((k, 2, 7, 7)), picks=np.tile(s[:, :1], 200), r2=r2)
        if h == "both" and c in "RE":
            for i in range(2):
                np.savez(folder / f"best_both_{c}_0_{i}of2.npz", names=[names[i]], unread=1 - r2[:, None, [i]])
    (folder / "saved.json").write_text(json.dumps({"whole": saved}))


def test_join_and_rule():
    """The whole reading on made-up parts: words, gates that fail, and the second script's check of the same file."""
    from argparse import Namespace

    for case, word, reads in (({}, "NO CLEAR DIFFERENCE", True), ({"shift": 0.1}, "BETTER GRAPH", True), ({"shift": -0.1}, "WORSE GRAPH", True), ({"useless": 0.3}, None, False), ({"miss": 0.01}, None, False)):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            made_parts(t, **case)
            G.join(Namespace(parts=t, saved304=t / "saved.json", saved323=t, out=t / "result.json"))
            (t / "again.json").write_text(json.dumps({"graphs": 10, "differ": 0, "gap": 0.0}))
            G.rule(t / "result.json", t / "again.json", t / "rule.txt")
            text = (t / "rule.txt").read_text()
            assert ("NOTHING IS READ" in text) == (not reads)
            if reads:
                assert word in [x for x in text.splitlines() if "Rule A" in x][0]
                K.words(t / "result.json")
            (t / "again.json").write_text(json.dumps({"graphs": 10, "differ": 3, "gap": 0.01}))
            G.rule(t / "result.json", t / "again.json", t / "rule.txt")
            assert "NOTHING IS READ" in (t / "rule.txt").read_text()


if __name__ == "__main__":
    import contextlib
    import io

    todo = [f for n, f in list(globals().items()) if n.startswith("test_") and (len(sys.argv) == 1 or n in sys.argv[1:])]
    for f in todo:
        with contextlib.redirect_stdout(io.StringIO()):
            f()
        print("ok", f.__name__, flush=True)
    print(f"ALL {len(todo)} TESTS PASS")
