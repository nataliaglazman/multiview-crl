"""Tests of what is new in stage 482, on made-up numbers and on the finished rehearsal.
Run in the made-up checkout, with the folders of job482.sh:   PYTHONPATH=... T482=adni/stage482-of-the-rehearsal python test482.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import answer482 as W

HERE, O = Path(__file__).resolve().parent, Path(os.environ["T482"])


def test_graph_words_are_stage_331s():
    import graph331 as G

    rng, seen = np.random.default_rng(0), set()
    for shift in np.linspace(-.15, .15, 61):
        for wide in (.005, .03):
            a, b = .6 + shift + rng.normal(0, wide, (3, 401)), .6 + rng.normal(0, wide, (3, 401))
            a[1:] = a[0]  # one copy in three places
            v = G.versus(a, b)
            seen.add(W.graph_word(v))  # stops if the two words differ
            assert len(v["pairs"]) == 9 and len(set(np.round(v["pairs"], 9))) == 3
    assert seen == {"BETTER GRAPH", "WORSE GRAPH", "NO CLEAR DIFFERENCE"}


def test_graph_word_edges():
    row = lambda gap, pairs, word: {"gap": gap, "pairs": pairs, "word": word}  # noqa: E731
    assert W.graph_word(row([.06, .01, .1], [.02, .06, .1], "better graph")) == "BETTER GRAPH"
    assert W.graph_word(row([.06, .01, .1], [-.01, .06, .13], "no clear difference")) == "NO CLEAR DIFFERENCE"  # one copy of the other is as good
    assert W.graph_word(row([.049, .01, .1], [.02, .06, .1], "no clear difference")) == "NO CLEAR DIFFERENCE"
    assert W.graph_word(row([.06, -.01, .1], [.02, .06, .1], "no clear difference")) == "NO CLEAR DIFFERENCE"
    assert W.graph_word(row([-.06, -.1, -.01], [-.02, -.06, -.1], "worse graph")) == "WORSE GRAPH"
    try:
        W.graph_word(row([.06, .01, .1], [.02, .06, .1], "no clear difference"))
    except SystemExit:
        return
    raise AssertionError("two different words were let through")


def test_two_settings():
    v = lambda word, gap: {"word": word, "gap": gap}  # noqa: E731
    real, none, cant = "REAL DIFFERENCE", "NO DIFFERENCE THAT COUNTS", "CAN'T TELL"
    hangs = "HANGS ON THE NUMBER OF COMPONENTS"
    assert W.two_settings(v(real, -.1), v(real, -.2)) == real
    assert W.two_settings(v(real, -.1), v(real, .1)) == hangs  # turned round
    assert W.two_settings(v(real, -.1), v(cant, -.1)) == W.two_settings(v(none, 0), v(real, .1)) == hangs
    assert W.two_settings(v(none, 0), v(none, .01)) == none
    assert W.two_settings(v(none, 0), v(cant, .06)) == W.two_settings(v(cant, 0), v(cant, .06)) == cant


def test_second_pc():
    """Chain, common cause and common effect, and stage 331's PC on the same made-up tables."""
    import pc331 as P
    import recount482 as R

    rng, crit, kept = np.random.default_rng(1), 1.959964, []
    for _ in range(400):  # at .05 a false link stays in about one chain of 20
        a = rng.normal(size=400)
        b = a + rng.normal(size=400)
        x = np.column_stack([a, b, b + rng.normal(size=400)])
        mine, theirs = R.links_kept(x, crit), np.asarray(P.skeletons(np.corrcoef(x.T)[None], 400))[0]
        assert 1 in mine[0] and 2 in mine[1]
        kept.append((2 in mine[0], bool(theirs[0, 2])))
    kept = np.array(kept)
    assert (kept[:, 0] == kept[:, 1]).all() and .02 < kept[:, 0].mean() < .08, kept.mean(0)
    a = rng.normal(size=4000)
    d = rng.normal(size=4000)
    e = a + d + rng.normal(size=4000)
    on = R.links_kept(np.column_stack([a, d, e]), 3.3)
    assert on == {0: {2}, 1: {2}, 2: {0, 1}}
    same = []
    for s in range(12):
        w = np.tril(rng.normal(0, .6, (12, 12)) * (rng.random((12, 12)) < .25), -1)
        x = rng.normal(size=(272, 12)) @ np.linalg.inv(np.eye(12) - w).T
        first = np.asarray(P.skeletons(np.corrcoef(x.T)[None], 272))[0]
        second = np.zeros((12, 12), bool)
        for i, v in R.links_kept(x, crit).items():
            second[i, list(v)] = True
        same.append((np.asarray(first, bool) == second).mean())
    assert min(same) == 1, same


def test_a_link_never_overwrites():
    import graph482 as F

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "old").write_text("old"), (t / "mine").write_text("mine")
        F.tie(t / "mine", t / "old")
        assert (t / "mine").read_text() == "mine"
        try:
            F.tie(t / "x", t / "not there")
        except SystemExit:
            return
    raise AssertionError("a missing piece was let through")


def test_networks():
    import graph482 as F
    import bio433 as B

    assert F.FILE == "stage476/exports/adni_n4_96_codebatch_predict0_aimpairs476F_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz"
    assert "".join(B.KINDS) == "gceqrabw" and set(B.MAIN) == set(B.KINDS) and B.ASK == [("g", "c"), ("g", "e")]


def test_a_failed_gate_hides_the_numbers():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "brain").mkdir()
        for f in ("result.json", "control.json", "again.json", "brain/result.json", "brain/control.json", "brain/again.json"):
            shutil.copy(O / f, t / f)
        x = json.loads((t / "brain/control.json").read_text())
        x["ok"] = False
        (t / "brain/control.json").write_text(json.dumps(x))
        out = subprocess.run([sys.executable, HERE / "answer482.py", t], capture_output=True, text=True).stdout
        assert "GATES FAIL" in out and "against" not in out and not (t / "answer.json").exists(), out


def test_no_older_piece_was_written():
    """Every piece of an older network is a link to where it was, and the new network's three names are one file."""
    old = [f for d in ("parts", "reads", "seven", "codes") for f in (O / d).iterdir() if f.name[0] in "ceqrabwtFn" or f.name.startswith("age")]
    mine = [f for f in old if not f.is_symlink() and not f.name.startswith("node_g")]
    assert not mine, mine[:5]
    assert (O / "codes/g1.npy").resolve() == (O / "codes/g42.npy").resolve() and (O / "brain/local/block_g2.npz").resolve() == (O / "brain/local/block_g42.npz").resolve()


if __name__ == "__main__":
    bad = 0
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                print("ok  ", name)
            except BaseException as e:  # noqa: BLE001
                bad += 1
                print("FAIL", name, type(e).__name__, str(e)[:300])
    print("ALL PASS" if not bad else f"{bad} FAIL")
