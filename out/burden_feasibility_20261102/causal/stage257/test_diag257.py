"""diag257.py on made-up data and a stand-in world (no ADNI data).

ties    a 128-wide set of noise with one held person's near twin among the fitting rows, the first check standing in
        for the amended one: the cells found take another alpha among settings that tie exactly in both arithmetics, the
        best score is that of predicting nothing, each path's prediction at the other's setting is the other's, and the
        person who differs has the nearest fitting row of the fold;
clean   the amended check on the same set: no cell, and the tables give all three paths again;
solve   a planted change of read_chain's arithmetic (every solution times 1 + 1e-4) on a readable set: a cell with the
        same setting in both paths whose predictions differ;
codes   end to end on stage 235's stand-in world: score257.py's codes part up to its gate, then the diagnostic
        (--dissect T1+whole); the scorer writes nothing.

    python test_diag257.py WORLD235 OUT_DIR
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
HERE = Path(__file__).resolve().parent
import test_score257 as T  # noqa: E402  (sets the import path)

C, K, W, R = T.C, T.K, T.W, T.R
import diag257 as D  # noqa: E402

T0 = time.time()


def say(text):
    print(f"[{time.time() - T0:5.0f} s] {text}", flush=True)


def layout(n=1019):
    rng = np.random.default_rng(257)
    groups = R.column_groups()
    job = T.job_for(rng.standard_normal((n, sum(len(c) for c in groups.values()))), groups, 1)
    group_of = {j: g for g in T.SC.GROUPS for j in job.lay.ms[g]}
    return job.lay, [f"{group_of[j]} {n}" for j, n in enumerate(job.names)]


def twin_set(lay, width=128, gap=25.0):
    rng = np.random.default_rng(3)
    n = len(lay.u)
    i, j = int(lay.splits[0][1][0]), int(lay.splits[0][0][0])  # i is held in fold 0, j fitted there
    x = rng.standard_normal((n, width))
    x[j] = x[i] + rng.standard_normal(width) * np.sqrt(gap / width)
    return x


def test_ties(lay, names):
    """The first check on the near-twin set, dissected as the check (no patching)."""
    _, rep = D.one_set("twin", twin_set(lay), lay, False, names, check="first")
    cells = rep["cells"]
    assert rep["check dissected"] == "first" and rep["g2, first check"] > 1e-4 and cells, rep["g2, first check"]
    assert max(rep["the tables give each path again, within"].values()) < 1e-9, rep["the tables give each path again, within"]
    i, j = int(lay.splits[0][1][0]), int(lay.splits[0][0][0])
    pair_folds = {f for f, (_, te) in enumerate(lay.splits) if i in te or j in te}
    for c in cells:
        st = c["setting (alpha, gamma)"]
        assert st["O"] == st["amended check"] and st["O"][0] == 0.001 and st["first check"][0] == 1.0, c
        assert st["O"][1] == st["first check"][1] and min(c["settings at the best score exactly"].values()) >= 2, c
        assert c["read_chain at O's setting against O"] < 1e-9, c
        assert c["O's code at the check's setting against the check"] < 1e-9, c
        assert c["best training score is that of predicting nothing (within 1e-9)"], c
        rank = c["people who differ: rank of their nearest fitting row among the fold's held people"]
        assert c["people past 1e-9"] == 1 and rank == [1] and c["fold"] in pair_folds, c
    say(f"ties: {len(cells)} cells of the first check, each another alpha among exact ties (largest "
        f"{cells[0]['largest difference']:.1e}); each path at the other's setting gives the other's prediction; the one "
        f"person who differs is the fold's nearest to a fitting row")


def test_clean(lay, names):
    _, rep = D.one_set("twin", twin_set(lay), lay, True, names)
    assert rep["g2, amended check"] < 1e-12 and rep["cells"] == [], rep["g2, amended check"]
    assert rep["g2, first check"] > 1e-4 and rep["cells past 1e-9, first check"] > 0, rep
    assert max(rep["the tables give each path again, within"].values()) < 1e-9, rep["the tables give each path again, within"]
    assert rep["O's scaling against read_chain's"] < 1e-12, rep
    say(f"clean: amended check {rep['g2, amended check']:.1e}, first {rep['g2, first check']:.1e}; the tables give all "
        f"three paths again")


def test_solve(lay, names):
    rng = np.random.default_rng(5)
    x = rng.standard_normal((len(lay.u), 64))
    x[:, :2] = 3 * (lay.u[:, :2] - lay.u[:, :2].mean(0)) / lay.u[:, :2].std(0)
    real = C.solve
    C.solve = lambda k, alpha, y: real(k, alpha, y) * (1 + 1e-4)
    try:
        _, rep = D.one_set("planted", x, lay, False, names)
    finally:
        C.solve = real
    same = [c for c in rep["cells"] if c["setting (alpha, gamma)"]["O"] == c["setting (alpha, gamma)"]["amended check"]]
    assert same and all(c["read_chain at O's setting against O"] > 1e-9 for c in same), rep["cells"][:2]
    assert rep["largest change of a measure's read on this box, amended check against O"] > 0, rep
    say(f"solve: {len(same)} cells with the same setting and different predictions (largest "
        f"{max(c['largest difference'] for c in same):.1e})")


def test_codes(world, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "stage241_score.json").write_text(json.dumps(
        {"rules": {f"R241c {g}": {"verdict": "closed"} for g in T.SC.RULE_GROUPS}}))
    target = out / "diag.json"
    opts = ["--bank", world / "bank", "--new-bank", world / "bank_same", "--exports160k", world / "exports", "--work",
            world / "work", "--parcels", world / "parcels212.npz", "--cached235", world / "score.json", "--cached241",
            out / "stage241_score.json", "--jobs", 4, "--subjects-from-bank"]
    res = subprocess.run([sys.executable, str(HERE / "diag257.py"), "codes", target, "--dissect", "T1+whole",
                          *map(str, opts)], env=T.ENV, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    print(res.stdout, end="", flush=True)
    rep = json.loads(target.read_text())
    assert not target.with_suffix(".scorer.json").exists()
    assert rep["people"] == 109 and len(rep["sets"]) == 9 and "_S_" not in json.dumps(rep), list(rep["sets"])
    w = rep["sets"]["T1+whole"]
    assert w["width"] == 128 and "cells" in w and max(w["the tables give each path again, within"].values()) < 1e-9, w
    assert all(r["g2, amended check"] < 1e-9 for r in rep["sets"].values()), {s: r["g2, amended check"] for s, r in rep["sets"].items()}
    res = subprocess.run([sys.executable, str(HERE / "diag257.py"), "codes", target, *map(str, opts)], env=T.ENV,
                         capture_output=True, text=True)
    assert res.returncode != 0 and "already exists" in res.stderr, res.stderr[-500:]
    say(f"codes, end to end: {len(rep['sets'])} sets on {rep['box']}, T1+whole dissected; a second run refuses to "
        f"overwrite ({rep['seconds']} s)")


if __name__ == "__main__":
    lay, names = layout()
    test_ties(lay, names)
    test_clean(lay, names)
    test_solve(lay, names)
    test_codes(Path(ARGS[0]), Path(ARGS[1]))
    say("TESTDIAG257 PASSES with diag257.py " + T.SC.sha256(HERE / "diag257.py")[:12])
