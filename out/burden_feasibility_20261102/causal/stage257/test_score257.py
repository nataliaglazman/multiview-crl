"""Stage 257's scorer on stand-ins (no ADNI data, no downloaded weights).

basics  the rules' words: each old rule at its thresholds, "stands", "changes clearly", "changes at the margin",
        "grid-limited" and V6's middle line; W's two-block read is core254's; W held to O's settings is core235's read,
        also where settings score the same and one held person has a near twin among the fitting rows (amendment A4);
        amendment A5's test: there the first check's cells are ties up to rounding, and a planted change of read_chain's
        arithmetic (every solution times 1 + 1e-4) is not.
worlds  V1 to V4 at 1,014 people on made-up boxes, through the scorer's own code:
          same    T1 and FLAIR hold the same, the codes and the whole brain nothing: every verdict stands;
          narrow  the codes hold the same too, in half the width: O calls them better than T1, W does not, so V1 changes
                  clearly (two sides that hold the same stand under O only when they are equally wide);
          curved  T1's leading components hold the own parts as a curve, nothing else does: O misses it, W reads it, and
                  V1 and V3 change clearly, in the right direction; V2 and V4 stand;
          fine    one dominant component holds both groups as a wave so short that W takes its largest gamma in every fit
                  and still reads it: grid-limited, not ruled. (A wave too short to read at all is not flagged: nothing
                  reads above .02, so there is nothing to judge. Tried, and recorded in NOTES.md.)
        G2 and G3 bite: a moved reader, a value that is not finite, a block too narrow; G2 runs before any box is read,
        and no set is read that did not pass it. A5 in the gate: a box beside the whole brain with a near twin, the first
        check standing in, passes G2 as ties up to rounding, and the report lists those cells.
codes   end to end, run as a script, on a copy of stage 235's stand-in world (109 people, 256 boxes, real file formats);
        a moved read, another published word, a reordered bank and a stopped report each stop it.
fine    end to end on stage 243's stand-in worlds with stage 247's reports (1,019 people, 12 boxes): nothing planted, a
        useless second block moves no verdict; planted 1 mm detail that follows the DGM own parts is still called
        "adds" for DGM. That world's DGM own parts predict .045 of its MTL own parts, so the planted detail holds a little
        of MTL too: O misses it (.010) and W reads it (.044), and T1 MTL "changes clearly" to "adds". Its gates.
nets    stage 252's planted world, built again and scored by score252.py; nets257.py saves the components and score257.py
        gives stage 252's reads and verdict from them. Its gates.

    python test_score257.py basics|worlds
    python test_score257.py codes OUT_DIR WORLD235          python test_score257.py fine OUT_DIR WORLDS243 REPORTS247
    python test_score257.py nets OUT_DIR
Each part's last line names it and the checksums of the code it ran; submit_s257.sh wants all five for its own files.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D, CAUSAL = HERE.parents[1], HERE.parent
STAGES = (254, 252, 247, 245, 243, 241, 235, 234, 227, 225, 223, 221, 218, 214, 213, 212, 190, 179, 156, 90)
sys.path[:0] = [str(HERE)] + [str(CAUSAL / f"stage{s}") for s in STAGES] + [
    str(D), str(D.parent / "regional_pilot_20261028" / "shim"), str(D.parents[1])]
import core235 as K  # noqa: E402
import core254 as C  # noqa: E402
import core257 as W  # noqa: E402
import region_adni as R  # noqa: E402
import score235 as S35  # noqa: E402
import score257 as SC  # noqa: E402

T0 = time.time()
JOBS = int(os.environ.get("JOBS", 6))
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1")
CODE = ("core257.py", "score257.py", "nets257.py")


def say(text):
    print(f"[{time.time() - T0:5.0f} s] {text}", flush=True)


# --- basics ----------------------------------------------------------------------------------------------------------


def gain(w, o, shift=0.02, half=0.01):
    """A comparison with gains w and o, each with an interval of `half` to each side, and a shift clear by `shift`."""
    return {"W": (w, w - half, w + half), "O": (o, o - half, o + half), "shift": (w - o, w - o - shift, w - o + shift)}


def test_words():
    ok = {"T1": 0.0, "x": None}
    seeds = lambda *c: {f"s{i}": x for i, x in enumerate(c)}  # noqa: E731
    v = lambda *c, pub="no different", ends=ok, words=S35.CODE_WORDS: SC.by_seeds(seeds(*c), words, pub, ends)  # noqa: E731
    same, less, near = gain(0.0, 0.0), gain(-0.05, 0.0), gain(-0.03, -0.015)
    assert v(same, same, same)["outcome"] == "stands" and v(same, same, less)["outcome"] == "stands"
    assert (v(less, less, same)["outcome"], v(less, less, same)["W"]) == ("changes clearly", "less")
    assert v(near, near, near)["outcome"] == "changes at the margin" and v(near, near, near)["W"] == "less"
    assert v(less, near, near)["outcome"] == "changes at the margin"
    assert v(less, less, less, ends={"T1": 0.11})["outcome"] == "grid-limited"
    assert v(less, less, less, ends={"T1": 0.10})["outcome"] == "changes clearly"
    lost = gain(0.0, 0.05)
    x = v(lost, lost, gain(0.05, 0.05), pub="above", words={})
    assert (x["O"], x["W"], x["outcome"]) == ("above", "level", "changes clearly")
    x = v(gain(0.05, 0.0), gain(-0.05, 0.0), same, pub="level", words={})
    assert (x["W"], x["outcome"]) == ("mixed", "changes at the margin")

    over = "the T1 bar overstates the content bar"
    assert SC.t1_over_flair(gain(0.05, 0.05), over, ok)["outcome"] == "stands"
    x = SC.t1_over_flair(gain(0.01, 0.05), over, ok)
    assert (x["W"], x["outcome"]) == ("no different", "changes clearly")
    assert SC.t1_over_flair(gain(0.015, 0.025), over, ok)["outcome"] == "changes at the margin"

    adds = "the whole brain still adds"
    assert SC.whole_brain(gain(0.005, -0.02), "closed", ok)["outcome"] == "stands"
    x = SC.whole_brain(gain(0.05, 0.0), "closed", ok)
    assert (x["W"], x["outcome"]) == (adds, "changes clearly")
    assert SC.whole_brain(gain(0.015, 0.0), "closed", ok)["W"] == "unresolved"
    assert SC.whole_brain(gain(0.0, 0.04), adds, ok)["outcome"] == "changes clearly"

    nd = "no different"
    assert SC.fine_detail(gain(0.03, -0.01), gain(0.05, 0.01), nd, ok)["outcome"] == "stands"
    x = SC.fine_detail(gain(0.04, -0.01), gain(0.05, 0.01), nd, ok)
    assert (x["W"], x["outcome"]) == ("adds", "changes clearly")
    assert SC.fine_detail(gain(0.04, 0.03), gain(0.05, 0.01), nd, ok)["outcome"] == "changes at the margin"
    x = SC.fine_detail(gain(-0.05, 0.0), gain(0.0, 0.0), nd, ok)
    assert (x["W"], x["outcome"]) == ("less", "changes clearly")

    n = lambda bar, twin, pub="better", ends=ok: SC.network(bar, twin, pub, ends)  # noqa: E731
    assert n(gain(0.06, 0.06), gain(0.09, 0.09))["outcome"] == "stands"
    x = n(gain(0.02, 0.06), gain(0.09, 0.09))
    assert (x["outcome"], x["reading"]) == ("changes clearly", "ahead by less than the margin")
    x = n(gain(0.045, 0.055), gain(0.09, 0.09))
    assert (x["outcome"], x["reading"]) == ("changes at the margin", "ahead by less than the margin")
    assert n(gain(0.005, 0.06), gain(0.09, 0.09))["reading"] == "not ahead"
    assert n(gain(0.09, 0.0), gain(0.09, 0.09), "not better")["outcome"] == "changes clearly"
    assert n(gain(0.06, 0.045), gain(0.09, 0.0), "not better")["outcome"] == "changes at the margin"
    assert n(gain(0.01, 0.01), gain(0.0, 0.0), "not better")["outcome"] == "stands"
    say("words: every old rule at its thresholds; stands, changes clearly, changes at the margin, grid-limited; V6's "
        "middle line")


def test_reader():
    rng = np.random.default_rng(257)
    n = 200
    f, g, h = (rng.standard_normal((n, 64)) for _ in range(3))
    y = np.column_stack([f[:, 0] + 0.5 * g[:, 1], np.square(h[:, 0]), rng.standard_normal(n)])
    y = y + 0.5 * rng.standard_normal(y.shape)
    splits = K.outer_splits(n)
    honest = [y[tr] for tr, _ in splits]
    centred = [x - x.mean(0) for x in honest]
    r = W.read(f, {"g": g, "h": h}, centred, splits)
    for s, x in (("g", g), ("h", h)):
        whole = C.read_chain(f, x, {}, centred, splits, gammas=W.GAMMAS,
                             triples=tuple((b, e, 0.0) for b, _, e in W.WEIGHTS))["X"]
        assert np.allclose(r[s]["pred"], whole["pred"], atol=1e-10) and np.allclose(r[s]["inner"], whole["inner"])
    alone = W.read(f, {}, centred, splits)[None]
    assert np.allclose(alone["pred"], r[None]["pred"]) and {p[3] for row in alone["picks"] for p in row} == {(1.0, 0.0, 0.0)}
    p, _ = K.reads_folds(np.hstack([f, g]), centred, splits)
    assert np.abs(W.held_to_old(np.hstack([f, g]), centred, splits)["pred"] - p).max() < 1e-9
    try:
        W.read(f, {"a": g, "b": h, "c": g}, centred, splits)
    except ValueError:
        pass
    else:
        raise AssertionError("three second blocks")
    settings = [[("even", 0.3, 1.0, None), ("even", 0.01, 100.0, None)] + [("kept", 0.01, 1.0, None)] * 4] * 5
    assert W.at_grid_end(settings, [0.1] * 6, range(6)) == 10 / 30 and W.at_grid_end(settings, [0, 0] + [0.1] * 4, range(6)) == 0
    assert W.at_grid_end(settings, [0.1] * 4 + [0.02] * 2, range(6)) == 10 / 20
    assert W.at_grid_end(settings, [0.1] * 3 + [0.02] * 3, range(6)) is None  # three readable measures: not judged
    t = K.standardized_cols(y)
    c = W.gains(t, (p, 0 * p), (0.5 * p, 0 * p), [0, 1], np.ones(2), 257, 200)
    assert abs(c["shift"][0] - (c["W"][0] - c["O"][0])) < 1e-12
    want = C.paired(t, p, 0 * p, [0, 1], np.ones(2), 257, 200)
    assert np.allclose(c["W"], want), (c["W"], want)
    say("reader: two blocks are core254's; held to O's settings it is core235's read; the intervals are core254's")


def test_ties():
    """Amendment A4 (pilot/g2_ties.py's first world). 26 measures of noise and a 128-wide set of noise: the best training
    score is that of a kernel that is the identity on the fitting rows, and eight settings share it exactly. One held
    person has a near twin among the fitting rows, so the alpha taken shows in that person's prediction."""
    import crop_gate as G

    rng = np.random.default_rng(3)
    n, width = 1019, 128
    splits = K.outer_splits(n)
    i, j = int(splits[0][1][0]), int(splits[0][0][0])  # i is held out in fold 0, j is fitted there
    x = rng.standard_normal((n, width))
    x[j] = x[i] + rng.standard_normal(width) * np.sqrt(25.0 / width)
    y = rng.standard_normal((n, 26))
    y = (y - y.mean(0)) / y.std(0)
    centred = [y[tr] - y[tr].mean(0) for tr, _ in splits]
    p, inner = K.reads_folds(x, centred, splits)
    plain = C.read_chain(x, None, {}, centred, splits, gammas=tuple(G.GRID["gamma"]), alphas=tuple(G.GRID["alpha"]),
                         scalings=("even",))["B"]
    held = W.held_to_old(x, centred, splits)
    off, on = np.abs(plain["pred"] - p).max(), np.abs(held["pred"] - p).max()
    assert off > 1e-4, off  # the fault is in this world: read_chain's own order among equal scores is not O's
    assert on < 1e-9 and np.abs(held["inner"] - inner).max() < 1e-9, (on, np.abs(held["inner"] - inner).max())
    tied = sum(a[2] != b[2] for ra, rb in zip(plain["picks"], held["picks"]) for a, b in zip(ra, rb))
    assert tied > 20 and all(b[2] == G.GRID["alpha"][0] for ra, rb in zip(plain["picks"], held["picks"])
                             for a, b in zip(ra, rb) if a[2] != b[2]), tied
    say(f"ties: a near twin in a 128-wide set: read_chain's own order sits {off:.1e} from O, held_to_old {on:.1e}; "
        f"{tied} of 130 fits took another alpha among equal scores")
    return x, centred, splits, p, plain


def test_a5(x, centred, splits, p, plain):
    """Amendment A5's test (core257.rounding_ties). On test_ties' world the first check's cells past 1e-6 take another
    alpha among exact ties: ties up to rounding. A planted change of read_chain's arithmetic (every solution times
    1 + 1e-4) on a readable measure is not."""
    m = p.shape[1]
    cells = [(f, c) for f, (_, te) in enumerate(splits) for c in range(m) if np.abs(plain["pred"][te, c] - p[te, c]).max() > 1e-6]
    ties = W.rounding_ties(x, centred, splits, p, plain, cells, np.ones(m))
    assert cells and all(t["tie up to rounding"] for t in ties), ties[:2]
    assert all(t["settings (alpha, gamma)"]["O"][0] == 0.001 and t["settings (alpha, gamma)"]["check"][0] == 1.0 for t in ties)
    gap = max(max(t["score gap, O's arithmetic and read_chain's"]) for t in ties)
    rng = np.random.default_rng(6)
    x2 = rng.standard_normal((len(x), 64))
    y2 = np.column_stack([x2[:, 0] + 0.5 * rng.standard_normal(len(x)), rng.standard_normal(len(x))])
    y2 = (y2 - y2.mean(0)) / y2.std(0)
    c2 = [y2[tr] - y2[tr].mean(0) for tr, _ in splits]
    p2, _ = K.reads_folds(x2, c2, splits)
    real = C.solve
    C.solve = lambda k, alpha, y: real(k, alpha, y) * (1 + 1e-4)
    try:
        held = W.held_to_old(x2, c2, splits)
        cells2 = [(f, c) for f, (_, te) in enumerate(splits) for c in range(2)
                  if np.abs(held["pred"][te, c] - p2[te, c]).max() > 1e-6]
        ties2 = W.rounding_ties(x2, c2, splits, p2, held, cells2, np.ones(2))
    finally:
        C.solve = real
    assert cells2 and not any(t["tie up to rounding"] for t in ties2), ties2[:2]
    say(f"A5: the first check's {len(cells)} cells on that world are ties up to rounding (largest score gap {gap:.0e}); "
        f"a planted change of read_chain's arithmetic is not ({len(cells2)} cells)")


# --- worlds ----------------------------------------------------------------------------------------------------------

BOXES, VOXELS = ("b0", "b1"), 80


def made_up(mode, n=1014, seed=1):
    """Two boxes of made-up T1 and FLAIR voxels, three codes and a whole brain that holds nothing. The signals of the
    MTL and DGM own parts sit in two components of large variance."""
    rng = np.random.default_rng([257, seed])
    groups = R.column_groups()
    z = rng.standard_normal((n, sum(len(c) for c in groups.values())))
    s = rng.standard_normal((n, 2))
    shape = {"same": lambda x: x, "narrow": lambda x: x, "curved": lambda x: (x ** 2 - 1) / np.sqrt(2),
             "fine": lambda x: np.sqrt(2) * np.sin(2 * np.pi * x / 0.5)}[mode]
    share = {"same": 0.25, "narrow": 0.25, "curved": 0.4, "fine": 0.9}[mode]
    if mode == "fine":  # both groups ride on the first component, a quarter of a wave apart
        s[:, 1] = s[:, 0] + 0.125
    for i, g in enumerate(SC.RULE_GROUPS):
        z[:, groups[g]] = np.sqrt(share) * shape(s[:, [i]]) + np.sqrt(1 - share) * z[:, groups[g]]
    sizes = np.r_[30.0, np.linspace(0.5, 0.1, 63)] if mode == "fine" else np.r_[8.0, 8.0, np.linspace(2, 0.5, 62)]
    mix = np.linalg.qr(rng.standard_normal((VOXELS, 64)))[0].T

    def features(holds, k=64):
        x = rng.standard_normal((n, k))
        if holds:
            x[:, :1 if mode == "fine" else 2] = s[:, :1 if mode == "fine" else 2]
        return x * sizes[:k]

    tasks = []
    for b in BOXES:
        here = b == "b0"
        t1, flair = (features(h) @ mix for h in (here, here and mode in ("same", "narrow")))
        codes = {f"s{k}{x}": features(here and mode == "narrow", 32) for k in SC.SEEDS for x in ("", "_flair")}
        tasks.append((b, ((t1[:812], t1), (flair[:812], flair), features(False), codes)))
    return z, groups, tasks


def listed(tasks):
    """A list of (box, payload) as the scorer's task function: every box, or one box alone."""
    return lambda only=None: [t for t in tasks if only in (None, t[0])]


def job_for(z, groups, jobs):
    job = SC.Job("/dev/null", "codes", argparse.Namespace(jobs=jobs, subjects_from_bank=True))
    job.names, job.same = SC.measure_names(groups), BOXES[0]
    job.layout(z, groups)
    return job


def four(job, published=None):
    """V1 to V4 for both groups, as score257.codes applies them; the published words are O's own."""
    pairs = [(f"s{s}", y) for y in ("T1", "FLAIR") for s in SC.SEEDS] + [("T1", "FLAIR"), ("T1+whole", "T1")]
    comp, out, names = job.compare(pairs), {}, [f"s{s}" for s in SC.SEEDS]
    for g in SC.RULE_GROUPS:
        def both(make):
            return make(make("")["O"])

        out[f"V1 {g}"] = both(lambda p: SC.by_seeds({s: comp[f"{s} - T1"][g] for s in names}, S35.CODE_WORDS, p,
                                                    job.ends(g, *names, "T1")))
        out[f"V2 {g}"] = both(lambda p: SC.by_seeds({s: comp[f"{s} - FLAIR"][g] for s in names}, {}, p,
                                                    job.ends(g, *names, "FLAIR")))
        out[f"V3 {g}"] = both(lambda p: SC.t1_over_flair(comp["T1 - FLAIR"][g], p, job.ends(g, "T1", "FLAIR")))
        out[f"V4 {g}"] = SC.whole_brain(comp["T1+whole - T1"][g], "closed", job.ends(g, "T1", "T1+whole"))
    return out


def test_worlds():
    want = {"same": {"V1": "stands", "V2": "stands", "V3": "stands", "V4": "stands"},
            "narrow": {"V1": "changes clearly", "V3": "stands", "V4": "stands"},
            "curved": {"V1": "changes clearly", "V2": "stands", "V3": "changes clearly", "V4": "stands"},
            "fine": {"V1": "grid-limited", "V2": "stands", "V3": "grid-limited", "V4": "grid-limited"}}
    end = "at the grid's end"
    for mode in want:
        z, groups, tasks = made_up(mode)
        job = job_for(z, groups, min(JOBS, len(BOXES)))
        job.gate("codes", listed(tasks))
        job.families(job.read("codes", listed(tasks)))
        v = four(job)
        for s in ("T1", "T1+whole", "FLAIR", "s42"):
            f = job.fam[s].report(job.lay, job.names)
            say(f"   {mode}, {s}: " + ", ".join(
                f"{g} {f['reads']['O'][g]:.3f} -> {f['reads']['W'][g]:.3f} (grid end {f[end][g]})" for g in SC.RULE_GROUPS))
        say(f"   {mode}: " + "; ".join(f"{k} {x['outcome']} ({x['O']} -> {x['W']})" for k, x in v.items()))
        for k, x in v.items():
            assert x["outcome"] == want[mode].get(k[:2], x["outcome"]), (mode, k, x)
        if mode == "narrow":  # the old reader's error is the reader's, and the new one takes it back
            for g in SC.RULE_GROUPS:
                assert (v[f"V1 {g}"]["O"], v[f"V1 {g}"]["W"]) == (S35.CODE_WORDS["above"], "no different"), v
                assert v[f"V2 {g}"]["W"] == "level", v
        if mode == "same":
            for g in SC.RULE_GROUPS:
                assert (v[f"V1 {g}"]["W"], v[f"V2 {g}"]["W"], v[f"V3 {g}"]["W"]) == ("less", "below", "no different"), v
        if mode == "fine":
            f = job.fam["T1"].report(job.lay, job.names)
            assert min(f["reads"]["W"][g] for g in SC.RULE_GROUPS) > 0.5 and min(f[end][g] for g in SC.RULE_GROUPS) > 0.9, f
        if mode == "curved":
            for g in SC.RULE_GROUPS:
                assert (v[f"V1 {g}"]["W"], v[f"V3 {g}"]["W"]) == ("less", S35.WORDS["R227b"]["above"]), v
    say("worlds: what holds the same stands; a narrow code that O overrates is put right; a curve only W reads changes clearly, the right way; a curve too fine for "
        "the grid is not ruled; a useless whole brain moves nothing")


def test_g2_g3():
    z, groups, tasks = made_up("same", n=150)
    tasks = [(b, ((t[0][0][:120], t[0][1]), (t[1][0][:120], t[1][1]), *t[2:])) for b, t in tasks[:1]]
    job = job_for(z, groups, 1)

    def expect(payload, words, more=(), gate=True):
        try:
            if gate:
                job.gate("codes", listed([("b0", payload)]))
            job.read("codes", listed([("b0", payload), *more]))
        except SystemExit as e:
            assert words in str(e), e
        else:
            raise AssertionError(words)

    t1, flair, whole, codes = tasks[0][1]
    bad = {**codes, "s1": np.where(np.arange(32) == 3, np.nan, codes["s1"])}
    expect((t1, flair, whole, bad), "G3: b0: s1 is not finite")
    expect((t1, flair, whole, {**codes, "s2": codes["s2"][:, :31]}), "G3: b0: s2 has a block 31 wide, not 32")
    expect((t1, flair, whole[:, :60], codes), "G3: b0: T1+whole has a block 60 wide, not 64")
    real = W.held_to_old
    W.held_to_old = lambda *a: {**(r := real(*a)), "pred": r["pred"] + 1e-4}
    try:
        expect(tasks[0][1], "G2: W held to O's settings is not O")
    finally:
        W.held_to_old = real
    job = job_for(z, groups, 1)  # a stopped job's report keeps the difference it stopped on; a real job ends there
    expect(tasks[0][1], "G2 has not run for ", gate=False)
    read, calls = W.read, []
    W.read = lambda *a: calls.append(1) or read(*a)
    try:
        expect(tasks[0][1], "G3: b1: s1 is not finite", more=[("b1", (t1, flair, whole, bad))])  # past G2, in the pass
        n_reads = len(calls)
        expect((t1, flair, whole, bad), "G3: b0: s1 is not finite")
        assert len(calls) == n_reads > 0  # a stop at the gate comes before any box is read
    finally:
        W.read = read
    say("G2 and G3 bite: a moved reader, a value that is not finite, two blocks too narrow; G2 runs before any box is "
        "read, and a set that did not pass it is not read")


def test_a5_gate():
    """Amendment A5 in the gate: T1, FLAIR and the whole brain each with a near twin (one held person's partner among
    the fitting rows), the first check standing in for the amended one. The cells past 1e-6 are ties up to rounding, so
    G2 passes and the report lists them."""
    import crop_gate as G

    groups = R.column_groups()
    rng = np.random.default_rng(31)
    n = 1019
    job = job_for(rng.standard_normal((n, sum(len(c) for c in groups.values()))), groups, 1)
    i, j = int(job.lay.splits[0][1][0]), int(job.lay.splits[0][0][0])

    def twin(width, gap=4.0):
        x = rng.standard_normal((n, width))
        x[j] = x[i] + rng.standard_normal(width) * np.sqrt(gap / width)
        return x

    t1, flair = twin(VOXELS), twin(VOXELS)
    payload = ((t1[:812], t1), (flair[:812], flair), twin(64),
               {f"s{k}{x}": rng.standard_normal((n, 32)) for k in SC.SEEDS for x in ("", "_flair")})
    real = W.held_to_old
    W.held_to_old = lambda x, t, s: C.read_chain(x, None, {}, t, s, gammas=tuple(G.GRID["gamma"]),
                                                 alphas=tuple(G.GRID["alpha"]), scalings=("even",))["B"]
    try:
        job.gate("codes", listed([("b0", payload)]))
    finally:
        W.held_to_old = real
    g2 = job.report["g2"]
    ties = g2.get(SC.A5, {})
    assert g2["max_diff"] > 1e-6 and "T1+whole" in ties, g2
    assert all(t["tie up to rounding"] and t["measure"] for cells in ties.values() for t in cells), ties
    say(f"A5 in the gate: {sum(map(len, ties.values()))} cells in {sorted(ties)} pass as ties up to rounding (largest "
        f"difference {g2['max_diff']:.1e})")


# --- end to end ------------------------------------------------------------------------------------------------------


def run(script, *argv):
    return subprocess.run([sys.executable, str(HERE / script), *map(str, argv)], env=ENV, capture_output=True, text=True)


def finished(part, out, opts, name="score.json", subjects=None):
    res = run("score257.py", part, out / name, *opts)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    print(res.stdout, end="", flush=True)
    text = run("score257.py", "rules", out / name, "--summary", out / "rules.txt")
    assert text.returncode == 0, text.stderr[-3000:]
    rep = json.loads((out / name).read_text())
    assert "stopped" not in rep and rep["subjects"] == subjects and "_S_" not in json.dumps(rep) + text.stdout
    for pair, per in rep["comparisons"].items():
        x, y = pair.split(" - ")
        for g in SC.GROUPS:
            for r in SC.READERS:
                assert abs(per[g][r][0] - rep["sets"][x]["reads"][r][g] + rep["sets"][y]["reads"][r][g]) < 1e-9, (pair, g, r)
    for x in rep["sets"].values():
        assert len(x["measures"]) == 26 and all(sum(b.values()) == 5 * SC.MEASURES[g] for r in SC.READERS
                                                for g, b in x["boxes"][r].items())
    for k, v in rep["verdicts"].items():
        assert v["outcome"] == "grid-limited" or (v["outcome"] == "stands") == (v["W"] == v["published"]), (k, v)
        assert f"rule {k}: {v['outcome'].upper()}" in text.stdout
    return rep


def expect_stop(part, out, opts, words):
    res = run("score257.py", part, out / "stop.json", *opts)
    rep = json.loads((out / "stop.json").read_text()) if (out / "stop.json").exists() else {}
    assert res.returncode != 0 and words in rep.get("stopped", ""), (words, rep.get("stopped"), res.stderr[-1500:])
    assert not {"sets", "verdicts", "comparisons"} & set(rep)
    (out / "stop.json").unlink()
    say(f"   stops: {rep['stopped'][:140]}")


def edited(out, src, dst, change):
    rep = json.loads(Path(src).read_text())
    change(rep)
    (out / dst).write_text(json.dumps(rep))
    return out / dst


def stopped(out):
    (out / "stopped.json").write_text(json.dumps({"stopped": "a stand-in failure"}))
    return out / "stopped.json"


def test_codes(out, world):
    shutil.copytree(world, out, ignore=shutil.ignore_patterns("bad*", "moved*", "flipped*", "runs", "*_missing", "*80k*", "*20k*"))
    c241 = {"rules": {f"R241c {g}": {"verdict": "closed"} for g in SC.RULE_GROUPS}}
    (out / "stage241_score.json").write_text(json.dumps(c241))

    def opts(new="bank_same", c235="here.json"):
        return ["--bank", out / "bank", "--new-bank", out / new, "--exports160k", out / "exports", "--work", out / "work",
                "--parcels", out / "parcels212.npz", "--cached235", out / c235, "--cached241", out / "stage241_score.json",
                "--jobs", JOBS, "--subjects-from-bank"]

    def words(rep):  # stage 235 judged D218 on 112 people, this stage on 109: the world's own words on 109
        for g in SC.RULE_GROUPS:
            rep["verdicts"]["corrected"][f"D218 {g}"]["verdict"] = d218[g]

    d218 = {g: "no different" for g in SC.RULE_GROUPS}
    edited(out, out / "score.json", "here.json", words)
    (out / "score.json").unlink()
    rep = finished("codes", out, opts(), subjects=109)
    assert rep["g1"]["reads"] == 24 and rep["g1"]["max_diff"] < 1e-9 and rep["g2"]["sets"] == 9, (rep["g1"], rep["g2"])
    assert list(rep["verdicts"]) == [f"V{i} {g}" for i in (1, 2, 3, 4) for g in ("DGM", "MTL")]
    say(f"codes, end to end: stage 235's reads within {rep['g1']['max_diff']:.1e} ({rep['seconds']} s)")

    expect_stop("codes", out, opts(new="bank_reordered"), "minus the dropped, in order")
    expect_stop("codes", out, opts(c235=stopped(out).name), "stage 235's score.json is a stopped report")
    f = edited(out, out / "here.json", "moved.json",
               lambda r: r["reads"]["corrected"]["pass_b"]["s1"].update(DGM=r["reads"]["corrected"]["pass_b"]["s1"]["DGM"] + 0.003))
    expect_stop("codes", out, opts(c235=f.name), "G1: O does not reproduce the published reads (s1 DGM")
    f = edited(out, out / "here.json", "word.json", lambda r: r["verdicts"]["corrected"]["R227b MTL"].update(verdict="FLAIR reads more"))
    expect_stop("codes", out, opts(c235=f.name), "G1: O does not give the published verdict (V3 MTL")
    say("codes: each gate stops the job and leaves no reads")


def test_fine(out, worlds, reports):
    out.mkdir(parents=True)
    rep = {}
    for w in ("null", "planted"):
        def opts(c247=reports / w / "score.json", bank1="bank1"):
            return ["--bank", worlds / w / "bank2", "--bank1", worlds / w / bank1, "--work", worlds / w / "work", "--parcels",
                    worlds / w / "parcels212.npz", "--cached247", c247, "--jobs", JOBS, "--subjects-from-bank"]

        rep = finished("fine", out, opts(), f"{w}.json", subjects=1019)
        assert rep["g1"]["reads"] == 18 and rep["g1"]["max_diff"] < 1e-9 and rep["g2"]["sets"] == 6, (rep["g1"], rep["g2"])
        v = rep["verdicts"]
        moved = {k: (x["W"], x["outcome"]) for k, x in v.items() if x["outcome"] != "stands"}
        assert moved == ({"V5 T1 MTL": ("adds", "changes clearly")} if w == "planted" else {}), v
        assert v["V5 T1 DGM"]["W"] == ("adds" if w == "planted" else "no different") and v["V5 FLAIR DGM"]["W"] == "no different"
        if w == "planted":
            r = rep["sets"]["T1 pf"]["reads"]
            assert r["O"]["MTL"] < 0.02 < 0.035 < r["W"]["MTL"] < 0.06, r
        say(f"fine, {w} world: " + "; ".join(f"{k} {x['outcome']} ({x['W']})" for k, x in v.items()) + f" ({rep['seconds']} s)")
        if w == "null":
            base = reports / w / "score.json"
            expect_stop("fine", out, opts(stopped(out)), "stage 247's score.json is a stopped report")
            expect_stop("fine", out, opts(edited(out, base, "offsets.json", lambda r: r.update(offsets=[0, 0, 0]))), "G1: the banks' offsets")
            expect_stop("fine", out, opts(bank1="bank1_reordered"), "do not hold the same subjects")
            expect_stop("fine", out, opts(edited(out, base, "word.json", lambda r: r["calls"]["FLAIR"].update(MTL="adds"))),
                        "G1: O does not give the published verdict (V5 FLAIR MTL")
    say("fine: each gate stops the job and leaves no reads")


def test_nets(out):
    import test_score252 as T252

    T252.JOBS = JOBS
    out.mkdir(parents=True)
    win = T252.build(out, True)
    net = T252.with_stored_statistics(T252.seeded("anatomix", 0), list(T252.SC.windows(
        out / "bank1" / "val_t1.npy", "anatomix", win.start1, win.size1))[:40])
    T252.export(out / "nets", T252.stand_ins(net))
    say("nets: stage 252's planted world built")
    then = T252.finished(out, "planted")
    assert then["verdict"] == "mae reads DGM better", then["verdict"]
    (out / "score.json").rename(out / "stage252_score.json")
    say(f"nets: score252.py: {then['verdict']}")
    res = run("nets257.py", out / "components", "--bank", out / "bank2", "--bank1", out / "bank1", "--parcels",
              out / "parcels212.npz", "--nets", out / "nets", "--cached252", out / "stage252_score.json", "--jobs", JOBS)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    print(res.stdout, end="", flush=True)
    meta = json.loads((out / "components" / "components257.json").read_text())
    assert len(meta["files"]) == 16 and "stand0" not in json.dumps(meta), list(meta["files"])

    def opts(components="components", c252="stage252_score.json"):
        return ["--bank", out / "bank2", "--work", out / "work", "--parcels", out / "parcels212.npz", "--components",
                out / components, "--cached252", out / c252, "--jobs", JOBS, "--subjects-from-bank"]

    rep = finished("nets", out, opts(), subjects=1019)
    every = rep["g1"]["every read, levels and averages too (described)"]
    assert rep["g1"]["reads"] == 18 and rep["g1"]["max_diff"] < 1e-4 and every["max_diff"] < 1e-4, rep["g1"]
    v = rep["verdicts"]
    assert len(v) == 6 and v["V6 mae DGM"]["published"] == "better" and {x["outcome"] for x in v.values()} == {"stands"}, v
    say(f"nets, end to end: stage 252's reads from the saved components within {rep['g1']['max_diff']:.1e} (every level "
        f"and average {every['max_diff']:.1e}); " + "; ".join(f"{k} {x['outcome']}" for k, x in v.items()))

    def other(name, change):
        shutil.copytree(out / "components", out / name, copy_function=os.link)
        (out / name / "components257.json").unlink()
        m = json.loads(json.dumps(meta))
        change(m, out / name)
        (out / name / "components257.json").write_text(json.dumps(m))
        return name

    def moved_file(m, folder):
        x = np.load(folder / "mae_4mm.npy")
        x[0, 0, 0] += 1
        (folder / "mae_4mm.npy").unlink()
        np.save(folder / "mae_4mm.npy", x)

    expect_stop("nets", out, opts(other("c_unfinished", lambda m, f: m.pop("done"))), "G4: the network job stopped or did not finish")
    expect_stop("nets", out, opts(other("c_people", lambda m, f: m.update(ids_sha256="0"))), "G4: the components are for other people")
    expect_stop("nets", out, opts(other("c_file", moved_file)), "G4: mae_4mm.npy is not the file")
    f = edited(out, out / "stage252_score.json", "moved.json", lambda r: r["reads"]["simclr"].update(MTL=r["reads"]["simclr"]["MTL"] + 0.003))
    expect_stop("nets", out, opts(c252=f.name), "G1: O does not reproduce the published reads (simclr MTL")
    say("nets: each gate stops the job and leaves no reads")


def main(argv):
    part, paths = argv[0], [Path(x).resolve() for x in argv[1:]]
    if part == "basics":
        test_words()
        test_reader()
        test_a5(*test_ties())
    elif part == "worlds":
        test_g2_g3()
        test_a5_gate()
        test_worlds()
    else:
        if paths[0].exists():
            shutil.rmtree(paths[0])
        {"codes": test_codes, "fine": test_fine, "nets": test_nets}[part](*paths)
    say(f"TEST257 {part} PASSES with " + ", ".join(f"{f} {SC.sha256(HERE / f)[:12]}" for f in CODE))


if __name__ == "__main__":
    main(sys.argv[1:] or ["help"])
