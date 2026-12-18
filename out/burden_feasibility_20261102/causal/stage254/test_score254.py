"""Stage 254's scorer on stand-ins (no ADNI data, no torch). The reader itself is tested in test_core254.py.

1. The verdicts: the rules' words and thresholds for R254a, R254b and the pyramid overall.
2. Targets: own parts and training targets are core235's with every column outside the group as the base; `back` is
   core235.corrected_reads' last step.
3. A planted world at n = 1,014 (four boxes, each with its chain), through the scorer's own analyse: MTL only in the
   middle parcels is read by P alone and R254b says "the middle scales add"; DGM only in the whole brain's later
   components is read by Y alone and P - X does not pass; VENT's left measures in box 0 and right in box 1: a box per
   measure (B) reads both, one box per group (BG) does not.
4. A null world at n = 1,014: the same targets in two boxes, noise in every other block: P is within .005 of X.
5. G3 and G4 bite: a moved reader, a feature that is not finite, a missing block.
6. End to end, run as a script, on stage 235's stand-in world with stage 234's report on it (n = 109; blocks of 16
   because it has 77 training subjects): G1, G2 and G3 pass; every part is in the report; each comparison's gain is its
   reads' difference; no ID-like string; the rules print.
7. G1 and G2 bite end to end, and leave no reads or verdict: a moved stage 234 read, a changed pyramid, a moved stage
   235 read; noise in place of the new bank's FLAIR passes T1 and stops at FLAIR (the stand-in's FLAIR is minus its T1,
   which the reader cannot tell from T1). So do stopped reports, a report without its reads, another subject count, a
   reordered bank and a block width outside the test.

    python test_score254.py OUT_DIR WORLD_DIR [--quick]     (--quick: parts 1, 2, 5 and the cheap half of 7)
WORLD_DIR: stage 241's stand-in world (bank, bank_same, bank_reordered, work, parcels212.npz, stage235_score.json) with
stage 234's test report on it as stage234_score.json and its noise-FLAIR bank as bank_noise.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE.parent / f"stage{k}") for k in (235, 234, 227, 223, 218, 214, 213, 212, 197, 179, 156, 90)] \
    + [str(HERE.parent.parent), str(HERE.parent.parent.parent.parent)]
import core235 as K  # noqa: E402
import core254 as C  # noqa: E402
import region_adni as R  # noqa: E402
import score254 as SC  # noqa: E402

T0 = time.time()
JOBS = int(os.environ.get("TEST_JOBS", "6"))
BOXES = ["b0", "b1", "b2", "b3"]


def say(text):
    print(f"{text} ({time.time() - T0:.0f} s)", flush=True)


def test_verdicts():
    up, small, down = (0.03, 0.01, 0.05), (0.01, -0.01, 0.019), (-0.03, -0.05, -0.01)
    wide, crossing = (0.01, -0.01, 0.03), (0.03, -0.001, 0.06)
    assert [SC.r254a(d) for d in (up, small, down, wide, crossing)] == \
        ["understates", "reads as much", "the repair costs", "unresolved", "unresolved"]
    assert SC.r254a((0.015, 0.005, 0.019)) == "reads as much" and SC.r254a((-0.01, -0.02, -0.001)) == "reads as much"

    def one(px, py):
        comp = {"B-O": {g: small for g in SC.RULE_GROUPS}, "P-X": {g: px for g in SC.RULE_GROUPS},
                "P-Y": {g: py for g in SC.RULE_GROUPS}}
        return SC.verdicts(comp)

    assert one(up, up)["R254b"]["MTL"] == "the middle scales add" and one(up, up)["pyramid"] == "reopened"
    assert one(up, crossing)["R254b"]["DGM"] == "more of the brain, not scale" and one(up, crossing)["pyramid"] == "closed"
    assert one(small, up)["R254b"]["VENT"] == "no gain of m" and one(small, up)["pyramid"] == "closed"
    assert one(wide, up)["R254b"]["MTL"] == "unresolved" and one(wide, up)["pyramid"] == "not settled"
    assert SC.pyramid_verdict(["no gain of m", "unresolved", "the middle scales add"]) == "reopened"
    assert SC.pyramid_verdict(["no gain of m", "more of the brain, not scale", "unresolved"]) == "not settled"
    say("verdicts: the rules' words and thresholds")


def test_targets():
    rng = np.random.default_rng(254)
    n, groups, keys = 160, R.column_groups(), SC.measure_keys()
    assert len(keys) == 37 and {g: len(groups[g]) for g in SC.READ_GROUPS} == {"MTL": 12, "DGM": 8, "VENT": 6, "THICK": 4, "WMH": 1}
    z = rng.standard_normal((n, 3)) @ rng.standard_normal((3, 37)) + rng.standard_normal((n, 37))
    splits = K.outer_splits(n)
    tg = SC.Targets(z, groups, splits)
    feats = rng.standard_normal((n, 64)) + z[:, :1]
    for g in SC.READ_GROUPS:
        others = [j for j in range(37) if j not in groups[g]]
        ms = tg.ms[("own", g)]
        u, h = K.base_oof(z[:, others], z[:, groups[g]], splits), K.honest_targets(z[:, others], z[:, groups[g]], splits)
        assert np.array_equal(tg.u[:, ms], u) and all(np.array_equal(tg.honest[f][:, ms], h[f]) for f in range(len(splits)))
        assert [tg.keys[j] for j in ms] == [keys[j] for j in groups[g]]
        assert np.allclose(tg.u[:, tg.ms[("raw", g)]], K.standardized_cols(z[:, groups[g]]))
    p, _ = K.reads_folds(feats, tg.centred, splits)
    q, _ = K.corrected_reads(feats, tg.honest, tg.u, splits)
    assert np.allclose(tg.back(p), q, atol=1e-12)
    say("targets: core235's own parts and training targets, every column outside the group as the base; raw beside them")


def world(n, seed, planted):
    """A 37-column table whose own latents are independent, and four boxes with their chains (64-component blocks)."""
    rng = np.random.default_rng([254, seed])
    groups = R.column_groups()
    lat = {g: rng.standard_normal((n, 2)) for g in ("MTL", "DGM", "VENT")}
    z = rng.standard_normal((n, 37))
    for g, x in lat.items():
        for i, j in enumerate(groups[g]):
            z[:, j] = 0.75 * x[:, i % 2] + 0.66 * z[:, j]

    def block(*held):
        f = rng.standard_normal((n, 64))
        for x in held:
            f = f + 0.6 * x @ rng.standard_normal((x.shape[1], 64))
        return f

    whole = [block() for _ in range(4)]
    if planted:
        whole[2] = block(lat["DGM"])
        held = {"b0": [lat["VENT"][:, :1]], "b1": [lat["VENT"][:, 1:]], "b2": [], "b3": []}
        middle = {c: [block(lat["MTL"]) if k == 1 and c in ("b0", "b2") else block() for k in range(3)] for c in BOXES}
    else:
        held = {"b0": list(lat.values()), "b1": list(lat.values()), "b2": [], "b3": []}
        middle = {c: [block() for _ in range(3)] for c in BOXES}
    return z, groups, [(c, "feats", (block(*held[c]), np.hstack(whole), middle[c])) for c in BOXES]


def test_worlds():
    for name, planted in (("planted", True), ("null", False)):
        z, groups, tasks = world(1014, 1, planted)
        tg = SC.Targets(z, groups, K.outer_splits(len(z)), JOBS)
        part = SC.analyse(tasks, tg, JOBS, same_boxes=BOXES, note=lambda t: None)
        r, comp = {f: v["own"] for f, v in part["reads"].items()}, part["comparisons"]["own"]
        v = SC.verdicts(comp)
        say(f"{name} world: " + "; ".join(f"{g} " + " ".join(f"{f} {r[f][g]:.3f}" for f in SC.FAMILIES) for g in SC.RULE_GROUPS))
        say(f"   {v['reading']}; P-X " + ", ".join(f"{g} {SC.fmt(comp['P-X'][g])}" for g in SC.RULE_GROUPS))
        if planted:
            assert r["P"]["MTL"] > 0.15 and max(r["X"]["MTL"], r["Y"]["MTL"]) < 0.02, r
            assert v["R254b"]["MTL"] == "the middle scales add" and v["pyramid"] == "reopened", v
            assert r["Y"]["DGM"] > 0.15 and max(r["X"]["DGM"], r["P"]["DGM"]) < 0.02, r
            assert v["R254b"]["DGM"] == "no gain of m", v
            each = part["measures (own parts, described)"]
            side = [[each[f][tg.keys[j]]["read"] for j in tg.ms[("own", "VENT")]] for f in ("B", "BG", "O")]
            assert min(side[0]) > 0.1 and np.mean(side[1]) < 0.7 * np.mean(side[0]), side
            assert np.mean(side[2]) < 0.7 * np.mean(side[0]), side
            say("   VENT per measure: B " + " ".join(f"{x:.2f}" for x in side[0]) + " | BG " +
                " ".join(f"{x:.2f}" for x in side[1]))
        else:
            gaps = [r["P"][g] - r["X"][g] for g in SC.RULE_GROUPS]
            assert max(abs(x) for x in gaps) <= 0.005, gaps
            assert set(v["R254b"].values()) == {"no gain of m"} and v["pyramid"] == "closed", v
    say("worlds: the planted world calls what was planted; with noise in the extra blocks P is within .005 of X")


def test_g3_g4_bite():
    z, groups, tasks = world(120, 2, True)
    tg = SC.Targets(z, groups, K.outer_splits(len(z)))

    def expect(tasks, words):
        try:
            SC.analyse(tasks, tg, 1, same_boxes=BOXES[:1], note=lambda t: None)
        except ValueError as e:
            assert words in str(e), e
        else:
            raise AssertionError(words)

    name, kind, (f, whole, middle) = tasks[0]
    bad = middle[1].copy()
    bad[3, 5] = np.nan
    expect([(name, kind, (f, whole, [middle[0], bad, middle[2]]))], "G4: b0 not finite")
    expect([(name, kind, (f, whole, middle[:2]))], "G4: b0 its blocks are")
    expect([(name, kind, (f, whole[:, :200], middle))], "G4: b0 its blocks are")
    real = C.read_chain

    def moved(*a, **kw):
        out = real(*a, **kw)
        out["B"]["pred"] = out["B"]["pred"] + 1e-4
        return out

    C.read_chain = moved
    try:
        expect(tasks[:1], "G3: N held to O's settings is not O")
    finally:
        C.read_chain = real
    say("G3 and G4 bite: a moved reader, a value that is not finite, a missing middle block, a short whole brain")


def args(world_dir, out, name, new="bank_same", c235="stage235_score.json", c234="stage234_score.json", block="16"):
    return [str(out / name), "--old-bank", str(world_dir / "bank"), "--new-bank", str(world_dir / new), "--work",
            str(world_dir / "work"), "--parcels", str(world_dir / "parcels212.npz"),
            "--cached235", str(world_dir / c235), "--cached234", str(world_dir / c234),
            "--jobs", str(JOBS), "--subjects-from-bank", "--block", block]


def expect_stop(world_dir, out, name, words, drop=(), **kw):
    (out / name).unlink(missing_ok=True)
    try:
        SC.main([x for x in args(world_dir, out, name, **kw) if x not in drop])
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    rep = json.loads((out / name).read_text())
    assert words in rep["stopped"] and not {"rules", "T1", "FLAIR"} & set(rep), (words, list(rep))


def edited(world_dir, out, src, dst, fn):
    d = json.loads((world_dir / src).read_text())
    fn(d)
    (out / dst).write_text(json.dumps(d))
    return str(out / dst)  # an absolute path replaces WORLD_DIR in args()


def test_cheap_stops(world_dir, out):
    s5, s4 = "stage235_score.json", "stage234_score.json"
    (out / "stopped.json").write_text(json.dumps({"stopped": "a check"}))
    expect_stop(world_dir, out, "bad1.json", "stage 235's score.json is a stopped report", c235=str(out / "stopped.json"))
    expect_stop(world_dir, out, "bad2.json", "stage 234's score.json is a stopped report", c234=str(out / "stopped.json"))
    f = edited(world_dir, out, s5, "no_pass_b.json", lambda d: d["reads"]["corrected"].pop("pass_b"))
    expect_stop(world_dir, out, "bad3.json", "lacks its reads", c235=f)
    f = edited(world_dir, out, s4, "count.json", lambda d: d.update(subjects=108))
    expect_stop(world_dir, out, "bad4.json", "109 matched subjects, stages 234 and 235 read [108, 109]", c234=f)
    expect_stop(world_dir, out, "bad5.json", "minus the dropped, in order", new="bank_reordered")
    expect_stop(world_dir, out, "bad6.json", "--block is for the stand-in test only", drop=("--subjects-from-bank",))
    f = edited(world_dir, out, s4, "pyramid.json", lambda d: d["pyramid"]["levels"]["L16"]["boxes"].__setitem__(0, -1))
    expect_stop(world_dir, out, "bad7.json", "G2: the pyramid is not stage 234's", c234=f)
    say("cheap checks bite: stopped reports, no reads, another subject count, a reordered bank, --block, the pyramid")

    def move(d):
        d["families"]["T1"]["P"]["unique"]["DGM"]["read"] += 0.01

    f = edited(world_dir, out, s4, "moved234.json", move)
    expect_stop(world_dir, out, "bad8.json", "G2: stage 234's reads are not reproduced", c234=f)
    say("G2 bites: a stage 234 read moved by .01")


def test_end_to_end(world_dir, out):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    (out / "score.json").unlink(missing_ok=True)
    run = subprocess.run([sys.executable, str(HERE / "score254.py")] + args(world_dir, out, "score.json"), env=env,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    print(run.stdout, end="")
    run = subprocess.run([sys.executable, str(HERE / "score254.py"), "rules", str(out / "score.json"), "--summary",
                          str(out / "rules.txt")], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep and rep["subjects"] == 109 and rep["block"] == 16
    assert rep["g2"]["reads"] == 12 and rep["g2"]["max_diff"] < 1e-9, rep["g2"]
    assert [v["parcels"] for v in rep["pyramid"]["levels"].values()] == [64, 16, 4]
    for s, _ in SC.SOURCES:
        part = rep[s]
        assert rep["g1"][s]["max_diff"] < 1e-9 and part["boxes"] == 256, rep["g1"]
        assert part["same_as_O"]["boxes"] == list(SC.SAME_BOXES) and part["same_as_O"]["max_diff"] < 1e-6, part["same_as_O"]
        assert set(part["reads"]) == set(part["settings"]) == set(SC.FAMILIES)
        for k in SC.KINDS:
            for pair, per in part["comparisons"][k].items():
                x, y = pair.split("-")
                for g in SC.READ_GROUPS:
                    assert abs(per[g][0] - (part["reads"][x][k][g] - part["reads"][y][k][g])) < 1e-12 and per[g][1] <= per[g][2]
        for f, per in part["measures (own parts, described)"].items():
            assert len(per) == 31 and all(len(v["boxes"]) == 5 and v["left"] + v["right"] <= 5 for v in per.values())
            for g, cols in (("MTL", range(12)), ("DGM", range(12, 20))):
                if f in ("O", "BG"):  # one box per group and fold
                    picks = [list(per.values())[j]["boxes"] for j in cols]
                    assert all(p == picks[0] for p in picks), (f, g)
        s0 = part["settings"]
        assert s0["O"]["extra blocks used"] == s0["B"]["extra blocks used"] == s0["X"]["extra blocks used"] == 0
        assert s0["B"]["mean weights (box, whole, extra)"] == [1, 0, 0] and s0["P"]["extra blocks used"] > 0
    assert rep["rules"] == SC.verdicts(rep["T1"]["comparisons"]["own"])
    assert "_S_" not in json.dumps(rep)
    text = (out / "rules.txt").read_text()
    assert "READING: R254a" in text and "rule R254b VENT" in text and "N's own grid" in text
    say(f"end to end, as a script: G1 {rep['g1']['T1']['max_diff']:.1e}, G2 {rep['g2']['max_diff']:.1e}, G3 "
        f"{rep['T1']['same_as_O']['max_diff']:.1e}; {rep['seconds']:.0f} s; {rep['rules']['reading']} (stand-in, n = 109)")


def test_g1_bites(world_dir, out):
    def move(d):
        d["reads"]["corrected"]["pass_b"]["T1"]["MTL"] += 0.01

    f = edited(world_dir, out, "stage235_score.json", "moved235.json", move)
    expect_stop(world_dir, out, "bad9.json", "G1: O does not reproduce stage 235's reads", c235=f)
    say("G1 bites on T1: a stage 235 read moved by .01; the stopped report holds no reads")
    expect_stop(world_dir, out, "bad10.json", "G1: O does not reproduce stage 235's reads", new="bank_noise")
    rep = json.loads((out / "bad10.json").read_text())
    assert rep["g1"]["T1"]["max_diff"] < 1e-9 and "FLAIR" in rep["stopped"], rep["g1"]
    say("G1 bites on FLAIR: with noise for FLAIR, T1 still reproduces stage 235 and the job stops at FLAIR")


if __name__ == "__main__":
    out, world_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert os.environ.get(k) == "1", f"run single-threaded: {k}=1"
    test_verdicts()
    test_targets()
    test_g3_g4_bite()
    test_cheap_stops(world_dir, out)
    if "--quick" in sys.argv[3:]:
        print("quick parts pass")
        sys.exit(0)
    test_worlds()
    test_end_to_end(world_dir, out)
    test_g1_bites(world_dir, out)
    print("TEST SCORE254 PASSES")
