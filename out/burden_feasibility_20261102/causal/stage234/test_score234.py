"""Stage 234's scorer on stand-ins (stage 230's stand-in chain; no ADNI data, no torch).

1. The verdicts: R234a adds, costs or no different (amendment A1); R234b the middle scales add, the whole brain
   carries it, or unresolved, and not read unless R234a adds; whether a gain of m is excluded is described.
2. The pyramid: four separate cubes split into 256 grid boxes come back as the four top parcels; every level has all
   its parcels, nests exactly in the next, is numbered by first box and is the same when rebuilt.
3. pcs: equal to region_adni.pcs at 64 components; at more components its first 64 are the same.
4. The arms' wiring: with the target only in the "whole brain" features, X and P read it and W does not; the widths
   are the ones passed in.
5. End to end on stage 223's stand-in world with stage 227's report (FLAIR unchanged between the banks), at stand-in
   widths (arms 32: W 32; X 16 + 16; P 16 + 4 x 4): B reproduces stage 227 exactly; every arm and level is read for T1
   and FLAIR; the widths are the rules'; the arms differ; each comparison's gain is its reads' difference; no ID-like
   string; the rules print.
6. Noise in place of the new bank's FLAIR (stage 227's report remade on it, as stage 227's own test does): every T1
   read and comparison equals the unchanged run's exactly, and the FLAIR reads move. The stand-in's FLAIR is exactly
   minus its T1, and the readout does not see a sign flip, so without this the two sources read alike.
7. The checks bite: no margin, unmatched widths, a moved stage 227 read and a reordered new bank each stop the job.

    python test_score234.py OUT_DIR [--reuse]   (--reuse: the stand-in world already built in OUT_DIR by this test)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage227"), str(HERE.parent / "stage223"), str(HERE.parent / "stage218"),
                str(HERE.parent / "stage216"), str(HERE.parent / "stage214"), str(HERE.parent / "stage213"),
                str(HERE.parent / "stage212"), str(HERE.parent / "stage197")]
import score213 as S3  # noqa: E402
import score223 as SC3  # noqa: E402
import score227 as SC7  # noqa: E402
import score234 as SC  # noqa: E402
import test_score223 as T3  # noqa: E402
import test_score227 as T7  # noqa: E402

STAND_IN = {"BOX": 16, "WHOLE": 16, "ANCESTOR": 4, "WIDE": 32}  # the stand-in bank has 77 training subjects


def comp(gain, lo, hi):
    return {"gain": gain, "interval": [lo, hi]}


def test_verdicts():
    m = 0.03
    up, flat, down = comp(0.05, 0.02, 0.08), comp(0.0, -0.01, 0.01), comp(-0.05, -0.08, -0.02)
    wide, big_but_crossing = comp(0.02, -0.02, 0.06), comp(0.04, -0.001, 0.08)

    def build(pw, px, xw):
        return {"P-W": {"MTL": pw, "DGM": pw}, "P-X": {"MTL": px, "DGM": px}, "X-W": {"MTL": xw, "DGM": xw}}

    def one(pw, px, xw):
        return SC.verdicts(build(pw, px, xw), m)["rules"]["DGM"]

    v = one(up, up, flat)
    assert (v["R234a"], v["R234b"]) == ("adds", "the middle scales add"), v
    v = one(up, flat, up)
    assert (v["R234a"], v["R234b"]) == ("adds", "the whole brain carries it"), v
    v = one(up, down, up)  # X beats P: P - X does not gain, so the whole brain carries it
    assert (v["R234a"], v["R234b"]) == ("adds", "the whole brain carries it"), v
    v = one(up, flat, flat)
    assert (v["R234a"], v["R234b"]) == ("adds", "unresolved"), v
    v = one(flat, up, up)
    assert (v["R234a"], v["R234b"]) == ("no different", "not read"), v
    assert v["gain_of_m_excluded (described)"] is True
    v = one(wide, flat, flat)
    assert v["R234a"] == "no different" and v["gain_of_m_excluded (described)"] is False, v
    assert one(big_but_crossing, up, up)["R234a"] == "no different"
    assert one(down, flat, flat)["R234a"] == "costs"
    assert "R234b" not in SC.verdicts(build(flat, up, up), m)["verdict"]
    print("verdicts: R234a adds / costs / no different; R234b middle scales / whole brain / unresolved, read only "
          "where R234a adds; the excluded-gain line is described")


def test_pyramid():
    import region_adni as R

    domain = np.zeros((40, 40, 40), bool)
    cubes = np.full(domain.shape, -1, np.int64)
    for c, (x0, y0) in enumerate(((2, 2), (2, 22), (22, 2), (22, 22))):
        domain[x0:x0 + 14, y0:y0 + 14, 13:27] = True
        cubes[x0:x0 + 14, y0:y0 + 14, 13:27] = c
    labels = R.geometric(domain, 256)
    values, lv = SC.pyramid(labels, domain)
    assert list(values) == list(range(256))
    box_cube = np.array([np.unique(cubes[labels == v]) for v in values], dtype=object)
    assert all(len(x) == 1 for x in box_cube), "a grid box spans two cubes (the toy's precondition)"
    box_cube = np.array([x[0] for x in box_cube])
    for k in SC.LEVELS:
        assert sorted(set(lv[k])) == list(range(k)), k
        first = [int(np.flatnonzero(lv[k] == p)[0]) for p in range(k)]
        assert first == sorted(first), f"level {k} is not numbered by first box"
    for fine, coarse in zip(SC.LEVELS, SC.LEVELS[1:]):
        assert all(len(set(lv[coarse][lv[fine] == p])) == 1 for p in range(fine)), f"{fine} does not nest in {coarse}"
    assert all(len(set(box_cube[lv[4] == p])) == 1 for p in range(4)) and len(set(lv[4])) == 4
    assert all(len(set(lv[4][box_cube == c])) == 1 for c in range(4)), "a cube is split at the top level"
    _, again = SC.pyramid(labels, domain)
    assert all(np.array_equal(lv[k], again[k]) for k in SC.LEVELS)
    d = SC.describe(lv, np.searchsorted(values, labels[domain]), domain)
    assert d["L4"]["parcels_in_more_than_one_piece"] == 0 and d["L4"]["voxels"][0] == d["L4"]["voxels"][2] == 14 ** 3
    print(f"pyramid: four cubes come back as the four top parcels; levels nest, are complete, numbered by first box "
          f"and rebuild the same (boxes per 64-parcel {d['L64']['boxes']})")


def test_pcs():
    import region_adni as R

    rng = np.random.default_rng(1)
    tr, rows = rng.standard_normal((90, 300)).astype(np.float32), rng.standard_normal((40, 300)).astype(np.float32)
    a = SC.pcs(tr, rows, 64)
    assert R.COMPONENTS == 64 and np.array_equal(a, R.pcs(tr, rows))
    wide = SC.pcs(tr, rows, 80)
    assert wide.shape == (40, 80) and np.allclose(wide[:, :64], a, atol=1e-6 * np.abs(a).max())
    print("pcs: region_adni.pcs exactly at 64; the first 64 of 80 the same")


def test_arms_wiring():
    import crop_gate as G
    import score212 as SC2

    rng = np.random.default_rng(234)
    n = 300
    lat = rng.standard_normal((n, 2))
    targets = lat + 0.3 * rng.standard_normal((n, 2))
    box_train, box_rows = rng.standard_normal((200, 50)), rng.standard_normal((n, 50))
    whole = lat @ rng.standard_normal((2, 16)) + 0.3 * rng.standard_normal((n, 16))
    ancestors = [rng.standard_normal((n, 4)) for _ in range(3)] + [whole[:, :4]]
    r = SC.read_box("box", box_train, box_rows, targets, whole, ancestors, {"B": 8, "W": 32, "box": 16})
    assert r["widths"] == {"B": 8, "W": 32, "X": 32, "P": 32}, r["widths"]
    t = np.column_stack([G.standardized(targets[:, j].reshape(-1, 1))[:, 0] for j in range(2)])
    read = {arm: np.mean([SC2.r2(t[:, j], r[arm][:, j]) for j in range(2)]) for arm in ("W", "X", "P")}
    assert read["X"] > 0.5 and read["P"] > 0.3 and read["W"] < 0.1, read
    print("arms: the whole-brain features reach X and P, not W (" +
          ", ".join(f"{k} {v:.2f}" for k, v in read.items()) + "); widths as passed")


def args(out, work, name, new, cached227="stage227_score.json"):
    return [str(out / name), "--old-bank", str(out / "bank"), "--new-bank", str(new), "--work", str(work),
            "--parcels", str(out / "parcels212.npz"), "--cached227", str(out / cached227), "--jobs", T3.JOBS,
            "--subjects-from-bank"]


def expect_stop(out, work, name, words, new, **kw):
    try:
        SC.main(args(out, work, name, new, **kw))
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    assert words in json.loads((out / name).read_text())["stopped"]


def test_end_to_end(out, work, new):
    SC.main(args(out, work, "score.json", new))
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    assert rep["B_check"]["max_diff"] < 1e-9, rep["B_check"]
    assert rep["pyramid"]["boxes"] == 256 and [v["parcels"] for v in rep["pyramid"]["levels"].values()] == [64, 16, 4]
    w = STAND_IN["WIDE"]
    assert rep["arm_widths"] == {s: [{"B": 64, "P": w, "W": w, "X": w}] for s in ("T1", "FLAIR")}, rep["arm_widths"]
    fam, lvl = rep["families"], rep["levels (described)"]
    for source in ("T1", "FLAIR"):
        assert set(fam[source]) == {"B", "W", "X", "P"} and set(lvl[source]) == {"L64", "L16", "L4", "L1"}
        for tag in fam[source]:
            assert all(len(fam[source][tag][k][g]["picks"]) == 5 for k in S3.KINDS for g in S3.READ_GROUPS)
        assert all(p == "L1_00" for p in lvl[source]["L1"]["unique"]["MTL"]["picks"])
    reads = {tag: [fam["T1"][tag][k][g]["read"] for k in S3.KINDS for g in S3.READ_GROUPS] for tag in fam["T1"]}
    assert reads["W"] != reads["X"] != reads["P"] != reads["W"], "two arms read exactly alike"
    comp = rep["comparisons"]
    for source in ("T1", "FLAIR"):
        for kind in S3.KINDS:
            assert set(comp[source][kind]) == {"P-W", "P-X", "X-W", "W-B", "X-B", "P-B"}
            for pair, per in comp[source][kind].items():
                x, y = pair.split("-")
                for g in S3.READ_GROUPS:
                    gap = fam[source][x][kind][g]["read"] - fam[source][y][kind][g]["read"]
                    assert abs(per[g]["gain"] - gap) < 1e-12, (source, kind, pair, g)
                    assert per[g]["interval"][0] <= per[g]["interval"][1]
    assert set(rep["rules"]["rules"]) == set(S3.RULE_GROUPS)
    assert "_S_" not in json.dumps(rep)
    assert "rules:" in (out / "rules.txt").read_text()
    print(f"end to end: B exact; every arm and level read; widths {rep['arm_widths']['T1'][0]}; gains are the reads' "
          f"differences; {rep['rules']['verdict']} (stand-in, n = {rep['subjects']})")


def test_noise_flair(out, work):
    noise = T7.new_bank(out, "bank_noise", T7.drop_of(out), flair="noise")
    SC7.main(T7.args(out, work, "stage227_noise.json", noise))
    assert "stopped" not in json.loads((out / "stage227_noise.json").read_text())
    SC.main(args(out, work, "score_noise.json", noise, cached227="stage227_noise.json"))
    a, b = (json.loads((out / f).read_text()) for f in ("score.json", "score_noise.json"))
    assert "stopped" not in b, b.get("stopped")
    for key in ("families", "levels (described)"):
        assert a[key]["T1"] == b[key]["T1"], f"{key}: the T1 reads moved when only FLAIR changed"
        assert a[key]["FLAIR"] != b[key]["FLAIR"], f"{key}: the FLAIR reads did not move with noise for FLAIR"
    assert a["comparisons"]["T1"] == b["comparisons"]["T1"] and a["rules"] == b["rules"]
    assert a["comparisons"]["FLAIR"] != b["comparisons"]["FLAIR"]
    print("noise FLAIR: every T1 read, comparison and verdict equals the unchanged run's exactly; the FLAIR reads move")


def test_checks_bite(out, work, new):
    keep = SC.MARGIN
    SC.MARGIN = None
    expect_stop(out, work, "badmargin.json", "margin has not been set", new)
    SC.MARGIN = keep
    SC.WIDE += 1
    expect_stop(out, work, "badwidth.json", "widths are not matched", new)
    SC.WIDE -= 1
    T3.moved(out, "stage227_score.json", "moved227.json", ["families", "FLAIR", "unique", "DGM", "read"])
    expect_stop(out, work, "bad227.json", "does not reproduce stage 227", new, cached227="moved227.json")
    rev = T7.new_bank(out, "bank_reordered", T7.drop_of(out), reorder=True)
    expect_stop(out, work, "badorder.json", "minus the dropped, in order", rev)
    print("checks bite: no margin, unmatched widths, a moved stage 227 read and a reordered new bank each stop the job")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    T3.JOBS = os.environ.get("TEST_JOBS", T3.JOBS)
    test_verdicts()
    test_pyramid()
    test_pcs()
    test_arms_wiring()
    if "--reuse" in sys.argv[2:]:
        work, new = out / "work", out / "bank_same"
        assert work.is_dir() and new.is_dir(), "no stand-in world to reuse"
        print("reusing the stand-in world in OUT_DIR")
    else:
        bank, work = T3.build(out)
        SC3.FLAIR_VENT_RAW_CHECK = -1.0
        SC3.main(T3.args(out, work, "stage223_score.json"))
        new = T7.new_bank(out, "bank_same", T7.drop_of(out))
        SC7.main(T7.args(out, work, "stage227_score.json", new))
    assert "stopped" not in json.loads((out / "stage227_score.json").read_text())
    SC.MARGIN = 0.03  # the stand-in's; the real one comes from noise234.py
    for name, value in STAND_IN.items():
        setattr(SC, name, value)
    test_end_to_end(out, work, new)
    test_noise_flair(out, work)
    test_checks_bite(out, work, new)
    print("TEST SCORE234 PASSES")
