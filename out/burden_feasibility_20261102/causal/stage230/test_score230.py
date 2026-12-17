"""Stage 230's scorer on stand-ins (stage 223's stand-in world; no ADNI data, no torch).

1. The verdicts: reader-limited (an arm raises FLAIR and closes the gap), reader helps both scans, scan-limited (every
   arm's FLAIR gain excluded at the margin) and unresolved.
2. End to end with the FLAIR unchanged between the banks (a stage 227 report made by score227 on the same stand-ins):
   B reproduces stage 227 exactly; every arm is read for T1 and FLAIR; C, A and G differ from B; M picks 4 boxes in
   every fold; 512 boxes; the per-measure and per-box alignment changes are exactly 0 (the FLAIR did not change); no
   ID-like string; the rules print.
3. The checks bite: no margin, a moved stage 227 read and a reordered new bank each stop the job.

    python test_score230.py OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage227"), str(HERE.parent / "stage223"), str(HERE.parent / "stage218"),
                str(HERE.parent / "stage216"), str(HERE.parent / "stage214"), str(HERE.parent / "stage213"),
                str(HERE.parent / "stage212"), str(HERE.parent / "stage197")]
import score213 as S3  # noqa: E402
import score223 as SC3  # noqa: E402
import score227 as SC7  # noqa: E402
import score230 as SC  # noqa: E402
import test_score223 as T3  # noqa: E402
import test_score227 as T7  # noqa: E402


def comp(gain, lo, hi):
    return {"gain": gain, "interval": [lo, hi]}


def test_verdicts():
    m = 0.03
    up, flat, down, wide = comp(0.05, 0.02, 0.08), comp(0.0, -0.01, 0.01), comp(-0.05, -0.08, -0.02), \
        comp(0.01, -0.02, 0.04)

    def build(a_arms, b_arms):
        return {"R230a": {arm: {"MTL": a_arms[i], "DGM": a_arms[i]} for i, arm in enumerate(SC.ARMS)},
                "R230b": {arm: {"MTL": b_arms[i], "DGM": b_arms[i]} for i, arm in enumerate(SC.ARMS)}}

    v = SC.verdicts(build([flat, up, flat, flat], [flat, down, flat, flat]), m)
    assert v["rules"]["DGM"]["verdict"] == "reader-limited", v
    v = SC.verdicts(build([up, flat, flat, flat], [flat, flat, flat, flat]), m)
    assert v["rules"]["DGM"]["verdict"] == "reader helps both scans", v
    v = SC.verdicts(build([flat, flat, down, flat], [flat, flat, flat, flat]), m)
    assert v["rules"]["DGM"]["verdict"] == "scan-limited", v
    v = SC.verdicts(build([flat, wide, flat, flat], [flat, flat, flat, flat]), m)
    assert v["rules"]["DGM"]["verdict"] == "unresolved", v
    # an arm that closes the gap without raising FLAIR (T1 falls) is not reader-limited
    v = SC.verdicts(build([flat, flat, flat, flat], [down, flat, flat, flat]), m)
    assert v["rules"]["DGM"]["verdict"] == "scan-limited", v
    print("verdicts: reader-limited, reader helps both scans, scan-limited and unresolved as the rules define them")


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
    assert rep["boxes"] == {"GEO256": 256, "GEO512": 512}, rep["boxes"]
    fam = rep["families"]
    for source in ("T1", "FLAIR"):
        assert set(fam[source]) == {"B"} | set(SC.ARMS), set(fam[source])
        for g in S3.READ_GROUPS:
            assert all(len(top) == SC.TOP_BOXES for top in fam[source]["M"]["unique"][g]["picks"])
    assert set(fam["FLAIR_stored"]) == {"B"}
    for arm in ("C", "A", "G", "M"):
        assert any(fam["FLAIR"][arm][k][g]["read"] != fam["FLAIR"]["B"][k][g]["read"]
                   for k in S3.KINDS for g in S3.READ_GROUPS), f"{arm} reads exactly as B"
    pm = rep["per_measure"]
    assert len(pm) == 6 + 12 + 8, len(pm)  # the VENT, MTL and DGM measures
    assert all(v["aligned_minus_stored"] == 0.0 for v in pm.values()), "FLAIR unchanged, yet a measure moved"
    assert all(v["median"] == 0.0 and v["boxes"] == 256 for v in rep["per_box_alignment_change"].values())
    assert set(rep["rules"]["rules"]) == set(S3.RULE_GROUPS)
    assert "_S_" not in json.dumps(rep)
    assert "rules:" in (out / "rules.txt").read_text()
    print(f"end to end: B exact; every arm read; {len(pm)} measures and 256 boxes with no alignment change (FLAIR "
          f"unchanged); {rep['rules']['verdict']} (stand-in, n = {rep['subjects']})")


def test_checks_bite(out, work, new):
    keep = SC.MARGIN
    SC.MARGIN = None
    expect_stop(out, work, "badmargin.json", "margin has not been set", new)
    SC.MARGIN = keep
    T3.moved(out, "stage227_score.json", "moved227.json", ["families", "FLAIR", "unique", "DGM", "read"])
    expect_stop(out, work, "bad227.json", "does not reproduce stage 227", new, cached227="moved227.json")
    rev = T7.new_bank(out, "bank_reordered", T7.drop_of(out), reorder=True)
    expect_stop(out, work, "badorder.json", "minus the dropped, in order", rev)
    print("checks bite: no margin, a moved stage 227 read and a reordered new bank each stop the job")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_verdicts()
    bank, work = T3.build(out)
    SC3.FLAIR_VENT_RAW_CHECK = -1.0
    SC3.main(T3.args(out, work, "stage223_score.json"))
    new = T7.new_bank(out, "bank_same", T7.drop_of(out))
    SC7.main(T7.args(out, work, "stage227_score.json", new))
    assert "stopped" not in json.loads((out / "stage227_score.json").read_text())
    SC.MARGIN = 0.03  # the stand-in's; the real one comes from noise230.py
    test_end_to_end(out, work, new)
    test_checks_bite(out, work, new)
    print("TEST SCORE230 PASSES")
