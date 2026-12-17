"""Stage 218's scorer on stand-ins (no ADNI data, no torch).

1. R218's verdicts on either side of .02, with intervals crossing zero, in 1, 2 and 3 seeds.
2. End to end on stage 214's stand-in world (stage 213's fake bank and boxes, stand-in exports): every check passes,
   every part of the report is there, no ID-like string appears and the rules print. The reads at n = 112 mean nothing.
3. The checks bite: a stage 212 read moved by .01 and a missing set each stop the job.

    python test_score218.py OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage214"), str(HERE.parent / "stage213"), str(HERE.parent / "stage212"),
                str(HERE.parent / "stage197")]
import test_score_codes as TC  # noqa: E402  (stage 214's stand-in world)
import score218 as SC  # noqa: E402
import score213 as S3  # noqa: E402


def test_verdicts():
    def comp(*vals):
        return {str(s): {"gain": g, "interval": [lo, hi]} for s, (g, lo, hi) in zip(S3.SEEDS, vals)}

    up, flat, cross, down = (0.03, 0.01, 0.05), (0.01, -0.01, 0.03), (0.03, -0.001, 0.06), (-0.03, -0.05, -0.01)
    v = SC.verdicts(218, {"R218": {"MTL": comp(up, up, flat), "DGM": comp(up, cross, flat)}})["rules"]
    assert v["R218 MTL"]["verdict"] == "longer training improves" and v["R218 DGM"]["verdict"] == "no different"
    v = SC.verdicts(218, {"R218": {"MTL": comp(down, down, up), "DGM": comp(flat, flat, flat)}})["rules"]
    assert v["R218 MTL"]["verdict"] == "longer training lowers it" and v["R218 DGM"]["verdict"] == "no different"
    print("verdicts: 2 or 3 seeds over .02 with the interval clear of zero, either way; otherwise no different")


def sets_for(out):
    ex = out / "exports"
    sets = [f"s{s}_160k={ex / f's{s}_40k.npz'}" for s in S3.SEEDS]  # stage 214's world names its perturbed copy _40k
    sets += [f"s{s}_80k={ex / f's{s}_trained.npz'}" for s in S3.SEEDS]
    sets += [f"s{s}_20k={ex / f's{s}_trained.npz'}" for s in S3.SEEDS]
    return sets + [f"s{s}_160k_flair={ex / f's{s}_trained.npz'}:flair" for s in S3.SEEDS]


def args(out, work, name, sets=None, cached="stage212_score.json"):
    argv = [str(out / name), "--stage", "218", "--work", str(work), "--bank", str(out / "bank"),
            "--parcels", str(out / "parcels212.npz"), "--cached212", str(out / cached),
            "--crops", str(out / "crops_anat.npz"), "--jobs", "8", "--subjects-from-bank"]
    for item in (sets_for(out) if sets is None else sets):
        argv += ["--set", item]
    for s in S3.SEEDS:
        argv += ["--runs", f"s{s}={out / 'runs' / f's{s}'}"]
    return argv


def expect_stop(out, work, name, words, **kw):
    try:
        SC.main(args(out, work, name, **kw))
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    assert words in json.loads((out / name).read_text())["stopped"]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_verdicts()
    bank, work = TC.build(out)
    S3.VENT_RAW_CHECK = -1.0
    SC.main(args(out, work, "score.json"))
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    assert set(rep["comparisons"]) == {"R218", "against PCA", "against 20,000"} and rep["bar_check"]["max_diff"] < 1e-9
    assert "_S_" not in json.dumps(rep) and "rules:" in (out / "rules.txt").read_text()
    print(f"end to end: passes; {rep['rules']['verdict']} (stand-in, n = 112)")
    c = json.loads((out / "stage212_score.json").read_text())
    c["sets"]["GEO256"]["reads"]["GEO256_011"]["raw"]["VENT"] += 0.01
    (out / "stage212_moved.json").write_text(json.dumps(c))
    expect_stop(out, work, "bad212.json", "do not reproduce stage 212", cached="stage212_moved.json")
    expect_stop(out, work, "badmissing.json", "no code set named s2_80k",
                sets=[x for x in sets_for(out) if not x.startswith("s2_80k=")])
    print("checks bite: a moved stage 212 read and a missing set each stop the job")
    print("TEST SCORE218 PASSES")
