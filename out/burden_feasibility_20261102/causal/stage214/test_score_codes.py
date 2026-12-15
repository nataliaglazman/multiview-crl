"""Stages 214 and 215's scorer on stand-ins (no ADNI data, no torch).

1. The verdicts: R214a and R214b, and R215, on either side of .02 and with intervals crossing zero.
2. End to end on stage 213's stand-in world (stage 197's fake 2 mm bank, 256 boxes on its domain, a stage 212 report
   made with score212's own readout), once per stage: stage 214 with T1-only exports in box_t1t1.py's format beside
   stage 213-format exports, stage 215 with two stage 213-format sets. Every check passes, every part of the report is
   there, no ID-like string appears and the rules print. The reads at n = 112 mean nothing.
3. The checks bite: a stage 212 read moved by .01, a code that is not finite, subjects out of the bank's order and a
   missing set each stop the job.

    python test_score_codes.py OUT_DIR
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage213"), str(HERE.parent / "stage212"), str(HERE.parent / "stage197")]
import test_score213 as T3  # noqa: E402  (stage 213's stand-in world; puts stage197, 179, 156 on sys.path)
import score_codes as SC  # noqa: E402
import score213 as S3  # noqa: E402

SPLITS = ("train", "val", "test")


def test_verdicts():
    def comp(*vals):
        return {str(s): {"gain": g, "interval": [lo, hi]} for s, (g, lo, hi) in zip(S3.SEEDS, vals)}

    up, flat, cross, down = (0.03, 0.01, 0.05), (0.01, -0.01, 0.03), (0.03, -0.001, 0.06), (-0.03, -0.05, -0.01)
    v = SC.verdicts(214, {"R214a": {"MTL": comp(flat, flat, up), "DGM": comp(down, down, flat)},
                          "R214b": {"DGM": comp(up, up, cross)}})["rules"]
    assert v["R214a MTL"]["verdict"] == "no different" and v["R214a DGM"]["verdict"] == "less"
    assert v["R214b DGM"]["verdict"] == "the FLAIR pairing explains the deep-grey loss"
    v = SC.verdicts(214, {"R214a": {"MTL": comp(up, up, up), "DGM": comp(flat, up, flat)},
                          "R214b": {"DGM": comp(up, cross, flat)}})["rules"]
    assert v["R214a MTL"]["verdict"] == "more" and v["R214a DGM"]["verdict"] == "no different"
    assert v["R214b DGM"]["verdict"] == "it does not"
    v = SC.verdicts(215, {"R215": {"MTL": comp(up, flat, up), "DGM": comp(down, cross, down)}})["rules"]
    assert v["R215 MTL"]["verdict"] == "longer training improves"
    assert v["R215 DGM"]["verdict"] == "longer training lowers it"
    v = SC.verdicts(215, {"R215": {"MTL": comp(cross, flat, up), "DGM": comp(down, flat, up)}})["rules"]
    assert v["R215 MTL"]["verdict"] == v["R215 DGM"]["verdict"] == "no different"
    print("verdicts: R214a, R214b and R215 on either side of .02; intervals must clear zero; 2 of 3 seeds")


def t1_only(src, dst, scale=None, rng=None):
    e = dict(np.load(src))
    keep = {k: v for k, v in e.items() if not k.endswith("_flair")}
    if scale is not None:
        for sp in SPLITS:
            keep[f"{sp}_t1"] = (keep[f"{sp}_t1"] + scale * rng.standard_normal(keep[f"{sp}_t1"].shape)).astype(np.float32)
    np.savez(dst, **keep)


def build(out):
    bank, work = T3.build(out)
    rng = np.random.default_rng(214)
    ex = out / "exports"
    for s in S3.SEEDS:
        t1_only(ex / f"s{s}_trained.npz", ex / f"t1t1_s{s}.npz", 0.3, rng)
        t1_only(ex / f"s{s}_untrained.npz", ex / f"t1t1_untrained_s{s}.npz")
        t1_only(ex / f"s{s}_trained.npz", ex / f"s{s}_40k.npz", 0.05, rng)
    return bank, work


def default_sets(out, stage):
    ex = out / "exports"
    if stage == 214:
        sets = [f"{k}_s{s}={ex / f'{k}_s{s}.npz'}" for s in S3.SEEDS for k in ("t1t1", "t1t1_untrained")]
        return sets + [f"t1flair_s{s}={ex / f's{s}_trained.npz'}:t1" for s in S3.SEEDS]
    sets = [f"s{s}_40k={ex / f's{s}_40k.npz'}" for s in S3.SEEDS]
    sets += [f"s{s}_20k={ex / f's{s}_trained.npz'}" for s in S3.SEEDS]
    return sets + [f"s{s}_40k_flair={ex / f's{s}_trained.npz'}:flair" for s in S3.SEEDS]


def args(out, work, name, stage, sets=None, cached="stage212_score.json"):
    sets = default_sets(out, stage) if sets is None else sets
    argv = [str(out / name), "--stage", str(stage), "--work", str(work), "--bank", str(out / "bank"),
            "--parcels", str(out / "parcels212.npz"), "--cached212", str(out / cached),
            "--crops", str(out / "crops_anat.npz"), "--jobs", "8", "--subjects-from-bank"]
    for item in sets:
        argv += ["--set", item]
    for s in S3.SEEDS:
        argv += ["--runs", f"s{s}={out / 'runs' / f's{s}'}"]
    return argv


def test_end_to_end(out):
    bank, work = build(out)
    S3.VENT_RAW_CHECK = -1.0  # the stand-in's reads mean nothing
    for stage in (214, 215):
        SC.main(args(out, work, f"score{stage}.json", stage))
        SC.main(["rules", str(out / f"score{stage}.json"), "--summary", str(out / f"rules{stage}.txt")])
        rep = json.loads((out / f"score{stage}.json").read_text())
        assert "stopped" not in rep, rep.get("stopped")
        for part in ("bar_check", "masks", "families", "best", "picks_described", "vent_check", "comparisons",
                     "acquisition", "curves", "rules"):
            assert part in rep, f"the report lacks {part}"
        assert rep["bar_check"]["max_diff"] < 1e-9
        rules = {214: ("R214a", "R214b", "twin"), 215: ("R215", "against PCA")}[stage]
        assert set(rep["comparisons"]) == set(rules)
        for rule in rules:
            for g in S3.READ_GROUPS:
                assert set(rep["comparisons"][rule][g]) == {str(s) for s in S3.SEEDS}
        assert len(rep["curves"]) == 3 and len(rep["acquisition"]) == 6
        assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
        assert "rules:" in (out / f"rules{stage}.txt").read_text()
        print(f"end to end, stage {stage}: passes; {rep['rules']['verdict']} (stand-in, n = 112)")
    return work


def expect_stop(out, work, name, words, stage=214, **kw):
    try:
        SC.main(args(out, work, name, stage, **kw))
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    rep = json.loads((out / name).read_text())
    assert words in rep["stopped"], rep["stopped"]
    return rep


def test_checks_bite(out, work):
    c = json.loads((out / "stage212_score.json").read_text())
    c["sets"]["GEO256"]["reads"]["GEO256_009"]["unique"]["MTL"] += 0.01
    (out / "stage212_moved.json").write_text(json.dumps(c))
    rep = expect_stop(out, work, "bad212.json", "do not reproduce stage 212", cached="stage212_moved.json")
    assert "GEO256_009" in rep["bar_check"]["worst"] and "families" not in rep
    ex = out / "exports"
    bad = out / "exports_bad"
    shutil.copytree(ex, bad, dirs_exist_ok=True)
    e = dict(np.load(bad / "t1t1_s1.npz"))
    e["train_t1"] = e["train_t1"].copy()
    e["train_t1"][2, 5, 1] = np.nan
    np.savez(bad / "t1t1_s1.npz", **e)
    e = dict(np.load(bad / "s2_trained.npz"))
    e["val_ids"] = e["val_ids"][::-1]
    np.savez(bad / "s2_trained.npz", **e)
    sets = default_sets(out, 214)
    nan_sets = [x.replace(str(ex / "t1t1_s1.npz"), str(bad / "t1t1_s1.npz")) for x in sets]
    rep = expect_stop(out, work, "badnan.json", "not finite", sets=nan_sets)
    order_sets = [x.replace(str(ex / "s2_trained.npz"), str(bad / "s2_trained.npz")) for x in sets]
    rep = expect_stop(out, work, "badorder.json", "bank's order", sets=order_sets)
    missing = [x for x in sets if not x.startswith("t1flair_s2=")]
    rep = expect_stop(out, work, "badmissing.json", "no code set named t1flair_s2", sets=missing)
    assert "families" not in rep
    print("checks bite: a moved stage 212 read, a code that is not finite, subjects out of order and a missing set "
          "each stop the job")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_verdicts()
    work = test_end_to_end(out)
    test_checks_bite(out, work)
    print("TEST SCORE_CODES PASSES")
