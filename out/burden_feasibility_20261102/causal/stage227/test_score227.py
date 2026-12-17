"""Stage 227's scorer on stand-ins (stage 223's stand-in world; no ADNI data, no torch).

1. The verdicts: R227a and R227b on either side of .02, intervals that must clear zero; R227c 2 of 3 seeds.
2. Unchanged FLAIR: a new bank that is the old one minus three subjects, FLAIR untouched. Pass 1 recomputes stage 156's
   stand-in mask reads and a stage 223 report made by score223 on the same stand-ins, exactly. With the same training
   subjects for both banks, aligned and stored FLAIR read identically (R227a gain exactly 0), T1 against either FLAIR
   is the same comparison, and every part of the report is there with no ID-like string.
3. FLAIR made noise in the new bank: only the aligned-FLAIR source moves; T1 and stored FLAIR read exactly as before.
4. The checks bite: a moved stage 223 read, a moved stage 156 read, a reordered new bank, a missing code set and a set
   whose view does not match its name each stop the job.

    python test_score227.py OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage223"), str(HERE.parent / "stage218"), str(HERE.parent / "stage216"),
                str(HERE.parent / "stage214"), str(HERE.parent / "stage213"), str(HERE.parent / "stage212"),
                str(HERE.parent / "stage197")]
import score213 as S3  # noqa: E402
import score223 as SC3  # noqa: E402
import score227 as SC  # noqa: E402
import test_score223 as T3  # noqa: E402

SPLITS = ("train", "val", "test")


def comp(gain, lo, hi):
    return {"gain": gain, "interval": [lo, hi]}


def test_verdicts():
    up, flat, cross, down = comp(0.03, 0.01, 0.05), comp(0.01, -0.01, 0.03), comp(0.03, -0.001, 0.06), \
        comp(-0.03, -0.05, -0.01)
    seeds = lambda *ds: {str(s): d for s, d in zip(S3.SEEDS, ds)}  # noqa: E731
    v = SC.verdicts({"R227a": {"MTL": up, "DGM": down}, "R227b": {"MTL": cross, "DGM": up},
                     "R227c": {"MTL": seeds(up, up, flat), "DGM": seeds(down, flat, up)}})["rules"]
    assert v["R227a MTL"]["verdict"] == "alignment raises the FLAIR read"
    assert v["R227a DGM"]["verdict"] == "alignment lowers the FLAIR read"
    assert v["R227b MTL"]["verdict"] == "no different"
    assert v["R227b DGM"]["verdict"] == "the T1 bar overstates the content bar"
    assert v["R227c MTL"]["verdict"] == "above" and v["R227c DGM"]["verdict"] == "mixed"
    print("verdicts: R227a/b on either side of .02, intervals must clear zero; R227c 2 of 3 seeds")


def new_bank(out, name, drop, flair=None, reorder=False):
    old, new = out / "bank", out / name
    new.mkdir(exist_ok=True)
    rng = np.random.default_rng(227)
    for sp in SPLITS:
        ids = np.load(old / f"{sp}_ids.npy", allow_pickle=True).astype(str)
        keep = np.flatnonzero([s not in drop for s in ids])
        if reorder and sp == "train":
            keep = keep[::-1]
        np.save(new / f"{sp}_ids.npy", ids[keep])
        np.save(new / f"{sp}_t1.npy", np.load(old / f"{sp}_t1.npy")[keep])
        x = np.load(old / f"{sp}_flair.npy")[keep]
        if flair == "noise":
            x = rng.standard_normal(x.shape).astype(x.dtype)
        np.save(new / f"{sp}_flair.npy", x)
    return new


def sets_for(out):
    ex = out / "exports"
    return [f"s{s}{suffix}={ex / f's{s}_160k.npz'}:{view}" for s in S3.SEEDS for view, suffix in SC.CODE_SUFFIX.items()]


def args(out, work, name, new, sets=None, **cached):
    files = {"cached223": "stage223_score.json", "cached156": "stage156_score.json"}
    files.update(cached)
    argv = [str(out / name), "--old-bank", str(out / "bank"), "--new-bank", str(new), "--work", str(work),
            "--parcels", str(out / "parcels212.npz"), "--crops", str(out / "crops_anat.npz"), "--jobs", T3.JOBS,
            "--subjects-from-bank"]
    for k, f in files.items():
        argv += [f"--{k}", str(out / f)]
    for item in (sets_for(out) if sets is None else sets):
        argv += ["--set", item]
    return argv


def expect_stop(out, work, name, words, new, **kw):
    try:
        SC.main(args(out, work, name, new, **kw))
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    assert words in json.loads((out / name).read_text())["stopped"]


def drop_of(out):
    ids = np.load(out / "bank" / "train_ids.npy", allow_pickle=True).astype(str)
    val = np.load(out / "bank" / "val_ids.npy", allow_pickle=True).astype(str)
    return {ids[3], ids[10], val[1]}


def test_unchanged(out, work):
    drop = drop_of(out)
    new = new_bank(out, "bank_same", drop)
    SC.main(args(out, work, "score.json", new))
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    for part in ("pass1", "families", "comparisons", "picks_described", "rules"):
        assert part in rep, part
    assert rep["pass1"]["family_check"]["max_diff"] < 1e-9 and len(rep["pass1"]["masks"]) == 4
    assert all(abs(m["read"] - m["stage156"]) < 1e-9 for m in rep["pass1"]["masks"].values())
    assert rep["dropped_in_bank"] == 3 and rep["dropped_among_subjects"] == 3
    assert rep["subjects"] == rep["pass1"]["subjects"] - 3
    for g in S3.READ_GROUPS:
        d = rep["comparisons"]["R227a"][g]
        assert d["gain"] == 0.0 and d["interval"] == [0.0, 0.0], d
        assert rep["comparisons"]["R227b"][g]["gain"] == \
            rep["comparisons"]["T1 against the stored FLAIR read (R223a on matched subjects)"][g]["gain"]
    assert set(rep["rules"]["rules"]) == {f"R227{r} {g}" for r in "abc" for g in S3.RULE_GROUPS}
    assert rep["rules"]["rules"]["R227a DGM"]["verdict"] == "no different"
    assert "_S_" not in json.dumps(rep)
    assert "rules:" in (out / "rules.txt").read_text()
    print(f"unchanged FLAIR: pass 1 exact; R227a gain 0 with interval [0, 0]; {rep['subjects']} matched subjects; "
          f"{rep['rules']['verdict']} (stand-in, n = {rep['subjects']})")


def test_noise(out, work):
    """The stand-in's own parts read nothing at n = 109, so noise cannot read "lower"; the wiring is checked instead:
    only the aligned-FLAIR source reads the new bank's FLAIR."""
    new = new_bank(out, "bank_noise", drop_of(out), flair="noise")
    SC.main(args(out, work, "score_noise.json", new))
    rep = json.loads((out / "score_noise.json").read_text())
    same = json.loads((out / "score.json").read_text())
    for k in S3.KINDS:
        for g in S3.READ_GROUPS:
            for tag in ("T1", "FLAIR_stored"):
                assert rep["families"][tag][k][g]["read"] == same["families"][tag][k][g]["read"], (tag, k, g)
            assert rep["families"]["FLAIR"][k][g]["read"] != same["families"]["FLAIR"][k][g]["read"], (k, g)
    assert all(rep["comparisons"]["R227a"][g]["gain"] != 0 for g in S3.READ_GROUPS)
    print("noise FLAIR in the new bank: the T1 and stored-FLAIR reads equal the unchanged run's exactly; only the "
          "aligned-FLAIR read moves")


def test_checks_bite(out, work):
    same = out / "bank_same"
    T3.moved(out, "stage223_score.json", "moved223.json", ["families", "FLAIR", "unique", "DGM", "read"])
    expect_stop(out, work, "bad223.json", "do not recompute stage 223", same, cached223="moved223.json")
    T3.moved(out, "stage156_score.json", "moved156.json",
             ["sets", "ANAT", "step_a", "regions", "DG", "FLAIR", "unique", "DGM"])
    expect_stop(out, work, "bad156.json", "do not recompute stage 156's DG-DGM", same, cached156="moved156.json")
    rev = new_bank(out, "bank_reordered", drop_of(out), reorder=True)
    expect_stop(out, work, "badorder.json", "minus the dropped, in order", rev)
    expect_stop(out, work, "badmissing.json", "no code set named s2_mean", same,
                sets=[x for x in sets_for(out) if not x.startswith("s2_mean=")])
    bad = [x.replace(":flair", ":t1") if x.startswith("s1_flair=") else x for x in sets_for(out)]
    expect_stop(out, work, "badview.json", "does not match its name", same, sets=bad)
    print("checks bite: moved stage 223 and 156 reads, a reordered new bank, a missing set and a mislabelled view each "
          "stop the job")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_verdicts()
    bank, work = T3.build(out)
    SC3.FLAIR_VENT_RAW_CHECK = -1.0  # the stand-in's reads mean nothing
    SC3.main(T3.args(out, work, "stage223_score.json"))
    assert "stopped" not in json.loads((out / "stage223_score.json").read_text())
    test_unchanged(out, work)
    test_noise(out, work)
    test_checks_bite(out, work)
    print("TEST SCORE227 PASSES")
