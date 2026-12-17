"""Stage 223's scorer on stand-ins (no ADNI data, no torch).

1. The verdicts: R223a and R223b on either side of .02, with intervals crossing zero; the codes' length chosen from
   stage 218's verdicts (stage 221's choice), and no choice without them.
2. End to end on stage 214's stand-in world (stage 213's fake bank with T1 and FLAIR, its 256 boxes and a stage 212
   report made with score212's own readout), with stand-in 160k and 80k exports, and stage 218 and 216 reports made
   by their own scorers on the same stand-ins. Every check passes: the masks' T1 and FLAIR voxels recompute stage 156's
   stand-in reads, the T1 boxes recompute stage 212's and the codes recompute stages 218 and 216's, all exactly. Every
   part of the report is there, no ID-like string appears and the rules print. The reads at n = 112 mean nothing.
3. The checks bite: a stage 212 read, a stage 156 FLAIR read and a stage 218 code read each moved by .01, a missing set,
   a stopped stage 218 report and an unmet FLAIR VENT check each stop the job.

    python test_score223.py OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage218"), str(HERE.parent / "stage216"), str(HERE.parent / "stage214"),
                str(HERE.parent / "stage213"), str(HERE.parent / "stage212"), str(HERE.parent / "stage197")]
import test_score_codes as TC  # noqa: E402  (stage 214's stand-in world)
import score213 as S3  # noqa: E402
import score216 as S6  # noqa: E402
import score218 as S8  # noqa: E402
import score223 as SC  # noqa: E402

SPLITS = ("train", "val", "test")
JOBS = "6"


def comp(gain, lo, hi):
    return {"gain": gain, "interval": [lo, hi]}


def test_verdicts():
    up, flat, cross, down = comp(0.03, 0.01, 0.05), comp(0.01, -0.01, 0.03), comp(0.03, -0.001, 0.06), \
        comp(-0.03, -0.05, -0.01)
    seeds = lambda *ds: {str(s): d for s, d in zip(S3.SEEDS, ds)}  # noqa: E731
    v = SC.verdicts({"R223a": {"MTL": up, "DGM": cross},
                     "R223b": {"MTL": seeds(up, up, flat), "DGM": seeds(down, flat, up)}})["rules"]
    assert v["R223a MTL"]["verdict"] == "the T1 bar overstates the content bar"
    assert v["R223a DGM"]["verdict"] == "no different"
    assert v["R223b MTL"]["verdict"] == "above" and v["R223b DGM"]["verdict"] == "mixed"
    v = SC.verdicts({"R223a": {"MTL": down, "DGM": flat},
                     "R223b": {"MTL": seeds(down, down, up), "DGM": seeds(flat, cross, up)}})["rules"]
    assert v["R223a MTL"]["verdict"] == "FLAIR reads more" and v["R223a DGM"]["verdict"] == "no different"
    assert v["R223b MTL"]["verdict"] == "below" and v["R223b DGM"]["verdict"] == "level"
    assert v["R223b DGM"]["calls"] == {"42": "level", "1": "level", "2": "above"}
    rep = {"rules": {"rules": {"R218 MTL": {"verdict": "no different"},
                               "R218 DGM": {"verdict": "longer training improves"}}, "verdict": "x"}}
    assert SC.primary_length(rep)[0] == "160k"
    rep["rules"]["rules"]["R218 DGM"]["verdict"] = SC.LOWERS
    assert SC.primary_length(rep)[0] == "80k"
    for bad in ({"stopped": "a check"}, {"families": {}}):
        try:
            SC.primary_length(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("a stage 218 report without verdicts chose the codes")
    print("verdicts: R223a and R223b on either side of .02, intervals must clear zero, 2 of 3 seeds; the codes' length "
          "follows stage 218's verdicts and needs them")


def build(out):
    bank, work = TC.build(out)
    rng = np.random.default_rng(223)
    ex = out / "exports"
    for s in S3.SEEDS:
        e = dict(np.load(ex / f"s{s}_trained.npz"))
        np.savez(ex / f"s{s}_80k.npz", **e)
        for sp in SPLITS:
            for v in ("t1", "flair"):
                e[f"{sp}_{v}"] = (e[f"{sp}_{v}"] + 0.05 * rng.standard_normal(e[f"{sp}_{v}"].shape)).astype(np.float32)
        np.savez(ex / f"s{s}_160k.npz", **e)
    common = ["--work", str(work), "--bank", str(out / "bank"), "--parcels", str(out / "parcels212.npz"),
              "--cached212", str(out / "stage212_score.json"), "--crops", str(out / "crops_anat.npz"),
              "--jobs", JOBS, "--subjects-from-bank"]
    S3.VENT_RAW_CHECK = -1.0  # stages 216 and 218's check; the stand-in's reads mean nothing
    for stage, scorer, names in ((218, S8, ("160k", "80k", "20k", "160k_flair")),
                                 (216, S6, ("80k", "40k", "20k", "80k_flair"))):
        files = {"160k": "s{s}_160k.npz", "80k": "s{s}_80k.npz", "40k": "s{s}_trained.npz", "20k": "s{s}_trained.npz",
                 "160k_flair": "s{s}_160k.npz:flair", "80k_flair": "s{s}_80k.npz:flair"}
        argv = [str(out / f"stage{stage}_score.json"), "--stage", str(stage)] + common
        for s in S3.SEEDS:
            for nm in names:
                argv += ["--set", f"s{s}_{nm}={ex / files[nm].format(s=s)}"]
        scorer.main(argv)
        assert "stopped" not in json.loads((out / f"stage{stage}_score.json").read_text())
    return bank, work


def sets_for(out):
    ex = out / "exports"
    return [f"s{s}_{L}{suffix}={ex / f's{s}_{L}.npz'}:{view}" for s in S3.SEEDS for L in SC.LENGTHS
            for view, suffix in SC.VIEW_SUFFIX.items()]


def args(out, work, name, sets=None, bank="bank", **cached):
    files = {"cached212": "stage212_score.json", "cached156": "stage156_score.json",
             "cached218": "stage218_score.json", "cached216": "stage216_score.json"}
    files.update(cached)
    argv = [str(out / name), "--work", str(work), "--bank", str(out / bank), "--parcels", str(out / "parcels212.npz"),
            "--crops", str(out / "crops_anat.npz"), "--jobs", JOBS, "--subjects-from-bank"]
    for k, f in files.items():
        argv += [f"--{k}", str(out / f)]
    for item in (sets_for(out) if sets is None else sets):
        argv += ["--set", item]
    return argv


def expect_stop(out, work, name, words, **kw):
    try:
        SC.main(args(out, work, name, **kw))
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    rep = json.loads((out / name).read_text())
    assert words in rep["stopped"], rep["stopped"]
    return rep


def moved(out, src, dst, path, by=0.01):
    d = json.loads((out / src).read_text())
    x = d
    for k in path[:-1]:
        x = x[k]
    x[path[-1]] += by
    (out / dst).write_text(json.dumps(d))


def test_end_to_end(out, work):
    SC.FLAIR_VENT_RAW_CHECK = -1.0  # the stand-in's reads mean nothing
    SC.main(args(out, work, "score.json"))
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    for part in ("codes_used", "masks", "bar_check", "flair_vent_check", "code_check", "families", "comparisons",
                 "anchors", "error_correlation", "picks_described", "rules"):
        assert part in rep, f"the report lacks {part}"
    assert all(abs(m["read"] - m["stage156"]) < 1e-9 for m in rep["masks"].values()), rep["masks"]
    assert len(rep["masks"]) == 4 and rep["bar_check"]["max_diff"] < 1e-9 and rep["code_check"]["max_diff"] < 1e-9
    assert rep["code_check"]["reads"] == 4 * 3 * 2 * 3
    length = SC.primary_length(json.loads((out / "stage218_score.json").read_text()))[0]
    assert rep["codes_used"]["length"] == length
    assert set(rep["families"]) == {"T1", "FLAIR"} | {x.split("=")[0] for x in sets_for(out)}
    assert set(rep["comparisons"]["R223a"]) == set(S3.READ_GROUPS) and len(rep["comparisons"]) == 8
    for label, per in rep["comparisons"].items():
        if label != "R223a":
            assert all(set(per[g]) == {str(s) for s in S3.SEEDS} for g in S3.READ_GROUPS), label
    d = rep["comparisons"]["R223b"]["DGM"]["1"]
    assert d["x"] == f"s1_{length}" and d["y"] == "FLAIR"
    assert abs(d["gain"] - (rep["families"][f"s1_{length}"]["unique"]["DGM"]["read"]
                            - rep["families"]["FLAIR"]["unique"]["DGM"]["read"])) < 1e-12
    assert set(rep["anchors"]) == set(SC.ANCHORS) and set(rep["rules"]["rules"]) == {
        f"R223{r} {g}" for r in "ab" for g in S3.RULE_GROUPS}
    assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
    assert "rules:" in (out / "rules.txt").read_text()
    print(f"end to end: passes; codes {length}; {rep['rules']['verdict']} (stand-in, n = 112)")


def test_checks_bite(out, work):
    moved(out, "stage212_score.json", "moved212.json", ["sets", "GEO256", "reads", "GEO256_011", "unique", "DGM"])
    expect_stop(out, work, "bad212.json", "do not reproduce stage 212", cached212="moved212.json")
    moved(out, "stage156_score.json", "moved156.json",
          ["sets", "ANAT", "step_a", "regions", "DG", "FLAIR", "unique", "DGM"])
    expect_stop(out, work, "bad156.json", "do not recompute stage 156's DG-DGM", cached156="moved156.json")
    length = SC.primary_length(json.loads((out / "stage218_score.json").read_text()))[0]
    moved(out, "stage218_score.json", "moved218.json", ["families", "s1_160k_flair", "unique", "DGM", "read"])
    rep = expect_stop(out, work, "bad218.json", "do not reproduce stages 218 and 216", cached218="moved218.json")
    assert "s1_160k_flair" in rep["code_check"]["worst"]
    d = json.loads((out / "stage218_score.json").read_text())
    (out / "stopped218.json").write_text(json.dumps({"stage": 218, "stopped": "a check", "families": d["families"]}))
    expect_stop(out, work, "badstop.json", "holds no verdicts", cached218="stopped218.json")
    expect_stop(out, work, "badmissing.json", "no code set named s2_80k_mean",
                sets=[x for x in sets_for(out) if not x.startswith("s2_80k_mean=")])
    SC.FLAIR_VENT_RAW_CHECK = 2.0
    expect_stop(out, work, "badvent.json", "VENT's raw measures")
    SC.FLAIR_VENT_RAW_CHECK = -1.0
    # the stand-in's FLAIR is an exact linear flip of its T1, so both scans read alike; with the bank's FLAIR replaced
    # by noise, the T1 masks still recompute and the FLAIR masks must not: the FLAIR path reads the FLAIR files
    noisy = out / "bank_noise_flair"
    noisy.mkdir(exist_ok=True)
    rng = np.random.default_rng(2230)
    for sp in SPLITS:
        for k in ("t1", "ids"):
            dst = noisy / f"{sp}_{k}.npy"
            if not dst.exists():
                dst.symlink_to(out / "bank" / f"{sp}_{k}.npy")
        x = np.load(out / "bank" / f"{sp}_flair.npy")
        np.save(noisy / f"{sp}_flair.npy", rng.standard_normal(x.shape).astype(x.dtype))
    rep = expect_stop(out, work, "badflair.json", "mask's FLAIR voxels do not recompute", bank=noisy.name)
    assert abs(rep["masks"]["MT-MTL T1"]["read"] - rep["masks"]["MT-MTL T1"]["stage156"]) < 1e-9
    print(f"checks bite: moved stage 212, 156 and 218 reads, a stopped stage 218 report, a missing set, an unmet "
          f"FLAIR VENT check and noise in place of the bank's FLAIR each stop the job (codes {length})")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_verdicts()
    bank, work = build(out)
    test_end_to_end(out, work)
    test_checks_bite(out, work)
    print("TEST SCORE223 PASSES")
