"""Stage 235's scorer on stand-ins (stage 227's stand-in world; no ADNI data, no torch).

1. The verdicts: R212's reach, R213 and D218 (2 of 3 seeds, stage 213's words), R223a, R227a and R227b (one
   comparison), R223b and R227c (2 of 3 seeds), each equal to its own stage's verdict function on the same
   comparisons; "stands" and "changes".
2. Honesty (core235): two held-out rows of one outer fold swap their measures, so no column's mean or spread moves.
   That fold's honest training targets and the corrected readout's predictions for its held rows do not move at all;
   the original design's training targets do (their bases saw the two rows): the leak this stage removes.
3. End to end, run as a script: stage 213, 223 and 227 reports made by their own scorers on the same stand-ins (and
   stages 212, 216 and 218's from the stand-in chain). Every gate passes exactly: the fast base, stage 212's per-box
   reads, every published read, comparison and verdict. The report holds both designs and every part (the verdicts at
   a stricter margin when asked), the shift is
   corrected minus original on the same held-out targets, stored and aligned FLAIR (identical here) differ by exactly
   0 in both designs, no ID-like string appears and the rules print.
4. The checks bite: a stopped report, a report without its verdicts, a reordered new bank, a missing export, a moved
   per-box read, mask read, code read, stage 227 read, published comparison and published verdict each stop the job.

    python test_score235.py OUT_DIR
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage227"), str(HERE.parent / "stage223"), str(HERE.parent / "stage218"),
                str(HERE.parent / "stage216"), str(HERE.parent / "stage214"), str(HERE.parent / "stage213"),
                str(HERE.parent / "stage212"), str(HERE.parent / "stage197")]
import core235 as K  # noqa: E402
import score213 as S3  # noqa: E402
import score223 as SC3  # noqa: E402
import score227 as SC7  # noqa: E402
import score235 as SC  # noqa: E402
import test_score223 as T3  # noqa: E402
import test_score227 as T7  # noqa: E402

T0 = time.time()


def say(text):
    print(f"{text} ({time.time() - T0:.0f} s)", flush=True)


def comp(gain, lo, hi, read=0.1, against=0.1):
    return {"gain": gain, "interval": [lo, hi], "read": read, "against_read": against}


def test_verdicts():
    up, flat, cross, down = comp(0.03, 0.01, 0.05), comp(0.01, -0.01, 0.03), comp(0.03, -0.001, 0.06), \
        comp(-0.03, -0.05, -0.01)
    seeds = lambda *ds: {str(s): d for s, d in zip(SC.SEEDS, ds)}  # noqa: E731
    c = {"R212": {"MTL": comp(0.011, 0, 0, read=0.094, against=0.083),
                  "DGM": comp(-0.021, 0, 0, read=0.115, against=0.136)},
         "R213": {"MTL": seeds(up, up, flat), "DGM": seeds(down, down, up)},
         "D218": {"MTL": seeds(flat, cross, up), "DGM": seeds(up, flat, down)},
         "R223a": {"MTL": up, "DGM": cross},
         "R223b": {"MTL": seeds(up, up, flat), "DGM": seeds(down, flat, up)},
         "R227a": {"MTL": up, "DGM": down}, "R227b": {"MTL": down, "DGM": flat},
         "R227c": {"MTL": seeds(down, down, flat), "DGM": seeds(flat, flat, up)}}
    v = SC.verdicts(c)
    assert v["R212 MTL"]["verdict"] == "reaches the mask" and v["R212 DGM"]["verdict"] == "short of the mask"
    assert v["R213 MTL"]["verdict"] == SC.CODE_WORDS["above"] and v["R213 DGM"]["verdict"] == "less"
    assert v["D218 MTL"]["verdict"] == "no different" and v["D218 DGM"]["verdict"] == "no different"
    assert v["R223a MTL"]["verdict"] == "the T1 bar overstates the content bar"
    assert v["R223a DGM"]["verdict"] == "no different"
    assert v["R223b MTL"]["verdict"] == "above" and v["R223b DGM"]["verdict"] == "mixed"
    assert v["R227a MTL"]["verdict"] == "alignment raises the FLAIR read"
    assert v["R227a DGM"]["verdict"] == "alignment lowers the FLAIR read"
    assert v["R227b MTL"]["verdict"] == "FLAIR reads more" and v["R227b DGM"]["verdict"] == "no different"
    assert v["R227c MTL"]["verdict"] == "below" and v["R227c DGM"]["verdict"] == "level"
    # the same words as the stages' own verdict functions on the same comparisons
    v213 = S3.verdicts({g: c["R213"][g] for g in SC.RULE_GROUPS})["groups"]
    assert all(v213[g]["verdict"] == v[f"R213 {g}"]["verdict"] for g in SC.RULE_GROUPS)
    v223 = SC3.verdicts({"R223a": c["R223a"], "R223b": c["R223b"]})["rules"]
    v227 = SC7.verdicts({"R227a": c["R227a"], "R227b": c["R227b"], "R227c": c["R227c"]})["rules"]
    for k, x in {**v223, **v227}.items():
        assert v[k]["verdict"] == x["verdict"], k
    st = SC.standing(v, {**v, "R213 DGM": {"verdict": "no different"}})
    assert st["R213 DGM"]["outcome"] == "changes" and st["R213 MTL"]["outcome"] == "stands"
    assert SC.reading(SC.standing(v, v)).startswith("every re-read verdict stands")
    assert "R213 DGM (less -> no different)" in SC.reading(st)
    say("verdicts: every rule's words and thresholds as its own stage's; stands and changes")


def test_honest():
    rng = np.random.default_rng(235)
    n = 90
    xb = rng.standard_normal((n, 4))
    y = np.column_stack([np.tanh(xb[:, 0]) + 0.5 * xb[:, 1] ** 2 + 0.5 * rng.standard_normal(n),
                         xb[:, 2] * xb[:, 3] + 0.5 * rng.standard_normal(n)])
    feats = np.column_stack([y[:, 0] + rng.standard_normal(n), xb[:, 0] + rng.standard_normal(n),
                             rng.standard_normal(n)])
    splits = K.outer_splits(n)
    tr, te = splits[0]
    i, j = te[0], te[1]
    y2 = y.copy()
    y2[[i, j]] = y[[j, i]]
    h1, h2 = K.honest_targets(xb, y, splits), K.honest_targets(xb, y2, splits)
    assert np.array_equal(h1[0], h2[0]), "a held row entered its own fold's honest targets"
    assert not np.allclose(h1[1], h2[1]), "the other folds' targets should see the two rows"
    p1, _ = K.reads_folds(feats, [r - r.mean(0) for r in h1], splits)
    p2, _ = K.reads_folds(feats, [r - r.mean(0) for r in h2], splits)
    assert np.array_equal(p1[te], p2[te])
    u1, u2 = K.base_oof(xb, y, splits), K.base_oof(xb, y2, splits)
    c1, _ = K.corrected_reads(feats, h1, u1, splits)
    c2, _ = K.corrected_reads(feats, h2, u2, splits)
    assert np.allclose(c1[te] * u1.std(0) + u1.mean(0), c2[te] * u2.std(0) + u2.mean(0), atol=1e-12, rtol=0)
    assert not np.allclose(u1[tr], u2[tr]), "the original training targets should see the held rows (the leak)"
    o1, _ = K.original_reads(feats, u1, splits)
    o2, _ = K.original_reads(feats, u2, splits)
    assert not np.allclose(o1[te], o2[te])
    say("honesty: two held rows swapped; their fold's honest targets and corrected predictions are unchanged, the "
        "original design's training targets are not")


def build(out):
    bank, work = T3.build(out)  # stages 212, 216 and 218's stand-in reports; exports at 20k, 80k and 160k
    S3.main([str(out / "stage213_score.json"), "--work", str(work), "--bank", str(bank), "--parcels",
             str(out / "parcels212.npz"), "--cached212", str(out / "stage212_score.json"), "--exports",
             str(out / "exports"), "--runs", str(out / "runs"), "--crops", str(out / "crops_anat.npz"), "--jobs",
             T3.JOBS, "--subjects-from-bank"])
    SC3.FLAIR_VENT_RAW_CHECK = -1.0  # the stand-in's reads mean nothing
    SC3.main(T3.args(out, work, "stage223_score.json"))
    new = T7.new_bank(out, "bank_same", T7.drop_of(out))
    SC7.main(T7.args(out, work, "stage227_score.json", new))
    for k in (213, 223, 227):
        assert "stopped" not in json.loads((out / f"stage{k}_score.json").read_text()), k
    # stage 212's real report holds R212's verdict fields; the stand-in chain's does not, so they are added here, as
    # stage 212 computed them (the boxes' chosen read against the mask's stage 156 read minus .02)
    rep212 = json.loads((out / "stage212_score.json").read_text())
    fam = json.loads((out / "stage213_score.json").read_text())["families"]["PCA"]["unique"]
    rep212["r212"] = {"groups": {g: {"geo_reaches": bool(fam[g]["read"] >= rep212["mask"][g]["stage156"] - SC.REACH)}
                                 for g in SC.RULE_GROUPS}}
    (out / "stage212_score235.json").write_text(json.dumps(rep212))
    say("stand-ins: stage 213, 223 and 227 reports made by their own scorers")
    return work


def args(out, work, name, new="bank_same", ex20="exports", ex160="exports", **cached):
    files = {"cached156": "stage156_score.json", "cached212": "stage212_score235.json",
             "cached213": "stage213_score.json", "cached218": "stage218_score.json",
             "cached223": "stage223_score.json", "cached227": "stage227_score.json"}
    files.update(cached)
    argv = [str(out / name), "--old-bank", str(out / "bank"), "--new-bank", str(out / new), "--work", str(work),
            "--parcels", str(out / "parcels212.npz"), "--crops", str(out / "crops_anat.npz"),
            "--exports20k", str(out / ex20), "--exports160k", str(out / ex160), "--jobs", T3.JOBS,
            "--subjects-from-bank"]
    for k, f in files.items():
        argv += [f"--{k}", str(out / f)]
    return argv


def test_end_to_end(out, work):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    run = subprocess.run([sys.executable, str(HERE / "score235.py")] + args(out, work, "score.json")
                         + ["--strict-margin", "0.03"], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    run = subprocess.run([sys.executable, str(HERE / "score235.py"), "rules", str(out / "score.json"), "--summary",
                          str(out / "rules.txt")], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    for part in ("subjects", "base_check", "base_r2", "bar_check", "read_check", "comparisons", "change", "reads",
                 "picks", "comparison_check", "verdicts", "published_check", "shift", "r235", "reading"):
        assert part in rep, f"the report lacks {part}"
    assert rep["subjects"] == {"pass_a": 112, "pass_b": 109, "dropped_among_subjects": 3, "dropped_in_bank": 3}
    assert rep["base_check"]["max_diff"] < 1e-9 and rep["bar_check"]["max_diff"] < 1e-9
    rc = rep["read_check"]
    assert rc["pass_a"]["reads"] == 2 + 2 * 3 + 2 * 3 * 3 and rc["pass_a"]["max_diff"] < 1e-9, rc
    assert rc["pass_b"]["reads"] == 9 * 3 and rc["pass_b"]["max_diff"] < 1e-9, rc
    assert rep["comparison_check"]["comparisons"] == 6 + 9 + 3 + 9 + 3 + 3 + 9 + 9
    assert rep["comparison_check"]["max_diff"] < 1e-9, rep["comparison_check"]
    assert rep["published_check"] == {"verdicts": 16, "mismatch": {}}
    keys = {f"{r} {g}" for r in ("R212", "R213", "D218", "R223a", "R223b", "R227a", "R227b", "R227c")
            for g in SC.RULE_GROUPS}
    assert set(rep["r235"]) == keys and set(rep["verdicts"]["corrected"]) == keys
    assert rep["strict"]["margin"] == 0.03 and set(rep["strict"]["standing"]) == keys
    assert set(rep["comparisons"]) == set(SC.DESIGNS)
    assert set(rep["comparisons"]["original"]) == set(rep["comparisons"]["corrected"])
    o, c = rep["reads"]["original"]["pass_a"], rep["reads"]["corrected"]["pass_a"]
    assert max(abs(o[t][g] - c[t][g]) for t in o for g in SC.READ_GROUPS) > 1e-6, "the designs read alike"
    for tag, per in rep["shift"].items():
        for g, x in per.items():
            assert x["original"] == o[tag][g] and x["corrected"] == c[tag][g]
            assert abs(x["shift"] - (c[tag][g] - o[tag][g])) < 1e-15
    for d in SC.DESIGNS:
        for g in SC.READ_GROUPS:
            x = rep["comparisons"][d]["R227a"][g]
            assert x["gain"] == 0.0 and x["interval"] == [0.0, 0.0], (d, g, x)
    assert rep["change"]["R227a"]["MTL"]["change"] == 0.0 and rep["change"]["R227a"]["MTL"]["interval"] == [0.0, 0.0]
    for r, per in rep["comparisons"]["original"].items():
        for g, x in per.items():
            pairs = [(x, rep["comparisons"]["corrected"][r][g], rep["change"][r][g])] if "gain" in x else \
                [(x[s], rep["comparisons"]["corrected"][r][g][s], rep["change"][r][g][s]) for s in x]
            for xo, xc, m in pairs:
                assert abs(m["change"] - (xc["gain"] - xo["gain"])) < 1e-12, (r, g)
                assert m["interval"][0] <= m["change"] + 1e-9 or m["interval"][1] >= m["change"] - 1e-9
    assert len(rep["picks"]["corrected"]["pass_a"]["T1"]["MTL"]) == K.OUTER
    assert "_S_" not in json.dumps(rep)
    text = (out / "rules.txt").read_text()
    assert "READING:" in text and "rule R235 R227c DGM" in text and "strict margin 0.030" in text
    say(f"end to end, as a script: every gate passes exactly; {rep['reading']} (stand-in, n = 112 and 109)")


def expect_stop(out, work, name, words, **kw):
    try:
        SC.main(args(out, work, name, **kw))
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    assert words in json.loads((out / name).read_text())["stopped"]


def edited(out, src, dst, fn):
    d = json.loads((out / src).read_text())
    fn(d)
    (out / dst).write_text(json.dumps(d))


def test_checks_bite(out, work):
    (out / "stopped213.json").write_text(json.dumps({"stage": 213, "stopped": "a check"}))
    expect_stop(out, work, "bad_stopped.json", "stage 213's score.json is a stopped report", cached213="stopped213.json")
    edited(out, "stage212_score235.json", "no_r212.json", lambda d: d.pop("r212"))
    expect_stop(out, work, "bad_noverdict.json", "lacks its comparisons or verdicts", cached212="no_r212.json")
    T7.new_bank(out, "bank_reordered", T7.drop_of(out), reorder=True)
    expect_stop(out, work, "bad_order.json", "minus the dropped, in order", new="bank_reordered")
    missing = out / "exports_missing"
    missing.mkdir(exist_ok=True)
    for s in SC.SEEDS[:2]:
        if not (missing / f"s{s}_160k.npz").exists():
            (missing / f"s{s}_160k.npz").symlink_to(out / "exports" / f"s{s}_160k.npz")
    expect_stop(out, work, "bad_missing.json", "No such file", ex160="exports_missing")
    say("checks bite: a stopped report, a report without its verdicts, a reordered new bank and a missing export")
    T3.moved(out, "stage212_score235.json", "moved212.json", ["sets", "GEO256", "reads", "GEO256_011", "unique", "DGM"])
    expect_stop(out, work, "bad212.json", "stage 212's per-box reads", cached212="moved212.json")
    T3.moved(out, "stage156_score.json", "moved156.json", ["sets", "ANAT", "step_a", "regions", "MT", "T1", "unique",
                                                           "MTL"])
    expect_stop(out, work, "bad156.json", "pass A: the original design does not reproduce the published reads",
                cached156="moved156.json")
    T3.moved(out, "stage213_score.json", "moved213.json", ["families", "s1_trained_t1", "unique", "DGM", "read"])
    expect_stop(out, work, "bad213.json", "pass A: the original design does not reproduce the published reads",
                cached213="moved213.json")
    say("checks bite: moved per-box, mask and code reads")
    T3.moved(out, "stage227_score.json", "moved227f.json", ["families", "FLAIR_stored", "unique", "MTL", "read"])
    expect_stop(out, work, "bad227f.json", "pass B: the original design does not reproduce stage 227's reads",
                cached227="moved227f.json")
    T3.moved(out, "stage227_score.json", "moved227c.json", ["comparisons", "R227b", "MTL", "gain"])
    expect_stop(out, work, "bad227c.json", "does not reproduce the published comparisons", cached227="moved227c.json")

    def flip(d):
        v = d["rules"]["rules"]["R223a MTL"]
        v["verdict"] = "FLAIR reads more" if v["verdict"] != "FLAIR reads more" else "no different"

    edited(out, "stage223_score.json", "flipped223.json", flip)
    expect_stop(out, work, "bad223v.json", "does not recompute the published verdicts", cached223="flipped223.json")
    say("checks bite: a moved stage 227 read, a moved published comparison and a changed published verdict")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert os.environ.get(k) == "1", f"run single-threaded: {k}=1"
    T3.JOBS = os.environ.get("TEST_JOBS", T3.JOBS)  # the workers every scorer here uses (stage 223's test: 6)
    test_verdicts()
    test_honest()
    work = build(out)
    test_end_to_end(out, work)
    test_checks_bite(out, work)
    print("TEST SCORE235 PASSES")
