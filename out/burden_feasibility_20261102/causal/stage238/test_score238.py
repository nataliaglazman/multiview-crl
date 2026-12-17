"""Stage 238's scorer on stand-ins (stage 235's stand-in world; no ADNI data).

1. The rules: R238a's calls (.035, the interval's side, 2 of 3 seeds; at .02 too) and R238b's margin (the .05 floor,
   twice the largest plain difference) and calls.
2. Redundancy: a column built from three others plus noise reads the R2 it was built with (within .05); a column of
   noise reads about 0.
3. End to end, run as a script, on stage 235's stand-ins with stage 213's and stage 235's reports made by their own
   scorers, and code-batch "exports" that are the stand-in 160,000-step exports: every gate passes exactly; the
   code-batch reads equal the 160k reads exactly, so the code-batch-minus-160k comparisons are exactly 0 with interval
   [0, 0]; R238a's gains are the reads' differences; the verdicts are the rule functions of the stored comparisons;
   R238b's medians equal redundancy() run directly; no ID-like string; the rules print.
4. The checks bite: a stopped stage 235 report, a run without DONE, a run with a rebuild missing, a rebuild after the
   first with spread .80, a non-finite code-batch export, a moved stage 213 read and a moved stage 235 read each stop
   the job.

    python test_score238.py OUT_DIR
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "stage235"), str(HERE.parent / "stage225"),
                str(HERE.parent / "stage221"), str(HERE.parent / "stage227"), str(HERE.parent / "stage223"),
                str(HERE.parent / "stage218"), str(HERE.parent / "stage216"), str(HERE.parent / "stage214"),
                str(HERE.parent / "stage213"), str(HERE.parent / "stage212"), str(HERE.parent / "stage197"), str(D),
                str(D.parent / "regional_pilot_20261028" / "shim"), str(D.parents[1])]
import test_score235 as T35  # noqa: E402  (stage 235's stand-in world)
import score235 as S35  # noqa: E402
import score238 as SC  # noqa: E402

T0 = time.time()
JOBS = "6"
SEEDS = [str(s) for s in SC.SEEDS]


def say(text):
    print(f"{text} ({time.time() - T0:.0f} s)", flush=True)


def comp(gain, lo, hi):
    return {"gain": gain, "interval": [lo, hi]}


def test_rules():
    v = SC.verdict_a(dict(zip(SEEDS, [comp(.04, .01, .07), comp(.036, .001, .07), comp(-.1, -.2, -.05)])))
    assert v["verdict"] == "more" and v["calls"] == dict(zip(SEEDS, ["more", "more", "less"])), v
    v = SC.verdict_a(dict(zip(SEEDS, [comp(.04, -.01, .07), comp(.036, .001, .07), comp(.0, -.2, .2)])))
    assert v["verdict"] == "no different", v  # one seed's interval crosses zero
    near = dict(zip(SEEDS, [comp(.034, .01, .07), comp(.05, .001, .07), comp(.0, -.2, .2)]))
    assert SC.verdict_a(near)["verdict"] == "no different"  # .034 is below the margin
    assert SC.verdict_a(near, SC.DESCRIBED_MARGIN)["verdict"] == "more"
    v = SC.verdict_a(dict(zip(SEEDS, [comp(-.04, -.07, -.01), comp(-.036, -.06, -.001), comp(.1, .05, .2)])))
    assert v["verdict"] == "less", v
    plain = dict(zip(SEEDS, [.80, .81, .79]))
    assert abs(SC.margin_b(plain) - .05) < 1e-12  # twice .02 is below the floor
    assert abs(SC.margin_b(dict(zip(SEEDS, [.80, .84, .79]))) - .10) < 1e-12  # twice .05
    v = SC.verdict_b(plain, dict(zip(SEEDS, [.74, .75, .80])))
    assert v["verdict"] == "less redundant" and v["calls"] == dict(zip(SEEDS, ["less", "less", "no"])), v
    assert SC.verdict_b(plain, dict(zip(SEEDS, [.76, .75, .80])))["verdict"] == "no different"  # -.04 is inside
    assert SC.verdict_b(plain, dict(zip(SEEDS, [.86, .87, .70])))["verdict"] == "more redundant"
    say("rules: R238a's calls at .035 and .02 and R238b's margin and calls are as written")


def test_redundancy():
    rng = np.random.default_rng(238)
    n = 600
    base = rng.standard_normal((n, 6))
    signal = base[:, :3] @ np.array([1.0, 0.5, -0.7])
    y = signal + np.sqrt(signal.var() * 0.4 / 0.6) * rng.standard_normal(n)  # R2 .6 by construction
    r2 = SC.box_redundancy(np.column_stack([y, base]), 0)
    r0 = SC.box_redundancy(np.column_stack([rng.standard_normal(n), base]), 0)
    assert abs(r2 - 0.6) < 0.05 and -0.05 < r0 < 0.03, (r2, r0)
    say(f"redundancy: a column built with R2 .60 reads {r2:.3f}; noise reads {r0:.3f}")


def cb_run(run, spread=None, done=True, drop=None):
    """A code-batch run's folder as box_infonce_cb.py writes it (log records and DONE); spread maps a step to its
    median spread (default .9 at step 1, .5 after)."""
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    spread = spread or {}
    recs = []
    for st in range(1, SC.STEPS + 1, SC.EVERY):
        if st == drop:
            continue
        m = spread.get(st, 0.9 if st == 1 else 0.5)
        recs.append({"step": st, "rebuild": True, "spread_median": m, "spread_quartiles": [m - .02, m + .02],
                     "spread_max": m + .05, "rebuild_seconds": 20.0})
        if (st - 1 + SC.EVERY) % 1000 == 0:
            recs.append({"step": st - 1 + SC.EVERY, "train_loss": 3.1, "fit_loss": 3.0, "fit_top1": 0.3,
                         "val_loss": 3.5, "val_top1": 0.2, "seconds": 1.0})
    recs.append({"step": SC.STEPS, "draws": {"min": 300, "p5": 400.0, "median": 600.0, "p95": 800.0, "max": 900,
                                              "mean": 600.0, "below_quarter_mean": 0}})
    (run / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    if done:
        (run / "DONE").write_text(f"{SC.STEPS}\n")


def build(out):
    work = T35.build(out)  # bank, exports (trained, untrained, 80k, 160k), runs; stages 212-227's reports
    S35.main(T35.args(out, work, "stage235_score.json"))
    assert "stopped" not in json.loads((out / "stage235_score.json").read_text())
    cb = out / "cb"
    cb.mkdir(exist_ok=True)
    for s in SEEDS:
        shutil.copy(out / "exports" / f"s{s}_160k.npz", cb / f"s{s}_trained.npz")
        shutil.copy(out / "exports" / f"s{s}_untrained.npz", cb / f"s{s}_untrained.npz")
        cb_run(out / "cbruns" / f"s{s}")
    say("stand-ins: stage 213 and 235 reports made by their own scorers; code-batch exports = the 160k exports")
    return work


def args(out, work, name, cb="cb", cbruns="cbruns", c213="stage213_score.json", c235="stage235_score.json"):
    return [str(out / name), "--bank", str(out / "bank"), "--work", str(work), "--parcels",
            str(out / "parcels212.npz"), "--plain", str(out / "exports"), "--cb", str(out / cb), "--plain-runs",
            str(out / "runs"), "--cb-runs", str(out / cbruns), "--exports160k", str(out / "exports"), "--cached213",
            str(out / c213), "--cached235", str(out / c235), "--jobs", JOBS, "--subjects-from-bank"]


def test_end_to_end(out, work):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    run = subprocess.run([sys.executable, str(HERE / "score238.py")] + args(out, work, "score.json"), env=env,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    run = subprocess.run([sys.executable, str(HERE / "score238.py"), "rules", str(out / "score.json"), "--summary",
                          str(out / "rules.txt")], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    for part in ("runs", "subjects", "base_check", "reads", "picks", "read_check", "r238a", "verdicts_a",
                 "verdicts_a_described_margin", "described", "redundancy", "verdict_b"):
        assert part in rep, f"the report lacks {part}"
    assert rep["read_check"]["reads"] == 3 + 3 * 3 * 2 and rep["read_check"]["max_diff"] < 1e-9, rep["read_check"]
    reads = rep["reads"]
    for d in SC.DESIGNS:
        for g in SC.GROUPS:
            for s in SEEDS:
                assert reads[d][f"s{s}_cb"][g] == reads[d][f"s{s}_160k"][g], (d, g, s)
                x = rep["r238a"][d][g][s]
                assert abs(x["gain"] - (reads[d][f"s{s}_cb"][g] - reads[d][f"s{s}_plain"][g])) < 1e-12
                assert x["interval"][0] <= x["gain"] + 1e-9 or x["interval"][1] >= x["gain"] - 1e-9
            assert rep["verdicts_a"][d][g] == SC.verdict_a(rep["r238a"][d][g])
            assert rep["verdicts_a_described_margin"][d][g] == SC.verdict_a(rep["r238a"][d][g], SC.DESCRIBED_MARGIN)
    for g in SC.GROUPS:
        for s in SEEDS:
            x = rep["described"]["160k"][g][s]
            assert x["gain"] == 0.0 and x["interval"] == [0.0, 0.0], (g, s, x)
    assert max(abs(reads["corrected"][f"s{s}_cb"][g] - reads["corrected"][f"s{s}_plain"][g])
               for s in SEEDS for g in SC.GROUPS) > 1e-6, "the code-batch and plain codes read alike"
    for s in SEEDS:
        direct = SC.redundancy(out / "exports" / f"s{s}_160k.npz", out / "bank", int(JOBS))
        assert rep["redundancy"][f"cb_s{s}"]["median"] == direct["median"], (s, direct["median"])
    vb = SC.verdict_b({s: rep["redundancy"][f"plain_s{s}"]["median"] for s in SEEDS},
                      {s: rep["redundancy"][f"cb_s{s}"]["median"] for s in SEEDS})
    assert rep["verdict_b"] == json.loads(json.dumps(vb)), (rep["verdict_b"], vb)
    assert rep["runs"]["42"]["cb"]["spread_worst_after_first"] == 0.5 and rep["runs"]["42"]["plain"] is not None
    assert "_S_" not in json.dumps(rep)
    text = (out / "rules.txt").read_text()
    assert "VERDICTS:" in text and "rule R238a MTL" in text and "rule R238b" in text
    say(f"end to end, as a script: every gate passes exactly ({rep['read_check']['reads']} published reads); "
        f"{text.strip().splitlines()[-1]} (stand-in, n = {rep['subjects']})")


def expect_stop(out, work, name, words, **kw):
    try:
        SC.main(args(out, work, name, **kw))
    except SystemExit as e:
        assert words in str(e), (words, str(e))
    else:
        raise AssertionError(f"not caught: {words}")
    assert words in json.loads((out / name).read_text())["stopped"]


def edited(out, src, dst, fn):
    rep = json.loads((out / src).read_text())
    fn(rep)
    (out / dst).write_text(json.dumps(rep))


def test_checks_bite(out, work):
    edited(out, "stage235_score.json", "s235_stopped.json", lambda r: r.update(stopped="a stand-in stop"))
    expect_stop(out, work, "bite0.json", "stopped report", c235="s235_stopped.json")
    for tag, kw, words in (("nodone", {"done": False}, "did not finish"), ("drop", {"drop": 10001}, "rebuilt at"),
                           ("spread", {"spread": {501: 0.80}}, "G3")):
        runs = out / f"cbruns_{tag}"
        for s in SEEDS:
            cb_run(runs / f"s{s}", **(kw if s == "1" else {}))
        expect_stop(out, work, f"bite_{tag}.json", words, cbruns=runs.name)
    nan = out / "cb_nan"
    shutil.copytree(out / "cb", nan, dirs_exist_ok=True)
    e = dict(np.load(nan / "s2_trained.npz"))
    e["val_t1"] = e["val_t1"].copy()
    e["val_t1"][0, 0, 0] = np.nan
    np.savez(nan / "s2_trained.npz", **e)
    expect_stop(out, work, "bite_nan.json", "G2", cb=nan.name)
    say("checks bite: a stopped report, a run without DONE, a missing rebuild, a spread of .80 and a non-finite export")

    def move213(r):
        r["families"]["s42_trained_t1"]["unique"]["MTL"]["read"] += 0.01

    def move235(r):
        r["reads"]["corrected"]["pass_a"]["s1_20k"]["DGM"] += 0.01

    edited(out, "stage213_score.json", "s213_moved.json", move213)
    expect_stop(out, work, "bite_213.json", "G1", c213="s213_moved.json")
    edited(out, "stage235_score.json", "s235_moved.json", move235)
    expect_stop(out, work, "bite_235.json", "G1", c235="s235_moved.json")
    say("checks bite: a moved stage 213 read and a moved stage 235 read")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    test_rules()
    test_redundancy()
    work = build(out)
    test_end_to_end(out, work)
    test_checks_bite(out, work)
    print("TEST SCORE238 PASSES")
