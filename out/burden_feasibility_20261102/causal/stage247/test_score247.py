"""Stage 247's scorer on stand-ins: stage 243's stand-in worlds (1,019 subjects; banks built by adni_bank.py's own
functions; no ADNI data) with stage 245's stand-in reports, reused as they are.
1. Helpers: the call needs both gains (against the 2 mm part and against the width control) above .035 with intervals
   above zero; "less"; what follows.
2. End to end, nothing planted: every gate passes (G1 reproduces stage 245's stand-in anchor reads exactly); no call is
   "adds"; the calls are the rule function of the stored comparisons; nothing returned holds a stand-in ID; the rules
   print.
3. Positive control: the planted world (a one-voxel checkerboard following the DGM own parts in one T1 box; 2 mm means
   cancel it): T1 DGM "adds" and FLAIR DGM does not.
4. The checks bite: a stopped stage 245 report, a moved stage 245 anchor read and other offsets each stop the job.

    python test_score247.py OUT_DIR [WORLDS_DIR [REPORTS_245_DIR]]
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
C = HERE.parent
sys.path[:0] = [str(HERE)] + [str(C / f"stage{s}") for s in (245, 243, 235, 225, 223, 221, 218, 214, 213, 212, 190,
                                                             179, 156, 90)] + [
    str(D), str(D.parent / "regional_pilot_20261028" / "shim"), str(D.parents[1])]
import score247 as SC  # noqa: E402

T0 = time.time()
JOBS = 6
SCRATCH = Path("/tmp/claude-9972/-home-ng24-projects-multiview-crl/774476b4-837d-4af9-bdf8-017b5dd3b602/scratchpad")
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def say(text):
    print(f"[{time.time() - T0:5.0f} s] {text}", flush=True)


def test_helpers():
    up = {"gain": 0.04, "interval": [0.01, 0.07]}
    flat = {"gain": 0.01, "interval": [-0.01, 0.03]}
    assert SC.call(up, up) == "adds"
    assert SC.call(up, flat) == "no different", "a gain the width control matches must not count"
    assert SC.call(flat, up) == "no different"
    assert SC.call({"gain": 0.05, "interval": [-0.001, 0.1]}, up) == "no different"
    assert SC.call({"gain": -0.04, "interval": [-0.07, -0.01]}, flat) == "less"
    assert SC.call({"gain": 0.025, "interval": [0.01, 0.04]}, {"gain": 0.03, "interval": [0.01, 0.05]},
                   SC.DESCRIBED_MARGIN) == "adds"
    none = {v: {g: "no different" for g in SC.RULE_GROUPS} for v in SC.VIEWS}
    assert SC.follows(none).startswith("the 1 mm-only signal is a copy")
    some = json.loads(json.dumps(none))
    some["T1"]["DGM"] = "adds"
    assert "T1 DGM" in SC.follows(some) and "worth building" in SC.follows(some)
    say("helpers: both gains needed for adds; less; what follows")


def run(world, rep245, out, name="score.json"):
    argv = [sys.executable, str(HERE / "score247.py"), str(out / name), "--bank", str(world / "bank2"), "--bank1",
            str(world / "bank1"), "--work", str(world / "work"), "--parcels", str(world / "parcels212.npz"),
            "--rep245", str(rep245), "--jobs", str(JOBS), "--subjects-from-bank"]
    return subprocess.run(argv, env=ENV, capture_output=True, text=True)


def finished(world, rep245, out):
    out.mkdir(parents=True, exist_ok=True)
    res = run(world, rep245, out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    rules = subprocess.run([sys.executable, str(HERE / "score247.py"), "rules", str(out / "score.json"), "--summary",
                            str(out / "rules.txt")], env=ENV, capture_output=True, text=True)
    assert rules.returncode == 0, rules.stderr[-3000:]
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep["stopped"]
    for view in SC.VIEWS:
        assert rep["read_check"][view]["max_diff"] < 1e-9 and rep["read_check"][view]["reads"] == 6, rep["read_check"]
    for d, key in (("corrected", "calls"), ("original", "calls_original")):
        assert rep[key] == SC.calls(rep["comparisons"][d])
        for view in SC.VIEWS:
            for g in SC.GROUPS:
                c = rep["comparisons"][d][view][g]
                r = rep["reads"][d][view]
                assert abs(c["vs_2mm"]["gain"] - (r["pf"][g] - r["p2"][g])) < 1e-12
                assert abs(c["vs_width"]["gain"] - (r["pf"][g] - r["p2w"][g])) < 1e-12
    assert rep["calls_described_margin"] == SC.calls(rep["comparisons"]["corrected"], SC.DESCRIBED_MARGIN)
    assert rep["follows"] == SC.follows(rep["calls"])
    ids = [str(s) for s in np.load(world / "bank2" / "test_ids.npy", allow_pickle=True)[:3]]
    for f in ("score.json", "rules.txt"):
        blob = (out / f).read_text()
        assert not any(i in blob for i in ids) and "_S_" not in blob, f"an ID-like string in {f}"
    text = (out / "rules.txt").read_text()
    assert "CALLS (R247)" in text and "rule R247 T1 DGM" in text and "G1 FLAIR" in text
    return rep, text


def test_null(worlds, reps, out):
    rep, text = finished(worlds / "null", reps / "null" / "score.json", out / "null")
    assert all(c != "adds" for v in rep["calls"].values() for c in v.values()), rep["calls"]
    gaps = {f"{v} {g}": rep["comparisons"]["corrected"][v][g]["vs_2mm"]["gain"] for v in SC.VIEWS for g in SC.GROUPS}
    say("null world: every gate passes (stage 245's anchor reads exact); no call is adds; together minus 2 mm part "
        + ", ".join(f"{k} {x:+.3f}" for k, x in gaps.items()))
    print(text, flush=True)


def test_planted(worlds, reps, out):
    rep, text = finished(worlds / "planted", reps / "planted" / "score.json", out / "planted")
    c = rep["comparisons"]["corrected"]
    assert rep["calls"]["T1"]["DGM"] == "adds", (rep["calls"], c["T1"]["DGM"])
    assert rep["calls"]["FLAIR"]["DGM"] != "adds", (rep["calls"], c["FLAIR"]["DGM"])
    assert rep["follows"].startswith("the 1 mm-only detail adds")
    say(f"positive control: T1 DGM together minus 2 mm part {c['T1']['DGM']['vs_2mm']['gain']:+.3f}, minus width "
        f"control {c['T1']['DGM']['vs_width']['gain']:+.3f} -> adds; FLAIR DGM {c['FLAIR']['DGM']['vs_2mm']['gain']:+.3f} "
        f"-> {rep['calls']['FLAIR']['DGM']}")


def expect_stop(worlds, out, rep, words):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rep245.json"
    path.write_text(json.dumps(rep))
    res = run(worlds / "null", path, out, "stop.json")
    text = res.stdout + res.stderr
    assert res.returncode != 0 and words in text, (words, text[-2000:])
    assert words in json.loads((out / "stop.json").read_text())["stopped"]
    (out / "stop.json").unlink()


def test_checks_bite(worlds, reps, out):
    base = json.loads((reps / "null" / "score.json").read_text())
    expect_stop(worlds, out, {"stopped": "a stand-in failure"}, "stopped report")
    moved = json.loads(json.dumps(base))
    box = next(iter(moved["coarse_anchor_reads"]["T1"]))
    moved["coarse_anchor_reads"]["T1"][box]["DGM"] += 0.01
    expect_stop(worlds, out, moved, "G1")
    other = json.loads(json.dumps(base))
    other["offsets"] = [0, 0, 0]
    expect_stop(worlds, out, other, "G2: the banks' offsets")
    say("checks bite: a stopped stage 245 report, a moved anchor read and other offsets each stop the job")


def main(out, worlds=SCRATCH / "test_score243", reps=SCRATCH / "test_score245"):
    out, worlds, reps = Path(out), Path(worlds), Path(reps)
    for w in ("null", "planted"):
        assert (worlds / w / "bank1").exists() and (reps / w / "score.json").exists(), f"no stand-in world {w}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    test_helpers()
    test_null(worlds, reps, out)
    test_planted(worlds, reps, out)
    test_checks_bite(worlds, reps, out / "bite")
    say("TEST SCORE247 PASSES")


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["/tmp/test_score247"]))
