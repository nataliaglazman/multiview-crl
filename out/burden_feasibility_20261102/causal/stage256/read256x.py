"""An independent look at the export's report (no export256, no core257): recomputes rule R256x's word from the report's
own gains, checks each gate's number against its limit, each gain against the reads it is a difference of, and the
cross-fitted codes' reads against the re-read's report. Reads only aggregate reports.

    python read256x.py run_x/score.json [--first run/score.json] [--reread run_w/score.json]

Exit 0 when everything agrees; every disagreement is listed.
"""

import argparse
import json
import math
import sys
from pathlib import Path

GROUPS, SEEDS, MARGIN, GRID_END = ("VENT", "MTL", "DGM"), ("42", "1", "2"), 0.03, 0.10
GAINS = "export minus the adopted code"
FILES = [f.format(s) for s in SEEDS for f in ("s{}.npz", "head_s{}.pt")]


def call(gain, low, high):
    return "above" if gain >= MARGIN and low > 0 else "below" if gain <= -MARGIN and high < 0 else "level"


def numbers(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from numbers(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from numbers(v)
    elif isinstance(x, float):
        yield x


def main(argv=None):
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("report")
    p.add_argument("--first", default=str(here / "run" / "score.json"))
    p.add_argument("--reread", default=str(here / "run_w" / "score.json"))
    p.add_argument("--stand-in", action="store_true", help="a made-up bank: no check of ADNI's sizes")
    a = p.parse_args(argv)
    text = Path(a.report).read_text()
    rep, first, again = json.loads(text), json.loads(Path(a.first).read_text()), json.loads(Path(a.reread).read_text())
    wrong = []

    def need(ok, what):
        if not ok:
            wrong.append(what)

    need("_S_" not in text, "an ID-like string in the report")
    need(all(math.isfinite(v) for v in numbers(rep)), "a number that is not finite")
    if "stopped" in rep:
        print(f"STOPPED: {rep['stopped']}")
        need(not {"verdict", "accepted", "files", "comparisons"} & set(rep), "a stopped report holds a verdict")
        for w in wrong:
            print("DISAGREES:", w)
        return 1
    if not a.stand_in:
        need(rep["people"] == 1019 and rep["bank"] == {"train": 1121, "val": 275, "test": 156}, f"people {rep['people']}, bank {rep['bank']}")
        need(rep["steps limit"] == 10000, f"steps limit {rep['steps limit']}")
    need(rep["margin"] == MARGIN and rep["seed"] == 256 and rep["units"] == 32, "margin, seed or units")
    need(rep["people"] == first["people"] == again["people"], "the three reports read different numbers of people")
    need(rep["base_check"] <= 1e-9, f"base check {rep['base_check']:.1e}")
    need(rep["gw"]["sets"] == 6 and rep["gw"]["max_diff"] <= 1e-6, f"GW {rep['gw']['max_diff']:.1e}")
    need(set(rep["gr"]) == {"O", "W"} and max(rep["gr"].values()) <= 0.002, f"GR {rep['gr']}")
    print(f"gates: GW {rep['gw']['max_diff']:.1e} on {rep['gw']['box']}; GR O {rep['gr']['O']:.1e}, W {rep['gr']['W']:.1e}; base "
          f"check {rep['base_check']:.1e}")
    for s in SEEDS:
        h, gx, then = rep["heads"][s]["here"], rep["gx"][s], first["heads"][f"same-split code s{s}"][0]
        need(h["fit"] == rep["bank"]["train"] and h["held"] == rep["bank"]["val"] and h["seed"] == int(s), f"seed {s}: fitted on {h['fit']}, stopped on {h['held']}")
        need(h["top1"] >= 10 * h["chance"], f"GT, seed {s}: {h['top1']:.3f} against chance {h['chance']:.4f}")
        need(gx["same"] <= 1e-3, f"GX, seed {s}: the file is off its head's code by {gx['same']:.1e}")
        need(gx["match"] >= 10 * gx["chance"] and abs(gx["chance"] - 1 / rep["bank"]["test"]) < 1e-12, f"GX, seed {s}: test match {gx['match']:.3f}")
        need(all(rep["heads"][s]["first job"][k] == then[k] for k in ("fit", "held", "loss", "step", "top1")), f"seed {s}: the first job's head is misquoted")
        print(f"head s{s}: best step {h['step']} (first job {then['step']}), held-back loss {h['loss']:.3f} ({then['loss']:.3f}), match "
              f"{h['top1']:.3f} ({then['top1']:.3f}); file off by {gx['same']:.1e}; test people match {gx['match']:.3f} "
              f"(chance {gx['chance']:.4f})")
    reads = {k: v["reads"] for k, v in rep["sets"].items()}
    need(list(reads) == [f"code s{s}" for s in SEEDS] + [f"export s{s}" for s in SEEDS], f"representations {list(reads)}")
    calls, worst = {}, 0.0
    for s in SEEDS:
        for r in ("O", "W"):
            for g in GROUPS:
                gap = abs(reads[f"code s{s}"][r][g] - again["sets"][f"code s{s}"]["reads"][r][g])
                worst = max(worst, gap)
                need(gap <= 0.002, f"code s{s} under {r}, {g}: {reads[f'code s{s}'][r][g]:.4f} against the re-read's")
        calls[s] = {}
        for g in GROUPS:
            c = rep["comparisons"][GAINS][s][g]
            for r in ("O", "W"):
                need(abs(c[r][0] - (reads[f"export s{s}"][r][g] - reads[f"code s{s}"][r][g])) < 1e-9, f"gain s{s} {g} {r} is not the reads' difference")
                need(c[r][1] <= c[r][0] <= c[r][2], f"gain s{s} {g} {r} lies outside its interval")
            calls[s][g] = call(*c["W"])
            need(abs(rep["old reads"][f"export s{s}"][g][1] - first["reads"][f"same-split code s{s}"][g]) < 1e-12, f"s{s} {g}: the first job's same-split read is misquoted")
    print(f"the cross-fitted codes read as in the re-read's report within {worst:.1e}")
    ends = {k: v["at the grid's end"] for k, v in rep["sets"].items()}
    limited = any(x is not None and x > GRID_END for per in ends.values() for x in per.values())
    word = "not judged" if limited else "accepted" if all(v == "level" for c in calls.values() for v in c.values()) else "not accepted"
    need(calls == rep["calls"], f"calls differ: {calls} against {rep['calls']}")
    need(word == rep["verdict"] and rep["accepted"] == (word == "accepted"), f"the rule gives \"{word}\", the report \"{rep['verdict']}\"")
    names = [f["file"] for f in rep["files"]]
    need(names == (FILES if rep["accepted"] else ["pending_" + f for f in FILES]), f"files {names}")
    need(all(f["bytes"] > 0 and len(f["sha256"]) == 12 for f in rep["files"]), "a file without size or checksum")
    print(f"{'':12s}" + "".join(f"{g + ' O':>9s}{g + ' W':>9s}" for g in GROUPS))
    for k, r in reads.items():
        print(f"{k:12s}" + "".join(f"{r['O'][g]:9.3f}{r['W'][g]:9.3f}" for g in GROUPS))
    for s in SEEDS:
        print(f"first job's same-split head s{s} under O: " + ", ".join(f"{g} {first['reads'][f'same-split code s{s}'][g]:.3f}" for g in GROUPS))
    for g in GROUPS:
        for s in SEEDS:
            c = rep["comparisons"][GAINS][s][g]
            print(f"{g} s{s}: export minus the code under W {c['W'][0]:+.4f} [{c['W'][1]:+.4f}, {c['W'][2]:+.4f}] {calls[s][g]}; "
                  f"under O {c['O'][0]:+.4f} [{c['O'][1]:+.4f}, {c['O'][2]:+.4f}]")
    print("W at its grid's end, largest share: "
          + format(max((x for per in ends.values() for x in per.values() if x is not None), default=float("nan")), ".2f"))
    print("files: " + "; ".join(f"{f['file']} {f['bytes']} bytes {f['sha256']}" for f in rep["files"]))
    print(f"R256x by this script: {word.upper()}; the report says {rep['verdict'].upper()} ({rep['seconds']} s)")
    for w in wrong:
        print("DISAGREES:", w)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
