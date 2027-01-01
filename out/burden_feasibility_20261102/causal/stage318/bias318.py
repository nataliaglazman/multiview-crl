"""Stage 318: stage 304's bias test with stage 305's regional code (rules in causal/stage318/NOTES.md, written before this code or any
result). Only the code that is adjusted for changes: stage 304's script (bias304.py) draws the studies, reads, estimates and gathers, and
its saved parts give R_stop and ae512 on the same people, studies and resamples. Nothing is trained. Group results only.

  python bias318.py part OUT.npz --set best|two|ucd --how both|T1|FLAIR --code E|K|J <bias304.py part's other flags>       # cluster
  python bias318.py join OUT.json --parts DIR --parts304 DIR --ref304 F --ref305 F --measures F                          # cluster
  python bias318.py rule OUT.json [--out TXT]
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

import bias304 as F
import both304 as B
import score281 as S
import score305 as P

MARGIN = 0.06  # rule A's margin, stage 304's R3
TOL304, TOLSAME = 1e-6, 1e-9  # how closely stage 304's own numbers, and the bias with nothing adjusted, must come back
CODES = {"E": [f"{P.ER}_s{s}" for s in S.SEEDS], "J": [f"{P.RS3}_s0"]}
CODES["K"] = CODES["E"]  # the regional code read with stage 305's reader, one kernel per region among its choices
NAMES = {"E": "regional code", "R": "whole-brain code (R_stop)", "A": "autoencoder (ae512)", "J": "three R_stop seeds joined",
         "K": "regional code, a kernel per region"}
JOBS = ([("best", "both", "E"), ("ucd", "both", "E")] + [("two", h, "E") for h in ("T1", "FLAIR")]
        + [("two", h, c) for c in ("K", "J") for h in B.HOW])
F.JOBS = F.JOBS + JOBS


def load(a):
    """(representations, ids, this code's labels); representations() stops if the people are not R_stop's in R_stop's order."""
    import adni_anchors as A

    first = "Rstop_s42"
    codes = {first: str(S.code_paths(a.adni)[0][first])}
    codes.update({x: str(Path(a.adni) / "stage305" / "joined" / f"{x}.npz") for x in CODES[a.code]})
    reps, ids = A.representations(codes, {}, [], None)
    return reps, ids, CODES[a.code]


def region_reader(x_fit, x_held, y_fit):
    return P.predict_blocks()(x_fit, x_held, y_fit)


def bias_of(got, how, c, x):
    """(seeds, 1 + resamples): the bias left on measure x, with both scans or the average of the two single scans ("one")."""
    if how == "one":
        return F.one_scan(bias_of(got, "T1", c, x), bias_of(got, "FLAIR", c, x))
    g = got["ucd" if x == B.UCD else "best" if how == "both" and c in "ERA" else "two", how, c]
    return g["bias"][:, :, g["names"].index(x)]


def versus(a, b):
    """The first code's bias minus the second's: the seeds' medians with their interval, and every pair of seeds."""
    d, pairs = F.compare(a, b)
    return {"delta": d, "pairs": pairs, "biases": [F.point(np.median(v, 0)) for v in (a, b)]}


def join(a):
    with tempfile.TemporaryDirectory() as tmp:  # gather() stops unless every part met stage 304's studies and people
        for f in (*Path(a.parts304).glob("*.npz"), *Path(a.parts).glob("*.npz")):
            (Path(tmp) / f.name).symlink_to(f.resolve())
        got = F.gather(tmp, F.measures_of(a.measures))
    sides = {f"{s} {h} {c}": {x: F.side(got[s, h, c], j) for j, x in enumerate(got[s, h, c]["names"]) if s != "best" or x in (B.LESION, F.VENT)}
             for s, h, c in F.JOBS}
    old = [(sides[k][x][q], v[q]) for k, both in json.loads(Path(a.ref304).read_text())["codes"].items() for x, v in both.items()
           if x not in ("held", "n") for q in ("bias", "unread", "price", "rule", "over", "seeds")]
    file305 = json.loads(Path(a.ref305).read_text())["anatomy"]
    read = np.median(1 - F.one_scan(*(got["two", h, "K"]["unread"][:, 0] for h in ("T1", "FLAIR"))), 0)
    want = [file305["tables"]["whole"]["per_measure"][P.ER][file305["names"].index(x)] for x in (B.LESION, F.VENT)]
    e = got["best", "both", "E"]
    same = 0.0  # the bias with nothing adjusted depends only on the people and the studies
    for s, h, c in JOBS:
        g, first = got[s, h, c], got[next(j for j in F.JOBS if j[0] == s)]
        same = max(same, float(np.abs(g["price"] - first["price"][:, [first["names"].index(x) for x in g["names"]]]).max()))
    out = {"gate": {"same studies": same, "stage 304's numbers": max(float(np.max(np.abs(np.subtract(p, q)))) for p, q in old), "numbers compared": len(old),
                    "stage 305's reads": float(np.max(np.abs(read - want))), "reads": read.tolist()},
           "codes": {k: v for k, v in sides.items() if k.split()[2] in "ERAKJ"}, "between": {}, "average": {},
           "miss": F.point(F.average_miss(e["bias"], e["price"], e["unread"])),
           "signed": F.point(np.median((e["bias"] - e["price"] * e["unread"]).mean(2), 0)),
           "each": {"names": e["names"], "price": e["price"][0].tolist(),
                    **{c: np.median(got["best", "both", c]["bias"][:, 0], 0).tolist() for c in "ERA"}}}
    for x in (B.LESION, F.VENT, B.UCD):
        for how in ("both",) if x == B.UCD else ("both", "one"):
            for c in "RA" if x == B.UCD else "RAJ":
                out["between"][f"{how} {x} {c}"] = versus(bias_of(got, how, "E", x), bias_of(got, how, c, x))
    for c in "RA":
        g = got["best", "both", c]
        out["average"][c] = {**versus(e["bias"].mean(2), g["bias"].mean(2)),
                             "lower in": int((np.median(e["bias"][:, 0], 0) < np.median(g["bias"][:, 0], 0)).sum()), "of": len(e["names"])}
    Path(a.out).write_text(json.dumps(out))
    print("JOINED", {k: round(v, 9) for k, v in out["gate"].items() if k != "reads"}, flush=True)


def word(d, lo, hi, pairs):
    if d <= -MARGIN and hi < 0 and max(pairs) < 0:
        return "the regional code leaves less bias"
    if d >= MARGIN and lo > 0 and min(pairs) > 0:
        return "the regional code leaves more bias"
    return "no clear difference"


def passed(g):
    return g["same studies"] <= TOLSAME and g["stage 304's numbers"] <= TOL304 and g["stage 305's reads"] <= B.TOL


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    g, ok = d["gate"], passed(d["gate"])
    f = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    s = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    pairs = lambda b: f"seed pairs {min(b['pairs']):+.3f} to {max(b['pairs']):+.3f}"
    lines = [f"Gate 2, the regional code's one-scan reads against stage 305's: largest difference {g['stage 305' + chr(39) + 's reads']:.6f} (lesion load {g['reads'][0]:.3f}, ventricle {g['reads'][1]:.3f})",
             f"Gate 3, stage 304's own numbers come back: largest difference {g['stage 304' + chr(39) + 's numbers']:.1e} over {g['numbers compared']}; same studies and people in every part: {g['same studies']:.1e}",
             "GATES PASS" if ok else "A GATE FAILS, nothing is read"]
    if ok:
        both = d["codes"]["best both E"][B.LESION]
        for how, title in (("both", "both scans (the main answer)"), ("one", "one scan")):
            b = d["between"][f"{how} {B.LESION} R"]
            lines.append(f"RULE A, lesion load, {title}: regional {f(b['biases'][0])}, whole-brain {f(b['biases'][1])}, difference {s(b['delta'])}, {pairs(b)}: "
                         f"{word(*b['delta'], b['pairs']).upper()}")
        lines.append(f"RULE B, lesion load, both scans, regional code: bias left {f(both['bias'])}: {F.word_r1(*both['bias'][1:]).upper()}")
        lines.append(f"RULE C, {len(d['each']['names'])} measures, both scans, regional code: average miss {f(d['miss'])}: {F.word_r2(*d['miss'][1:]).upper()} (signed {s(d['signed'])})")
        for x, title in ((B.LESION, "Lesion load"), (F.VENT, "Right lateral ventricle"), (B.UCD, "UC Davis lesion volume")):
            lines.append(f"\n{title}, both scans (bias left; the cost rule says; unread share; seeds); nothing adjusted "
                         f"{f(d['codes']['ucd both E' if x == B.UCD else 'best both E'][x]['price'])}")
            for c in "ERA" if x == B.UCD else "ERAJK":
                v = d["codes"][f"{'ucd' if x == B.UCD else 'best' if c in 'ERA' else 'two'} both {c}"][x]
                lines.append(f"  {NAMES[c]:36s} {f(v['bias'])}; {v['rule'][0]:.3f}; {v['unread'][0]:.3f}; " + ", ".join(f"{q:.3f}" for q in v["seeds"]))
            for c in "RA" if x == B.UCD else "RAJ":
                b = d["between"][f"both {x} {c}"]
                lines.append(f"  regional minus {NAMES[c]}: {s(b['delta'])}, {pairs(b)}")
            if x != B.UCD:
                for c in "RAJ":
                    b = d["between"][f"one {x} {c}"]
                    lines.append(f"  one scan: regional {f(b['biases'][0])}, {NAMES[c]} {f(b['biases'][1])}, difference {s(b['delta'])}")
                lines += [f"    {h:5s} " + "; ".join(f"{NAMES[c]} {d['codes'][f'two {h} {c}'][x]['bias'][0]:.3f} (unread {d['codes'][f'two {h} {c}'][x]['unread'][0]:.3f})" for c in "ERAJK")
                          for h in ("T1", "FLAIR")]
        lines.append("\nAverage bias left over the measures, both scans")
        for c in "RA":
            b = d["average"][c]
            lines.append(f"  regional {f(b['biases'][0])}, {NAMES[c]} {f(b['biases'][1])}, difference {s(b['delta'])}, {pairs(b)}; lower in {b['lower in']} of {b['of']}")
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return ok


def main():
    if sys.argv[1:2] == ["part"]:  # stage 304's own command, with this stage's codes
        F.load = load
        if "K" in sys.argv[sys.argv.index("--code") + 1]:
            F.reader = region_reader
        return F.main()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--parts304", "--ref304", "--ref305", "--measures"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    join(a) if a.cmd == "join" else rule(a.result, a.out)


if __name__ == "__main__":
    main()
