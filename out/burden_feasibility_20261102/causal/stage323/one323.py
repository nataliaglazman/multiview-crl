"""Stage 323, part 3 (rules in NOTES.md, "Part 3"): with one scan, does training pay over all 84 measures, or only for lesions? The parts are made
by the scripts of parts 1 and 2 as they are (ways323.py: R, E; codes323.py: the others), with T1 alone and with FLAIR alone. This joins and
reads them. Group results only.

  python one323.py list                                                    # the parts: SCRIPT SET HOW CODE CHUNK
  python one323.py join OUT.json --parts DIR --parts1 DIR --parts2 DIR      # parts1, parts2: what parts 1 and 2 saved
  python one323.py rule OUT.json [--out TXT]
"""

import argparse
import json
from pathlib import Path

import numpy as np

import both304 as B
import codes323 as Q
import core281 as C
import ways323 as M
from check318 import ends, middle

TRAINED = ("R", "E")  # made by ways323.py, whose files also name how many numbers are kept (0: all)
CODES = ("A", "X", "R", "E", "W", "Wraw", "P", "Praw")
PARTS = [("ways323" if c in TRAINED else "codes323", "best", h, c, f"{i}/6") for c in CODES for h in C.VIEWS for i in range(6)]
LINE, WAYS, GENTLE = 0.02, M.WAYS, M.GENTLE


def stem(s, h, c):
    return f"{s}_{h}_{c}" + ("_0" if c in TRAINED else "")


def join(a):
    saved = lambda s, h, c: Q.load_parts(a.parts1 if c in TRAINED else a.parts2, stem(s, h, c))
    one = {(h, c): Q.load_parts(a.parts, stem("best", h, c)) for h in C.VIEWS for c in CODES}
    both = {c: saved("best", "both", c) for c in CODES if c != "X"}
    gap, far = {"one-scan numbers": 0.0, "nothing adjusted": 0.0}, lambda p, q: float(np.abs(p - q).max())
    for (h, c), rows in one.items():
        assert set(rows) == set(both["A"]), (h, c)
        gap["nothing adjusted"] = max(gap["nothing adjusted"], *(far(v["price"], both["A"][x]["price"]) for x, v in rows.items()))
        if c != "X":
            for x, v in saved("two", h, c).items():
                gap["one-scan numbers"] = max(gap["one-scan numbers"], *(far(rows[x][k], v[k]) for k in ("unread", "bias")))
    mean = lambda rows, skip="": np.mean([v["bias"] for x, v in rows.items() if x != skip], axis=0)
    halves = lambda f: {c: (f("T1", c) + f("FLAIR", c)) / 2 for c in CODES}
    view = {h: {c: mean(one[h, c]) for c in CODES} for h in C.VIEWS}
    single, two = halves(lambda h, c: view[h][c]), {c: mean(both[c]) for c in both}
    reads = {"one scan": single, "T1 alone": view["T1"], "FLAIR alone": view["FLAIR"], "without lesion load": halves(lambda h, c: mean(one[h, c], B.LESION))}
    out = {"gate": gap, "control": {}, "pairs": {}, "agree": {}, "codes": {}}
    for h in C.VIEWS:
        out["control"][h] = {"nothing adjusted": float(np.mean([v["price"][0] for v in one[h, "X"].values()])), **{way: float(middle(view[h]["X"][:, j])[0]) for j, way in enumerate(WAYS)}}
    for n, versions, other in Q.PAIRS:
        for j, way in enumerate(WAYS):
            for k, x in reads.items():
                out["pairs"][f"{n}; {k}; {way}"] = Q.versus({c: x[c][:, j] for c in versions}, x[other][:, j])
        each = lambda c: np.array([middle((one["T1", c][x]["bias"] + one["FLAIR", c][x]["bias"])[:, WAYS.index(GENTLE)] / 2)[0] for x in sorted(both["A"])])
        out["agree"][n] = [int((each(other) < each(out["pairs"][f"{n}; one scan; {GENTLE}"]["code"])).sum()), len(both["A"])]
    for c in both:
        read = [float(np.median(np.mean([1 - v["unread"][:, 0] for v in one[h, c].values()], axis=0))) for h in C.VIEWS]
        out["codes"][c] = {"read": read, **{way: {"one": ends(middle(single[c][:, j])), "both": ends(middle(two[c][:, j])), "missing scan": ends(middle(single[c][:, j]) - middle(two[c][:, j]))} for j, way in enumerate(WAYS)}}
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", gap, flush=True)


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda x: f"{x[0]:.3f}"
    g, ok = d["gate"], d["gate"]["one-scan numbers"] <= M.NEAR and d["gate"]["nothing adjusted"] <= M.SAME
    fair = all(abs(c[GENTLE] - c["nothing adjusted"]) <= M.CONTROL for c in d["control"].values())
    lines = ["Gate, against what parts 1 and 2 saved: " + ", ".join(f"{k} within {max(v, 1e-12):.1e}" for k, v in g.items()) + (": PASSES" if ok else ": FAILS, nothing is read"),
             "Control, a code that knows nothing: " + "; ".join(f"{h} alone {c[GENTLE]:.3f} with the gentler adjustment, {c['nothing adjusted']:.3f} with nothing adjusted" for h, c in d["control"].items())
             + (": PASSES" if fair else ": FAILS, nothing is read")]
    if ok and fair:
        show = lambda v: f"{f(v['rival'])}, {f(v['other'])}, {s(v['delta'])}, {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}"
        lines.append("\nTHE RULE. Mean of the 84 measures with one scan (T1 alone and FLAIR alone, averaged), gentler: the rival, the other, rival minus other, range over seed pairs")
        for n, versions, other in Q.PAIRS:
            v = d["pairs"][f"{n}; one scan; {GENTLE}"]
            lines.append(f"  pair {n}, {Q.NAMES[v['code']]} against {Q.NAMES[other]}: {show(v)}: {Q.word(v, LINE).upper()} ({d['agree'][n][0]} of {d['agree'][n][1]} measures)")
        lines.append("\nShown beside it, the same line")
        for n, versions, other in Q.PAIRS:
            for k, way in (("T1 alone", GENTLE), ("FLAIR alone", GENTLE), ("without lesion load", GENTLE), ("one scan", "as now")):
                v = d["pairs"][f"{n}; {k}; {way}"]
                lines.append(f"  pair {n}, {k + (', as now' if way != GENTLE else ''):20s} {show(v)}: {Q.word(v, LINE)} [{Q.NAMES[v['code']]}]")
        lines.append("\nEach code: R2 of the 84 measures from T1 and from FLAIR; bias with one scan, with both, what the missing scan costs, gentler; one scan as now")
        lines += [f"  {Q.NAMES[c]:28s} {v['read'][0]:.3f}, {v['read'][1]:.3f}; {f(v[GENTLE]['one'])}, {f(v[GENTLE]['both'])}, {s(v[GENTLE]['missing scan'])}; {f(v['as now']['one'])}" for c, v in d["codes"].items()]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return ok and fair


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--parts1", "--parts2"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    sub.add_parser("list")
    a = p.parse_args()
    {"join": join, "rule": lambda a: rule(a.result, a.out), "list": lambda a: print("\n".join(" ".join(x) for x in PARTS))}[a.cmd](a)


if __name__ == "__main__":
    main()
