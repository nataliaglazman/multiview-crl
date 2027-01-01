"""Stage 371: every gap and word counted again from the part files, without all371.py. Plain loops, its own weights.   python recount371.py RESULT.json RULE.txt --parts DIR"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

result, text, parts = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]).read_text(), Path(sys.argv[4])
listed = json.loads((Path(__file__).resolve().parent / "measures371.json").read_text())["measures"]
old = {x["name"] for x in listed if x["old"]}
kind_of = {"SV": "volumes inside the brain", "SA": "cortical area", "CV": "cortical volume", "TA": "cortical thickness"}
PAIRS = {"QUESTION 1": "Se T40", "QUESTION 2": "F16 R1", "beside: Se - Qe": "Se Qe", "beside: R1e - P1e": "R1e P1e", "beside: ER - R_stop": "ER Rstop", "beside: ER - W16": "ER W16",
         "beside: F16 seed 42 - Ap seed 42": "F16 Ap", "beside: Se - 64 components": "Se PC64"}
cache = {}


def scores(test, code, how):
    """{measure: {what: runs x draws}}"""
    if (test, code, how) not in cache:
        got = {}
        for path in parts.glob(f"{test}_{code}_{how}_*.npz"):
            with np.load(path) as z:
                ways = list(z["ways"].astype(str))
                for m, x in enumerate(z["names"].astype(str)):
                    assert x not in got
                    got[x] = {"reading": 1 - z["unread"][:, :, m], "bias": z["bias"][:, ways.index("a tenth"), :, m], "usual": z["bias"][:, ways.index("as now"), :, m], "price": z["price"][0, m]}
        assert len(got) == 253, (test, code, how, len(got))
        cache[test, code, how] = got
    return cache[test, code, how]


def average(test, code, scans, what, group):
    hows = ("T1", "FLAIR") if scans == "one scan" else ("side",)
    boxes = defaultdict(list)
    for how in hows:
        for x, v in scores(test, code, how).items():
            family = kind_of[x[-2:]]
            if group in ("253, families alike", family):
                boxes[family].append(v[what])
            elif group == "253, plain mean" or (group == "the 84" and x in old) or (group == "the other 169" and x not in old):
                boxes["all"].append(v[what])
    return sum(sum(b) / len(b) for b in boxes.values()) / len(boxes)


pick = np.random.default_rng(344).integers(0, 3, (1000, 3))


def line_of(x, alone):
    middle = lambda v: sorted(v)[len(v) // 2]
    if alone:
        return np.array([middle(x[:, d]) for d in range(1001)])
    return np.array([middle(x[:, 0])] + [middle([x[r, d + 1] for r in pick[d]]) for d in range(1000)])


def called(v, line):
    d, lo, hi = v
    if lo > 0 or hi < 0:
        if abs(d) >= line:
            return "REAL DIFFERENCE"
        return "NO DIFFERENCE THAT COUNTS" if max(abs(lo), abs(hi)) < line else "CLEAR BUT SMALL"
    return "NO DIFFERENCE THAT COUNTS" if max(abs(lo), abs(hi)) < line else "CANNOT TELL"


far, seen, words = 0.0, 0, 0
for where, test in (("answers", "bias"), ("twin answers", "twin")):
    for key, saved in result[where].items():
        ask, scans, what, group = key.split("; ")
        first, second = PAIRS[ask].split()
        x, z = (average(test, c, scans, what, group) for c in (first, second))
        if "seed 42" in ask:
            x = x[:1]
        alone = len(x) == 1 or len(z) == 1
        gap = (1 if what == "reading" else -1) * (line_of(x, alone) - line_of(z, alone))
        mine = [gap[0], np.percentile(gap[1:], 2.5), np.percentile(gap[1:], 97.5)]
        far, seen = max(far, *(abs(p - q) for p, q in zip(mine, saved))), seen + 1
        if group == "253, families alike" and what != "usual" and where == "answers":
            block = text[text.index("EVERY COMPARISON"):].split(f"  {ask}: ", 1)[1]
            row = next(r for r in block.splitlines() if re.match(rf"\s+{scans}\s+{what} ", r))
            want = "for this one copy" if alone else called(mine, {"bias": 0.02, "reading": 0.01}[what])
            words += want in row
            if want not in row:
                print("ANOTHER WORD:", key, want)
for key, saved in result["rule"].items():
    code, scans = key.split("; ")
    hows = ("T1", "FLAIR") if scans == "one scan" else ("side",)
    a = [scores("bias", code, h) for h in hows]
    runs = len(next(iter(a[0].values()))["bias"])
    miss = [np.mean([abs(np.mean([s[x]["usual"][r, 0] for s in a]) - a[0][x]["price"] * (1 - np.mean([s[x]["reading"][r, 0] for s in a]))) for x in a[0] if x not in old]) for r in range(runs)]
    far, seen = max(far, abs(sorted(miss)[runs // 2] - saved["value"])), seen + 1
total = len(result["answers"]) + len(result["twin answers"]) + len(result["rule"])
print(f"RECOUNT {seen} of {total} numbers, largest distance {far:.1e}; {words} of 32 words")
good = seen == total and far < 1e-9 and words == 32
print("RECOUNT AGREES" if good else "RECOUNT DISAGREES")
sys.exit(not good)
