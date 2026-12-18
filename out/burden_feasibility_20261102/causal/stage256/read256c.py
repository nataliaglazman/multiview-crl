"""Re-reads the width control's score.json without width256.py or core257.py: rule R256b's word for each group
recomputed from the stored gains, intervals and grid-end shares; each gain against the two reads it is the difference
of; the gates against the first job's and the re-read's own reports on the PC; the reads as a table. Every number must
be finite and no subject ID may appear. Exits non-zero when anything differs or the report is a stopped one.

    python read256c.py run_c/score.json [--first run/score.json] [--reread run_w/score.json]
"""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARGIN, NEED, GRID_END, READ_TOL, SAME_TOL = 0.03, 2, 0.10, 0.002, 1e-6
G, RULE_G, SEEDS, READERS = ("MTL", "DGM", "VENT"), ("MTL", "DGM"), ("42", "1", "2"), ("O", "W")
WIDE, SLIM = "SimCLR features", "SimCLR features, 32 components"
CODE, START = "code s{}", "untrained head s{}"
RULED = (WIDE, SLIM, *(CODE.format(s) for s in SEEDS))
A, B, TOTAL = "code minus the 32", "the 32 minus the 64", "code minus the 64"
PAIRS = {A: (CODE, SLIM), B: (SLIM, WIDE), TOTAL: (CODE, WIDE), "code minus the untrained head": (CODE, START),
         "untrained head minus the 32": (START, SLIM)}
problems = []


def check(ok, text):
    if not ok:
        problems.append(text)
        print(f"DIFFERS: {text}")


def numbers(x, at=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from numbers(v, f"{at}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from numbers(v, f"{at}/{i}")
    elif isinstance(x, float):
        yield at, x


def call(c):
    gain, low, high = c
    return "above" if gain >= MARGIN and low > 0 else "below" if gain <= -MARGIN and high < 0 else "level"


def fmt(c):
    return f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]"


args = sys.argv[1:]
paths = {"--first": HERE / "run" / "score.json", "--reread": HERE / "run_w" / "score.json"}
while len(args) > 1:
    paths[args[-2]] = Path(args[-1])
    args = args[:-2]
text = Path(args[0]).read_text()
r = json.loads(text)
assert not re.search(r"\d{3}_S_\d{3,5}", text), "a subject ID"
if "stopped" in r:
    sys.exit(f"STOPPED: {r['stopped']}")
first, again = (json.loads(paths[k].read_text()) for k in ("--first", "--reread"))
odd = [at for at, v in numbers(r) if not math.isfinite(v)]
check(not odd, f"numbers that are not finite: {odd[:5]}")
check((r["stage"], r["margin"], r["seed"], r["narrow"]) == (256, MARGIN, 256, 32), "the stage, margin, seed or width")
check(r["people"] == first["people"] == again["people"], f"people: {r['people']}, {first['people']}, {again['people']}")
check(list(r["sets"]) == [WIDE, SLIM, *(CODE.format(s) for s in SEEDS), *(START.format(s) for s in SEEDS)], "the eight sets")
check(r["gw"]["sets"] == 8 and r["gw"]["max_diff"] <= SAME_TOL, f"GW: {r['gw']['max_diff']:.1e} on {r['gw']['sets']} sets")
print(f"people {r['people']}; W held to O's settings within {r['gw']['max_diff']:.1e} ({r['gw']['sets']} representations, "
      f"{r['gw']['box']}); the report's gates: GR {r['gr']}, GU {r['gu']:.1e}; {r['seconds']} s")

# the gates again, from the earlier reports as they are on the PC
worst = {"GR, O": 0.0, "GR, W": 0.0, "GU": 0.0, "GR, gains": 0.0}
for g in G:
    for k in (WIDE, *(CODE.format(s) for s in SEEDS)):
        for reader in READERS:
            d = abs(r["sets"][k]["reads"][reader][g] - again["sets"][k]["reads"][reader][g])
            worst[f"GR, {reader}"] = max(worst[f"GR, {reader}"], d)
    for s in SEEDS:
        worst["GU"] = max(worst["GU"], abs(r["sets"][START.format(s)]["reads"]["O"][g] - first["reads"][START.format(s)][g]))
        for reader in READERS:
            then = again["described"]["code minus its input features"][s][g][reader]
            worst["GR, gains"] = max(worst["GR, gains"], *(abs(p - q) for p, q in zip(r["comparisons"][TOTAL][s][g][reader], then)))
for k, v in worst.items():
    check(v <= READ_TOL, f"{k}: {v:.1e}")
print("against the earlier reports on the PC: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items())
      + " (the gains' line includes both ends of each interval)")

print("\nreads, O -> W (share of W's fits at its grid's end)" + "".join(f"{g:>26s}" for g in G))
for s, x in r["sets"].items():
    cells = []
    for g in G:
        end = x["at the grid's end"][g]
        cells.append(f"{x['reads']['O'][g]:.3f} -> {x['reads']['W'][g]:.3f} ({'-' if end is None else format(end, '.2f')})")
    print(f"{s:34s}" + "".join(f"{c:>26s}" for c in cells))

# every gain is the difference of the two reads it names, and the rule's two parts add up to the code minus the 64
off = 0.0
for title, per in (*r["comparisons"].items(), *r["described"].items()):
    for s, c in per.items():
        for g in G:
            for reader in READERS:
                x, y = (r["sets"][n.format(s)]["reads"][reader][g] for n in PAIRS[title])
                off = max(off, abs(c[g][reader][0] - (x - y)))
                check(c[g][reader][1] <= c[g][reader][0] <= c[g][reader][2], f"{title}, {s}, {g}, {reader}: gain outside its interval")
for s in SEEDS:
    for g in G:
        for reader in READERS:
            parts = r["comparisons"][A][s][g][reader][0] + r["comparisons"][B]["-"][g][reader][0]
            off = max(off, abs(parts - r["comparisons"][TOTAL][s][g][reader][0]))
check(off < 1e-9, f"a gain is not the difference of its two reads ({off:.1e})")

print()
mine = {}
for g in RULE_G:
    v = r["verdicts"][g]
    calls = {s: call(r["comparisons"][A][s][g]["W"]) for s in SEEDS}
    below = sum(c == "below" for c in calls.values())
    short = sum(call(r["comparisons"][TOTAL][s][g]["W"]) == "below" for s in SEEDS)
    wide = call(r["comparisons"][B]["-"][g]["W"])
    ends = {s: r["sets"][s]["at the grid's end"][g] for s in RULED}
    check(ends == v["at the grid's end"], f"{g}: the grid-end shares in the verdict are not the sets'")
    if any(x is not None and x > GRID_END for x in ends.values()):
        word = "grid-limited"
    elif short < NEED:
        word = "no shortfall"
    elif below >= NEED:
        word = "the training's"
    else:
        word = "the width's" if wide == "below" else "not separated"
    mine[g] = word
    for s in SEEDS:
        print(f"{g} seed {s}: code minus the 32 W {fmt(r['comparisons'][A][s][g]['W'])} {calls[s]} (O "
              f"{r['comparisons'][A][s][g]['O'][0]:+.3f}); code minus the 64 W {fmt(r['comparisons'][TOTAL][s][g]['W'])} (O "
              f"{r['comparisons'][TOTAL][s][g]['O'][0]:+.3f})")
    print(f"{g}: the 32 minus the 64 W {fmt(r['comparisons'][B]['-'][g]['W'])} {wide} (O {r['comparisons'][B]['-'][g]['O'][0]:+.3f})")
    said = (v["outcome"], v["seeds below"], v["seeds short"], v["width"], v["calls"])
    check(said == (word, below, short, wide, calls), f"{g}: recomputed {(word, below, short, wide, calls)}, the report says {said}")
    check(f"{g}: {word} (" in r["verdict"], f"{g}: the verdict's text does not say {word}")
    print(f"R256b {g} recomputed: {word.upper()} (below the 64 in {short} seeds, below the 32 in {below}; the 32 against the "
          f"64 {wide}); the report says: {v['outcome']}; at the grid's end: "
          + ", ".join(f"{s} {'-' if x is None else format(x, '.2f')}" for s, x in ends.items()))
print()
for name, per in r["described"].items():
    for g in G:
        print(f"{name}, {g}: " + " | ".join(f"s{s} W {fmt(c[g]['W'])}, O {c[g]['O'][0]:+.3f}" for s, c in per.items()))
print(f"VENT (described): code minus the 32 " + ", ".join(fmt(r["comparisons"][A][s]["VENT"]["W"]) for s in SEEDS)
      + f"; the 32 minus the 64 {fmt(r['comparisons'][B]['-']['VENT']['W'])}")
print(f"\nthe report's verdict: {r['verdict']}\nwhat follows: {r['follows']}")
if problems:
    sys.exit(f"{len(problems)} difference(s) from the report")
print("the recomputed words, gains and gates agree with the report")
