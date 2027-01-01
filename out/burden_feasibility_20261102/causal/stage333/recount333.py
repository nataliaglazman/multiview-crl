"""Stage 333: the report's main numbers worked out again from its per-measure values and copies, without the scorer's code, and against
earlier stages' reports.   python recount333.py score.json ../stage330/score_r2.json"""
import json
import statistics as st
import sys

new, old = (json.load(open(f)) for f in sys.argv[1:3])
ARMS, bad, n = {"R": "C512", "S": "S512", "R1": "F512"}, [], 0


def same(what, a, b, tol=1e-9):
    global n
    n += 1
    if not abs(a - b) <= tol:
        bad.append(f"{what}: {a:.6f} against {b:.6f}")


m, copies = {}, {}
for t in ("whole", "own"):
    block = new["tables"][t]
    for arm, side in ARMS.items():
        for end in ("", "at20"):
            values = [block["per_measure"][side + end][j] for j in block["readable"]]
            m[arm, t, end] = sum(values) / len(values)
            got = block["sides"]["all"]["M"][side + end]
            same(f"M {arm} {t} {end}", m[arm, t, end], got["point"])
            copies[arm, t, end] = [got["seeds"][k] for k in sorted(got["seeds"])]
    for d, v in block["sides"]["all"]["diffs"].items():
        a, b = ({s + e: (k, e) for k, s in ARMS.items() for e in ("", "at20")}[x] for x in d.split("-"))
        same(f"difference {d} {t}", m[a[0], t, a[1]] - m[b[0], t, b[1]], v["point"])


def share(values, cells):
    return sum(values["S", t, e] - values["R", t, e] for t, e in cells) / sum(values["R1", t, e] - values["R", t, e] for t, e in cells)


every = [(t, e) for t in ("whole", "own") for e in ("", "at20")]
sets = {"the lead": every, "where training stops": [c for c in every if c[1] == ""], "at step 20,000": [c for c in every if c[1]],
        "all measures": every[:2], "own parts": every[2:]}
for name, cells in sets.items():
    same(f"share, {name}", share(m, cells), new["shares"][name]["point"])
    one = [share({k: v[i] for k, v in copies.items()}, cells) for i in range(3)]
    for a, b in zip(sorted(one), sorted(new["shares"][name]["copies"].values())):
        same(f"copies' share, {name}", a, b)
print("share of the lead by hand:", {k: round(share(m, c), 3) for k, c in sets.items()})
for t in ("whole", "own"):
    for arm, side in (("R", "C512"), ("R1", "R1")):  # stage 330 calls them so
        theirs = old["tables"][t]["sides"]["all"]["M"]
        if side in theirs:
            same(f"stage 330's {arm} {t}", m[arm, t, ""], theirs[side]["point"], 1e-6)
drops = {s: st.median(r["own"]["drop"] for r in rows.values()) for s, rows in new["memorisation"].items()}
for side, was in (("C512", .180), ("F512", .294), ("C512at20", .305), ("F512at20", .345)):
    same(f"stage 290's drop of {side}", drops[side], was, .002)
print(f"{n} numbers worked out again:", "all equal" if not bad else "; ".join(bad))
