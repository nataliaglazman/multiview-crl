"""Stage 323, part 4: gate, controls and both rules once more from the saved parts, in plain NumPy and without studies323.py, codes323.py or
ways323.py.

  python check323d.py RESULT.json PARTS PARTS1 PARTS2 PARTS3
"""
import json
import sys
from glob import glob

import numpy as np

from check318 import LESION, VENT, ends, middle
from check323 import load

NOW, GENTLE, KINDS, SCANS = 0, 2, ("several", "cut-off", "small"), ("T1", "FLAIR", "both")
CODES, MEANT = ("E", "R", "A", "W", "Wraw", "P", "Praw"), {"one scan": ("T1", "FLAIR"), "both scans": ("both",)}
PAIRS = (("1", ["A"], "R"), ("2", ["W", "Wraw"], "R"), ("3", ["P", "Praw"], "E"))


def made(folder, how, code, kind):
    """{measure: (bias (copies, ways, 1001), unread (copies, 1001), price (1001,))} of one kind of study."""
    out = {}
    for f in sorted(glob(f"{folder}/{how}_{code}_*of*.npz")):
        with np.load(f) as d:
            assert list(d["ways"]) == ["as now", "same settings", "a tenth", "a hundredth"]
            if f"{kind} bias" in d.files:
                for j, m in enumerate(d["checked" if kind == "old" else "names"].astype(str)):
                    assert m not in out
                    out[m] = d[f"{kind} bias"][..., j], d[f"{kind} unread"][..., j], d[f"{kind} price"][:, j]
    return out


def side(v, others):
    return "still ahead" if v[0] >= 0.02 and v[1] > 0 and np.min(others) > 0 else "behind" if v[0] <= -0.02 and v[2] < 0 and np.max(others) < 0 else "not shown"


def main(result, parts, parts1, parts2, parts3):
    said, gap, gate = json.load(open(result)), 0.0, [0.0, 0.0]
    show = lambda x: f"{100 * x[0]:+.2f} [{100 * x[1]:+.2f}, {100 * x[2]:+.2f}]"

    def same(mine, theirs):
        nonlocal gap
        gap = max(gap, float(np.abs(np.array(mine, float) - np.array(theirs, float)).max()))

    G = {}
    for h in SCANS:
        for c in CODES:
            folder = parts3 if h != "both" else parts1 if c in "ER" else parts2
            G["old", h, c] = load(folder, f"best_{h}_{c}" + ("_0" if c in "ER" else ""))
            again = made(parts, h, c, "old")
            assert sorted(again) == sorted([LESION, VENT])
            for m, v in again.items():
                gate[0] = max(gate[0], *(float(np.abs(v[i] - G["old", h, c][m][i]).max()) for i in range(3)))
        for c in (*CODES, "X"):
            for k in KINDS:
                G[k, h, c] = made(parts, h, c, k)
    names = sorted(G["old", "both", "W"])
    for (k, h, c), rows in G.items():
        assert sorted(rows) == names, (k, h, c)
        if k == "small":
            gate[1] = max(gate[1], max(float(np.abs(rows[m][2] - G["old", "both", "W"][m][2]).max()) for m in names))
    print(f"gate: parts 1 to 3's numbers within {gate[0]:.1e}, nothing adjusted within {gate[1]:.1e}:", "PASSES" if gate[0] <= 0.002 and gate[1] <= 1e-9 else "FAILS")
    price = {k: sum(G[k, "both", "R"][m][2][0] for m in names) / len(names) for k in ("old", *KINDS)}
    left = lambda k, h, c, way: sum(G[k, h, c][m][0][:, way] for m in names) / len(names) / price[k]
    for k in KINDS:
        blind = [left(k, h, "X", GENTLE)[0, 0] for h in SCANS]
        true = made(parts, "both", "true", k)
        true = sum(true[m][0][0, GENTLE, 0] for m in names) / len(names) / price[k]
        same(blind + [true, price[k]], [said["control"][k][h]["a tenth"] for h in SCANS] + [said["true"][k]["a tenth"], said["price"][k]])
        fine = max(abs(b - 1) for b in blind) * price[k] <= 0.02 and abs(true) <= 0.15
        print(f"{k}: nothing adjusted {price[k]:.4f}; a code that knows nothing leaves " + ", ".join(f"{100 * b:.1f}%" for b in blind) + f"; the true measures {100 * true:.1f}%:", "READ" if fine else "NOT READ")
    for n, versions, d in PAIRS:
        for s, scans in MEANT.items():
            for k in ("old", *KINDS):
                mean = lambda c: sum(left(k, h, c, GENTLE) for h in scans) / len(scans)
                c = sorted(versions, key=lambda x: middle(mean(x))[0])[0]
                p, q, theirs = mean(c), mean(d), said["pairs"][f"{k}; {n}; {s}; a tenth"]
                v, pairs = ends(middle(p) - middle(q)), (p[:, None, 0] - q[None, :, 0]).ravel()
                assert theirs["code"] == c
                same([*v, *pairs], [*theirs["delta"], *theirs["pairs"]])
                print(f"pair {n} ({c} against {d}), {s}, {k}: {100 * middle(p)[0]:.2f} against {100 * middle(q)[0]:.2f}, {show(v)}: {side(v, pairs).upper()}")
    for c in "RE":
        for k in ("old", *KINDS):
            g, b = left(k, "both", c, GENTLE), left(k, "both", c, NOW)
            v, each = ends(middle(g) - middle(b)), g[:, 0] - b[:, 0]
            same([*v, *each], [*said["ways"][f"{k}; {c}; both scans"]["delta"], *said["ways"][f"{k}; {c}; both scans"]["seeds"]])
            print(f"gentler minus as now, {c}, both scans, {k}: {show(v)}:", {"still ahead": "HURTS", "behind": "HELPS", "not shown": "NOT SHOWN"}[side(v, each)])
    print(f"largest gap to the scorer's own numbers: {gap:.1e}:", "THE SAME" if gap < 1e-9 else "NOT THE SAME")
    return gap


if __name__ == "__main__":
    main(*sys.argv[1:6])
