"""Stage 328: gates, control, rules and thirds once more from the saved parts, in plain NumPy and without pairs328.py, codes323.py or ways323.py.

  python check328.py RESULT.json PARTS ADNI MEASURES.json SETS.json
"""
import json
import sys
from glob import glob

import numpy as np

LESION, GENTLE = "ST128SV", 2
PAIR = {512: ("R1", "P1", "P1t"), 256: ("R256", "P256", "P256t"), 128: ("R128", "P128", "P128t"), 64: ("R64", "P64", "P64t")}
EARLY = ("R1", "P1", "P1t", "R256", "R128", "R64")


def parts(folder, stem):
    """measure -> (bias (3, 4, 1001), unread (3, 1001), nothing adjusted (1001,))"""
    out = {}
    for f in sorted(glob(f"{folder}/{stem}_[0-9]of*.npz")):
        with np.load(f) as d:
            for j, m in enumerate(d["names"].astype(str)):
                assert m not in out
                out[m] = d["bias"][..., j], d["unread"][..., j], d["price"][:, j]
    assert out, stem
    return out


def mid(x):
    return np.sort(x, axis=0)[1]


def ends(x, share=.025):
    return np.array([x[0], *np.quantile(x[1:], [share, 1 - share])])


def main(result, folder, adni, measures, sets):
    said, sets = json.load(open(result)), json.load(open(sets))
    order = [m["name"] for m in json.load(open(measures))["measures"]]
    show, worst = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]", 0.0

    def same(mine, theirs):
        nonlocal worst
        worst = max(worst, float(np.abs(np.asarray(mine, float) - np.asarray(theirs, float)).max()))

    got = {(k, h): parts(folder, f"bias_{k}_{h}") for p in PAIR.values() for i, k in enumerate(p) for h in ("T1", "FLAIR", "side", "average")[: 3 if i else 4]}
    shuffled = {h: parts(folder, f"bias_X_{h}") for h in ("T1", "FLAIR", "side", "average")}
    # gates
    first = parts(f"{adni}/stage323c/parts", "best_T1_R_0")
    price = max(float(np.abs(rows[m][2] - first[m][2]).max()) for rows in (*got.values(), *shuffled.values()) for m in order)
    read = 0.0
    for (k, h), rows in got.items():
        with np.load(f"{adni}/{'stage313' if k in EARLY else 'stage315'}/score/parts/read_{k}_{'both' if h == 'side' else h}.npz") as d:
            names = d["names"].astype(str).tolist()
            read = max(read, max(float(np.abs(1 - rows[m][1][:, 0] - d["r2"][:, names.index(m)]).max()) for m in order))
    again = max(max(float(np.abs(v[i] - first[m][i]).max()) for i in (0, 1)) for m, v in parts(folder, "bias_Rstop_T1").items())
    same([price, read, again], [said["gate"][k] for k in ("nothing adjusted", "reads of the 84 measures", "bias, best 2 mm code")])
    print(f"gates: nothing adjusted within {price:.1e}, reads within {read:.1e}, the 2 mm code's bias within {again:.1e}")
    nothing = np.mean([first[m][2][0] for m in order])
    for h, rows in shuffled.items():
        v = mid(np.mean([rows[m][0][:, GENTLE] for m in order], 0))[0]
        same([v, nothing], [said["control"][h]["a tenth"], said["control"][h]["nothing adjusted"]])
        print(f"control, {h}: {v:.4f} against {nothing:.4f}")
    # rules 1 and 2
    pick = lambda k, h, ms: np.mean([got[k, h][m][0][:, GENTLE] for m in ms], 0) if h != "one" else (pick(k, "T1", ms) + pick(k, "FLAIR", ms)) / 2
    for n, (label, ms, line) in enumerate((("84 measures", order, .02), ("lesion load", [LESION], .06)), 1):
        for w, p in PAIR.items():
            for scans, (hc, ha) in (("one scan", ("one", "one")), ("both scans", ("average", "side"))):
                words = []
                for step, a in (("own stop", p[1]), ("partner's step", p[2])):
                    r, c = pick(a, ha, ms), pick(p[0], hc, ms)
                    v, pairs = ends(mid(r) - mid(c)), (r[:, None, 0] - c[None, :, 0]).ravel()
                    t = said["bias"][f"{w}; {scans}; {step}; {label}; a tenth"]
                    same([*v, *pairs], [*t["delta"], *t["pairs"]])
                    words.append("LESS BIAS" if v[0] >= line and v[1] > 0 and pairs.min() > 0 else "MORE BIAS" if v[0] <= -line and v[2] < 0 and pairs.max() < 0 else "NO CLEAR DIFFERENCE")
                    print(f"rule {n}, {w} units, {scans}, {step}: {mid(r)[0]:.4f} {mid(c)[0]:.4f} {show(v)}: {words[-1]}")
                print(f"rule {n}, {w} units, {scans}: " + (words[0] if words[0] == words[1] else "DEPENDS ON THE STEP"))
    # rule 3 and the thirds, 512 units, both scans
    for key, where in (("reads", None), ("own", folder)):
        x = {}
        for k, h in (("R1", "average"), ("P1", "side"), ("P1t", "side")):
            with np.load(f"{folder}/own_{k}_{h}_0of1.npz" if where else f"{adni}/stage313/score/parts/read_{k}_{'both' if h == 'side' else h}.npz") as d:
                x[k] = d["names"].astype(str).tolist(), np.median(d["r2"], 0), np.median(d["boot"].astype(float), 0)
        for third in ("faint third", "middle third", "strong third"):
            take = lambda k: np.concatenate([[x[k][1][[x[k][0].index(m) for m in sets[third]]].mean()], x[k][2][:, [x[k][0].index(m) for m in sets[third]]].mean(1)])
            for step, a in (("own stop", "P1"), ("partner's step", "P1t")):
                v = ends(take("R1") - take(a))
                same(v, said[key][f"512; both scans; {step}; {third}"]["lead"])
                if third == "faint third":
                    print(f"rule 3, {'particular parts' if where else 'whole measures'}, {step}: {show(v)}: " + ("YES" if v[0] >= .01 and v[1] > 0 else "NO" if v[0] <= -.01 and v[2] < 0 else "NOT CLEAR"))
    print(f"largest distance from the scorer's own numbers: {worst:.1e}:", "THE SAME" if worst < 1e-9 else "NOT THE SAME")
    return worst


if __name__ == "__main__":
    main(*sys.argv[1:6])
