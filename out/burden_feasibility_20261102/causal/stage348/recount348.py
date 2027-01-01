"""Stage 348: the main numbers counted again from the saved group tables, without stable348.py's or seed_stability.py's code.

  python recount348.py RESULT.json --parts DIR

Agreement from the saved tables of what the target varies (cy) and what is left unpredicted (cr): 1 - trace(cy^-1 cr) / k, by a linear solve. Counts of shared
directions by a generalized eigenvalue problem. Medians, gaps, intervals and the rule's words with their own code. Group results only."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

BANDS = {"1-20": (1, 20), "1-5": (1, 5), "6-10": (6, 10), "11-20": (11, 20), "21-50": (21, 50), "51-100": (51, 100)}


def middle(v):
    v = sorted(float(x) for x in v)
    h = len(v) // 2
    return v[h] if len(v) % 2 else (v[h - 1] + v[h]) / 2


def one_kind(folder, kind, runs):
    files = {s: np.load(Path(folder) / f"agree_{kind}_{s}.npz") for s in runs}
    names = [str(x) for x in files[runs[0]]["groups"]]
    a, scan, counts, boots = {b: [] for b in BANDS}, [], {0.5: [], 0.9: []}, {b: [] for b in BANDS}
    for i in runs:
        for j in runs:
            if i == j:
                continue
            share = lambda v, w, lo, hi: 1 - float(np.trace(np.linalg.solve(files[i][f"{v}|{j}|{w}|cy"][lo - 1 : hi, lo - 1 : hi], files[i][f"{v}|{j}|{w}|cr"][lo - 1 : hi, lo - 1 : hi]))) / (hi - lo + 1)
            for b, (lo, hi) in BANDS.items():
                a[b].append((share(0, 0, lo, hi) + share(1, 1, lo, hi)) / 2)
                boots[b].append((files[i][f"0|{j}|0|boot"][names.index(b)] + files[i][f"1|{j}|1|boot"][names.index(b)]) / 2)
            scan.append((share(0, 1, 1, 20) + share(1, 0, 1, 20)) / 2)
            left = [eigh(files[i][f"{v}|{j}|{v}|cr"], files[i][f"{v}|{j}|{v}|cy"], eigvals_only=True) for v in (0, 1)]
            for c in counts:  # stage 184's way: the sorted shares of the two scan types averaged, then counted
                counts[c].append(int((np.mean([np.sort(1 - x) for x in left], axis=0) >= c).sum()))
    return a, scan, counts, boots


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result")
    p.add_argument("--parts", required=True)
    q = p.parse_args()
    d, worst, bad, seen = json.loads(Path(q.result).read_text()), 0.0, 0, 0
    far = lambda x, y: abs(float(x) - float(y))
    kinds = {k: one_kind(q.parts, k, c["runs"]) for k, c in d["codes"].items()}
    for k, (a, scan, counts, _) in kinds.items():
        c = d["codes"][k]
        for b in BANDS:
            worst = max(worst, far(middle(a[b]), c[b]["kernel"][0]), far(min(a[b]), c[b]["kernel"][1]), far(max(a[b]), c[b]["kernel"][2]))
            seen += 1
        worst = max(worst, far(middle(scan), c["scans"]["other scan, another run"]["1-20"][0]))
        for t, v in counts.items():
            if far(middle(v), c["shared"][str(t)]["kernel"][0]) > 0:
                print(f"DIFFERS {k}: directions shared at {t}: {middle(v)} against {c['shared'][str(t)]['kernel'][0]}")
                bad += 1
    pair = {"2 mm, end": ("Se", "Qe"), "1 mm, end": ("R1e", "P1e"), "2 mm, best step": ("S", "Qt"), "1 mm, best step": ("R1", "P1t"), "1 mm, end, six runs": ("R6", "P6")}
    for where, (x, y) in pair.items():
        if x not in kinds:
            continue
        for b in BANDS:
            (ax, _, _, bx), (ay, _, _, by) = kinds[x], kinds[y]
            gap = middle(ax[b]) - middle(ay[b])
            draws = sorted(middle(u) - middle(v) for u, v in zip(np.array(bx[b]).T, np.array(by[b]).T))
            at = lambda s: draws[int(s)] + (s - int(s)) * (draws[int(s) + 1] - draws[int(s)])
            lo, hi = at(0.025 * (len(draws) - 1)), at(0.975 * (len(draws) - 1))
            g = d["gaps"][where][b]
            worst, seen = max(worst, far(gap, g["gap"][0]), far(lo, g["gap"][1]), far(hi, g["gap"][2])), seen + 1
            apart = min(ax[b]) > max(ay[b]) or min(ay[b]) > max(ax[b])
            if apart != g["apart"]:
                print(f"DIFFERS {where} {b}: the ranges")
                bad += 1
            if b == "1-20" and where in ("2 mm, end", "1 mm, end"):
                clear = abs(gap) >= 0.03 and lo * hi > 0 and apart
                print(f"{where}: {gap:+.4f} [{lo:+.4f}, {hi:+.4f}], ranges {'apart' if apart else 'overlap'}: {'CLEAR DIFFERENCE' if clear else 'NO DIFFERENCE THAT COUNTS' if abs(gap) < 0.03 and max(-lo, hi) < 0.03 else 'CANNOT TELL'}")
    good = worst <= 1e-6 and not bad
    print(f"{'RECOUNT AGREES' if good else 'RECOUNT DISAGREES'}: {seen} numbers with their ends, largest distance {max(worst, 1e-12):.1e}, {bad} other differences")
    sys.exit(0 if good else 1)


main()
