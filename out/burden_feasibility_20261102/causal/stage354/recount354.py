"""Stage 354: the main numbers counted again from the saved group tables, without split354.py's, stable348.py's or seed_stability.py's code.

  python recount354.py RESULT.json --parts DIR

Error and size tables give every score (sums of diagonals; a generalized eigenvalue problem for "every direction"). Medians, gaps, intervals and words with their own code."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh


def middle(v):
    v = sorted(float(x) for x in v)
    h = len(v) // 2
    return v[h] if len(v) % 2 else (v[h - 1] + v[h]) / 2


def ends(draws):
    d = sorted(draws)
    at = lambda s: d[int(s)] + (s - int(s)) * (d[int(s) + 1] - d[int(s)])
    return at(0.025 * (len(d) - 1)), at(0.975 * (len(d) - 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result")
    p.add_argument("--parts", required=True)
    q = p.parse_args()
    d, worst, seen, bad, draws = json.loads(Path(q.result).read_text()), 0.0, 0, 0, {}

    def same(x, y):
        nonlocal worst, seen
        worst, seen = max(worst, abs(float(x) - float(y))), seen + 1

    def three(values, saved):
        same(middle(values), saved[0]), same(min(values), saved[1]), same(max(values), saved[2])

    for variant, kinds in d["split"].items():
        for kind, modes in kinds.items():
            f = np.load(Path(q.parts) / f"split_{kind}_{variant}.npz")
            runs = [int(x) for x in f["runs"]]
            pairs = [(i, j) for i in runs for j in runs if i != j]
            for mode in ("new", "inside new", "all"):
                o = modes[mode]
                for name in "YSR":
                    cell = lambda i, j, v: (f[f"{mode}|{i}|{j}|{v}|{name} cy"], f[f"{mode}|{i}|{j}|{v}|{name} cr"])
                    flat = lambda i, j: sum(1 - sum(np.diag(e)) / sum(np.diag(c)) for c, e in (cell(i, j, 0), cell(i, j, 1))) / 2
                    each = lambda i, j: sum(1 - eigh(e, c, eigvals_only=True).mean() for c, e in (cell(i, j, 0), cell(i, j, 1))) / 2
                    three([flat(*x) for x in pairs], o[name]["by variance"]["raw"])
                    three([flat(j, j) for j in runs], o[name]["by variance"]["ceiling"])
                    three([flat(i, j) / flat(j, j) for i, j in pairs], o[name]["by variance"]["ratio"])
                    three([each(*x) for x in pairs], o[name]["every direction"]["raw"])
                share = []
                for i, j in pairs:
                    a = [f[f"{mode}|{i}|{j}|{v}|pieces"][:, 0] for v in (0, 1)]
                    share.append((a[0][1] + a[1][1]) / (a[0].sum() + a[1].sum()))
                three(share, o["pieces"]["left-over share"])
                boot = lambda i, j: (f[f"{mode}|{i}|{j}|0|S boot"][1:] + f[f"{mode}|{i}|{j}|1|S boot"][1:]) / 2
                draws[variant, kind, mode] = [middle(x) for x in np.array([boot(i, j) / boot(j, j) for i, j in pairs]).T]
    for variant, places in d["gaps"].items():
        for (where, modes), (c, x) in zip(places.items(), (("Se", "Qe"), ("R1e", "P1e"), ("R6", "P6"))):
            for mode, g in modes.items():
                s, t = (d["split"][variant][k][mode]["S"]["by variance"] for k in (c, x))
                gap, (lo, hi) = s["ratio"][0] - t["ratio"][0], ends([u - v for u, v in zip(draws[variant, c, mode], draws[variant, x, mode])])
                same(gap, g["gap"][0]), same(lo, g["gap"][1]), same(hi, g["gap"][2])
                apart = s["ratio"][1] > t["ratio"][2] or t["ratio"][1] > s["ratio"][2]
                bad += apart != g["apart"]
                if variant == "plain" and mode == "new" and where in ("2 mm", "1 mm"):
                    low = min(s["ceiling"][0], t["ceiling"][0]) < 0.2
                    text = "NOT READ" if low else "CLEAR DIFFERENCE" if abs(gap) >= 0.03 and lo * hi > 0 and apart else "NO DIFFERENCE THAT COUNTS" if abs(gap) < 0.03 and max(-lo, hi) < 0.03 else "CANNOT TELL"
                    print(f"{where}: {gap:+.4f} [{lo:+.4f}, {hi:+.4f}], ranges {'apart' if apart else 'overlap'}: {text}")
    good = worst <= 1e-6 and not bad
    print(f"{'RECOUNT AGREES' if good else 'RECOUNT DISAGREES'}: {seen} numbers, largest distance {max(worst, 1e-12):.1e}, {bad} other differences")
    sys.exit(0 if good else 1)


main()
