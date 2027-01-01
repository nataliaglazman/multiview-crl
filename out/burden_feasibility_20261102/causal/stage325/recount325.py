"""Stage 325, a second count, written apart from graph325.py.

    python recount325.py score.json direct.json rules.txt ../stage320/homes.json

1. The words of the rules from score.json's raw p values (three networks, every set).
2. From the login node's correlations (login325.py: standard library, its own reading of the tables): the people, every link between two
   biomarkers, APOE4 and cognition, and FreeSurfer's whole-brain test for every biomarker and every set (null by numerical integration).
"""
import json
import sys
from itertools import combinations

import numpy as np
from scipy.special import erfc

report, there = (json.load(open(p)) for p in sys.argv[1:3])
said = json.loads(open(sys.argv[3]).read().split("WORDS ")[1])
KEY = ["APOE4", "amyloid", "ab42_40", "ptau217", "tau", "nfl", "gfap", "brain", "cognition"]
nets = report["variants"]["T1"]
num = lambda rows: np.array(rows, dtype=float)  # noqa: E731


# --- 1. the words -------------------------------------------------------------------------------------------------------------
def every(net, a, b):
    """{the other nodes adjusted for: p} of the pair a < b."""
    out = {}
    for bits in range(256):
        others = frozenset(j for j in range(8) if bits >> j & 1)
        if a in others or b in others:
            continue
        if b == 7:
            p = net["p"][a][bits & 127] if bits < 128 else None
        elif a == 7:
            p = net["p"][7][bits & 127] if bits < 128 else None
        else:
            p = net["pairs"][f"{a} {b}"][bits >> 7][bits & 127]
        if p is not None:
            out[others] = p
    return out


pairs = {(a, b): [every(net, a, b) for net in nets] for a, b in combinations(range(9), 2)}
mid = lambda ps: sorted(ps)[1]  # noqa: E731
largest = {k: mid([max(e.values()) for e in v]) for k, v in pairs.items()}
beside = lambda a, b, *others: mid([e[frozenset(others)] for e in pairs[min(a, b), max(a, b)]])  # noqa: E731


def word(a, b):
    if beside(a, b) >= 0.05:
        return "no link even alone", []
    if largest[min(a, b), max(a, b)] < 0.05:
        return ("direct" if largest[min(a, b), max(a, b)] < 0.01 else "perhaps direct"), []
    by = [x for x in range(8) if x not in (a, b) and (b == 8 or x != 7) and beside(a, b, x) >= 0.05 and beside(x, b, a) < 0.05]
    return ("explained", [KEY[x] for x in by]) if by else ("cannot tell", [])


bad = 0
for what, targets, b in (("markers", range(1, 7), 7), ("cognition", (0, 1, 2, 3, 4, 5, 6, 7), 8)):
    print(f"links to {KEY[b]}")
    for a in targets:
        w, by = word(a, b)
        bad += w != said[what][KEY[a]]
        print(f"   {KEY[a]:8s} {w}{' by ' + ', '.join(by) if by else ''}; alone {beside(a, b):.1e}, largest {largest[min(a, b), max(a, b)]:.2g}")
for m in (4, 5):
    cells = np.median([num(net["place"])[m, :, 1] for net in nets], 0)
    hit = [r for r in range(16) if cells[r] < 0.01]
    bad += hit != said["regions"][KEY[m]]
    print(f"   regions of {KEY[m]}: {hit}; smallest largest-p {np.sort(cells)[:3].round(4)}")
    for check in ("scanner", "curved", "body mass"):
        p = mid([net["links"][f"{m} 7"][1] for net in report["variants"][check]])
        bad += p >= 0.05
        print(f"      {check} too: largest p {p:.1e}")
false = num(report["planted"]["brain"])[:, :, 0].mean(0)
print("false links", false, "read" if false[0] <= 0.03 and false[1] <= 0.07 else "NOT READ", "| words that differ:", bad)

# --- 2. from the login node's correlations -----------------------------------------------------------------------------------
facts = report["people"]
print("people here and there:", {k: (facts.get(k), v) for k, v in there["counts"].items() if k in facts}, "->", "equal" if all(facts[k] == v for k, v in there["counts"].items() if k in facts) else "DIFFERENT")
full = lambda low: (lambda m: np.maximum(m, m.T) if False else m + m.T - np.diag(np.diag(m)))(num([row + [0] * (len(low) - len(row)) for row in low]))  # noqa: E731
BASE = [7, 8, 9, 10]


def beyond(c, keep, gone):
    """What is left of the correlations among ``keep`` after a fit on ``gone``."""
    return c[np.ix_(keep, keep)] - c[np.ix_(keep, gone)] @ np.linalg.solve(c[np.ix_(gone, gone)], c[np.ix_(gone, keep)])


def partial(c, n, a, b, given):
    s = beyond(c, [a, b], BASE + list(given))
    r2 = s[0, 1] ** 2 / (s[0, 0] * s[1, 1])
    return erfc(np.sqrt(-(n - 5 - len(given) - 1.5) * np.log1p(-r2) / 2))


worst, count = 0, 0
for name, n, ends in (("all", there["counts"]["all six biomarkers"], combinations(range(7), 2)), ("tested", there["counts"]["and cognition"], ((a, 11) for a in range(7)))):
    c = full(there[name])
    for a, b in ends:
        mine = report["variants"]["T1"][0]["pairs"][f"{a} {8 if b == 11 else b}"][0]
        for bits in range(128):
            given = [j for j in range(7) if bits >> j & 1]
            if a in given or b in given:
                continue
            p = partial(c, n, a, b, given)
            worst, count = max(worst, abs(np.log10(p) - np.log10(mine[bits]))), count + 1
print(f"links between biomarkers, APOE4 and cognition: {count} tests, largest difference {worst:.4f} in log10 p")


def null(a, many):
    """P(sum of a_i x chi-square with many_i degrees > 0), Imhof's integral."""
    u = np.linspace(0, 400 / np.sqrt((many * a**2).sum()), 40001)[1:]
    angle, size = np.zeros_like(u), np.zeros_like(u)
    for x, h in zip(a, many):
        angle += h * np.arctan(x * u) / 2
        size += h * np.log1p((x * u) ** 2) / 4
    f = np.sin(angle) / u * np.exp(-size)
    first = (many * a).sum() / 2
    return 0.5 + (np.r_[first, f[:-1]] + f).sum() * (u[1] - u[0]) / 2 / np.pi


c, n = full(there["volumes"]), there["counts"]["with volumes"]
vol = list(range(11, len(c)))
d = np.linalg.eigvalsh(n * beyond(c, vol, BASE)).clip(0)
low, high = 1e-9, 1e9
for _ in range(200):
    lam = (low * high) ** 0.5
    low, high = (lam, high) if (d / (d + lam)).sum() > 40 else (low, lam)
fs, gaps = report["variants"]["FreeSurfer"][0], []
print(f"FreeSurfer's {len(vol)} volumes, {n} people: largest p over every set, here and there")
for m in range(7):
    p = {}
    for bits in range(128):
        given = [j for j in range(7) if bits >> j & 1]
        if m in given:
            continue
        s = n * beyond(c, vol + [m], BASE + given)
        w, v = np.linalg.eigh(s[:-1, :-1])
        ok = w > 1e-9 * w[-1]
        z2, k = (v[:, ok].T @ s[:-1, -1]) ** 2 / w[ok], w[ok] / (w[ok] + lam)
        q, free = (k * z2).sum() / s[-1, -1], n - 5 - len(given)
        p[bits] = null(np.r_[k - q, -q], np.r_[np.ones(len(k)), free - len(k)])
        if fs["p"][m][bits] > 1e-6:
            gaps.append(abs(p[bits] / fs["p"][m][bits] - 1))
    print(f"   {KEY[m]:8s} job {max(x for x in fs['p'][m] if x is not None):.2g}, again {max(p.values()):.2g}")
print(f"   {len(gaps)} tests with p above 1e-06: largest difference {max(gaps):.1%} of p")

# --- 3. asked after the result: which way do the links to FreeSurfer's volumes run, and does amyloid's hang on the cerebellum, its yardstick? --
names = [s for s in json.load(open(sys.argv[4]))["structures"] if s.startswith(("Left", "Right"))]
for m in (4, 5, 1):
    s = beyond(c, [m, *vol], BASE + [j for j in range(7) if j != m])
    r = s[0, 1:] / np.sqrt(s[0, 0] * np.diag(s)[1:])
    print(f"   {KEY[m]:8s} given all others, r with the volumes: " + ", ".join(f"{names[i]} {r[i]:+.2f}" for i in np.argsort(-abs(r))[:6]) + f"; {(r > 0).sum()} of {len(r)} positive")
