"""Stage 324, a second count, written apart from place324.py: the words of the rules from score.json's numbers, and FreeSurfer's row against
the covariances the login node gave before the job (direct.json: the csv module, one person at a time, no numpy).

    python recount324.py score.json direct.json
"""
import json
import sys

r, d = (json.load(open(p)) for p in sys.argv[1:3])
v = r["variants"]
t1, fs = v["T1"]["together"]["groups"], v["FreeSurfer"]["together"]["groups"]
reads = sum(v["T1"]["together"]["reads"]) / 5
print("people", r["people"])
print("shuffled people, false alarms:", r["false"], "-> read" if max(r["false"]) <= 0.06 else "-> NOT READ")
for n, (group, key) in enumerate((("tau", "tau"), ("both", "difference"), ("tau", "place")), 1):
    x, ref = t1[group][key], fs[group][key]
    if x["low"] > 0:
        word = "yes"
    elif x["high"] < 0:
        word = "reversed"
    else:
        word = "no" if reads * ref["link"] > 2.8 * x["se"] else "cannot tell"
    print(f"{n}. {key}: {word}; {x['link']} [{x['low']}, {x['high']}], se {x['se']}; expected {reads:.2f} x {ref['link']} = {reads * ref['link']:.3f}, smallest found {2.8 * x['se']:.3f}")
for name in ("protocol", "ranks"):
    x = v[name]["together"]["groups"]["tau"]["tau"]
    print(f"caution check, {name}: {x['link']} [{x['low']}, {x['high']}] -> {'still there' if x['low'] > 0 else 'CAUTION'}")
for x in (g[key] for a in v.values() for s in a.values() for g in s["groups"].values() for key in g if key != "people"):
    assert x["low"] <= x["link"] + 0.02 and x["high"] >= x["link"] - 0.02, x
    if "pairs" in x:
        assert abs(sum(x["pairs"]) / 5 - x["link"]) < 2e-4, x


def invert(m):
    n = len(m)
    a = [[*row, *(float(i == j) for j in range(n))] for i, row in enumerate(m)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(a[k][i]))
        a[i], a[p] = a[p], a[i]
        a[i] = [x / a[i][i] for x in a[i]]
        for k in range(n):
            if k != i:
                a[k] = [x - a[k][i] * y for x, y in zip(a[k], a[i])]
    return [row[n:] for row in a]


# partial correlations from the login node's covariances: of a pair's tissue and marker, given age, sex, APOE4, overall tau, overall amyloid (and the rival)
c = [[d["cov"][max(i, j)][min(i, j)] for j in range(28)] for i in range(28)]
mix = [[float(i == j) for j in range(28)] for i in (0, 1, 2)] + [[0.2 * (13 <= j < 18) for j in range(28)], [0.2 * (23 <= j < 28) for j in range(28)]]


def partial(i, j, rival=None):
    rows = [[float(k == q) for k in range(28)] for q in (i, j)] + mix + ([[float(k == rival) for k in range(28)]] if rival is not None else [])
    s = [[sum(a[p] * c[p][q] * b[q] for p in range(28) if a[p] for q in range(28) if b[q]) for b in rows] for a in rows]
    w = invert(s)
    return w[0][1] / (w[0][0] * w[1][1]) ** 0.5  # minus the partial correlation: more marker, less tissue is positive


print(f"FreeSurfer's row, {fs['both']['people']} people in the job, {d['people']} on the login node:")
for key, value in (("tau", lambda p: partial(3 + p, 8 + p)), ("amyloid", lambda p: partial(3 + p, 18 + p)), ("tau beside amyloid", lambda p: partial(3 + p, 8 + p, 18 + p)),
                   ("amyloid beside tau", lambda p: partial(3 + p, 18 + p, 8 + p))):
    there, here = [value(p) for p in range(5)], fs["both"][key]["pairs"]
    print(f"   {key:19s} job {sum(here) / 5:+.4f}, login node {sum(there) / 5:+.4f}; largest difference of a pair {max(abs(a - b) for a, b in zip(here, there)):.4f}")
