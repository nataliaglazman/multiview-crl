"""Stage 422, the second program: the answer counted again from the group results. Shares no code with read422.py.   python recount422.py draws.npz result.json"""
import json
import math
import sys

import numpy as np

d, r = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
names, kinds = [str(x) for x in d["groups"]], [str(x) for x in d["kinds"]]
cols = [names.index(n) for n in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")]
luck = {"u": .0086, "a": .0045, "n": max(.0086, r["luck of one copy"].get("n", 0))}
rule = {"u": .024, "a": .013, "n": max(.024, 2 * math.sqrt(2) * luck["n"])}


def summary(x):
    s = sorted(float(v) for v in x[1:])
    at = lambda q: s[int(q * 999)] + (q * 999 % 1) * (s[int(q * 999) + 1] - s[int(q * 999)])
    return [float(x[0]), at(.025), at(.975)]


def verdict(v, line):
    if v[0] >= line and v[1] > 0:
        return "RAISES"
    return "LOWERS" if v[0] <= -line and v[2] < 0 else "CAN'T TELL"


far, same, total = 0.0, True, 0
for k in kinds:
    x = sum(d[f"{k}-ll|side"][:, c] - d[f"{k}-cc|side"][:, c] for c in cols) / 4
    assert x.shape == (1001,)
    total = total + x
    v = summary(x)
    far = max(far, *(abs(p - q) for p, q in zip(v, r["single"][k]["D"])))
    same &= verdict(v, rule[k]) == r["single"][k]["word"]
    print(k, [round(q, 4) for q in v], verdict(v, rule[k]))
v, n = summary(total / len(kinds)), len(kinds)
line = max({3: .012, 2: .014}[n], 2 * math.sqrt(2 * sum(luck[k] ** 2 for k in kinds)) / n)
far = max(far, *(abs(p - q) for p, q in zip(v, r["main"]["D"])), abs(line - r["main"]["line"]))
same &= verdict(v, line) == r["main"]["word"]
ok = same and far < 1e-9
print("COUNTED AGAIN:", "agrees" if ok else "DIFFERS", verdict(v, line), [round(q, 4) for q in v], f"line {line:.4f} (largest distance {far:.1e})")
sys.exit(not ok)
