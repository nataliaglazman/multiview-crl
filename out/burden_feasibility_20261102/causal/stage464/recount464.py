"""Stage 464 on ADNI, the second program: the answer counted again from the group results. Shares no code with read464.py.   python recount464.py draws.npz result.json"""
import json
import sys

import numpy as np

d, r = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
names = [str(x) for x in d["groups"]]
x = sum(d["g_side"][:, :, names.index(n)] - d["b_side"][:, :, names.index(n)] for n in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")) / 4
assert x.shape == (3, 1001) and [int(s) for s in d["seeds"]] == [42, 1, 2]
picks = np.random.default_rng([406, 3]).integers(0, 3, (1000, 3))
s = sorted((x[picks[i, 0], i + 1] + x[picks[i, 1], i + 1] + x[picks[i, 2], i + 1]) / 3 for i in range(1000))
at = lambda q: s[int(q * 999)] + (q * 999 % 1) * (s[int(q * 999) + 1] - s[int(q * 999)])
v, low, high, pairs = x[:, 0].sum() / 3, at(.025), at(.975), x[:, 0]
size = "LEAD" if abs(v) >= .015 else "SMALL LEAD"
if low > 0 and (pairs > 0).all():
    word = size
elif high < 0 and (pairs < 0).all():
    word = "THE AUTOENCODER IS AHEAD: " + size
else:
    word = "LEVEL" if low <= 0 <= high and max(-low, high) <= .015 else "CAN'T TELL"
there = r["gaps"]["side; contrastive with own-scan small matches minus autoencoder with own-scan small matches"]
far = max(*(abs(p - q) for p, q in zip((v, low, high), there["253, families alike"])), *(abs(p - q) for p, q in zip(pairs, there["pairs"])))
ok = word == r["answer"] and far < 1e-9
print("COUNTED AGAIN:", "agrees" if ok else "DIFFERS", word, [round(float(q), 4) for q in (v, low, high)], f"(largest distance {far:.1e})")
sys.exit(not ok)
