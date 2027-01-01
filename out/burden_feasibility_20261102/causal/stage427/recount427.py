"""Stage 427, the second program: the answer counted again from the group results. Shares no code with read427.py.   python recount427.py draws.npz result.json"""
import json
import sys

import numpy as np

d, r = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
names = [str(x) for x in d["groups"]]
x = sum(d["n_side"][:, :, names.index(n)] - d["b_side"][:, :, names.index(n)] for n in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")) / 4
assert x.shape == (3, 1001) and [int(s) for s in d["seeds"]] == [42, 1, 2]
picks = np.random.default_rng([406, 3]).integers(0, 3, (1000, 3))
s = sorted((x[picks[i, 0], i + 1] + x[picks[i, 1], i + 1] + x[picks[i, 2], i + 1]) / 3 for i in range(1000))
at = lambda q: s[int(q * 999)] + (q * 999 % 1) * (s[int(q * 999) + 1] - s[int(q * 999)])
v, low, high, pairs = x[:, 0].sum() / 3, at(.025), at(.975), x[:, 0]
if v >= .015:
    word = "CONTRASTIVE KEEPS AN EDGE" if low > 0 and (pairs > 0).all() else "CAN'T TELL"
elif v <= -.015:
    word = "THE AUTOENCODER IS AHEAD" if high < 0 and (pairs < 0).all() else "CAN'T TELL"
else:
    word = "LEVEL" if low > -.015 and high < .015 else "NO EDGE SHOWN"
there = r["gaps"]["side; contrastive with small T1-FLAIR matches minus autoencoder with own-scan small matches"]
far = max(*(abs(p - q) for p, q in zip((v, low, high), there["253, families alike"])), *(abs(p - q) for p, q in zip(pairs, there["pairs"])))
ok = word == r["answer"] and far < 1e-9
print("COUNTED AGAIN:", "agrees" if ok else "DIFFERS", word, [round(float(q), 4) for q in (v, low, high)], f"(largest distance {far:.1e})")
sys.exit(not ok)
