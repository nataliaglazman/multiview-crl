"""Stage 423, the second program: the answer counted again from the group results. Shares no code with read423.py.   python recount423.py draws.npz result.json"""
import json
import sys

import numpy as np

d, r = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
names = [str(x) for x in d["groups"]]
cols = [names.index(n) for n in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")]
picks = np.random.default_rng([406, 3]).integers(0, 3, (1000, 3))
x = sum(d["ll_side"][:, :, c] - d["cc_side"][:, :, c] for c in cols) / 4
assert x.shape == (3, 1001)
s = sorted((x[picks[i, 0], i + 1] + x[picks[i, 1], i + 1] + x[picks[i, 2], i + 1]) / 3 for i in range(1000))
at = lambda q: s[int(q * 999)] + (q * 999 % 1) * (s[int(q * 999) + 1] - s[int(q * 999)])
v = [x[:, 0].sum() / 3, at(.025), at(.975)]
word = "RAISES" if v[0] >= .014 and v[1] > 0 else "LOWERS" if v[0] <= -.014 and v[2] < 0 else "CAN'T TELL"
far = max(abs(p - q) for p, q in zip(v, r["answer"]["D"]))
ok = word == r["answer"]["word"] and far < 1e-9
print("COUNTED AGAIN:", "agrees" if ok else "DIFFERS", word, [round(float(q), 4) for q in v], f"(largest distance {far:.1e})")
sys.exit(not ok)
