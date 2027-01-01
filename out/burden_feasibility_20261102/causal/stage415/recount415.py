"""Stage 415, the second program: the answer counted again from the group results. Shares no code with read415.py.   python recount415.py draws.npz result.json"""
import json
import sys

import numpy as np

d, r = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
names = [str(x) for x in d["groups"]]
cols = [names.index(n) for n in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")]
picks = np.random.default_rng([406, 3]).integers(0, 3, (1000, 3))
ok, far = True, 0.0
for t, label in (("e", "step 20,000"), ("t", "stage 333's stopping step")):
    seen = {}
    for b, versus in (("q", "autoencoder"), ("s", "one match")):
        x = sum(d[f"m{t}_side"][:, :, c] - d[f"{b}{t}_side"][:, :, c] for c in cols) / 4
        assert x.shape == (3, 1001)
        s = sorted((x[picks[i, 0], i + 1] + x[picks[i, 1], i + 1] + x[picks[i, 2], i + 1]) / 3 for i in range(1000))
        at = lambda q: s[int(q * 999)] + (q * 999 % 1) * (s[int(q * 999) + 1] - s[int(q * 999)])
        seen[b] = [x[:, 0].sum() / 3, at(.025), at(.975)], x[:, 0]
        there = r["gaps"][f"{label}; side; many small matches minus {versus}"]
        far = max(far, *(abs(p - q) for p, q in zip(seen[b][0], there["253, families alike"])))
        print(label, versus, [round(float(v), 4) for v in seen[b][0]])
    (q, pairs), (s, _) = seen["q"], seen["s"]
    big = q[0] >= .03 and s[0] >= .015
    word = "DOES NOT PASS" if not big else "PASS" if q[1] > 0 and s[1] > 0 and (pairs > 0).all() else "CAN'T TELL"
    ok &= word == r["answer"][label]
    print(label, word)
ok = ok and far < 1e-9
print("COUNTED AGAIN:", "agrees" if ok else "DIFFERS", f"(largest distance {far:.1e})")
sys.exit(not ok)
