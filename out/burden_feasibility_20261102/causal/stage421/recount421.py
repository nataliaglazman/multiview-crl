"""Stage 421, the second program: the answer counted again from the group results. Shares no code with read421.py.   python recount421.py draws.npz result.json"""
import json
import sys

import numpy as np

d, r = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
names = [str(x) for x in d["groups"]]
cols = [names.index(n) for n in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")]
picks = np.random.default_rng([406, 3]).integers(0, 3, (1000, 3))
far, seen = 0.0, {}
for k, versus in (("a", "autoencoder, 1 mm"), ("c", "one match, 1 mm")):
    x = sum(d["n_side"][:, :, c] - d[f"{k}_side"][:, :, c] for c in cols) / 4
    assert x.shape == (3, 1001)
    s = sorted((x[picks[i, 0], i + 1] + x[picks[i, 1], i + 1] + x[picks[i, 2], i + 1]) / 3 for i in range(1000))
    at = lambda q: s[int(q * 999)] + (q * 999 % 1) * (s[int(q * 999) + 1] - s[int(q * 999)])
    seen[k] = [x[:, 0].sum() / 3, at(.025), at(.975)], x[:, 0]
    far = max(far, *(abs(p - q) for p, q in zip(seen[k][0], r["gaps"][f"side; many small matches minus {versus}"]["253, families alike"])))
    print(versus, [round(float(v), 4) for v in seen[k][0]])
(a, pairs), (c, _) = seen["a"], seen["c"]
word = "DOES NOT PASS" if a[0] < .03 or c[0] < .015 else "PASS" if a[1] > 0 and c[1] > 0 and (pairs > 0).all() else "CAN'T TELL"
ok = word == r["answer"] and far < 1e-9
print("COUNTED AGAIN:", "agrees" if ok else "DIFFERS", word, f"(largest distance {far:.1e})")
sys.exit(not ok)
