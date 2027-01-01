"""Stage 408, the second program: differences, intervals and words counted again from bias_draws.npz. Shares no code with bias408.py.   python recount408.py bias_draws.npz bias.json   exit 1 if anything differs"""
import json
import sys

import numpy as np

d, r = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
groups = [str(x) for x in d["groups"]]
cols = [groups.index(f) for f in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")]
get = lambda name: sum(d[name][:, :, c] for c in cols) / 4
far, ok = 0.0, True
QUESTIONS = (("1 regions: 8 mm against own codes", "regions codes", 1, "regions 8 mm", 1), ("2a regions: contrastive against untrained, 8 mm", "regions untrained 8 mm", 2, "regions 8 mm", 1),
             ("2b whole brain: contrastive against own starts, 8 mm", "whole brain untrained 8 mm", 3, "whole brain 8 mm", 3))


def line(x, tag):
    n = x.shape[0]
    picks = np.random.default_rng([408, tag, n]).integers(0, n, (1000, n))
    return [sum(x[:, 0]) / n] + [sum(x[p, i + 1] for p in picks[i]) / n for i in range(1000)]


for name, old, t_old, new, t_new in QUESTIONS:
    for key, label in (("bias", "gentler"), ("usual", "usual")):
        x = [p - q for p, q in zip(line(get(f"{old}; {key}"), t_old), line(get(f"{new}; {key}"), t_new))]
        s = sorted(x[1:])
        at = lambda q: s[int(q * 999)] + (q * 999 - int(q * 999)) * (s[int(q * 999) + 1] - s[int(q * 999)])
        v = [x[0], at(.025), at(.975)]
        word = "LESS BIAS" if v[0] >= .02 and v[1] > 0 else "NO GAIN WORTH HAVING" if v[2] < .02 else "CAN'T TELL"
        there = r["questions"][f"{name}; {label}"]
        far = max(far, *(abs(p - q) for p, q in zip(v, there["less by"])))
        ok &= word == there["word"]
        print(f"{name}; {label}: {word}", [round(float(z), 4) for z in v])
ok = ok and far < 1e-9 and len(r["questions"]) == 6
print("COUNTED AGAIN:", "agrees" if ok else "DIFFERS", f"(largest distance {far:.1e})")
sys.exit(not ok)
