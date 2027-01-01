"""Stage 406, the second program: the words, leads and intervals counted again from the returned group results. Shares no code with read406.py.
  python recount406.py reading draws.npz result.json      python recount406.py bias bias_draws.npz bias.json       exit 1 if anything differs"""
import json
import sys

import numpy as np

what, d, r = sys.argv[1], np.load(sys.argv[2]), json.load(open(sys.argv[3]))
groups = [str(x) for x in d["groups"]]
cols = [groups.index(f) for f in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")]
picks = np.random.default_rng([406, 6]).integers(0, 6, (1000, 6))
get = lambda name: sum(d[name][:, :, c] for c in cols) / 4
far, ok = 0.0, True


def between(x):
    """x: (6 pairs, 1 + 1000)"""
    assert x.shape == (6, 1001)
    s = np.sort([sum(x[p, i + 1] for p in picks[i]) / 6 for i in range(1000)])
    at = lambda q: s[int(q * 999)] + (q * 999 - int(q * 999)) * (s[int(q * 999) + 1] - s[int(q * 999)])
    return [sum(x[:, 0]) / 6, at(.025), at(.975)]


def same(mine, there, word, there_word):
    global far, ok
    far = max(far, *(abs(p - q) for p, q in zip(mine, there)))
    ok &= word == there_word
    print(" ", word, [round(float(v), 4) for v in mine])


if what == "reading":
    for step, c, a in (("partner's step", "c", "a"), ("step 20,000", "ce", "ae")):
        lead, code = get(f"p8_{c}") - get(f"p8_{a}"), get(f"code_{c}") - get(f"code_{a}")
        v, positive = between(lead), int((lead[:, 0] > 0).sum())
        one = "HOLDS" if v[0] >= .02 and v[1] > 0 and positive >= 5 else "DOES NOT HOLD" if v[2] < .02 else "CAN'T TELL"
        u = between(lead - code)
        print(step, positive, "of 6 pairs above 0")
        q = r["questions"][step]
        same(v, q["question 1"]["lead"], one, q["question 1"]["word"])
        same(u, q["question 2"]["change"], "YES" if u[1] > 0 else "CAN'T TELL", q["question 2"]["word"])
else:
    for key, label in (("bias", "gentler adjustment"), ("usual", "usual adjustment")):
        for form, name in (("p8", "8 mm"), ("code", "codes")):
            v = between(get(f"{form}_a_{key}") - get(f"{form}_c_{key}"))
            word = "LESS BIAS" if v[0] >= .02 and v[1] > 0 else "NO GAIN WORTH HAVING" if v[2] < .02 else "CAN'T TELL"
            print(label, name)
            same(v, r["less bias"][f"{label}; {name}"]["contrastive less by"], word, r["less bias"][f"{label}; {name}"]["word"])
ok = ok and far < 1e-9
print("COUNTED AGAIN:", "agrees" if ok else "DIFFERS", f"(largest distance {far:.1e})")
sys.exit(not ok)
