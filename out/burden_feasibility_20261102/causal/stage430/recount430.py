"""Stage 430, the second program: the answers counted again from the group results. Shares no code with read430.py.   python recount430.py draws.npz result.json"""
import json
import sys

import numpy as np

d, r = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
names = [str(x) for x in d["groups"]]
assert [int(s) for s in d["seeds"]] == [42, 1, 2]
cols = [names.index(n) for n in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")]
picks = np.random.default_rng([406, 3]).integers(0, 3, (1000, 3))
mean4 = lambda arm: sum(d[f"{arm}_side"][:, :, c] for c in cols) / 4
far = 0.0


def count(one, two):
    global far
    x = mean4(one) - mean4(two)
    assert x.shape == (3, 1001)
    s = sorted((x[picks[i, 0], i + 1] + x[picks[i, 1], i + 1] + x[picks[i, 2], i + 1]) / 3 for i in range(1000))
    at = lambda q: s[int(q * 999)] + (q * 999 % 1) * (s[int(q * 999) + 1] - s[int(q * 999)])
    v = [x[:, 0].sum() / 3, at(.025), at(.975)]
    far = max(far, *(abs(p - q) for p, q in zip(v, r["gaps"][f"{one} minus {two}"]["253, families alike"])))
    return v, (x[:, 0] > 0).all()


(a, up), (b, _), (c, _), (e, apart) = count("b1024", "b256"), count("b64", "one"), count("b256", "b64"), count("avg", "b256")
lead = lambda v, all3, yes, no: yes if v[0] >= .015 and v[1] > 0 and all3 else no if v[2] < .015 else "CAN'T TELL"
said = {"1": lead(a, up, "SMALLER BOXES HELP", "THEY DON'T"), "3": lead(e, apart, "TAKING OUT WHAT ALL BOXES SHARE HELPS", "IT DOESN'T"),
        "2": "THE FINER THE QUESTION, THE MORE THE CODE KEEPS" if min(b[1], c[1]) > 0 else "NOT SO: A STEP GOES DOWN" if min(b[2], c[2]) < 0 else "CAN'T TELL"}
for k, v in (("1", [a]), ("2", [b, c]), ("3", [e])):
    print(f"rule {k}:", said[k], [[round(float(y), 4) for y in x] for x in v])
ok = said == r["answers"] and far < 1e-9
print("COUNTED AGAIN:", "agrees" if ok else "DIFFERS", f"(largest distance {far:.1e})")
sys.exit(not ok)
