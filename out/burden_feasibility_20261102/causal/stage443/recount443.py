"""Stage 443, the second program: the answers counted again from the group results. Shares no code with read443.py.   python recount443.py draws.npz result.json 9|12|15"""
import json
import sys

import numpy as np

d, r = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
names, sizes = [str(x) for x in d["groups"]], {"9": (256, 512, 1024), "12": (64, 256, 512, 1024), "15": (64, 128, 256, 512, 1024)}[sys.argv[3]]
assert [int(s) for s in d["seeds"]] == [42, 1, 2]
cols = [names.index(n) for n in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")]
picks = np.random.default_rng([406, 3]).integers(0, 3, (1000, 3))
mean4 = lambda arm: sum(d[f"{arm}_side"][:, :, c] for c in cols) / 4
far = 0.0


def count(x, there):
    global far
    assert x.shape == (3, 1001)
    s = sorted((x[picks[i, 0], i + 1] + x[picks[i, 1], i + 1] + x[picks[i, 2], i + 1]) / 3 for i in range(1000))
    at = lambda q: s[int(q * 999)] + (q * 999 % 1) * (s[int(q * 999) + 1] - s[int(q * 999)])
    v = [x[:, 0].sum() / 3, at(.025), at(.975)]
    far = max(far, *(abs(p - q) for p, q in zip(v, r["gaps"][there]["253, families alike"])))
    return v, x[:, 0]


small, pairs = count(mean4("n1024") - mean4("n256"), "small matches, 1,024 minus 256")
more, _ = count(mean4("n1024") - mean4("n256") - mean4("s1024") + mean4("s256"), "gain of small matches minus gain of one match, 256 to 1,024")
word = "MORE ROOM HELPS ONCE THE TASK ASKS FOR MORE" if small[0] >= .015 and small[1] > 0 and (pairs > 0).all() and more[1] > 0 else "IT DOESN'T" if small[2] < .015 else "CAN'T TELL"
ok = word == r["answer"] and r["at each size"].keys() == {str(c) for c in sizes}
print("rule 1:", word, [round(float(x), 4) for x in small], "more than one match by", [round(float(x), 4) for x in more])
for c in sizes:
    v, _ = count(mean4(f"n{c}") - mean4(f"s{c}"), f"small matches minus one match, {c}")
    said = "HELPS AT THIS SIZE" if v[0] >= .015 and v[1] > 0 else "not shown at this size"
    ok &= said == r["at each size"][str(c)]
    print(f"rule 2, {c}:", said, [round(float(x), 4) for x in v])
ok = ok and far < 1e-9
print("COUNTED AGAIN:", "agrees" if ok else "DIFFERS", word, f"(largest distance {far:.1e})")
sys.exit(not ok)
