"""Stage 420, the second program: the answers counted again from the group results. Shares no code with read420.py.   python recount420.py draws.npz result.json   (or first_draws.npz first.json)"""
import json
import sys

import numpy as np

d, r = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
names = [str(x) for x in d["groups"]]
cols = [names.index(n) for n in ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")]
picks = np.random.default_rng([406, 3]).integers(0, 3, (1000, 3))


def count(x):
    assert x.shape == (3, 1001)
    s = sorted((x[picks[i, 0], i + 1] + x[picks[i, 1], i + 1] + x[picks[i, 2], i + 1]) / 3 for i in range(1000))
    at = lambda q: s[int(q * 999)] + (q * 999 % 1) * (s[int(q * 999) + 1] - s[int(q * 999)])
    return [x[:, 0].sum() / 3, at(.025), at(.975)], x[:, 0]


mean4 = lambda key: sum(d[key][:, :, c] for c in cols) / 4
far, ok, seen = 0.0, True, []
if "answers" in r:
    for (name, there), k in zip(r["answers"].items(), "ab"):
        (v, low, high), pairs = count(mean4("m_side") - mean4(f"{k}_side"))
        far = max(far, abs(v - there["lead"][0]), abs(low - there["lead"][1]), abs(high - there["lead"][2]))
        if k == "a":
            word = "THE PAIRING MATTERS" if v >= .015 and low > 0 and (pairs > 0).all() else "SMALL MATCHES HELP WHICHEVER SCAN ANSWERS" if low > -.015 and high < .015 else \
                "THE OWN SCAN'S ANSWERS READ BETTER" if v <= -.015 and high < 0 and (pairs < 0).all() else "CAN'T TELL"
        else:
            word = "THE EDGE STANDS" if v >= .03 and low > 0 and (pairs > 0).all() else "THE EDGE DOES NOT STAND" if v <= .015 else "CAN'T TELL"
        ok &= word == there["word"]
        print(name, [round(float(x), 4) for x in (v, low, high)], word)
else:
    for name, x in (("the usual code, more than a second copy of stage 415's adds to it", mean4("ms") - mean4("mm")), ("stage 415's code, more than a second copy of the usual adds to it", mean4("ms") - mean4("ss"))):
        v, _ = count(x)
        far = max(far, *(abs(p - q) for p, q in zip(v, r["what each adds"][name]["253, families alike"])))
        print(name, [round(float(x), 4) for x in v])
for name, there in r["prediction check"]["differences"].items():
    label = name.split("; 415 minus ")[0]
    kind = {"one match (333)": "s", "autoencoder (344)": "q", "answers of the own scan": "a", "autoencoder with own-scan matches": "b"}[name.split("; 415 minus ")[1]]
    (v, low, high), pairs = count(d[f"ratio|m|{label}"] - d[f"ratio|{kind}|{label}"])
    far = max(far, *(abs(p - q) for p, q in zip((v, low, high), there["ratio"])))
    word = "LESS" if v >= .05 and low > 0 and (pairs > 0).all() else "MORE" if v <= -.05 and high < 0 and (pairs < 0).all() else "ABOUT THE SAME" if low > -.05 and high < .05 else "CAN'T TELL"
    ok &= word == there["of what the other scan doesn't show, stage 415's code carries"]
ok = ok and far < 1e-9
print("COUNTED AGAIN:", "agrees" if ok else "DIFFERS", f"(largest distance {far:.1e})")
sys.exit(not ok)
