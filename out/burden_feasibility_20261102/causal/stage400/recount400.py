"""Stage 400, the second program: both words, the gains and the intervals counted again from draws.npz (groups' mean R2 per arm, copy and resample). Shares no code with read400.py.
  python recount400.py draws.npz result.json      exit 1 if anything differs"""
import json
import sys

import numpy as np

d, r = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
arms, groups = [str(x) for x in d["arms"]], [str(x) for x in d["groups"]]
FAMILIES = ["volumes inside the brain", "cortical area", "cortical volume", "cortical thickness"]
cols = [groups.index(f) for f in FAMILIES]
rng = np.random.default_rng(400)
picks = rng.integers(0, 3, (1000, 3))


def score(name):
    """The mean of the four families, then of the copies; row 0 as they are, then one row a resample."""
    x = d[f"arm{arms.index(name):02d}"][:, :, cols].sum(2) / 4
    assert x.shape[1] == 1001 and len(x) in (1, 3)
    rows = [sum(x[c, 0] for c in range(len(x))) / len(x)]
    for i in range(1000):
        rows.append(x[0, i + 1] if len(x) == 1 else (x[picks[i, 0], i + 1] + x[picks[i, 1], i + 1] + x[picks[i, 2], i + 1]) / 3)
    return np.array(rows)


def between(v):
    s = np.sort(v[1:])
    at = lambda q: s[int(q * 999)] + (q * 999 - int(q * 999)) * (s[int(q * 999) + 1] - s[int(q * 999)])
    return [v[0], at(.025), at(.975)]


last, fine, raw = score("last layer, contrastive"), score("4 mm, contrastive"), score("4 mm, untrained")
gain, learned = between(fine - last), between(fine - raw)
if gain[0] >= .02 and gain[1] > 0 and learned[1] > 0:
    one = "GAINS"
elif gain[0] >= .02 and gain[1] > 0:
    one = "A BETTER WAY OF READING, NOT SOMETHING THAT TRAINING ADDED"
elif gain[2] < .02:
    one = "NO GAIN WORTH HAVING"
else:
    one = "CAN'T TELL"
low, twin, ours = score("last layer, untrained"), score("SimCLR's random twin"), score("4 mm largest, untrained")
share = between((ours - low) / (twin - low))
if (twin - low).min() <= 0 or share[1] <= .5 <= share[2]:
    two = "CAN'T TELL"
else:
    two = "MOSTLY THE WAY OF READING" if share[1] > .5 else "MOSTLY THE LARGER NETWORK"
q1, q2 = r["question 1"], r["question 2"]
far = max(abs(p - q) for a, b in ((gain, q1["gain"]), (learned, q1["trained minus untrained"]), (share, q2["share"])) for p, q in zip(a, b))
for name in arms:
    x = d[f"arm{arms.index(name):02d}"][:, 0, cols].mean(1)
    far = max(far, *(abs(p - q) for p, q in zip(x, r["arms"][name]["copies"])))
ok = one == q1["word"] and two == q2["word"] and far < 1e-9
print("COUNTED AGAIN:", "agrees" if ok else "DIFFERS", f"(largest distance {far:.1e})")
print("question 1:", one, "gain", [round(v, 4) for v in gain], "trained minus untrained", [round(v, 4) for v in learned])
print("question 2:", two, "share", [round(v, 3) for v in share])
sys.exit(not ok)
