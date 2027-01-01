"""Stage 467, second program: the answer again from the group draws, without the first program's functions.   python recount467.py FOLDER"""
import json
import sys
from pathlib import Path

import numpy as np

here = Path(sys.argv[1])
said = json.loads((here / "result.json").read_text())
z = np.load(here / "groups.npz", allow_pickle=False)
pick = np.random.default_rng(0).integers(0, 3, (1000, 3))


def compare(x, y):
    d = [[x[i][j] - y[i][j] for j in range(1001)] for i in range(3)]
    drawn = sorted(sum(d[i][j + 1] for i in pick[j]) / 3 for j in range(1000))
    at = lambda q: (lambda f: drawn[int(f)] + (f - int(f)) * (drawn[int(f) + 1] - drawn[int(f)]))(q * 999)
    each = [d[i][0] for i in range(3)]
    return sum(each) / 3, at(.025), at(.975), each


far, n = 0.0, 0
for key, q in said["differences"].items():
    pair, row = key.split("|", 1)
    x, y = (z[f"{k}|{row}"] for k in pair.split("-"))
    m, lo, hi, each = compare(y, x) if row.split("|")[1] in ("bias", "usual") else compare(x, y)
    far, n = max(far, abs(m - q["lead"]), abs(lo - q["interval"][0]), abs(hi - q["interval"][1]), *(abs(p - r) for p, r in zip(each, q["each network"]))), n + 1
main = {k: compare(z["h|side|whole|all"], z[f"{k}|side|whole|all"]) for k in "uvd"}
ok = lambda v: v[0] >= .015 and v[1] > 0 and min(v[3]) > 0
word = "WORTH TRAINING" if ok(main["u"]) and ok(main["v"]) and main["d"][0] > 0 else "NOT WORTH TRAINING"
if far > 1e-9 or word != said["answer"]:
    raise SystemExit(f"RECOUNT DISAGREES: {far:.2g}, {word}")
for k, v in main.items():
    print(k, f"{v[0]:+.5f} [{v[1]:+.5f}, {v[2]:+.5f}]", " ".join(f"{x:+.5f}" for x in v[3]))
print(f"RECOUNT AGREES: {word}; {n} differences, largest distance {far:.2g}")
