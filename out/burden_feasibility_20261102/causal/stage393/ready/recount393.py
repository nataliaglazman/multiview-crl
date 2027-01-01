"""Stage 393: the main number counted a second time, by other code: plain loops, no shared function. python recount393.py ADNI STAGE
It checks the joined codes against stage 330's and the exports, then averages, pairs and takes the interval again from each code's kept read. It repeats neither the reader's fit nor the training."""
import json
import math
import pickle
import sys

import numpy as np

adni, stage = sys.argv[1:]
rep = json.load(open(f"{adni}/{stage}/score.json"))
names = json.load(open(f"{adni}/stage330/score_r2.json"))["names"]
TWELVE = "ST29SV ST88SV ST12SV ST71SV ST24CV ST24TA ST83CV ST83TA ST44CV ST44TA ST103CV ST103TA".split()
columns = [len(names) + names.index(n) for n in TWELVE]  # the second half of a read holds the own parts
for s in ("42", "1", "2"):
    today = np.load(f"{adni}/stage330/joined/F16_s{s}.npz")
    for arm in ("usual", "leftright"):
        new, both = np.load(f"{adni}/{stage}/exports/{arm}_s{s}_last.npz"), np.load(f"{adni}/{stage}/joined/plus_{arm}_last_s{s}.npz")
        for split in ("train", "val", "test"):
            c = both[f"code_{split}"]
            if not ((c[:, :, :512] == today[f"code_{split}"].astype(np.float32)).all() and (c[:, :, 512:] == new[f"code_{split}"]).all() and (new[f"ids_{split}"] == today[f"ids_{split}"]).all()):
                sys.exit(f"RECOUNT: the joined code of {arm} seed {s} is not its parts")


def read(name):
    r = pickle.load(open(f"{adni}/{stage}/parts/{name}.pkl", "rb"))["result"]
    point = draws = None
    for scan in ("T1", "FLAIR"):
        p = sum(float(r["r2h"][scan]["kernel"][c]) for c in columns) / 12
        b = [sum(float(row[c]) for c in columns) / 12 for row in r["boot"][scan]]
        point = p if point is None else (point + p) / 2
        draws = b if draws is None else [(x + y) / 2 for x, y in zip(draws, b)]
    return point, draws


def third(names_):
    got = [read(n) for n in names_]
    return sum(p for p, _ in got) / 3, [sum(x) / 3 for x in zip(*(d for _, d in got))]


def cut(values, q):
    v = sorted(values)
    at = q * (len(v) - 1)
    lo = math.floor(at)
    return v[lo] + (at - lo) * (v[min(lo + 1, len(v) - 1)] - v[lo])


codes = {"today": third([f"today_s{s}" for s in (42, 1, 2)]), **{a: third([f"plus_{a}_last_s{s}" for s in (42, 1, 2)]) for a in ("usual", "leftright")}}
block, worst, answers = rep["sets"]["12 medial temporal own parts"], 0, []
for other, theirs in (("usual", block["left-right minus usual"]["plus last"]), ("today", block["minus today"]["plus leftright last"])):
    d = [x - y for x, y in zip(codes["leftright"][1], codes[other][1])]
    mine = (codes["leftright"][0] - codes[other][0], cut(d, .025), cut(d, .975))
    worst = max(worst, *(abs(x - theirs[k]) for x, k in zip(mine, ("point", "lo", "hi"))))
    answers.append(mine)
    print(f"today + left-right minus {'today + usual' if other == 'usual' else 'today'}: {mine[0]:+.4f} [{mine[1]:+.4f}, {mine[2]:+.4f}] from {len(d)} resamples")
passes = answers[0][0] >= .015 and answers[0][1] > 0 and answers[1][0] > 0
word = "PILOT PASSES" if passes else "PILOT DOES NOT PASS"
print(word)
same = word in open(f"{adni}/{stage}/rule.txt").read()
print(f"RECOUNT {'AGREES' if worst < 1e-9 and same else 'DISAGREES'}: largest difference {worst:.1e}, same word {same}")
