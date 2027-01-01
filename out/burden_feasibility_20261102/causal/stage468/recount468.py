"""Stage 468: the words counted again from the group draws, without score468.py.   python recount468.py draws.npz result.json"""
import json
import sys

import numpy as np

d, said = np.load(sys.argv[1]), json.load(open(sys.argv[2]))["words"]


def three(x):
    low, high = np.quantile(x[1:], (.025, .975))
    return x[0], low, high


def call(x, line, up, down):
    m, low, high = three(x)
    if m >= line and low > 0:
        return up
    if m <= -line and high < 0:
        return down
    return "ABOUT THE SAME" if -line < low and high < line else "CAN'T TELL"


full, mine = {"plain": "c42", "autoencoder": "e42", "S": "S42", "R": "R42"}, {}
for a, b in (("S", "plain"), ("R", "plain"), ("S", "R"), ("S", "autoencoder"), ("R", "autoencoder")):
    x, y, t = full[a], full[b], f"{a} minus {b}"
    mine["reading, " + t] = call(d[f"read|{x}|side|all 253"] - d[f"read|{y}|side|all 253"], .015, "BETTER", "WORSE")
    mine["faintest third, " + t] = call(d[f"read|{x}|side|faintest third"] - d[f"read|{y}|side|faintest third"], .015, "BETTER", "WORSE")
    for c in ("curve", "moved"):
        mine[f"{c}, {t}"] = call(d[f"{c}|{x}"] - d[f"{c}|{y}"], .05, "MORE", "LESS")
    mine[f"match, {t}"] = call(d[f"match|{x}"] - d[f"match|{y}"], .03, "CLOSER", "LOOSER")
m, low, high = three(d["read|S42+T42|side|all 253"] - d["read|S42|side|all 253"])
mine["style"] = "ANATOMY HIDES IN STYLE" if m >= .015 and low > 0 else "DOES NOT SHOW" if high < .015 else "CAN'T TELL"
rises = [three(d[f"rise|S|{k}_of_another_person|{v}"]) for k in ("content", "style") for v in ("T1", "FLAIR")]
mine["decoder"] = "USES BOTH" if min(r[0] for r in rises) >= .05 and min(r[1] for r in rises) > 0 else "DOES NOT USE BOTH"
out = mine["match, S minus R"] == "CLOSER" and mine["curve, S minus R"] not in ("MORE", "CAN'T TELL")
clean = mine["match, S minus plain"] != "LOOSER" and mine["curve, S minus plain"] != "MORE"
mine["style out, against R"], mine["against plain"] = "STYLE IS OUT" if out else "NOT SHOWN", "KEPT AS CLEAN AS PLAIN" if clean else "NOT AS CLEAN"
reading = mine["reading, S minus plain"]
mine["seeds"] = "WORTH TWO MORE SEEDS" if mine["decoder"] == "USES BOTH" and (reading == "BETTER" or reading != "WORSE" and out and clean) else "NOT WORTH IT AS IT IS"
wrong = {k: (said.get(k), mine.get(k)) for k in {*said, *mine} if said.get(k) != mine.get(k)}
print("RECOUNT PASSES", len(mine)) if not wrong else sys.exit(f"RECOUNT DISAGREES: {wrong}")
