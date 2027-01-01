"""Made-up codes only: the whole of mem440, second program included, in one world.   python test440.py WORK WORLD
clean: nobody memorised. harmless: contrastive codes carry an extra personal part both scans share, in trained-on people only; in new people the two scans' extra parts differ, but are as strong.
harmful: the same, and the anatomy in trained-on people's contrastive codes is distorted. less: harmless, but the personal part of G1 and G2 is much weaker than their partners'."""
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

import mem440 as X

work, kind = Path(sys.argv[1]), sys.argv[2]
work.mkdir(parents=True, exist_ok=True)
N_ALL, N_TR = 1552, 1121
X.DRAWS = 2  # two draws of the 710 instead of ten: the trial only


def world(kind, seed):
    z = np.random.default_rng([seed, 1]).standard_normal((N_ALL, 40)) * np.linspace(1.5, .4, 40)
    out = {}
    for side, s in X.KEYS:
        q = np.random.default_rng([seed, X.SIDES.index(side), s])
        contrast = side != "AE"
        noise = 1. if contrast else 1.4
        size = .05 if kind == "less" and side in ("G1", "G2") else .5
        a, b = q.standard_normal((40, 512)) / 6, q.standard_normal((60, 512)) / 6
        pers, views = q.standard_normal((N_ALL, 60)), []
        for v in (0, 1):
            c = z @ a
            if contrast and kind != "clean":
                e = np.where(np.arange(N_ALL)[:, None] < N_TR, pers, q.standard_normal((N_ALL, 60)))
                c = c + size * e @ b
                if kind == "harmful":
                    c[:N_TR] += 1.2 * (z[:N_TR] @ q.standard_normal((40, 512)) / 6)
            views.append(c + noise * q.standard_normal(c.shape) * .3)
        out[side, s] = np.array(views)
    w = np.random.default_rng([seed, 2])
    rows = np.sort(np.concatenate([w.choice(N_TR, 710, replace=False), N_TR + w.choice(N_ALL - N_TR, 272, replace=False)]))
    y = z[rows] @ w.standard_normal((40, 253)) + 6 * w.standard_normal((982, 253))
    return out, (np.arange(N_TR).astype(str), np.arange(N_ALL - N_TR).astype(str)), rows, y


t = time.time()
x, ids, rows, y = world(kind, 7)
X.codes = lambda a: (x, ids)
X.table = lambda a, i: (rows, y, rows >= N_TR, 5)
p = lambda n: str(work / f"{kind}_{n}")
ns = lambda o, **k: Namespace(out=p(o), jobs=2, **k)
X.memorise(ns("mem.json"))
d = json.loads(Path(p("mem.json")).read_text())
d["gate"]["passes"] = True  # made-up codes cannot repeat the saved drops
Path(p("mem.json")).write_text(json.dumps(d))
X.read(ns("read.json"))
X.recount(ns("recount.json", saved=p("read.json")))
print(f"##### {kind} ({time.time() - t:.0f} s)")
X.rule(ns("rule.txt", saved=p("read.json"), mem=p("mem.json"), recount=p("recount.json")))
r = json.loads(Path(p("rule.json")).read_text())
own = {k: v["word"] for k, v in r["own"].items()}
word = {k: v["word"] for k, v in r["extra"].items()}
more = {k: v["word"] for k, v in r["more people"].items()}
hides, helps = "MEMORISING HIDES PART OF THE LEAD", ("MORE PEOPLE CURE MEMORISING", "HELP")
both, one = word["T - AE; both scans"], word["T - AE; one scan"]
want = {"second program agrees": json.loads(Path(p("recount.json")).read_text())["passes"], "AE does not memorise": own["AE"] != "MEMORISES"}
if kind == "harmful":
    want["harm found"] = both == hides and one == hides
else:
    want["no false harm"] = both != hides and one != hides
    want["no false help"] = kind == "less" or not set(more.values()) & set(helps)
if kind == "clean":
    want["nobody memorises"] = "MEMORISES" not in own.values()
if kind in ("harmless", "less"):
    want["T memorises"] = own["T"] == "MEMORISES"
if kind == "less":
    want["less-memorising partner found"] = all(v in helps for v in more.values())
for k, v in want.items():
    print("OK  " if v else "FAIL", k)
print("WORLD", kind, "RIGHT" if all(want.values()) else "WRONG")
