"""Made-up codes only: the whole of mem391 in three worlds.   python test391.py WORK
clean: nobody memorised. harmless: contrastive codes carry an extra personal part both scans share, in trained-on people only; in new people the two scans' extra parts
differ, but are as strong. harmful: the same, and the anatomy in trained-on people's contrastive codes is distorted."""
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

import mem391 as X

work = Path(sys.argv[1]); work.mkdir(parents=True)
listed = json.loads((X.STAGES / "stage386/measures371.json").read_text())["measures"]
N_ALL, N_TR = 1552, 1121
X.DRAWS = 2  # two draws of the 710 instead of ten: the trial only
X.KEYS = [k for k in X.KEYS if k[0] != "F16e"]; X.SIDES = tuple(s for s in X.SIDES if s != "F16e")  # one side fewer: the trial only


def world(kind, seed):
    r = np.random.default_rng([seed, 1])
    z = r.standard_normal((N_ALL, 40)) * np.linspace(1.5, .4, 40)
    out = {}
    for key in X.KEYS:
        side, s = key
        q = np.random.default_rng([seed, X.SIDES.index(side), s])
        contrast = side in ("F16", "F16e", "R1")
        noise = {"U16": 3., "Ap": 1.4, "P1t": 1.4}.get(side, 1.)
        a, b = q.standard_normal((40, 512)) / 6, q.standard_normal((60, 512)) / 6
        pers = q.standard_normal((N_ALL, 60))
        views = []
        for v in (0, 1):
            c = z @ a
            if contrast and kind != "clean":
                e = np.where(np.arange(N_ALL)[:, None] < N_TR, pers, q.standard_normal((N_ALL, 60)))
                c = c + .5 * e @ b
                if kind == "harmful":
                    c[:N_TR] += 1.2 * (z[:N_TR] @ q.standard_normal((40, 512)) / 6)
            views.append(c + noise * q.standard_normal(c.shape) * .3)
        out[key] = np.array(views)
    w = np.random.default_rng([seed, 2])
    rows = np.sort(np.concatenate([w.choice(N_TR, 710, replace=False), N_TR + w.choice(N_ALL - N_TR, 272, replace=False)]))
    y = z[rows] @ w.standard_normal((40, 253)) + 6 * w.standard_normal((982, 253))
    return out, (np.arange(N_TR).astype(str), np.arange(N_ALL - N_TR).astype(str)), rows, y


for kind in sys.argv[2:] or ("clean", "harmless", "harmful"):
    t = time.time()
    x, ids, rows, y = world(kind, 7)
    X.codes = lambda a: (x, ids)
    X.table = lambda a, i: (rows, y, rows >= N_TR, 5)
    p = lambda n: str(work / f"{kind}_{n}")
    ns = lambda o, **k: Namespace(out=p(o), jobs=2, **k)
    import threading  # joblib's processes get the data as arguments, so the patches above are enough
    X.memorise(ns("mem.json"))
    d = json.loads(Path(p("mem.json")).read_text()); d["gate"]["passes"] = True; Path(p("mem.json")).write_text(json.dumps(d))
    X.read(ns("read.json")); X.recount(ns("recount.json", saved=p("read.json")))
    print(f"##### {kind} ({time.time() - t:.0f} s)"); X.rule(ns("rule.txt", saved=p("read.json"), mem=p("mem.json"), recount=p("recount.json")))
