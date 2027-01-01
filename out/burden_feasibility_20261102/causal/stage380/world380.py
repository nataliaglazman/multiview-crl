"""Made-up people for stage 380's rehearsal. No real data. From stage 376's world376.py.
   python world380.py make CHECKOUT       the ADNI folder as the job finds it: 430 people, 160 with 253 measures (40 of them new), made-up codes, and the earlier stages' saved parts
   python world380.py driver SCRIPT ARGS  SCRIPT run as the job runs it, with the made-up table"""
import hashlib
import json
import multiprocessing
import runpy
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

import both304 as B
import core281 as C

N_TRAIN, N, D = 250, 430, 24
R = np.random.default_rng(380)
ROWS = np.sort(np.r_[R.choice(N_TRAIN, 120, replace=False), N_TRAIN + R.choice(N - N_TRAIN, 40, replace=False)])
IDS = np.array([f"made{i:05d}" for i in range(N)])
SPLIT = {"train": slice(0, 250), "val": slice(250, 350), "test": slice(350, N)}
H = Path(__file__).resolve().parent
LIST = json.loads((H / "lists380.json").read_text())["measures"]
NAMES = [x["name"] for x in json.loads((H.parent / "stage371/measures371.json").read_text())["measures"]]
PLACE = {x["name"]: x["structure"] for x in LIST}
PLACES = sorted(set(PLACE.values()))
Z, E = R.standard_normal((N, D)), R.standard_normal((N, len(PLACES)))  # what all measures share; what one place has of its own, both sides and all kinds alike
ORDER = np.random.default_rng(5).permutation(253)  # the table's own order is not the list's
OWN = np.stack([E[:, PLACES.index(PLACE[n])] if n in PLACE else np.zeros(N) for n in NAMES], 1)
Y = (Z @ R.standard_normal((D, 253)) / D**0.5 + 0.7 * OWN + 0.3 * R.standard_normal((N, 253)))[:, ORDER]
TABLE = [NAMES[i] for i in ORDER]


def table(name, ids, _a):
    assert name == "whole" and np.array_equal(np.concatenate(ids), IDS)
    return TABLE, ROWS, Y[ROWS], None, C.BOOT_SEED_FS


def save_part(job):
    import all371 as X
    import rest380 as S

    out, kind, how, i, adni = job
    B.table = table
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    a = Namespace(out=out, kind=kind, how=how, chunk=str(i), adni=adni, test="bias")
    S.score_cmd(a) if kind == "alone" else X.score_cmd(a)


def make(root):
    import score305 as S

    import all371 as X
    import rest380 as Y_

    adni = Path(root) / "out/burden_feasibility_20261102/adni"
    r = np.random.default_rng(1)
    code = lambda s, noise: np.stack([s @ r.standard_normal((s.shape[1], 512)) / s.shape[1] ** 0.5 + noise * r.standard_normal((N, 512)) for _ in range(2)])
    much, some = np.hstack([Z, E]), np.hstack([Z, E[:, ::4]])
    todo = [(f, code(some, 1.0)) for f, _ in X.FILES["F16"]] + [(f, code(Z, 1.5)) for f, _ in X.FILES["Se"]] + [(Y_.FILES["W"][0][0], code(much, 2.0))]
    for f, x in todo:
        path = adni / f
        path.parent.mkdir(parents=True, exist_ok=True)
        S.save(path.parent, path.stem, {a: x[:, b] for a, b in SPLIT.items()}, {a: IDS[b] for a, b in SPLIT.items()}, {"made": "up"})
    jobs = [(str(adni / f"stage371/parts/bias_{k}_{h}_{i}.npz"), k, h, i, str(adni)) for k in ("F16", "Se") for h in X.HOWS for i in range(18)]
    jobs += [(str(adni / Y_.SAVED84[h].format(i=i)), "alone", h, i, str(adni)) for h in X.HOWS for i in range(6)]
    with multiprocessing.get_context("fork").Pool(4) as pool:
        pool.map(save_part, jobs, chunksize=1)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        B.table = table
        sys.argv = sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")
