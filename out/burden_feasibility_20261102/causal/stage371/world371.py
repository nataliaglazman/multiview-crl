"""Made-up people for stage 371's trial. No real data.
   python world371.py make CHECKOUT        ADNI's folder as the job finds it: 430 people, 300 with 253 measures, small codes, small scans with planted near-twins, and the earlier stages'
                                           saved parts, made by stage 344's own scorer
   python world371.py driver SCRIPT ARGS   SCRIPT run as the job runs it, with the made-up table, and forty studies a measure"""
import json
import multiprocessing
import runpy
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

import bias304 as F
import both304 as B
import core281 as C

F.K = 40
N_TRAIN, N, D = 250, 430, 24
R = np.random.default_rng(371)
Z = R.standard_normal((N, D))
ROWS = np.sort(np.r_[R.choice(N_TRAIN, 220, replace=False), N_TRAIN + R.choice(N - N_TRAIN, 80, replace=False)])
IDS = np.array([f"made{i:05d}" for i in range(N)])
SPLIT = {"train": slice(0, 250), "val": slice(250, 350), "test": slice(350, N)}
NAMES = [x["name"] for x in json.loads((Path(__file__).resolve().parent / "measures371.json").read_text())["measures"]]
ORDER = np.random.default_rng(5).permutation(253)  # the table's own order is not the list's
Y = (Z @ R.standard_normal((D, 253)) / D**0.5 + 0.3 * R.standard_normal((N, 253)))[:, ORDER]
TABLE = [NAMES[i] for i in ORDER]
PLANTED = [(ROWS[3], ROWS[100]), (ROWS[100], ROWS[200]), (ROWS[10], ROWS[290]), (ROWS[230], ROWS[298]), (ROWS[50], ROWS[51])]


def table(name, ids, _a):
    assert name == "whole" and np.array_equal(np.concatenate(ids), IDS)
    return TABLE, ROWS, Y[ROWS], None, C.BOOT_SEED_FS


def make(root):
    import all371 as X
    import fair344 as O
    import score305 as S

    adni = Path(root) / "out/burden_feasibility_20261102/adni"
    noise = {"Se": 1.0, "T40": 2.0, "F16": .5, "R1": 1.0, "Qe": 2.0, "R1e": 1.0, "P1e": 2.0, "ER": .6, "Rstop": 1.2, "W16": 1.0, "Ap": 1.0, "PC64": 2.5}
    for k, (kind, runs) in enumerate(X.FILES.items()):
        for s, (f, _) in enumerate(runs):
            r = np.random.default_rng([k, s])
            x = np.stack([np.tanh(Z @ r.standard_normal((D, X.UNITS[kind])) * .3) + noise[kind] * r.standard_normal((N, X.UNITS[kind])) for _ in range(2)])
            path = adni / f
            path.parent.mkdir(parents=True, exist_ok=True)
            S.save(path.parent, path.stem, {a: x[:, b] for a, b in SPLIT.items()}, {a: IDS[b] for a, b in SPLIT.items()}, {"made": "up"})
    bank = adni / "bank_n4_96"
    bank.mkdir(parents=True, exist_ok=True)
    scans = R.standard_normal((N, 12, 12, 12)).astype(np.float32)
    scans[:, :3] = 0
    for i, j in PLANTED:
        scans[j] = scans[i] + .3 * (scans[i] != 0) * R.standard_normal((12, 12, 12))
    for a, b in SPLIT.items():
        np.save(bank / f"{a}_t1.npy", scans[b].astype(np.float16))
        np.save(bank / f"{a}_ids.npy", IDS[b])
    B.table = table
    O.codes = lambda _a, kind: X.load(adni, kind)
    todo = []
    for kind in X.FILES:
        for h in X.HOWS if kind != "PC64" else ("side",):
            for i in range(6):
                out = adni / X.SAVED[kind].format(h=h, i=i)
                out.parent.mkdir(parents=True, exist_ok=True)
                todo.append(Namespace(out=str(out), kind=kind, how=h, chunk=f"{i}/6", adni=str(adni), measures=str(Path(F.__file__).parent / "measures.json")))
    with multiprocessing.get_context("fork").Pool(8) as pool:
        pool.map(O.bias_cmd, todo, chunksize=1)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        B.table = table
        sys.argv = sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")
