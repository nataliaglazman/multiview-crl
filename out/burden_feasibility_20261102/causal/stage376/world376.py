"""Made-up people for stage 376's rehearsal. No real data. From stage 371's world371.py.
   python world376.py make CHECKOUT       the ADNI folder as the job finds it: 430 people, 300 with 253 measures, small codes; the small regions hold signals the big ones lack
   python world376.py driver SCRIPT ARGS  SCRIPT run as the job runs it, with the made-up table"""
import hashlib
import json
import runpy
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

import both304 as B
import core281 as C

N_TRAIN, N, D = 250, 430, 24
R = np.random.default_rng(376)
Z, E = R.standard_normal((N, D)), R.standard_normal((N, 6))
ROWS = np.sort(np.r_[R.choice(N_TRAIN, 220, replace=False), N_TRAIN + R.choice(N - N_TRAIN, 80, replace=False)])
IDS = np.array([f"made{i:05d}" for i in range(N)])
SPLIT = {"train": slice(0, 250), "val": slice(250, 350), "test": slice(350, N)}
H = Path(__file__).resolve().parent
NAMES = [x["name"] for x in json.loads((H.parent / "stage371/measures371.json").read_text())["measures"]]
ORDER = np.random.default_rng(5).permutation(253)
Y = (Z @ R.standard_normal((D, 253)) / D**0.5 + E @ R.standard_normal((6, 253)) / 6**0.5 + 0.3 * R.standard_normal((N, 253)))[:, ORDER]
TABLE = [NAMES[i] for i in ORDER]


def table(name, ids, _a):
    assert name == "whole" and np.array_equal(np.concatenate(ids), IDS)
    return TABLE, ROWS, Y[ROWS], None, C.BOOT_SEED_FS


def make(root):
    import score305 as S
    import score376 as X

    adni = Path(root) / "out/burden_feasibility_20261102/adni"
    r = np.random.default_rng(1)
    code = lambda s, w, noise: np.stack([s @ r.standard_normal((s.shape[1], w)) / s.shape[1] ** 0.5 + noise * r.standard_normal((N, w)) for _ in range(2)])
    f, s, v, long = [code(Z, 24, 0.6) for _ in range(3)], code(E, 24, 0.6), code(Z, 24, 1.0), code(E, 96, 0.6)
    side = lambda *x: np.concatenate(x, axis=2)
    arms = {"F": f, "FF": [side(f[0], f[1]), side(f[0], f[2]), side(f[1], f[2])], "FS": [side(x, s) for x in f], "FV": [side(x, v) for x in f], "FSV": [side(x, s, v) for x in f], "FFF": [side(*f)],
            "FL": [side(x, long) for x in f], "S": [s]}
    codes = json.loads((H / "codes376.json").read_text())
    for k, runs in arms.items():
        codes["units"][k] = runs[0].shape[2]
        for run, x in zip(codes["files"][k], runs):
            path = adni / run[0]
            path.parent.mkdir(parents=True, exist_ok=True)
            S.save(path.parent, path.stem, {a: x[:, b] for a, b in SPLIT.items()}, {a: IDS[b] for a, b in SPLIT.items()}, {"made": "up"})
            run[1] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    (H / "codes376.json").write_text(json.dumps(codes))
    X.FILES, X.UNITS, B.table = codes["files"], codes["units"], table
    for h in X.X.HOWS:
        for i in range(18):
            out = adni / codes["saved"].format(h=h, i=i)
            out.parent.mkdir(parents=True, exist_ok=True)
            X.score_cmd(Namespace(out=str(out), kind="F", how=h, chunk=str(i), adni=str(adni)))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        B.table = table
        sys.argv = sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")
