"""Stage 326, before the rules (no training, no code): the bias in a treatment-effect estimate when the true factors are
given without the spot, without sulcal width, or without both; all eight confound. 40 of stage 298's tasks, true effect 1.
From the repository root: python both326.py [WORKERS]"""

import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import power326 as P  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

Z, SPOT, _ = P.load("spot")
SULCAL = Z.shape[1] - 1
FOLDS = tuple(KFold(5, shuffle=True, random_state=0).split(Z))
SETS = {"all eight": [], "without the spot": [SPOT], "without sulcal width": [SULCAL], "without both": [SPOT, SULCAL]}


def one(seed):
    w, a, y = P.task(Z, seed, FOLDS, SPOT)["on"]
    return [P.S8.fit(a, y, x := np.c_[w, np.delete(Z, drop, axis=1)], FOLDS, x.shape[1])[0] for drop in SETS.values()]


if __name__ == "__main__":
    with mp.get_context("fork").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        x = np.array(pool.map(one, range(40)))
    for name, v in zip(SETS, x.T):
        print(f"{name:22s} bias {v.mean():+.3f} (standard error over tasks {v.std(ddof=1) / np.sqrt(len(v)):.3f})")
