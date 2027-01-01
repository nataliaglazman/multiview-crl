"""Stage 381: outside381.py's work shared by several jobs, each part saved so that no job repeats it.   python share381.py PARTS_DIR SEED OUT.json INPUT_FLAGS"""
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

import outside381 as S

DIR, SEED = Path(sys.argv.pop(1)), int(sys.argv.pop(1))
REAL = S.get_context


def name(t):
    return DIR / f"{t[0]}_{t[1]}_{t[2]}_{t[3][0]}.npz".replace(" ", "").replace(",", "")


def one(t):
    f = name(t)
    if not f.exists():
        tmp = f.with_name(f"tmp{SEED}_{f.name}")
        np.savez(tmp, *S.task(t)[1:])
        os.replace(tmp, f)
    return t


class Shared:
    def __init__(self, pool):
        self.pool = pool

    def __enter__(self):
        self.pool.__enter__()
        return self

    def __exit__(self, *a):
        return self.pool.__exit__(*a)

    def imap_unordered(self, _, todo):
        t0, order = time.time(), list(todo)
        random.Random(SEED).shuffle(order)
        for i, _ in enumerate(self.pool.imap_unordered(one, order)):
            if i % 40 == 39:
                print(f"{i + 1} of {len(order)}, {time.time() - t0:.0f} s", flush=True)
        for t in todo:
            with np.load(name(t)) as d:
                yield (t, *(d[f"arr_{j}"] for j in range(4)))


class Context:
    def __init__(self, how):
        self.how = how

    def Pool(self, n):
        return Shared(REAL(self.how).Pool(n))


if __name__ == "__main__":
    DIR.mkdir(parents=True, exist_ok=True)
    S.get_context = Context
    S.main()
