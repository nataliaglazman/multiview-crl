"""Rehearsal of both readings with stage 302's and 341's own runs in the new ones' place. Nothing here is a result; must end in IDENTICAL.   python test398.py DIR"""
import os
import sys
from pathlib import Path

import numpy as np

H, W = Path(__file__).resolve().parent, Path(sys.argv[1]).resolve()
sys.path.insert(0, str(H))
os.environ["PYTHONPATH"] = str(H) + ":" + os.environ.get("PYTHONPATH", "")


def brains():
    import score398 as A
    (W / "bundles").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for s in A.SEEDS:
        for k, kind in (("new", ""), ("floor", ".floor")):
            f = W / "bundles" / f"{k}_{s}.npz"
            if not f.exists():
                f.symlink_to(A.S302 / "bundles" / f"{A.NAME.format('', s)}{kind}.npz")
        with np.load(W / "bundles" / f"new_{s}.npz", allow_pickle=True) as b:
            test = np.stack([b["emb_view1"], b["emb_view2"]])
        train = np.concatenate([test, test], 1) + rng.normal(0, .01, (2, 2000, test.shape[2])) * test.std()
        for k in ("new", "old"):
            np.savez(W / "bundles" / f"codes_{k}_{s}.npz", train=train, test=test)
        np.savez(W / "bundles" / f"course_{s}.npz", **{f"{n}_{t}": x for t in range(2000, 20001, 2000) for n, x in (("train", train), ("test", test))})
    A.S, A.KINDS = W, {"new": "", "old": ""}
    A.ROOT = Path("/")                        # tally reads its bundles under its own root
    import tally as T
    T.ROOT = Path("/")
    A.read(4)


def land():
    import land398 as L
    L.H, L.RUNS = W, W / "land"
    L.RUNS.mkdir(exist_ok=True)
    for name in L.SETTINGS:
        f = L.RUNS / name
        if not f.exists():
            f.symlink_to(L.OLD / f"match_{name}")
    L.answer()


if __name__ == "__main__":
    brains(), land()
