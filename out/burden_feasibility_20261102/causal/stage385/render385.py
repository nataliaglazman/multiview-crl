"""The new people (rules in NOTES.md): bank.py's chunk with the main bank's settings, but each person's draws come from another seed. Only ds._inner.seed changes, after the
renderer, graph and training people's intensity scale are built as for the main bank's test split.  python render385.py OUT N SEED|own [WORKERS]   ("own" = the test split's own seed: gate G0)"""
import os, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
D = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(D)]
import bank as B
O = dict(sizes={"train": 2000, "val": 400, "test": 1000}, t1_values=[0.4], radius=None, sigma=None, nuisance=False, causal=True, field="off", gain="on", position="fixed")
def job(j):
    root, start, stop, n, seed = j; make = B.T.make_dataset
    def patched(args, split, k):
        ds = make(args, split, 1000 if split == "test" else k)
        if split == "test" and seed is not None: ds._inner.seed = seed
        return ds
    B.T.make_dataset = patched
    return B.chunk((root, "test", start, stop, {**O, "sizes": {**O["sizes"], "test": n}}))
if __name__ == "__main__":
    root, n, seed = sys.argv[1], int(sys.argv[2]), None if sys.argv[3] == "own" else int(sys.argv[3]); w = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    assert not Path(root).exists(), root; os.makedirs(root); np.save(f"{root}/causal_adj.npy", B.causal_scm(B.run_args(0.4).seed)["adj"]); B.arrays(root, "test", n, [0.4], "w+")
    step = max(1, n // (w * 2))
    with ProcessPoolExecutor(w) as p:
        for d in p.map(job, [(root, s, min(s + step, n), n, seed) for s in range(0, n, step)]): print("done", d, flush=True)
    print("BANK DONE")
