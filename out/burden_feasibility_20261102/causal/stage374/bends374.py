"""Strengths of the bends, found on the processors, many at once: run(jobs, workers), jobs = [(code, key)] -> [(strength, recovery, largest error of the way back)]."""
import multiprocessing as mp
import os


def one(job):
    import numpy as np
    import patch374 as P
    code, key, start = job
    from core289 import make_flow
    z = (code - code.mean(0)) / code.std(0)

    def recovery(g):
        b = make_flow(np.random.default_rng(key), z.shape[1], g)[0](z)
        return float((1 - ((z - P.read(b, z)) ** 2).sum(0) / ((z - z.mean(0)) ** 2).sum(0)).mean())
    lo, hi, rlo, rhi, g = 0.0, None, 1.0, None, start
    for _ in range(40):
        r = recovery(g)
        if abs(r - 0.9) <= 0.005:
            b, back, _ = P.bend(code, g, key)
            return g, r, float(np.abs(back(b) - z).max())
        lo, rlo, hi, rhi = (g, r, hi, rhi) if r > 0.9 else (lo, rlo, g, r)
        g = 1.3 * g if hi is None else lo + (hi - lo) * float(np.clip((rlo - 0.9) / (rlo - rhi), 0.1, 0.9))
    raise RuntimeError("no strength reaches .90")


def run(jobs, workers=8, start=3.0):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(one, [(c, k, start) for c, k in jobs], chunksize=1)
