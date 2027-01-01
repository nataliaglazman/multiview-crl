"""Stage 418, attempt D's rehearsal: scans, codes and stage 371's readings for stage 384's 430 made-up people. No real data.   python mock418d.py CHECKOUT"""
import multiprocessing
import sys
from argparse import Namespace
from pathlib import Path

import both304 as B
import numpy as np
import world384r as M


def one(t):
    import all371 as X

    k, i, adni = t
    out = adni / f"stage371/parts/bias_{k}_side_{i}.npz"
    X.score_cmd(Namespace(out=str(out), test="bias", kind=k, how="side", chunk=str(i), adni=str(adni), folds=None))


if __name__ == "__main__":
    import all371 as X
    import score305 as S

    adni, r = Path(sys.argv[1]) / "out/burden_feasibility_20261102/adni", np.random.default_rng(418)
    for b in ("bank_n4_96", "bank_n4_192", "stage355/bank_spots32", "stage355/bank_spots32x4"):
        (adni / b).mkdir(parents=True, exist_ok=True)
        for s, w in M.SPLIT.items():
            np.save(adni / b / f"{s}_ids.npy", M.IDS[w])
    f = adni / "bank_n4_64/manifest.csv"
    f.unlink()
    f.write_text("subject,mask_ml_t1\n" + "\n".join(f"{i},{1400 + 120 * x:.3f}" for i, x in zip(M.IDS, r.standard_normal(M.N))) + "\n")
    (adni / "bank_n4_64/manifest.csv").chmod(0o644)
    for v in ("t1", "flair"):   # half the signals loud, half of them in quiet voxels
        own = np.random.default_rng(355).standard_normal(M.N)
        w = r.standard_normal((M.D, 24**3)) * np.repeat([.1, 1], 24**3 // 2)
        x = M.Z @ w / M.D**.5 + r.standard_normal((M.N, 24**3)) * np.repeat([.1, 1], 24**3 // 2)
        x = x.reshape(M.N, 24, 24, 24).astype(np.float32)
        x[:, :2] = 0
        y = x.copy()
        y[:, 4:6, 4:8, 4:8] += .1 * own[:, None, None, None]
        for s, w in M.SPLIT.items():
            np.save(adni / f"bank_n4_96/{s}_{v}.npy", x[w].astype(np.float16)), np.save(adni / f"stage355/bank_spots32/{s}_{v}.npy", y[w].astype(np.float16))
    for k, noise in (("Se", 1.), ("Qe", 2.)):
        for f, _ in X.FILES[k]:
            z = M.Z[:, :18]
            code = np.stack([z @ r.standard_normal((18, 512)) / 4 + noise * r.standard_normal((M.N, 512)) for _ in range(2)])
            p = adni / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.unlink(missing_ok=True)
            S.save(p.parent, p.stem, {a: code[:, b] for a, b in M.SPLIT.items()}, {a: M.IDS[b] for a, b in M.SPLIT.items()}, {"made": "up"})
        for i in range(18):
            (adni / f"stage371/parts/bias_{k}_side_{i}.npz").unlink(missing_ok=True)
    B.table = M.table
    with multiprocessing.get_context("fork").Pool(8) as pool:
        pool.map(one, [(k, i, adni) for k in ("Se", "Qe") for i in range(18)], chunksize=1)
    with np.load(adni / "stage384/local/people.npz") as d:
        y = d["y"]
    o = adni / "stage418d/local"
    o.mkdir(parents=True)
    np.savez(o / "own.npz", own=y - y.mean(1, keepdims=True), size=y[:, :10], structures=np.array([f"s{i}" for i in range(10)]))
    print("WORLD DONE")
