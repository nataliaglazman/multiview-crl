"""Stage 400's rehearsal of the CPU job on stage 384's 430 made-up people (world384r.py). No real data.
   python world400r.py make CHECKOUT       adni/stage400 as the GPU job leaves it; the trained networks' averages hold signals their last layer lacks
   python world400r.py driver SCRIPT ARGS  SCRIPT run as the job runs it, with the made-up tables"""
import json
import sys
from pathlib import Path

import both304 as B
import core281 as C
import numpy as np
import world384r as M

N = M.N


def table(name, ids, a):
    if name == "own":
        y = M.Y[M.ROWS]
        return M.TABLE, M.ROWS, y - y.mean(1, keepdims=True), None, C.BOOT_SEED_FS
    return M.table(name, ids, a)


def make(root):
    out, r = Path(root) / "out/burden_feasibility_20261102/adni/stage400", np.random.default_rng(4)
    for d in ("avg", "layers", "logs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    np.save(out / "ids.npy", M.IDS)
    count = [30, 28, 33, 24, 27, 24, 27, 26, 27, 27, 27, 29, 26, 28, 26, 25]
    region = np.repeat(np.arange(16), count)
    largest = np.zeros(434, bool)
    largest[np.sort(r.choice(434, 256, replace=False))] = True
    np.savez(out / "pieces.npz", pieces=np.column_stack([region, np.arange(434), np.full(434, 600)]), largest=largest)
    made = lambda s, w, noise: np.stack([s @ r.standard_normal((s.shape[1], w)) / s.shape[1] ** 0.5 + noise * r.standard_normal((N, w)) for _ in range(2)]).astype(np.float32)
    both = np.hstack([M.Z, M.E])
    for run, s in {"c0": both, "c1": both, "c2": both, "a": M.Z, "u0": M.Z[:, :6], "u1": M.Z[:, :6], "u2": M.Z[:, :6]}.items():
        for g in range(16):
            x = {f"p{e}": made(s, count[g] * ch, 3.0).reshape(2, N, count[g], ch) for e, ch in ((4, 32), (8, 64))}
            x["p4"][:, :, 0, :5] = 0.25  # no brain there in anybody
            np.savez(out / f"avg/{run}_g{g:02d}.npz", **x, gap=0.0, step=1)
            if run in ("u1", "u2"):
                np.savez(out / f"layers/{run}_g{g:02d}.npz", x=made(M.Z[:, :3], 300, 2.0))
    (out / "logs/export.log").write_text("EXPORT COMPLETE\n")
    (out / "report.json").write_text(json.dumps({"made": "up"}))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        B.table = table
        sys.argv = sys.argv[2:]
        import read400

        read400.main()
