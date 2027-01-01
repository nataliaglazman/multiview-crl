"""bends/RULES.md, addition to F.   python fine_bends.py OUT A JOBS"""
import json
import sys
from pathlib import Path

import bend418 as B
import first_bends as F
import numpy as np
import thrown3_bends as T


def one(x, t):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return np.mean([B.r2(t, q) for q in T.halves(x, t)], 0)


def main(out, A, jobs):
    import adni_bends as P
    import read384 as Q
    from joblib import Parallel, delayed

    A, out = Path(A), Path(out)
    ids = tuple(np.load(A / "stage384/ids.npy").astype(str)[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552)))
    code = {}
    for name, kind in (("512 fine-detail numbers (256 a scan type)", "local"), ("512 plain patterns (256 a scan type)", "plain")):
        with np.load(A / f"stage418p/targets_{kind}.npz") as d:
            code[name] = np.concatenate([d["train"], d["rest"]]).astype(np.float64)
    stage, tag, loss, step = P.KIND["usual contrastive"]
    for s in (42, 1, 2):
        code[f"usual contrastive {s}"] = np.concatenate(list(Q.code_file(A / stage / "exports" / (P.HEAD.format(tag, loss, s) + f"_step{step:05d}.npz"), ids)[0]), 1).astype(np.float64)
    r, ten, bend, side, loud = F.sides(A)
    value = np.mean([(x - x[:1121].mean(0)) / x[:1121].std(0) for x in side], 0)
    value = value / value[:1121].std(0)
    plain = code["512 plain patterns (256 a scan type)"]
    same = [abs(np.corrcoef(plain[1121:, v * 256 + k], loud[v][1121:, k])[0, 1]) for v in range(2) for k in range(3)]
    if min(same) < .999 or any(x.shape[0] != 1552 or not np.isfinite(x).all() for x in code.values()):
        raise SystemExit(f"A CHECK FAILS: other people or another order, {min(same)}")
    got = dict(zip(code, Parallel(n_jobs=jobs)(delayed(one)(x[1121:], value[1121:]) for x in code.values())))
    box = lambda h: [float(h[(r >= low) & (r < high)].mean()) for low, high in F.BINS]
    mine, was = np.mean([box(got[f"usual contrastive {s}"]) for s in (42, 1, 2)], 0), json.loads((out / "level.json").read_text())["main reader | usual contrastive"]["bins"]
    if np.abs(mine - was).max() > 1e-6:
        raise SystemExit(f"A CHECK FAILS: other numbers than in F, {np.abs(mine - was).max()}")
    lines = ["main reader, mean R2 by agreement: above .8 | .6 to .8 | .4 to .6 | .2 to .4 | below .2"] + [f"  {n}: " + " | ".join(f"{x:.3f}" for x in box(h)) for n, h in got.items()]
    (out / "fine.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS FINE DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
