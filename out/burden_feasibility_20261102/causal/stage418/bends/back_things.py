"""bends/RULES.md, part N.   python back_things.py OUT A JOBS      Group numbers only; saved codes only."""
import json
import sys
from pathlib import Path

import bend418 as B
import numpy as np

SEEDS = (42, 1, 2)
SMALL = "stage415/exports/adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
OWN = "stage420/exports/adni_n4_96_codebatch_predict0_own256w4_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
REGION = "stage330/exports/adni_n4_192_F16_g{:02d}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{}_step20000.npz"


def one(x, y):
    import thrown3_bends as T
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return np.mean([B.r2(y, q) for q in T.halves(x, y)], 0)


def main(out, A, jobs):
    import adni_bends as P
    import first_bends as F
    import read384 as Q
    from joblib import Parallel, delayed

    A, out = Path(A), Path(out)
    ids = tuple(np.load(A / "stage384/ids.npy").astype(str)[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552)))
    code = {}
    for s in SEEDS:
        code["usual contrastive", s] = Q.code_file(A / "stage333/exports" / (P.HEAD.format("", "aeenc", s) + "_step20000.npz"), ids)[0]
        stage, tag, loss, step = P.KIND["contrastive + task"]
        code["contrastive + task", s] = Q.code_file(A / stage / "exports" / (P.HEAD.format(tag, loss, s) + f"_step{step:05d}.npz"), ids)[0]
        code["small matches", s] = Q.code_file(A / SMALL.format(s), ids)[0]
        code["small matches within one scan", s] = Q.code_file(A / OWN.format(s), ids)[0]
        code["16 region networks, 1 mm", s] = np.concatenate([Q.code_file(A / REGION.format(g, s), ids)[0] for g in range(16)], 2)
    wide = {k: np.concatenate(list(x), 1)[1121:].astype(np.float64) for k, x in code.items()}
    if any(x.shape != (431, 1024) or not np.isfinite(x).all() for x in wide.values()):
        raise SystemExit("A CHECK FAILS: codes " + str({k: x.shape for k, x in wide.items()}))
    wide["shuffled", 0] = wide["small matches", 42][np.random.default_rng(0).permutation(431)]
    r, _, _, side, _ = F.sides(A)
    value = np.mean([(x - x[:1121].mean(0)) / x[:1121].std(0) for x in side], 0)
    value = (value / value[:1121].std(0))[1121:]
    got = dict(zip(wide, Parallel(n_jobs=jobs)(delayed(one)(x, value) for x in wide.values())))
    if got["shuffled", 0].mean() > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    box = lambda h: np.array([h[(r >= low) & (r < high)].mean() for low, high in F.BINS])
    saved = json.loads((out / "level.json").read_text())
    for n in ("usual contrastive", "contrastive + task"):
        if np.abs(np.mean([box(got[n, s]) for s in SEEDS], 0) - saved[f"main reader | {n}"]["bins"]).max() > 1e-6:
            raise SystemExit("A CHECK FAILS: other numbers than in F")
    show = lambda x, sign="": " | ".join(f"{e:{sign}.3f}" for e in x)
    lines = ["mean R2 by agreement: above .8 | .6 to .8 | .4 to .6 | .2 to .4 | below .2"]
    for n in ("usual contrastive", "contrastive + task", "small matches", "small matches within one scan", "16 region networks, 1 mm"):
        lines.append(f"{n}: " + show(np.mean([box(got[n, s]) for s in SEEDS], 0)) + "; copies " + "; ".join(show(box(got[n, s])) for s in SEEDS))
    lines.append("1 mm contrastive, whole brain, six copies (part F): " + show(saved["main reader | 1 mm contrastive"]["bins"]))
    for word, n in (("n1", "small matches"), ("n2", "16 region networks, 1 mm")):
        d = np.array([box(got[n, s]) - box(got["usual contrastive", s]) for s in SEEDS])
        lines.append(f"{word} {'HOLDS' if d[:, 2].min() >= .08 and d[:, 3].min() >= .05 else 'FAILS'}: {n} minus usual, " + "; ".join(show(x, "+") for x in d))
    d = np.array([box(got["small matches within one scan", s]) - box(got["usual contrastive", s]) for s in SEEDS])
    lines.append("described: small matches within one scan minus usual, " + "; ".join(show(x, "+") for x in d))
    d = np.array([box(got["small matches", s]) - box(got["small matches within one scan", s]) for s in SEEDS])
    lines.append("described: small matches minus those within one scan, " + "; ".join(show(x, "+") for x in d))
    (out / "things.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS N DONE", flush=True)


if __name__ == "__main__":
    import back_things
    back_things.main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
