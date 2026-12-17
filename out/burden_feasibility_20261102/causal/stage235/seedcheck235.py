"""Stage 235 (NOTES.md): how far the honest residuals' inner split moves a corrected read. Synthetic only: sim235's
world and representations at n = 1,019; each world read with the corrected design twice, the honest residuals' inner
KFold seeded 235 (the job's) and 236; reports each pair's gain under both seeds and their difference.

    python seedcheck235.py OUT.json [--runs 6] [--jobs 6] [--seed 237000] [--group MTL]
    python seedcheck235.py summary OUT.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import core235 as K
import sim235 as M

SEEDS = (235, 236)
PAIRS = (("A", "A2"), ("A", "C"), ("A", "F"))


def one(seed, g, setting="base"):
    p = M.SETTINGS[setting]
    rng = np.random.default_rng(seed)
    z, own, s, groups = M.world(rng, p)
    zs = z[:M.N]
    splits = K.outer_splits(M.N)
    ms = list(range(len(groups[g])))
    others = [k for k in range(z.shape[1]) if k not in groups[g]]
    u = K.base_oof(zs[:, others], zs[:, groups[g]], splits)
    t, w = K.standardized_cols(u), u.var(0)
    reps = M.representations(rng, z, own, s, groups, g, p)
    reads = {}
    for hs in SEEDS:
        h = K.honest_targets(zs[:, others], zs[:, groups[g]], splits, seed=hs)
        reads[str(hs)] = {name: K.group_read(t, K.corrected_reads(f, h, u, splits)[0], ms, w) for name, f in reps.items()}
    return {"seed": seed, "group": g, "reads": reads}


def summary(path):
    runs = json.loads(Path(path).read_text())["runs"]
    lines = [f"{len(runs)} worlds ({', '.join(sorted({r['group'] for r in runs}))}); the corrected design with the "
             f"honest split seeded {SEEDS[0]} and {SEEDS[1]}"]
    for name in M.REPS:
        d = np.array([r["reads"][str(SEEDS[1])][name] - r["reads"][str(SEEDS[0])][name] for r in runs])
        lines.append(f"   read {name:3s}: seed {SEEDS[1]} minus seed {SEEDS[0]}: mean {d.mean():+.4f}, sd {d.std():.4f}, "
                     f"largest {np.abs(d).max():.4f}")
    for a, b in PAIRS:
        d = np.array([(r["reads"][str(SEEDS[1])][a] - r["reads"][str(SEEDS[1])][b])
                      - (r["reads"][str(SEEDS[0])][a] - r["reads"][str(SEEDS[0])][b]) for r in runs])
        lines.append(f"   gain {a}-{b}: seed {SEEDS[1]} minus seed {SEEDS[0]}: mean {d.mean():+.4f}, sd {d.std():.4f}, "
                     f"largest {np.abs(d).max():.4f}")
    text = "\n".join(lines)
    print(text)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "summary":
        return summary(argv[1])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--runs", type=int, default=6)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--seed", type=int, default=237000)
    p.add_argument("--group", default="MTL")
    a = p.parse_args(argv)
    from joblib import Parallel, delayed

    res = Parallel(n_jobs=a.jobs, backend="loky")(delayed(one)(a.seed + i, a.group) for i in range(a.runs))
    Path(a.out).write_text(json.dumps({"runs": res}, indent=1) + "\n")
    return summary(a.out)


if __name__ == "__main__":
    sys.exit(main())
