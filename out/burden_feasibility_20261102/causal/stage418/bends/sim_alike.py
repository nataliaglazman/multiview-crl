"""bends/RULES.md, part H.   py26.sh sim_alike.py JOBS SEED...      Simulated people, saved codes, no graphics card."""
import json
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C, D = S.parents[1], S.parents[2]
sys.path[:0] = [str(S), str(C / "stage277"), str(C / "stage413"), str(D.parents[1])]
import bend418 as B  # noqa: E402

STEPS = (2000, 8000, 20000)
FILE = {"look-alikes": "stage413/codes/alikeA_512_{}_course.npz", "random": "stage413/codes/new_512_{}_course.npz"}


def one(x, ys):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return [B.r2(y, B.folds(x, y)) for y in ys]


def main(jobs, seeds):
    import causal_bundle
    import wide413
    from data.cluster_batches import nearest_neighbours
    from joblib import Parallel, delayed

    names, truth = wide413.truth()
    i, bank, own = names.index("spot"), D / "bank_causal_nofield_fixedpos_s302a", {}
    for s in ("train", "test"):
        z = np.load(bank / f"{s}_zc.npy").astype(np.float64)
        own[s] = np.insert(np.asarray(causal_bundle.own_noise(z, str(bank), [0, 1, 2, 5, 6, 7, 8]), float), 3, z[:, 3], 1)
    if np.abs(own["test"] - truth).max() > 1e-4 or i != 3:
        raise SystemExit("A CHECK FAILS: other own parts")
    rest = [j for j in range(8) if j != i]
    a, b, p, q = B.targets(own["train"][:, rest], own["test"][:, rest])
    style = np.load(S.parent / "m26/styles.npz")["style"]
    keys, todo, close, js = [], [], {}, {}
    for s in seeds:
        for side, f in FILE.items():
            with np.load(C / f.format(s)) as h:
                for t in STEPS:
                    for v in range(2):
                        x = h[f"test_{t}"][v]
                        if x.shape != (1000, 512) or not np.isfinite(x).all():
                            raise SystemExit("A CHECK FAILS: codes")
                        keys.append((side, s, t, v)), todo.append((x, [b, q, own["test"][:, [i]], style[:, v]]))
                    if side == "look-alikes":
                        rows = np.c_[np.arange(2000), nearest_neighbours(np.concatenate(list(h[f"train_{t}"]), 1), 31)]
                        random = np.stack([np.random.default_rng(k).choice(2000, 32, False) for k in range(2000)])
                        close[s, t] = [[(y[w].var(1, ddof=1).mean(0) / y.var(0, ddof=1)) for y in (own["train"], p)] for w in (rows, random)]
    keys.append("shuffled"), todo.append((todo[0][0][np.random.default_rng(0).permutation(1000)], todo[0][1]))
    got = dict(zip(keys, Parallel(n_jobs=jobs)(delayed(one)(*t) for t in todo)))
    if got["shuffled"][1].mean() > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    mean = lambda side, s, t, k: float(np.mean([got[side, s, t, v][k].mean() for v in range(2)]))
    lines, h1, h2 = [], [], []
    for s in seeds:
        for t in STEPS:
            m = {side: [mean(side, s, t, k) for k in range(4)] for side in FILE}
            js[f"seed {s}, step {t}"] = m
            lines.append(f"seed {s}, step {t:>6,}: " + " | ".join(f"{side}: factors {x[0]:.3f} bends {x[1]:+.3f} spot {x[2]:+.3f} own style {x[3]:.3f}" for side, x in m.items()))
            (o, e), (_, r) = close[s, t]
            lines.append(f"    spread in a batch of look-alikes (random people {r.mean():.2f}): " + ", ".join(f"{n} {x:.2f}" for n, x in zip(names, o)) + f"; bends {e.mean():.2f}")
        h1.append(m["look-alikes"][1] - m["random"][1]), h2.append(m["look-alikes"][0] - m["random"][0])
    lines.append(f"(h1) {'HOLDS' if max(h1) <= -.05 else 'FAILS'} for seeds {seeds}: bends " + ", ".join(f"{x:+.3f}" for x in h1))
    lines.append(f"(h2) {'HOLDS' if min(h2) >= -.05 else 'FAILS'}: factors " + ", ".join(f"{x:+.3f}" for x in h2))
    n = "".join(map(str, seeds))
    (S / f"sim_alike_{n}.json").write_text(json.dumps(js, indent=1))
    (S / f"sim_alike_{n}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS H DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), [int(s) for s in sys.argv[2:]])
