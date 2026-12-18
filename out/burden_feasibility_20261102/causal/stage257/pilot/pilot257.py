"""Stage 257's pilot, before its rules (17 Dec; made-up data only): what does a wider gamma grid cost or buy, and how often
do the re-read rules fire when nothing differs?

World: stage 252's (sim235.world "base", n = 1,019, its honest targets), MTL and DGM. Per run and group: bar, twin, net_0
(64 features that hold the same), net_5 and net_8 (see the own latents better), three 32-feature codes that hold the same.
Every representation is read by O (core235) and N7 (gammas up to .3); one candidate box each. A first trial of 14 runs
(runs_trial, trial.txt) also read N4 (stage 254's grid: equal to N7 within .0015 here) and gave the 32-feature codes the
same noise per feature as the 64, so they truly held less; since then total signal to noise is equal at any width.
    python pilot257.py run OUT_DIR RUNS JOBS | summary OUT_DIR | curved (a steep, curved world: where does gamma land?)"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / s) for s in ("stage254", "stage252", "stage235", "stage212", "stage156")]
import core235 as K  # noqa: E402
import core254 as C  # noqa: E402
import noise252 as NZ  # noqa: E402
import sim235 as S  # noqa: E402

N7 = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)
REPS = {"bar": (1.6, 64), "twin": (1.6, 64), "net_0": (1.6, 64), "net_5": (1.31, 64),
        "code_1": (1.6, 32), "code_2": (1.6, 32), "code_3": (1.6, 32)}


def seen(rng, lat, sh, noise, k):
    def part(x, s):
        x = x + s * rng.standard_normal(x.shape)
        return (x - x.mean(0)) / x.std(0) @ rng.standard_normal((x.shape[1], k))

    f = part(lat, noise) + part(sh, NZ.P["seen_shared"]) + NZ.P["feat_noise"] * np.sqrt(k / 64) * rng.standard_normal((len(lat), k))  # equal total signal to noise at any k
    return f * np.arange(1, k + 1) ** -0.5  # components come in falling order


def n_read(f, honest, u, splits, gammas):
    cen = [h.mean(0) for h in honest]
    o = C.read_chain(f, None, {}, [h - c for h, c in zip(honest, cen)], splits, gammas=gammas)["B"]
    p = o["pred"].copy()
    for (_, te), c in zip(splits, cen):
        p[te] += c
    return (p - u.mean(0)) / u.std(0), [q[:3] for row in o["picks"] for q in row]


def one(seed, folder):
    path = Path(folder) / f"run{seed}.json"
    if path.exists():
        return
    rng = np.random.default_rng([257, seed])
    z, own, shared, groups = S.world(rng, NZ.P, n=NZ.N)
    splits, out = K.outer_splits(NZ.N), {}
    for g in NZ.GROUPS:
        u, t, w, honest = NZ.targets_of(z, groups, g, splits)
        ms, pred, picks = list(range(u.shape[1])), {}, {}
        for r, (noise, k) in REPS.items():
            f = seen(rng, own[g], shared, noise, k)
            pred[("O", r)] = K.corrected_reads(f, honest, u, splits)[0]
            pred[("N7", r)], picks[r] = n_read(f, honest, u, splits, N7)
        d = {"reads": {f"{a} {r}": C.group_read(t, p, ms, w) for (a, r), p in pred.items()}, "picks": picks, "pairs": {}}
        for a in ("O", "N7"):
            for x in REPS:
                for y in ("bar", "twin"):
                    if x not in ("bar", "twin"):
                        d["pairs"][f"{a} {x}-{y}"] = C.paired(t, pred[(a, x)], pred[(a, y)], ms, w, 257, 1000)
        out[g] = d
    path.write_text(json.dumps(out))


def summary(folder):
    runs = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("run*.json"))]
    print(f"{len(runs)} runs, n = {NZ.N}")
    for g in NZ.GROUPS:
        print(g, "mean reads:", ", ".join(f"{k} {np.mean([r[g]['reads'][k] for r in runs]):.3f}" for k in runs[0][g]["reads"]))
        d = lambda a, b, r: np.array([x[g]["reads"][f"{a} {r}"] - x[g]["reads"][f"{b} {r}"] for x in runs])  # noqa: E731
        for r in ("bar", "code_1"):
            o = "N4" if f"N4 {r}" in runs[0][g]["reads"] else "O"
            print(f"   {r}: N7 - {o} mean {d('N7', o, r).mean():+.4f} SD {d('N7', o, r).std():.4f}, largest loss {d('N7', o, r).min():+.4f}")
        for a in ("O", "N7"):
            for x in ("net_0", "code_1"):
                v = np.array([r[g]["pairs"][f"{a} {x}-bar"] for r in runs])
                print(f"   {a} {x} - bar: mean {v[:, 0].mean():+.4f}, SD {v[:, 0].std():.4f}, interval width {(v[:, 2] - v[:, 1]).mean():.3f}")
    for a in ("O", "N7"):
        ok = lambda v, m: v[0] >= m - 1e-12 and v[1] > 0  # noqa: E731
        bad = lambda v, m: v[0] <= -m and v[2] < 0  # noqa: E731
        for m in (.02, .03, .05):
            P = lambda x: np.array([[ok(r[g]["pairs"][f"{a} {x}-bar"], m) and ok(r[g]["pairs"][f"{a} {x}-twin"], m) for g in NZ.GROUPS] for r in runs])  # noqa: E731
            seeds = np.array([[sum(f(r[g]["pairs"][f"{a} code_{i}-bar"], m) for i in (1, 2, 3)) >= 2 for g in NZ.GROUPS for f in (ok, bad)] for r in runs])
            print(f"{a} m {m}: null network passes bar and twin {P('net_0').mean():.3f}; truly better passes "
                  + ", ".join(f"{x} (+{np.mean([r[g]['reads'][f'{a} {x}'] - r[g]['reads'][f'{a} bar'] for r in runs for g in NZ.GROUPS]):.3f}) {P(x).mean():.2f}" for x in ("net_5", "net_8") if x in REPS)
                  + f"; codes that hold the same called above {seeds[:, ::2].mean():.3f}, below {seeds[:, 1::2].mean():.3f}")
    for k in ("bar", "code_1"):
        q = [p for r in runs for g in NZ.GROUPS for p in r[g]["picks"][k]]
        print(k, "N7 gammas:", {g: round(float(np.mean([p[1] == g for p in q])), 3) for g in N7}, "alpha 100:", round(float(np.mean([p[2] == 100 for p in q])), 3),
              "kept:", round(float(np.mean([p[0] == "kept" for p in q])), 2))


def curved():
    """Two to four strong curved directions under a steep spectrum, at ADNI's level of reads."""
    from joblib import Parallel, delayed

    def rep(seed, k, steep):
        rng = np.random.default_rng([2570, seed, k])
        n = 1014
        splits = K.outer_splits(n)
        lat = rng.standard_normal((n, 4))
        f = np.hstack([lat + 0.3 * rng.standard_normal((n, 4)), rng.standard_normal((n, k - 4))]) * np.arange(1, k + 1) ** -steep
        y = np.column_stack([np.sin(1.5 * lat[:, 0]) + lat[:, 1] * lat[:, 2], np.cos(2 * lat[:, 1]) + 0.5 * lat[:, 3], lat[:, 0] + 0.5 * lat[:, 1]])
        y = y / y.std(0) * 0.5 + rng.standard_normal((n, 3))
        u = K.standardized_cols(y)
        h = [u[tr] for tr, _ in splits]
        a, b = n_read(f, h, u, splits, C.GAMMAS), n_read(f, h, u, splits, N7)
        po, _ = K.corrected_reads(f, h, u, splits)
        r2 = lambda p: (1 - ((u - p) ** 2).mean(0)).tolist()  # noqa: E731
        return k, steep, r2(po), r2(a[0]), r2(b[0]), [q[1] for q in b[1]], [q[1] for q in a[1]]

    res = Parallel(n_jobs=12)(delayed(rep)(s, k, st) for k in (64, 32) for st in (0.5, 1.0) for s in range(6))
    for k in (64, 32):
        for st in (0.5, 1.0):
            x = [r for r in res if r[:2] == (k, st)]
            m = [np.mean([r[i] for r in x], 0).round(3).tolist() for i in (2, 3, 4)]
            top4 = np.mean([g == 1e-2 for r in x for g in r[6]])
            g7 = {g: round(float(np.mean([q == g for r in x for q in r[5]])), 2) for g in N7}
            print(f"{k} features, spectrum i^-{st}: O {m[0]}, N4 {m[1]} (largest gamma in {top4:.0%}), N7 {m[2]}; N7 gammas {g7}", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "run":
        from joblib import Parallel, delayed

        Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
        Parallel(n_jobs=int(sys.argv[4]))(delayed(one)(s, sys.argv[2]) for s in range(int(sys.argv[3])))
        summary(sys.argv[2])
    elif sys.argv[1] == "summary":
        summary(sys.argv[2])
    else:
        curved()
    print(f"{time.time() - t0:.0f} s")
