"""Stage 439, numbers for the figure (described only; asked for after the results were seen).
  python detail439.py run      movement, T1: with one direction out (found in the other half of the people, so everybody is read with a direction found without them; five splits): single people's change, wrongly different measures
  python detail439.py print    everything, group numbers only
"""
import json
import sys

import numpy as np

import score439 as S

KINDS = ("contrastive", "tunedcon", "tuned", "CF", "AF", "AP", "CS", "untrained")


def one(kind, seed):
    from scipy.stats import ttest_ind

    p, rows, c = S.codes_of(kind, seed, layer=False)
    y, held, b = p["y"].astype(float), p["held"], S.index(rows, "t1")
    who = sorted(k[1] for k in b if k[2] == "headmotion2" and ("B", k[1], "standard", "1") in b)
    x = c["adni", "t1"][0]
    sd, n = x[~held].std(0) + 1e-9, len(who)
    x, pub = x / sd, c["public", "t1"][0] / sd
    still, moved = (pub[[b["B", s, k, "1"] for s in who]] for k in ("standard", "headmotion2"))
    out = {}
    for k in (0, 1):
        F, spread, rms, wrong, r2 = [], [], [], [], []
        for split in range(5):
            o, q = np.random.default_rng([439, split]).permutation(n), np.zeros((2, n, 253))
            for find, use in ((o[::2], o[1::2]), (o[1::2], o[::2])):
                v = np.linalg.svd(moved[find] - still[find], full_matrices=False)[2][:k]
                off = lambda z: z - (z @ v.T) @ v
                got, score, _ = S.read(off(x), y, held, off(np.vstack([still[use], moved[use]])))
                q[0, use], q[1, use] = got[: len(use)], got[len(use):]
                r2.append(score.mean())
            d = q[1] - q[0]
            F.append(S.fake([(np.arange(n), d)], np.ones((1, n)))[0]), spread.append(d.std(0).mean()), rms.append(np.sqrt((d**2).mean()))
            for m in range(40):
                g = np.random.default_rng([443, split, m]).permutation(n)
                wrong.append(int((ttest_ind(q[0, g[: n // 2]], q[1, g[n // 2:]], equal_var=False).pvalue < 0.05).sum()))
        out[k] = dict(F=float(np.mean(F)), spread=float(np.mean(spread)), rms=float(np.mean(rms)), wrong=wrong, r2=float(np.mean(r2)))
    return kind, seed, out


def run():
    from joblib import Parallel, delayed

    import detail439 as me

    got = Parallel(n_jobs=5)(delayed(me.one)(k, s) for k, s in S.ALL if k in KINDS)
    (S.R / "detail.json").write_text(json.dumps([[k, s, o] for k, s, o in got]))
    print("RUN", len(got))


NAME = {"contrastive": "333", "tunedcon": "404 D", "tuned": "353", "plain": "344", "draws": "432", "moderate": "266 moderate", "strong": "266 strong", "twin": "266 twin", "untrained": "untrained", "CF": "CF", "AF": "AF", "AP": "AP", "CS": "CS"}


def show():
    z = {(k, s): np.load(S.R / f"scores/{k}_{s}.npz") for k, s in S.ALL if k in NAME}
    seeds = lambda k: [s for q, s in z if q == k]
    F = {}
    for layer in ("code", "eight"):
        for t, s, pairs in (("movement", "B", S.movement), ("scanner", "A", S.scanners)):
            for (k, seed), a in z.items():
                who, d = pairs(a[f"keys{s}"], a[f"{layer}_{s}"][:, :253])
                F[layer, t, k, seed] = float(S.fake(d, np.ones((1, len(who))))[0])
    print("A. test,network,copy,fake")
    for t in ("movement", "scanner"):
        for k in NAME:
            for s in seeds(k):
                print(f"{t},{NAME[k]},{s},{F['code', t, k, s]:.4f}")
    print("H. 8 mm layer: test,network,copy,fake")
    for t in ("movement", "scanner"):
        for k in ("tunedcon", "CF", "tuned", "AF"):
            print(f"{t},{NAME[k]}," + ",".join(f"{s}:{F['eight', t, k, s]:.4f}" for s in seeds(k)), f"mean {np.mean([F['eight', t, k, s] for s in seeds(k)]):.4f}")
    odd = set(json.loads((S.R / "odd.json").read_text()))
    print("F. without the flagged scans:", len(odd))
    G = {}
    for t, s, pairs in (("movement", "B", S.movement), ("scanner", "A", S.scanners)):
        for (k, seed), a in z.items():
            parts = [x.split("|") for x in a[f"keys{s}"]]
            keep = [i for i, x in enumerate(parts) if not any("_".join(x + [v]) in odd for v in (("t1",) if s == "B" else S.VIEWS))]
            who, d = pairs(a[f"keys{s}"][keep], a[f"code_{s}"][keep][:, :253])
            G[t, k, seed] = float(S.fake(d, np.ones((1, len(who))))[0]) if d else np.nan
        print(f"  {t}: {len(who)} people left, {len(d)} pairs of conditions with at least 8 people")
    mean = lambda t, ks: np.array([np.mean([G[t, k, s] for k in ks]) for s in (42, 1, 2)])
    for name, t, a, b, line in (("rule 1", "movement", ["contrastive"], ["tuned"], .75), ("rule 2 against the twin", "scanner", ["moderate", "strong"], ["twin"], .67), ("rule 2 against 353", "scanner", ["moderate", "strong"], ["tuned"], .67), ("Q1", "movement", ["CF"], ["tunedcon"], .67),
                                ("Q2", "scanner", ["CF"], ["tunedcon"], .67), ("Q3", "movement", ["CF"], ["AF"], .75), ("Q4", "scanner", ["CF"], ["AF"], .75)):
        x, y = mean(t, a), mean(t, b)
        print(f"  {name}: F {x.mean():.4f} against {y.mean():.4f}, ratio {x.mean() / y.mean():.4f} (line {line}), copies lower {(x < y).sum()} of 3")
    v = json.loads((S.R / "verdict.json").read_text())["asked"]
    print("B. rules")
    for q in ("439.1", "439.2 twin", "439.2 tuned", "442.1", "442.2", "442.3", "442.4"):
        a = v[q]
        print(f"  {q}: F {a['F'][0]:.4f} against {a['F'][1]:.4f}, ratio {a['ratio']:.4f}, difference {a['difference'][0]:+.4f} [{a['difference'][1]:+.4f}, {a['difference'][2]:+.4f}], copies {a['copies'][0]} of {a['copies'][1]}, ADNI R2 {a['R2'][0]:.4f} against {a['R2'][1]:.4f}")
    print("C. cleaning: directions", S.KS)
    for k in S.CLEAN:
        c = [np.load(S.R / f"clean/{k}_{s}.npz") for s in S.SEEDS]
        for t, s in (("movement", "B"), ("scanner", "A")):
            print(f"  {t},{NAME[k]}: F " + " ".join(f"{x:.3f}" for x in np.mean([a[f'{s}_F'].mean((0, 1)) for a in c], 0)) + "; R2 " + " ".join(f"{x:.3f}" for x in np.mean([a[f'{s}_r2'].mean((0, 1)) for a in c], 0)))
    print("D, E. movement: directions out; F; measures wrongly different, mean (5% to 95% of the draws, lowest to highest); spread of single people's change; its root mean square; ADNI R2")
    got = json.loads((S.R / "detail.json").read_text())
    for k in KINDS:
        for n in "01":
            o = [r[2][n] for r in got if r[0] == k]
            w = np.concatenate([a["wrong"] for a in o])
            print(f"  {NAME[k]}, {n} out: F {np.mean([a['F'] for a in o]):.3f}; {w.mean():.0f} ({np.percentile(w, 5):.0f} to {np.percentile(w, 95):.0f}, {w.min()} to {w.max()}); {np.mean([a['spread'] for a in o]):.3f}; {np.mean([a['rms'] for a in o]):.3f}; {np.mean([a['r2'] for a in o]):.3f}")


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else show()
