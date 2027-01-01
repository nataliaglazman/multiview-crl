"""Stage 439, described only, asked for after the results were seen: F with the shift divided by the spread of the FreeSurfer measure itself (272 test people), the same for every network.   python units439.py run|print"""
import json
import sys

import numpy as np

import score439 as S

KINDS = ("contrastive", "tunedcon", "tuned", "CF", "AF", "moderate", "strong", "twin")


def one(kind, seed):
    p, rows, c = S.codes_of(kind, seed, layer=False)
    y, held, out = p["y"].astype(float), p["held"], []
    t, f = (c["adni", v][0] for v in S.VIEWS)
    for x in (t, np.hstack([t, f])):
        a = S.reader(x, y, held, x[:2])[0]
        out.append((a.std(0) / y[held].std(0)).tolist())
    return kind, seed, out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        from joblib import Parallel, delayed

        import units439 as me

        (S.R / "units.json").write_text(json.dumps(Parallel(n_jobs=4)(delayed(me.one)(k, s) for k in KINDS for s in S.SEEDS)))
    got, F = {(k, s): o for k, s, o in json.loads((S.R / "units.json").read_text())}, {}
    for n, (t, s, pairs) in enumerate((("movement", "B", S.movement), ("scanner", "A", S.scanners))):
        for (k, seed), o in got.items():
            z = np.load(S.R / f"scores/{k}_{seed}.npz")
            who, d = pairs(z[f"keys{s}"], z[f"code_{s}"][:, :253] * np.array(o[n]))
            F[t, k, seed] = S.fake(d, S.weights(len(who)))
        for k in KINDS:
            x = [F[t, k, q][0] for q in S.SEEDS]
            print(f"{t},{k}: copies " + " ".join(f"{v:.4f}" for v in x) + f", mean {np.mean(x):.4f}; spread of readings over spread of measures {np.mean([np.mean(got[k, q][n]) for q in S.SEEDS]):.3f}")
    m = lambda t, ks: np.array([np.mean([F[t, k, s] for k in ks], 0) for s in S.SEEDS])
    for name, t, a, b, line, level in (("rule 1", "movement", ["contrastive"], ["tuned"], .75, 97.5), ("rule 2, twin", "scanner", ["moderate", "strong"], ["twin"], .67, 97.5), ("rule 2, 353", "scanner", ["moderate", "strong"], ["tuned"], .67, 97.5), ("Q1", "movement", ["CF"], ["tunedcon"], .67, 98.75), ("Q2", "scanner", ["CF"], ["tunedcon"], .67, 98.75),
                                       ("Q3", "movement", ["CF"], ["AF"], .75, 98.75), ("Q4", "scanner", ["CF"], ["AF"], .75, 98.75), ("404 D against 353", "movement", ["tunedcon"], ["tuned"], 0, 95), ("404 D against 353", "scanner", ["tunedcon"], ["tuned"], 0, 95), ("333 against 353", "scanner", ["contrastive"], ["tuned"], 0, 95)):
        x, y = m(t, a), m(t, b)
        d = x.mean(0) - y.mean(0)
        lo, hi = np.percentile(d[1:], [(100 - level) / 2, 50 + level / 2])
        print(f"{name}, {t}: {x.mean(0)[0]:.4f} against {y.mean(0)[0]:.4f}, ratio {x.mean(0)[0] / y.mean(0)[0]:.3f} (line {line}), difference {d[0]:+.4f} [{lo:+.4f}, {hi:+.4f}] ({level}%), lower in {(x[:, 0] < y[:, 0]).sum()} of 3")
