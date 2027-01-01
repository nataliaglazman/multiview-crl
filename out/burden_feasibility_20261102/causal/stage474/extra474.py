"""Stage 474, looked at AFTER the results, described only.
1. The agreement as it is quoted for the paper (T1's code guesses FLAIR's, line fitted on the 710 training people) after the step.
2. What the step takes out: the reading of the left-over part (code minus stepped code), and of both parts beside each other.
  python extra474.py [jobs]"""
import json
import sys

import numpy as np

import align474 as M

TRIPS = (0, .25, .5, 1)


def one(kind, seed):
    import read420 as A

    import bias304 as F
    import look471 as L

    p = L.people()
    w, m, train, new = F.weights(int(p.held.sum()), p.seed), A.scaled(p), np.flatnonzero(~p.held), np.flatnonzero(p.held)
    z = [M.scaled(c, train) for c in np.load(M.O / f"local/{kind}_{seed}.npz")["clean"]]
    steps = [M.Step(z, train, np.intersect1d(new, fit)) for fit, _ in p.folds]
    out = {}
    for t in TRIPS:
        miss = spread = 0.
        made = [z] * 5 if t == 0 else [s.change("trip", t) for s in steps]
        for (fit, o), c in zip(p.folds, made):
            b = np.intersect1d(new, o)
            x, y = (M.scaled(i, train) for i in c)
            g = M.guess(x, y, train, b)
            miss, spread = miss + ((y[b] - g) ** 2).sum(), spread + ((y[b] - y[new].mean(0)) ** 2).sum()
        out[f"quoted|{t}"] = float(1 - miss / spread)
        if t:
            rest = [[a - b for a, b in zip(z, c)] for c in made]
            k = [sum(np.stack([M.gram(c[v], fit) for (fit, _), c in zip(p.folds, q)]) for v in range(2)) for q in (made, rest)]
            out[f"rest|{t}"], out[f"both|{t}"] = M.reading(p, w, m, k[1], 1024), M.reading(p, w, m, k[0] + k[1], 2048)
    print("EXTRA", kind, seed, flush=True)
    return out


def main(jobs):
    from joblib import Parallel, delayed

    import answer474 as W
    import extra474 as me
    import look471 as L

    kinds = ("big", "detail", "one")
    names = [(k, s) for k in kinds for s in M.SEEDS]
    got = dict(zip(names, Parallel(n_jobs=jobs)([delayed(me.one)(*n) for n in names])))
    n, lines, out = W.Numbers(M.O, L.people()), [], {}
    for k in kinds:
        q = {t: [got[k, s][f"quoted|{t}"] for s in M.SEEDS] for t in TRIPS}
        out[f"quoted {k}"] = q
        lines.append(f"{k}: agreement as quoted for the paper, by trips: " + "; ".join(f"{t}: {np.mean(v):.3f} ({' '.join(f'{x:.3f}' for x in v)})" for t, v in q.items()))
        for t in TRIPS[1:]:
            rest, both = (np.stack([1 - got[k, s][f"{h}|{t}"] @ n.gw[:, n.main] for s in M.SEEDS]) for h in ("rest", "both"))
            d = both - n.read(k, "untouched|0")
            out[f"{k} {t}"] = dict(rest=n.over(rest), both=n.over(both), both_minus_untouched=n.over(d))
            lines.append(f"  {t} trips: left-over part reads {W.f(n.over(rest))}; both parts beside each other {W.f(n.over(both))}, minus untouched {W.g(n.over(d))}")
    (M.HERE / "results/extra.json").write_text(json.dumps(out, indent=1, default=float))
    (M.HERE / "results/extra.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import extra474

    extra474.main(int((sys.argv[1:] or [6])[0]))
