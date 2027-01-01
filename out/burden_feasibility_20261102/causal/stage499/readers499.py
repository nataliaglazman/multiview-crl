"""Stage 499: how the change to the other scan type's reader was chosen (RULES.md, the table). Made-up codes of world499.py at the study's size, one copy, two folds, 40 volumes of each kind. No real data.   python readers499.py [JOBS] > readers499.txt
Two sets of codes. like: agree and lose reading along the step about as the real ones do. hard: the volumes also need patterns that T1 and FLAIR share badly, so the step costs far more reading than on ADNI.
For six kinds of scanners in the four studies, N+P minus N+N' (volumes that need shared detail, half and half, one scan type's own, nothing more): as they are, and at the same agreement after stage 492's step and after one learned from the 431 alone."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import score499 as F
import world499 as W

X, S, R, M = F.X, F.S, F.R, F.M
KINDS, SCANNERS = ("shared", "mixed", "one", "nothing"), ("same", "better", "moved", "more", "swapped", "less")
SPLIT, OTHERS = W.sizes()
FIRST, ADNI = SPLIT[0], sum(SPLIT)
STUDY = np.repeat(np.arange(4), OTHERS)
P = SimpleNamespace(study=STUDY, where=np.eye(4)[STUDY], folds=S.folds(STUDY)[:2])


def hard_volumes(world, shared, own, r, k):
    a, b, unit = slice(0, W.A), slice(W.A, W.A + W.B), lambda x: x / x.std(0)
    mix = lambda x, on, p: unit(x[:, on]) * np.arange(1, on.stop - on.start + 1) ** -p @ r.standard_normal((on.stop - on.start, k))
    s, o = unit(mix(shared, b, .2)), unit(mix(own[0], b, .2) + mix(own[1], b, .2))
    return unit(mix(shared, a, .3)) + 1.1 * {"shared": s, "one": o, "mixed": (s + o) / 2 ** .5, "nothing": 0}[world] + .95 * r.standard_normal((len(shared), k))


def codes(kind, scanners):
    """{NP42, NP1, NN42: [T1's, FLAIR's]} for everybody, and the four studies' volumes."""
    if kind == "hard":
        W.SHARED = np.r_[np.linspace(.93, .35, W.A), np.random.default_rng(499).permutation(np.linspace(.7, .45, W.B))]
    code, shared, own, _ = W.networks(scanners)
    block = {("P", s): X.block([x.astype(np.float64) for x in code["P", s]], FIRST, False) for s in (42, 1)}
    for s in (42, 1):
        g = np.random.default_rng([493, s])
        weight, bias = g.standard_normal((292, 512)) * np.geomspace(1, .1, 292)[:, None] / 512 ** .5, g.standard_normal(292)
        block["N", s] = X.block(X.L.turned(X.E.answers([X.E.trainers(x.astype(np.float64), slice(0, FIRST)) for x in code["N", s]], weight, bias)), FIRST, True)
    make = hard_volumes if kind == "hard" else W.volumes
    y = np.hstack([make(w, shared, own, np.random.default_rng([499, 7]), 40) for w in KINDS])[ADNI:]
    return {"NP42": X.joined(block["N", 42], block["P", 42]), "NP1": X.joined(block["N", 1], block["P", 1]), "NN42": X.joined(block["N", 42], block["N", 1])}, y


def strength(kind):
    """The finished system's trips, chosen on ADNI's 431 as score499.strength does, from two copies."""
    here, (z, _) = Path(tempfile.mkdtemp()), codes(kind, "same")
    (here / "stage492/local").mkdir(parents=True)
    for k, v in z.items():
        np.savez(here / f"stage492/local/set_{k}.npz", t1=v[0][:ADNI], flair=v[1][:ADNI])
    at = {k: F.within(here, k)[1] for k in z}
    path = np.mean([at["NP42"], at["NP1"]], 0)
    t = round(F.reached(path, at["NN42"][0]), 2)
    return t, f"\n==== {kind}. ADNI's 431: N+N' {at['NN42'][0]:.3f}; N+P after {F.TRIPS} trips {' '.join(f'{v:.3f}' for v in path)}; the finished system gets {t} trips"


def one(kind, scanners, fixed):
    import read384 as Q
    import score260

    (z, y), grid, share = codes(kind, scanners), score260.GRIDS["wide"], lambda fit: R.own_share(P, fit)
    ts = [S.without(P.where, y, fit) for fit, _ in P.folds]
    ts = [t / t[fit].std(0) for t, (fit, _) in zip(ts, P.folds)]
    truth = np.vstack([t[out] for t, (_, out) in zip(ts, P.folds)])
    r2 = lambda g: (1 - ((truth - np.vstack(g)) ** 2).sum(0) / (truth**2).sum(0)).reshape(4, -1).mean(1)

    def alike(x, fit):
        x = [S.without(P.where, v, fit) for v in x]
        return [S.without(P.where, v / v[fit].std(0), fit) for v in x]

    def agree(x):
        fit, out = P.folds[0]
        x = alike(x, fit)
        return float(np.mean([1 - q[0].sum() / q[1].sum() for q in (F.B.crossed(x[1 - v], x[v], P.where, fit, out) for v in range(2))]))

    def read(x):
        """The usual reader, the changed one of the other scan type, stage 492's."""
        got = [[] for _ in range(5)]
        for t, (fit, out) in zip(ts, P.folds):
            w, wide = alike(x, fit), x[0].shape[1]
            usual = lambda k, n: R.two_steps(R.ready(Q.kernel_of(k, n, fit, out, grid), P, fit, 0), t[fit], grid["ridge"])[0]
            got[0].append(usual(w[0] @ w[0].T + w[1] @ w[1].T, 2 * wide))
            for v in range(2):
                u = w[v].copy()
                u[out] = w[1 - v][out]
                got[1 + v].append(F.by_the_other(w[v], w[1 - v], t[fit], fit, out, share(fit), grid)[0])
                got[3 + v].append(usual(u @ u.T, wide))
        a, b, c, d, e = (r2(g) for g in got)
        return a, (b + c) / 2, (d + e) / 2

    new, others = {k: [x[ADNI:] for x in v] for k, v in z.items()}, np.arange(FIRST, ADNI)
    ours, few = F.learned(z["NP42"], others), M.Step([M.scaled(x[FIRST:], np.arange(ADNI - FIRST)) for x in z["NP42"]], np.arange(ADNI - FIRST), None, naive=True)
    ours_after = lambda t: [x[ADNI:] for x in F.after(ours, t)]
    steps = {"stage 492's step": ours_after, "a step from the 431": lambda t: [x[ADNI - FIRST:] for x in F.after(few, t)]}
    goal, base = agree(new["NN42"]), read(new["NN42"])
    show = lambda q: "; ".join(f"{n} " + " ".join(f"{v:+.3f}" for v in i - j) for n, i, j in zip(("usual", "changed reader", "stage 492's reader"), q, base))
    lines = [f"== {kind}, {scanners}: agreement N+N' {goal:.3f}, N+P after the finished system's step {agree(ours_after(fixed)):.3f}", f"   as they are: {show(read(new['NP42']))}"]
    for name, step in steps.items():
        at = [agree(new["NP42"])]
        while at[-1] < goal and len(at) < len(F.TRIPS):
            at.append(agree(step(F.TRIPS[len(at)])))
        t = F.reached(at + at[-1:] * (len(F.TRIPS) - len(at)), goal)
        lines.append(f"   {name}, N+P {' '.join(f'{v:.3f}' for v in at)}, " + ("doesn't get there" if t is None else f"{t:.2f} trips: {show(read(step(t)))}"))
    return "\n".join(lines)


if __name__ == "__main__":
    from joblib import Parallel, delayed

    import readers499 as me

    jobs = int(sys.argv[1]) if sys.argv[1:] else 4
    print(__doc__.split("\n", 1)[1].rstrip(), "\nfour numbers each: volumes that need", ", ".join(KINDS), flush=True)
    for kind, (t, said) in zip(("like", "hard"), Parallel(n_jobs=min(jobs, 2))(delayed(me.strength)(k) for k in ("like", "hard"))):
        print(said, flush=True)
        for s in Parallel(n_jobs=jobs, return_as="generator")(delayed(me.one)(kind, k, t) for k in SCANNERS):
            print(s, flush=True)
