"""Stage 384, two repairs (causal/stage384/NOTES.md, 28 Dec): the recount of the layer question, and the scanner check. Nothing is trained; saved products between people and saved layers only.

  python repair384.py layer O ADNI RUN          recount384's fit of the layer, its columns centred again after the hold within 20 (its reader took their mean for zero)
  python repair384.py scanner O ARM RUN         one arm's reading with scanner, age and sex taken out, the penalties chosen by a leave-one-out error that counts what taking them out used up
  python repair384.py join O                    repair.json, and rule.txt with these two in place

Why the first scanner check was wrong: the covariates were fitted on the same people the penalty is chosen on, so both the codes and the measures lose the same 60 directions there. The usual leave-one-out
error does not know this: with more numbers than people it falls to zero as the penalty does, and the reader then copies its people instead of reading. Right: the covariates are part of the model,
without a penalty, and their own weight on each person (leverage) is counted in the leave-one-out error, in both steps of the reader.
"""
import json
import sys
from pathlib import Path

import numpy as np

import recount384 as R


def cleared(gram, cross, size, new_size, c, c_new):
    """Products between people after the covariates (with the ones) are taken out, learned on the people the reader is fitted on; and each one's leverage."""
    back = np.linalg.pinv(c)
    keep, line = np.eye(len(c)) - c @ back, c_new @ back
    g = keep @ gram @ keep
    moved = cross - line @ gram
    return (g + g.T) / 2, moved @ keep, np.diag(g).copy(), new_size - 2 * (cross * line).sum(1) + ((line @ gram) * line).sum(1), 1 - np.diag(keep)


def read(gram, cross, size, new_size, d, y, c, c_new):
    """recount384.guess with covariates beside the code: y already has them taken out on these people. Returns what the code adds."""
    g, k, s, t, used = cleared(gram, cross, size, new_size, c, c_new)
    eig, basis = np.linalg.eigh(g)
    eig = np.clip(eig, 0, None)
    ridge = R.RIDGES[R.errors(y, basis, eig, R.RIDGES, used).argmin(0)]
    dual = basis @ ((basis.T @ y) / (eig[:, None] + ridge))
    out, rest = k @ dual, y - g @ dual
    near, away = np.maximum(s[:, None] + s[None] - 2 * g, 0), np.maximum(t[:, None] + s[None] - 2 * k, 0)
    best, score, keep = np.zeros(y.shape[1], int), np.full(y.shape[1], np.inf), []
    for i, w in enumerate(R.WIDTHS):
        kk, ko = np.exp(-w / d * near), np.exp(-w / d * away)
        kk, ko, _, _, _ = cleared(kk, ko, np.ones(len(kk)), np.ones(len(ko)), c, c_new)
        lam, vec = np.linalg.eigh(kk)
        keep.append((np.clip(lam, 0, None), vec, ko))
        for j, e in enumerate(R.errors(rest, vec, keep[-1][0], R.ALPHAS, used)):
            better = e < score
            best[better], score[better] = i * len(R.ALPHAS) + j, e[better]
    for b in np.unique(best):
        at, (lam, vec, ko) = best == b, keep[b // len(R.ALPHAS)]
        out[:, at] += ko @ (vec @ ((vec.T @ rest[:, at]) / (lam + R.ALPHAS[b % len(R.ALPHAS)])[:, None]))
    return out


guess = R.guess


def centred_guess(gram, cross, size, new_size, d, y):
    ones = lambda n: np.ones((n, 1))
    g, k, s, t, _ = cleared(gram, cross, size, new_size, ones(len(gram)), ones(len(cross)))
    return guess(g, k, s, t, d, y)


def layer(o, adni, run):
    (o / "fits2").mkdir(exist_ok=True)
    R.guess = centred_guess
    R.fit(o, adni, "L", run, o / f"fits2/L_{run}.npy")


def scanner(o, arm, run):
    import bias304 as F
    import read384 as Q

    out = o / "cov2" / Q.file_of(o, "cov", arm, run, "side").name
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        return
    p = Q.people_of(o, "cov")
    m = (p.y - p.y.mean(0)) / p.y.std(0)
    k, wide = Q.joined(o, Q.ARMS[arm][run], "side", "cov")
    pred, seen = np.zeros(m.shape), np.zeros(m.shape)
    for f, (fit, new) in enumerate(p.folds):
        y = Q.without(p.cov, m, fit)
        g, size = k[f], np.diag(k[f])
        pred[new] = read(g[np.ix_(fit, fit)], g[np.ix_(new, fit)], size[fit], size[new], wide[f], y[fit], p.cov[fit], p.cov[new])
        seen[new] = y[new]
    x = F.unread(F.weights(int(p.held.sum()), p.seed), seen[p.held], pred[p.held])
    if not np.isfinite(x).all():
        raise SystemExit(f"{arm} {run}: not finite")
    np.save(out.with_name(f".{out.name}"), x)
    out.with_name(f".{out.name}").replace(out)
    print(f"SCANNER {arm} {run}: {1 - x[0].mean():.3f}", flush=True)


def join(o):
    import read384 as Q

    first = json.loads((o / "result.json").read_text())
    x = lambda folder, k, r: np.load(o / f"{folder}/{k}_{r}.npy").mean(1)
    pick = np.random.default_rng(344).integers(0, 3, (1000, 3))
    middle = lambda v: np.array([sorted(v[:, 0])[1], *(sorted(v[r, i + 1] for r in p)[1] for i, p in enumerate(pick))])
    gap = middle(np.array([x("fits2", "L", r) for r in range(3)])) - middle(np.array([x("fits", "R", r) for r in range(3)]))
    v = Q.ends(gap, Q.FOUR)
    again = json.loads((o / "again.json").read_text())
    said = Q.word(v, .02)
    far = max([abs(a - b) for a, b in zip(v, first["questions"]["LAYER"]["gain"])] + [abs(a - b) for q in first["questions"] if q in again["gains"] and q != "LAYER" for a, b in zip(again["gains"][q]["gain"], first["questions"][q]["gain"])])
    ok = bool(far <= 1e-3 and said == first["questions"]["LAYER"]["word"] and all(again["gains"][q]["word"] == first["questions"][q]["word"] for q in again["gains"] if q != "LAYER"))
    (o / "again2.json").write_text(json.dumps({"agrees": ok, "largest distance": far, "layer": v}, indent=1))
    old, w = Q.file_of, next(iter(Q.groups().values()))
    Q.file_of = lambda o_, which, *a: o / "cov2" / old(o_, which, *a).name if which == "cov" else old(o_, which, *a)
    new = {k: Q.ends(Q.gain(o, Q.ASK[k], w, Q.BOTH, "cov"), Q.ASK[k][4]) for k in Q.ASK}
    levels = {k: float(np.median(Q.reading_side(o, k) @ w)) for k in Q.asked() if k != "Wcc"}
    first["scanner, age and sex taken out"] = new
    (o / "result2.json").write_text(json.dumps(first | {"R2 with scanner, age and sex taken out": levels}, indent=1))
    print("REPAIRED", ok, f"{far:.1e}", {k: [round(z, 4) for z in v] for k, v in new.items()}, {k: round(z, 3) for k, z in levels.items()}, flush=True)
    return ok


if __name__ == "__main__":
    what, o, *a = sys.argv[1:]
    o = Path(o)
    if what == "layer":
        layer(o, Path(a[0]), int(a[1]))
    elif what == "scanner":
        scanner(o, a[0], int(a[1]))
    else:
        import read384 as Q0

        Q0.reading_side = lambda o_, arm: 1 - np.stack([np.load(Q0.file_of(o_, "cov", arm, r, "side"))[0] for r in range(len(Q0.ARMS[arm]))])
        join(o)
