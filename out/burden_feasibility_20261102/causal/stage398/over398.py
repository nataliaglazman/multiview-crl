"""Stage 398, ADDENDUM.md point 6 (described only): take out of every scan what its loudest patterns predict with a curve, then look for what T1 and FLAIR share in small windows.   over398.py check | run      -> over.json"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
sys.path[:0] = [str(S.parent / "stage302"), str(S.parent / "stage326"), str(S.parent / "stage296"), str(S.parent / "stage279")]
import shared398 as H  # noqa: E402
from loud398 import OLD, SEEDS, VIEWS  # noqa: E402

H.TOP, H.KEEP = 32, 4      # patterns and pairs a cube; the pairs are ordered, so 1 and 2 pairs are the first ones
WIDTHS, PENALTIES, LIMIT = (.03, .1, .3), np.logspace(-4, 2, 13), 2400
LEFT = {}                  # scan type -> (leftovers of the training people, of the test people, voxel places), seen by the forked workers


def loud(y, y_new, k):
    """People's numbers on the k loudest patterns of y (centred), at unit spread; also of new people, and those at natural size."""
    from scipy.linalg import eigh
    n = len(y)
    lam, u = eigh((y @ y.T).astype(np.float64), subset_by_index=[n - k, n - 1])
    lam, u = lam[::-1], u[:, ::-1]
    new = (y_new @ y.T).astype(np.float64) @ u / np.sqrt(lam)
    return u * np.sqrt(n), new / np.sqrt(lam / n), new


def kernel(a, b, w):
    d = np.maximum((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T, 0) / a.shape[1]
    return np.exp(-w * d) + a @ b.T / a.shape[1]


def predictor(g, g_new, gram):
    """Weights on the training people's scans: P_loo (own scan left out), P_new. Width and penalty by the left-out error, all from the scans' inner products."""
    total, best = np.trace(gram), (np.inf,)
    for w in WIDTHS:
        lam, q = np.linalg.eigh(kernel(g, g, w))
        for a in PENALTIES:
            inv = (q / (lam + a)) @ q.T
            d = np.diag(inv)
            err = float(((inv @ gram) * inv).sum(1) @ (1 / d**2) / total)
            if err < best[0]:
                best = (err, w, a, inv)
    err, w, a, inv = best
    return -inv / np.diag(inv)[:, None] + np.eye(len(g)), kernel(g_new, g, w) @ inv, (err, w, float(a))


def leftovers(scans, k=64, people=slice(None), given=None):
    """Fills LEFT for both scan types; returns the settings and G of the test people (natural size)."""
    notes, sizes = {}, {}
    for v in VIEWS:
        x, x_new, at = scans[v]
        x = x[people]
        m = x.mean(0, dtype=np.float64).astype(np.float32)
        y, y_new = x - m, x_new - m
        if given is None:
            g, g_new, sizes[v] = loud(y, y_new, k)
        else:
            a, b = (np.asarray(c, dtype=np.float64) for c in given[v])
            g, g_new = (a - a.mean(0)) / a.std(0), (b - a.mean(0)) / a.std(0)
        left, new, notes[v] = predictor(g, g_new, (y @ y.T).astype(np.float64))
        LEFT[v] = y - left.astype(np.float32) @ y, y_new - new.astype(np.float32) @ y, at
        notes[v] = {"left-out error, share of the variance": notes[v][0], "width": notes[v][1], "penalty": notes[v][2], "left in the new people": float((LEFT[v][1].astype(np.float64)**2).sum() / (y_new.astype(np.float64)**2).sum())}
    return notes, sizes


def cube(job):
    from threadpoolctl import threadpool_limits
    place, mixes = job
    data = {"train": {}, "test": {}}
    for v in VIEWS:
        a, b, at = LEFT[v]
        i, j, k = np.unravel_index(at, (64, 64, 64))
        on = np.flatnonzero((i >= place[0]) & (i < place[0] + 16) & (j >= place[1]) & (j < place[1] + 16) & (k >= place[2]) & (k < place[2] + 16))
        if len(on) < H.LEAST:
            return None
        data["train"][v], data["test"][v] = a[:, on], b[:, on]
    with threadpool_limits(limits=1):
        f = H.fit(data["train"], data["test"])
        out = {"pairs": H.share(f), "loudest": ({v: f[v][1][:, :2] for v in VIEWS}, None)}
        return out | {n: H.share(f, H.MIXES[n]) for n in mixes}


def windows(mixes=()):
    places = [(a, b, c) for s in (0, 8) for a in range(s, 49, 16) for b in range(s, 49, 16) for c in range(s, 49, 16)]
    with mp.get_context("fork").Pool(4) as pool:
        rows = [r for r in pool.map(cube, [(p, mixes) for p in places], chunksize=1) if r]
    match = {n: [round(float(np.median([r[n][1][w][q] for r in rows])), 3) for w in (0, 1) for q in (0, 1, 3)] for n in rows[0] if n != "loudest"}
    return {n: {v: [r[n][0][v] for r in rows] for v in VIEWS} for n in rows[0]}, match, len(rows)


def one(job):
    import read326 as W
    from threadpoolctl import threadpool_limits
    blocks, own = job
    with threadpool_limits(limits=1):
        turned = [b @ np.linalg.qr(np.random.default_rng(398).standard_normal((b.shape[1],) * 2))[0] for b in blocks]
        return [float(r) for r in W.read(np.concatenate(turned, 1), own, [b.shape[1] for b in blocks])]


def check():
    rng = np.random.default_rng(0)
    g, g_new, y = rng.standard_normal((40, 5)), rng.standard_normal((7, 5)), rng.standard_normal((40, 9))
    left, new, (err, w, a) = predictor(g, g_new, y @ y.T)
    solve = lambda rest, at: kernel(at, g[rest], w) @ np.linalg.solve(kernel(g[rest], g[rest], w) + a * np.eye(len(rest)), y[rest])
    slow = np.stack([solve(np.delete(np.arange(40), i), g[[i]])[0] for i in range(40)])
    print("one left out, formula against refitting:", np.abs(left @ y - slow).max(), "; its error:", abs(err - ((y - slow)**2).sum() / (y**2).sum()), "; new people:", np.abs(new @ y - solve(np.arange(40), g_new)).max())


def run():
    import quiet398 as Q
    t0, out = time.time(), {"readings": {}, "notes": {}}
    late = lambda: time.time() - t0 > LIMIT
    say = lambda *a: print(f"{time.time() - t0:5.0f} s", *a, flush=True)
    with np.load(OLD.format(6), allow_pickle=True) as b:
        names, own = json.loads(str(b["meta"]))["content_factor_names"], b["z_own"].astype(float)
    out["names"] = names

    def score(sets):
        """sets: name -> scan type -> blocks."""
        jobs = [(n, v) for n in sets for v in VIEWS]
        with mp.get_context("fork").Pool(4) as pool:
            for (n, v), r in zip(jobs, pool.imap(one, [([np.asarray(b, dtype=float) for b in sets[n][v]], own) for n, v in jobs])):
                out["readings"].setdefault(n, {})[v] = r
                say(f"{n:26s} {v:5s} {sum(b.shape[1] for b in sets[n][v]):4d} numbers: " + " ".join(f"{q} {x:.2f}" for q, x in zip(names, r)))
        (S / "over.json").write_text(json.dumps(out, indent=1) + "\n")

    def step(name, mixes=(), **how):
        notes, sizes = leftovers(scans, **how)
        codes, match, n = windows(mixes)
        out["notes"][name] = {"prediction": notes, "cubes": n, "match of pairs 1, 2, 4: training, new": match}
        say(name, json.dumps(out["notes"][name]))
        return codes, sizes
    first = lambda c, q: {v: [np.concatenate([x[:, :q] for x in c[v]], 1)] for v in VIEWS}

    scans = {}
    for v, (f, _) in VIEWS.items():
        at = Q.voxels(f)
        scans[v] = Q.flat(Q.OLD, "train", f, at), Q.flat(Q.OLD, "test", f, at), at
    say("scans read")
    codes, sizes = step("main", tuple(H.MIXES))
    with np.load(S / "loud.npz") as z:
        say("G is point 4's:", [float(np.abs(np.abs(sizes[v]) - np.abs(z[v][:, :64])).max() / z[v][:, 0].std()) for v in VIEWS])
    score({"MAIN, 2 pairs": first(codes["pairs"], 2)})
    score({f"partners shuffled {s}": first(codes[f"mixed{s}"], 2) for s in range(3)})
    if not late():
        import size302 as Z      # stage 302's supervised reader
        Z.S2.B.CAUSAL_FACTORS = dict(Z.S2.FACTORS8)
        y = [Z.Z.readable.own_parts(Q.OLD, s)[0] for s in ("train", "test")]
        for v in VIEWS:
            a, b = (LEFT[v][q].astype(np.float64) for q in (0, 1))
            a, b = a - a.mean(0), b - a.mean(0)
            r = Z.Z.readable.read(a @ a.T, b @ a.T, *y)[0]
            out["readings"].setdefault("labels, whole leftover", {})[v] = [float(q) for q in r]
            say(f"labels, whole leftover {v}: " + " ".join(f"{q} {x:.2f}" for q, x in zip(names, r)))
            del a, b
    if not late():
        score({"1 pair": first(codes["pairs"], 1), "4 pairs": first(codes["pairs"], 4), "2 loudest": first(codes["loudest"], 2)})
    for s in range(3):
        if not late():
            c, _ = step(f"1,121 people, draw {s}", people=H.DRAWS[f"draw{s}"])
            score({f"1,121 people, draw {s}": first(c["pairs"], 2)})
    for k in (32, 128):
        if not late():
            c, _ = step(f"G from {k}", k=k)
            score({f"G from {k}": first(c["pairs"], 2)})
    for s in SEEDS:
        if not late():
            with np.load(S / f"bundles/codes_old_{s}.npz") as z:
                given = {v: (z["train"][q], z["test"][q]) for q, v in enumerate(VIEWS)}
            c, _ = step(f"code of seed {s} instead of G", given=given)
            score({f"code {s} instead of G": first(c["pairs"], 2)})
    if not late():
        g = {v: sizes[v] for v in VIEWS}
        score({"G alone": {v: [g[v]] for v in VIEWS}, "G and MAIN": {v: [g[v], *first(codes["pairs"], 2)[v]] for v in VIEWS}})
    say("OVER DONE", "(stopped by the clock)" if late() else "")


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()
