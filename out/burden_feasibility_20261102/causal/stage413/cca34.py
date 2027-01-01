"""Rule 17 of attempt 34 (RULES_attempt34c.md).   py26.sh cca34.py fit | read | verdict      No network; group numbers only."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
VIEWS, WIDTHS = {"T1": "t1_04", "FLAIR": "flair"}, (128, 512)
PATTERNS, RIDGES = (256, 512, 1024, None), (1e-3, .03, .3, 3.0, 30.0)
BANK, STORE = D / "bank_causal_nofield_fixedpos_s302a_quiet398", Path("/data/natalia/stage398")


def products():
    """{scan: people x people products of the turned-up scans, 2,000 training people then 1,000 new ones}"""
    out = {}
    for scan, view in VIEWS.items():
        at = np.load(STORE / f"fit_{view}.npz")["at"]
        x = np.concatenate([np.load(BANK / f"{s}_{view}.npy", mmap_mode="r").reshape(n, -1)[:, at].astype(np.float32) for s, n in (("train", 2000), ("test", 1000))])
        x -= x[:2000].mean(0, dtype=np.float64).astype(np.float32)
        out[scan] = (x @ x.T).astype(np.float64)
        del x
    return out


def patterns(k, rows, new):
    """Pattern sizes of `rows` (which set mean and patterns) and of `new`, loudest first, and the variances."""
    a, b, m = k[np.ix_(rows, rows)], k[np.ix_(new, rows)], k[np.ix_(rows, rows)].mean(0)
    a = a - m[:, None] - m[None] + m.mean()
    b = b - b.mean(1, keepdims=True) - m[None] + m.mean()
    lam, u = np.linalg.eigh(a)
    keep = np.flatnonzero(lam > 1e-9 * lam[-1])[::-1]
    lam, u = lam[keep], u[:, keep]
    return u * np.sqrt(lam), b @ u / np.sqrt(lam), lam / len(rows)


def match(p, many, ridge, most=512):
    """p = {scan: patterns()} -> {scan: (numbers of the fitted people, of the new ones)}, pairs in falling order."""
    z = {t: [q[:, :many] / np.sqrt(var[:many] + ridge * var.mean()) for q in (x, y)] for t, (x, y, var) in p.items()}
    u, _, vt = np.linalg.svd(z["T1"][0].T @ z["FLAIR"][0], full_matrices=False)
    return {"T1": [q @ u[:, :most] for q in z["T1"]], "FLAIR": [q @ vt[:most].T for q in z["FLAIR"]]}


def agree(a, b):
    a, b = ((q - q.mean(0)) / q.std(0) for q in (a, b))
    return (a * b).mean(0)


def trained(p, units=128, steps=20000, seed=6, rate=1e-3):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(S.parents[3]))
    import data.cluster_batches as cb

    x = [[torch.from_numpy((q / np.sqrt(var.mean())).astype(np.float32)) for q in (a, b)] for a, b, var in p.values()]
    torch.manual_seed(seed)
    w = [torch.nn.Parameter(torch.randn(q[0].shape[1], units) / q[0].shape[1] ** .5) for q in x]
    best, source, said = torch.optim.AdamW(w, lr=rate), None, []
    for step in range(steps):
        if step % 500 == 0:
            with torch.no_grad():
                sampler = cb.NeighbourhoodBatchSampler(cb.nearest_neighbours(torch.cat([q[0] @ m for q, m in zip(x, w)], 1).numpy(), 31), 32, 42 + step + 1, 0.0)
            source = iter(sampler)
        rows = next(source, None)
        if rows is None:
            source = iter(sampler)
            rows = next(source)
        a, b = (q[0][rows] @ m for q, m in zip(x, w))
        a, b = (F.normalize((q - q.mean(0)) / (q.std(0, unbiased=False) + 1e-6), dim=1) for q in (a, b))
        s = a @ b.T / .1
        loss = (F.cross_entropy(s, torch.arange(32)) + F.cross_entropy(s.T, torch.arange(32))) / 2
        best.zero_grad(), loss.backward(), torch.nn.utils.clip_grad_norm_(w, 2.0), best.step()
        if (step + 1) % 5000 == 0:
            said.append(round(float(loss), 3))
    with torch.no_grad():
        return {t: [(q[0] @ m).numpy(), (q[1] @ m).numpy()] for t, q, m in zip(p, x, w)}, said


def line(x, y, new):
    """Ridge on pattern sizes, penalty chosen on a fifth of the people."""
    def fit(a, b, c, many):
        m, u = a.mean(0), b.mean()
        lam, v = np.linalg.eigh((a - m) @ (a - m).T)
        lam, v = np.maximum(lam, 0), (v, v.T @ (b - u))
        return [u + (c - m) @ ((a - m).T @ (v[0] @ (v[1] / (lam + r * lam.mean())))) for r in many]
    r = np.random.default_rng(17).permutation(len(x))
    held, rest, many = r[:len(x) // 5], r[len(x) // 5:], 10.0 ** np.arange(-4, 4.1, .5)
    best = many[np.argmin([((y[held] - q) ** 2).sum() for q in fit(x[rest], y[rest], x[held], many)])]
    return fit(x, y, new, [best])[0]


def fit():
    k = products()
    order = np.random.default_rng(3417).permutation(2000)
    some, held, every, new = np.sort(order[:1600]), np.sort(order[1600:]), np.arange(2000), np.arange(2000, 3000)
    p, out, said = {t: patterns(q, some, held) for t, q in k.items()}, {}, {}
    grid = {}
    for many in PATTERNS:
        for r in RIDGES:
            c = match(p, many, r)
            a = agree(c["T1"][1], c["FLAIR"][1])
            grid[many, r] = [float(a[:n].mean()) if len(a) >= n else -1.0 for n in WIDTHS]
            print(f"{many or 'all'} patterns, ridge {r}: mean agreement in the 400: " + ", ".join(f"{n} pairs {x:.4f}" for n, x in zip(WIDTHS, grid[many, r])), flush=True)
    p = {t: patterns(q, every, new) for t, q in k.items()}
    with np.load(S.parent / "stage398/loud.npz") as z:   # the same people and scans as the patterns that were read before
        near = min(abs(np.corrcoef(p[t][1][:, i], z[t][:, i])[0, 1]) for t in VIEWS for i in range(5))
    print("the five loudest patterns against stage 398's, lowest agreement", round(near, 4), flush=True)
    if near < .95:
        raise SystemExit("A CHECK FAILS: other patterns")
    for i, n in enumerate(WIDTHS):
        best = max(grid, key=lambda q: grid[q][i])
        c = match(p, *best)
        a = agree(c["T1"][1], c["FLAIR"][1])[:n]
        said[n] = {"patterns": best[0] or "all", "ridge": best[1], "agreement in the 400": grid[best][i], "in the 1,000 new people": float(a.mean()), "at an end of the ridges": best[1] in (RIDGES[0], RIDGES[-1])}
        print(f"CHOSEN for {n} numbers: {said[n]}", flush=True)
        out |= {f"cca{n}|{t}": c[t][1][:, :n] for t in VIEWS}
    c, loss = trained(p)
    out |= {f"line128|{t}": c[t][1] for t in VIEWS}
    said["trained line"] = {"loss at 5, 10, 15, 20 thousand steps": loss, "mean agreement, new people": float(agree(c["T1"][1], c["FLAIR"][1]).mean())}
    print("trained line:", said["trained line"], flush=True)

    spot = {s: np.load(BANK / f"{s}_zc.npy")[:n, 3].astype(float) for s, n in (("train", 2000), ("test", 1000))}
    folds = np.random.default_rng(5).permutation(2000) % 5
    told = {}
    for t, (x, y, _) in p.items():
        q = np.empty(2000)
        for f in range(5):   # patterns of all 2,000 are a turn of the axes only: a ridge line does not see it
            q[folds == f] = line(x[folds != f], spot["train"][folds != f], x[folds == f])
        told[t] = q, line(x, spot["train"], y)
    for i, s in enumerate(("train", "test")):
        a, b, y = told["T1"][i], told["FLAIR"][i], spot[s]
        left = [q - np.polyval(np.polyfit(y, q, 1), y) for q in (a, b)]
        r2 = lambda q: float(1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        said[f"spot, {s}"] = {"R2 T1": r2(a), "R2 FLAIR": r2(b), "the two readings agree": float(np.corrcoef(a, b)[0, 1]), "with the true spot taken out": float(np.corrcoef(*left)[0, 1])}
        print(f"the spot's best straight lines, {s}:", {q: round(v, 3) for q, v in said[f"spot, {s}"].items()}, flush=True)
    np.savez(S / "codes/cca34.npz", **out)
    (S / "cca34.json").write_text(json.dumps({"grid": {f"{a or 'all'}|{b}": v for (a, b), v in grid.items()}, "chosen": said}, indent=1, default=str))
    print("FIT DONE", flush=True)


def read():
    import score34 as Q

    names, own = Q.W.truth()
    with np.load(S / "codes/cca34.npz") as z:
        jobs = {k: (z[k].astype(float), own) for k in z.files}
    with ProcessPoolExecutor(2) as pool:
        got = dict(zip(jobs, pool.map(Q.told, jobs.values())))
    i = names.index("spot")
    np.savez(S / "cache_cca34.npz", **{f"{k}|{w}": v for k, (r, y, p) in got.items() for w, v in (("r2", r), ("y", y[:, i]), ("p", p[:, i]))})
    print("READ DONE", flush=True)


def verdict():
    import score34 as Q

    names, i = Q.W.truth()[0], Q.W.truth()[0].index("spot")
    a, b = np.load(S / "cache_cca34.npz"), np.load(S / "cache34.npz")
    lines = [f"{k}: {t}: " + " ".join(f"{n} {x:.2f}" for n, x in zip(names, a[f"{k}|{t}|r2"])) for k in ("cca128", "cca512", "line128") for t in Q.SCANS]
    seeds, high = [s for s in Q.SEEDS if f"contrastive 128|{s}|20000|T1|r2" in b], [a[f"cca128|{t}|r2"][i] for t in Q.SCANS]
    good = []
    for s in seeds:
        gaps = []
        for t in Q.SCANS:
            c = f"contrastive 128|{s}|20000|{t}"
            d = Q.drawn(b[f"{c}|y"], b[f"{c}|p"]) - Q.drawn(a[f"cca128|{t}|y"], a[f"cca128|{t}|p"])
            gaps.append((b[f"{c}|r2"][i] - a[f"cca128|{t}|r2"][i], *np.percentile(d, (2.5, 97.5))))
        good.append(min(g[0] for g in gaps) >= .15)
        lines.append(f"contrastive 128, seed {s}, minus the straight-line match: " + "; ".join("{} {:+.3f} [{:+.3f}, {:+.3f}]".format(t, *g) for t, g in zip(Q.SCANS, gaps)))
    if min(high) >= .40:
        word = "nothing credited to the network: matching, with or without a network, keeps what compression loses"
    elif len(seeds) < 3:
        word = f"not yet: {sum(good)} of {len(seeds)} seeds"
    else:
        word = "a straight-line match with as many numbers loses it too" if all(good) else "the numbers, no sentence"
    lines.append("RULE 17: " + word)
    (S / "cca34.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    {"fit": fit, "read": read, "verdict": verdict}[sys.argv[1]]()
