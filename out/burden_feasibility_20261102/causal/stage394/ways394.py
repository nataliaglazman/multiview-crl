"""Stage 394, a look after the result (no rule, nothing trained): ways to take the first code out so that its bends go too. For each: what the straight-line list of agreeing pairs of patterns still reads from the leftovers (kernel reader, test people).
   straight: the 11 images (as in the stage); squares: also the images of the 66 squares and products; curve: each person's own scan as a curve from the code predicts it is subtracted (fit on training people, their own predictions leaving them out)"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import build394 as B
import score394 as Z
sys.path.insert(0, str(Z.D / "causal" / "stage96"))
import tally as T


def leave(x, y, c, d, way):
    """x, y: training and test scans, centred on the training mean; c, d: the codes."""
    m, s = c.mean(0), c.std(0)
    c, d = (c - m) / s, (d - m) / s
    if way == "curve":
        g = lambda a: np.maximum((a**2).sum(1)[:, None] + (c**2).sum(1)[None] - 2 * a @ c.T, 0)
        k, best = g(c), None
        med = np.median(k[np.triu_indices(len(k), 1)])
        gram, n = x @ x.T, len(x)
        for w in (0.5, 1, 2, 4):
            lam, u = np.linalg.eigh(np.exp(-k / (2 * w * med)))
            lam = np.maximum(lam, 0)
            for a in np.logspace(-4, 1, 11):
                f = np.eye(n) - (u * (lam / (lam + a))) @ u.T
                e = float(((f @ gram) * f).sum(1) @ (1 / np.diag(f) ** 2))
                if best is None or e < best[0]:
                    best = e, w, a, f
        e, w, a, f = best
        new = np.exp(-g(d) / (2 * w * med)) @ np.linalg.solve(np.exp(-k / (2 * w * med)) + a * np.eye(n), x)
        return f @ x / np.diag(f)[:, None], y - new, 1 - e / np.trace(gram)
    if way == "squares":
        i, j = np.triu_indices(c.shape[1])
        c, d = np.hstack([c, c[:, i] * c[:, j]]), np.hstack([d, d[:, i] * d[:, j]])
        c = c - c.mean(0)
    images = np.linalg.solve(c.T @ c / len(c) + 1e-3 * np.trace(c.T @ c / len(c)) / c.shape[1] * np.eye(c.shape[1]), c.T @ x / len(c))
    q = np.linalg.qr(images.T)[0].T
    left = x - (x @ q.T) @ q
    return left, y - (y @ q.T) @ q, 1 - (left**2).sum() / (x**2).sum()


def reads(job):
    from threadpoolctl import threadpool_limits
    label, codes, own = job
    with threadpool_limits(limits=1):
        return label, np.min([T.read_view(c.astype(float), own)["r2"] for c in codes], 0)


seed, jobs = int(sys.argv[1]), []
own = np.asarray(Z.of(Z.S / "bundles" / f"{Z.WR.format(seed)}.npz")["z_own"], float)
c, d = np.load(B.STORE / f"bank_a{seed}/code_train.npy"), np.load(B.STORE / f"bank_a{seed}/code_test.npy")
scans = []
for v, view in enumerate(B.VIEWS):
    at = np.load(B.STORE / f"bank_a{seed}/fit_{view}.npz")["at"]
    x, y = B.flat("train", view, at).astype(np.float32), B.flat("test", view, at).astype(np.float32)
    scans.append((x - x.mean(0), y - x.mean(0)))
for way in ("straight", "squares", "curve"):
    parts, gone = [], []
    for v in range(2):
        p, q, g = leave(*scans[v], c[v], d[v], way)
        parts.append(B.components(p.astype(np.float32), q.astype(np.float32))), gone.append(g)
    (x, p), (y, q) = parts
    u, _, w = np.linalg.svd(x.T @ y / len(x))
    print(way, "explained of what differs between training people, T1 FLAIR:", *(f"{g:.2f}" for g in gone), flush=True)
    jobs += [((way, k), (p @ u[:, :k], q @ w.T[:, :k]), own) for k in (11, 40)]
print("read by the list of k pairs (lower view): brain vent burden SPOT thick temp lr sulcal")
with ProcessPoolExecutor(6) as pool:
    for label, r in pool.map(reads, jobs):
        print(*label, " ".join(f"{i:.2f}" for i in r), flush=True)
