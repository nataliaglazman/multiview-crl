"""Stage 342, a look after its result (26 Dec 2026, evening). Described only: no rule, no network trained, CPU only.

On stage 326's made-up scans: how far down the list of things that T1 and FLAIR share does the tiny spot sit in a region, and what brings it forward?

  labels, 2,000   a ridge taught with labels on the region's voxels of the 2,000 training people, scored on the 1,000 test people (stage 326's reader)
  first N         no labels: the region's voxels in 100 principal components a scan, then the N pairs of directions that agree most between T1 and
                  FLAIR (CCA), all fitted on the training people. Only then half of the test people teach a ridge to read each feature's own part from
                  those N numbers, and the other half is scored; both ways round.
Every number is the lower of T1 and FLAIR.

    python depth342.py TEST.npz TRAIN.npz REGION WAY [WAY ...]        (the two files are made by extract342.py)
WAY   ordinary    the scans as they are
      othersN     minus what the N strongest components of the other regions' scans (averaged in blocks of 4 voxels, no block that touches the
                  region) predict: kernel ridge fitted on the training people, strength by leaving one person out; a training person's own scan is
                  never used for their own prediction
      truth       the same with the seven other true features in place of the other regions
      add @wrong  other people's scans as the predictor (control), or @sK: only 1,500 of the training people, drawn with seed 100 + K
"""
import sys, time
import numpy as np

ALPHAS = np.logspace(-7, 0, 15)                                              # stage 279's, times the kernel's mean diagonal
VIEWS = ("t1_04", "flair")


def leftover(train, test, w, w_new):
    m, s = w.mean(0), w.std(0) + 1e-6
    a, b = (w - m) / s, (w_new - m) / s
    d = lambda p, q: np.maximum((p ** 2).sum(1)[:, None] + (q ** 2).sum(1)[None] - 2 * p @ q.T, 0)
    da = d(a, a)
    width, mean = 2 * np.median(da[np.triu_indices(len(a), 1)]), train.mean(0)
    e, V = np.linalg.eigh(np.exp(-da / width).astype(np.float64))
    V, y = V.astype(np.float32), train - mean
    Vy = V.T @ y
    some = np.random.default_rng(0).choice(y.shape[1], 400, replace=False)      # the strength is chosen on 400 voxels, to save time
    def fit(lam, cols=slice(None)):
        g = (1 / (np.maximum(e, 0) + lam * len(a) / 10)).astype(np.float32)
        al = V @ (g[:, None] * Vy[:, cols])
        return al, al / ((V ** 2) @ g)[:, None]
    strengths = np.logspace(-6, 0, 13)
    al, loo = fit(strengths[np.argmin([(fit(q, some)[1] ** 2).sum() for q in strengths])])
    return loo, test - mean - np.exp(-d(b, a) / width).astype(np.float32) @ al


def predict(train, test, y):
    mean, m = train.mean(0), y.mean(0)
    a, b = train - mean, test - mean
    k = (a @ a.T).astype(np.float64)
    flat = np.trace(k) / len(k)                                              # a constant beside the voxels, so that leaving one out does not leak
    e, V = np.linalg.eigh(k + flat)
    Vy, best = V.T @ (y - m), None
    for alpha in ALPHAS:
        g = 1 / (np.maximum(e, 0) + alpha * flat)
        al = V @ (g[:, None] * Vy)
        sse = ((al / ((V ** 2) @ g)[:, None]) ** 2).sum(0)
        best = (sse, al) if best is None else (np.minimum(sse, best[0]), np.where(sse < best[0], al, best[1]))
    return b @ (a.T @ best[1].astype(a.dtype)) + flat * best[1].sum(0) + m


def components(a, new, k):
    m = a.mean(0)
    a = a - m
    e, u = np.linalg.eigh((a @ a.T).astype(np.float64))
    e, u = e[::-1][:k], u[:, ::-1][:, :k]
    w = (a.T @ u.astype(np.float32)) / e.astype(np.float32) * np.sqrt(len(a))
    return u * np.sqrt(len(a)), (new - m) @ w


def shared(train, test, k=100, n=64):
    (a, a_new), (b, b_new) = [components(train[v], test[v], k) for v in range(2)]
    U, _, Vt = np.linalg.svd(a.T @ b / len(a))
    return a_new @ U[:, :n], b_new @ Vt[:n].T


def r2(p, y):
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def read(f, y):
    even, odd, out = np.arange(0, len(y), 2), np.arange(1, len(y), 2), []
    for v in range(2):
        p = np.empty_like(y)
        for a, b in ((even, odd), (odd, even)): p[b] = predict(f[v][a].astype(np.float32), f[v][b].astype(np.float32), y[a])
        out.append(r2(p, y))
    return np.minimum(*out)


def main():
    T, L, region = np.load(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3]
    y, y_train, names = T["y"], T["y_train"], [str(s) for s in T["names"]]
    spot = names.index("spot")
    outside = T[f"block_{region}"] == 0
    X = [(L[f"train_{region}_{v}"].astype(np.float32), T[f"{region}_{v}"].astype(np.float32)) for v in VIEWS]
    O = [(L[f"train_blocks_{v}"][:, outside].astype(np.float32), T[f"blocks_{v}"][:, outside].astype(np.float32)) for v in VIEWS]
    print(f"{region}, {X[0][0].shape[1]} voxels, {len(y_train)} training and {len(y)} test people")
    print(f"{'':18s}{'labels, 2,000 people':>22s}   first 8    16    32    64   the other features, with labels")
    for spec in sys.argv[4:]:
        t = time.time()
        way, _, opt = spec.partition("@")
        some = np.sort(np.random.default_rng(100 + int(opt[1:])).choice(len(y_train), 1500, replace=False)) if opt.startswith("s") else np.arange(len(y_train))
        train, test = [x[0][some] for x in X], [x[1] for x in X]
        if way != "ordinary":
            w = []
            for v in range(2):
                a, b = O[v][0][some], O[v][1]
                if opt == "wrong":
                    r = np.random.default_rng(5)
                    a, b = a[r.permutation(len(a))], b[r.permutation(len(b))]
                w.append((np.delete(y_train[some], spot, 1), np.delete(y, spot, 1)) if way == "truth" else components(a, b, int(way[6:])))
            train, test = zip(*[leftover(train[v], test[v], w[v][0].astype(np.float64), w[v][1].astype(np.float64)) for v in range(2)])
        labels = np.minimum(*[r2(predict(train[v], test[v], y_train[some]), y) for v in range(2)])
        f = shared(train, test)
        first = [read([q[:, :n] for q in f], y)[spot] for n in (8, 16, 32, 64)]
        print(f"{spec:18s}{labels[spot]:22.2f}   " + " ".join(f"{q:+.2f}" for q in first) + "   " + " ".join(f"{n} {q:+.2f}" for n, q in zip(names, labels) if n != "spot")
              + f"   ({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
