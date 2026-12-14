"""(a) Can a decoded map agree with the other half's image map better than the image agrees with itself (r > c), and
is r bounded by sqrt(c)? Linear stand-in: image = A s + e (A: 20 decoder directions over p voxels), X shifts s along u.
(b) The fitting loss of a 10-fold least-squares R^2 on 20 standardized columns, as decode.partial_r2 computes it."""
import numpy as np

rng = np.random.default_rng(0)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def slope(y, x):
    x = x - x.mean()
    return (y - y.mean(0)).T @ x / (x @ x)


def one(n, p, k, gamma, noise, rng):
    A = rng.normal(size=(p, k)) / np.sqrt(k)
    u = rng.normal(size=k); u /= np.linalg.norm(u)
    x = rng.normal(size=n)
    s = rng.normal(size=(n, k)) + gamma * np.outer(x, u)
    y = s @ A.T + noise * rng.normal(size=(n, p))
    h = rng.permutation(n); a, b = h[: n // 2], h[n // 2:]
    va, vb = slope(y[a], x[a]), slope(y[b], x[b])
    da, db = A @ slope(s[a], x[a]), A @ slope(s[b], x[b])
    c = corr(va, vb)
    r = 0.5 * (corr(da, vb) + corr(db, va))
    return c, r


print("(a) n = 572, p = 4,000 voxels, 20 code directions; median over 50 draws")
for gamma, noise in ((0.0, 2.0), (0.10, 2.0), (0.15, 2.0), (0.25, 2.0), (0.4, 1.0), (0.8, 0.5)):
    cs, rs = zip(*(one(572, 4000, 20, gamma, noise, rng) for _ in range(50)))
    c, r = np.median(cs), np.median(rs)
    print(f"  shift {gamma:.2f}, voxel noise {noise}: c {c:+.3f}, sqrt(c) {np.sqrt(max(c, 0)):.3f}, r {r:+.3f}"
          f"  -> r > c: {r > c}, r <= sqrt(c): {r <= np.sqrt(max(c, 0)) + 0.01}")


def design(w):
    return np.column_stack([np.ones(len(w)), w])


def cv_r2(z, y, folds=10, rng=rng):
    fold = rng.permutation(len(y)) % folds
    pred = np.empty_like(y)
    for f in range(folds):
        t = fold == f
        beta, *_ = np.linalg.lstsq(design(z[~t]), y[~t], rcond=None)
        pred[t] = design(z[t]) @ beta
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


print("(b) 10-fold least-squares R^2 on 20 columns: mean over 200 draws (true R^2 -> estimate)")
for n in (572, 1120):
    row = []
    for true in (0.0, 0.02, 0.05, 0.10, 0.45):
        est = []
        for _ in range(200):
            z = rng.normal(size=(n, 20))
            b = rng.normal(size=20); b *= np.sqrt(true / (b @ b)) if true else 0
            y = z @ b + np.sqrt(1 - true) * rng.normal(size=n)
            est.append(cv_r2(z, y))
        row.append(f"{true:.2f} -> {np.mean(est):+.3f} (95% {np.quantile(est, 0.95):+.3f})")
    print(f"  n = {n}:", " | ".join(row))
