"""Synthetic checks of the projection and the fast refits."""

import numpy as np
from linear473 import Reader, D, Volunteers, correction


def test_refit():
    rng = np.random.default_rng(479)
    x, y = rng.normal(size=(100, 49)), rng.normal(size=(100, 25))
    h = np.arange(100) >= 70
    z = (x - x[~h].mean(0)) / (x[~h].std(0) + 1e-9)
    delta = rng.normal(size=(41, 49))
    q = np.linalg.qr(rng.normal(size=(49, 16)))[0]
    reader = Reader(x, z, y, h, delta)
    p0 = D.S.reader(x, y, h, x[~h][:4])[0]
    np.testing.assert_allclose(reader.base[:30], p0, atol=1e-9)
    for k, p in zip(D.KS, reader.predict(q)):
        proj = np.eye(49) - q[:, :k] @ q[:, :k].T
        np.testing.assert_allclose(proj @ q[:, :k], 0, atol=1e-10)
        x1 = z[~h] @ proj
        for col, r in enumerate(reader.lam):
            w = np.linalg.solve(x1.T @ x1 + np.eye(49) * 49 * r, x1.T @ (y[~h, col] - reader.mean[col]))
            np.testing.assert_allclose(z[h] @ proj @ w + reader.mean[col], p[:30, col], atol=1e-9)
            np.testing.assert_allclose(delta @ proj @ w, p[30:, col], atol=1e-9)
    print("Ridge and all nested refits match direct fits")


def test_shift():
    rng = np.random.default_rng(720)
    ids = np.arange(147)
    v = Volunteers(ids, np.zeros_like(ids))
    shifts = rng.normal(0.47, 1, (5, 147, 20))
    # Independently enumerate the pairs of distinct co-tested volunteers.
    cross = []
    for shift, f in zip(shifts, v.halves):
        for side in (0, 1):
            a = shift[f == side]
            i, j = np.triu_indices(len(a), 1)
            cross.extend(np.mean(a[i] * a[j], axis=1))
    np.testing.assert_allclose(v.shared(shifts, False), np.sqrt(np.mean(cross)), atol=1e-10)
    original = D.S.fake([(ids, shifts[0])], np.ones((1, len(ids))))
    np.testing.assert_allclose(v.shared(shifts[:1], False, True), original, atol=1e-10)
    print("Cross-fitted shift agrees with direct counting")


def test_bias():
    import bias473 as B
    import torch

    rng = np.random.default_rng(562)
    B.gpu = lambda x: torch.as_tensor(x, dtype=torch.float64, device="cpu")
    x = rng.normal(size=(96, 31))
    held = np.arange(96) >= 72
    x -= x[~held].mean(0)
    targets = rng.normal(size=(96, 66)) + x @ rng.normal(size=(31, 66)) * 0.2
    q = np.linalg.qr(rng.normal(size=(31, 8)))[0]
    r, parts = B.fit(x, held, targets)
    proj = np.eye(len(q)) - q @ q.T
    mean = targets[~held].mean(0)
    y = targets[~held] - mean
    xa = x[~held]
    errors = []
    for reg in D.S.RIDGE:
        h = xa @ np.linalg.solve(xa.T @ xa + np.eye(31) * 31 * reg, xa.T)
        errors.append(np.square(y - h @ y).sum(0) / (71 - np.trace(h)) ** 2)
    chosen = np.array(errors).argmin(0)
    for idx, u, w in parts:
        a, b = correction(u, q)
        r[:, idx] += B.gpu(x[held] @ a) @ (B.gpu(b.T) @ w)
    for j, k in enumerate(chosen):
        fit = xa @ proj
        coef = np.linalg.solve(fit.T @ fit + np.eye(31) * 31 * D.S.RIDGE[k], fit.T @ y[:, j])
        truth = targets[held, j] - mean[j] - x[held] @ proj @ coef
        np.testing.assert_allclose(r[:, j].numpy(), truth, atol=1e-9)
    print("Adjustment and training-only penalty selection agree with direct calculation")


if __name__ == "__main__":
    test_refit()
    test_shift()
    test_bias()
