"""Post hoc control. Random signs in the training principal axes preserve variance."""

from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

from linear473 import D, Reader, Volunteers


def rotated(q, axes):
    """Joint sign flips for all directions of a view."""
    out = np.zeros((D.NR, *q.shape))
    for i, v in enumerate(axes):
        s, t = slice(512 * i, 512 * (i + 1)), slice(i, None, len(axes))
        signs = np.random.default_rng([473, 508, i]).choice([-1.0, 1.0], size=(D.NR, 512, 1))
        out[:, s, t] = v @ (signs * (v.T @ q[s, t]))
    assert np.max(abs(out.transpose(0, 2, 1) @ out - np.eye(q.shape[1]))) < 1e-9
    return out


def predictions(reader, qs, idx):
    """All the random readers at the main count in one batch."""
    select = np.r_[np.arange(reader.n), reader.n + idx]
    new = reader.new[select]
    pred = np.repeat(reader.base[None, select], len(qs), axis=0)
    for cols, u, w in reader.blocks:
        a = u @ qs
        qt = qs.transpose(0, 2, 1)
        pred[:, :, cols] -= (new @ a) @ np.linalg.solve(qt @ a, qt @ w)
    return pred


def trial(n, task, c, rows, held, y, w):
    x, z, d, ii, jj = D.design(c, rows, held, task)
    pub = Volunteers(ii, jj)
    reader = Reader(x, z, y, held, d)
    train = reader.z
    total = np.sum(train**2) / len(train)
    axes = [np.linalg.eigh(a.T @ a)[1] for a in np.split(train, z.shape[1] // 512, axis=1)]
    count = D.MAIN[task] * len(axes)
    nh = reader.n

    def control(diff):
        q = D.basis(diff)[:, :count]
        qs = rotated(q, axes)
        loss = np.square(train @ q).sum() / len(train)
        errors = np.abs(np.square(train @ qs).sum((1, 2)) / len(train) - loss)
        assert max(errors) < 1e-9
        return qs, total - loss

    ds = np.empty((D.NR, D.SPLITS, len(ii)))
    shifts = np.empty((*ds.shape, 253))
    for j, f in enumerate(pub.halves):
        for side in (0, 1):
            use = np.flatnonzero(f[ii] == side)
            qs, left = control(d[f[ii] != side])
            pred = predictions(reader, qs, use)[:, :, :253]
            shifts[:, j, use] = pred[:, nh:] / pred[:, :nh].std(1)[:, None]
            ds[:, j, use] = (np.square(d[use]).sum(1) - np.square(d[use] @ qs).sum(2)) / (2 * left)
    qs, left = control(d)
    preds = predictions(reader, qs, np.array([], int))
    out = np.array(
        [
            np.r_[pub.metrics(ds[j], shifts[j], False)[0], D.scores(y[held], p, w), left / total]
            for j, p in enumerate(preds)
        ]
    )
    assert np.isfinite(out).all()
    print("Variance matched", *n, task, flush=True)
    return out


def main():
    start = time.time()
    h, y, w, _, at, rows = D.people()
    codes = D.encode(at, rows)
    orig = np.load(D.HERE / "linear.npz")
    saved = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for task, k in D.MAIN.items():
            a = list(pool.map(lambda n: trial(n, task, codes[n], rows, h, y, w), D.NETS))
            saved[task] = np.array(a).reshape(3, 3, D.NR, 7)
            np.testing.assert_allclose(
                saved[task][..., 6].mean(2), orig[task + "_learned"][:, :, D.KS.index(k), 0, 6], atol=1e-12, rtol=0
            )
            np.savez(D.HERE / "matched.npz", **saved)
            print(task, "done", round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    main()
