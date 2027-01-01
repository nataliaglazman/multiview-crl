"""Follow-up from LINEAR.md. All maps are fitted before looking up the targets."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from anatomy import ROOT, save
from score import NAMES, W, Y, labels

N = 2000


def project(z):
    x = z.reshape(len(z), -1)
    _, v = np.linalg.eigh(x[:N].T @ x[:N])
    return x[N:] @ v[:, -64:]


def predict(x, y):
    mat = np.einsum("nbi,nbj->bij", x[:N], y[:N]) / N
    for a, b, w in [(x, y, mat), (y, x, mat.transpose(0, 2, 1))]:
        for i, coef in enumerate(w):
            raw = a[:N, i]
            truth = b[:N, i]
            direct = np.linalg.lstsq(raw, truth, rcond=1e-6)[0]
            np.testing.assert_allclose(raw @ coef, raw @ direct, atol=1e-5)
    return mat


def represent():
    x, y = np.load(ROOT / "simulation/features.npy").astype(float)
    x -= x[:N].mean(0)
    y -= y[:N].mean(0)
    models = {"unfiltered": (project(x), project(y))}
    flat = [v.reshape(len(v), -1) for v in (x, y)]
    a, b = flat
    u, _, vt = np.linalg.svd(a[:N].T @ b[:N] / N, full_matrices=False)
    models["global"] = a[N:] @ u[:, :64], b[N:] @ vt.T[:, :64]
    for name in ("paired", "shuffled"):
        other = y[:N] if name == "paired" else np.random.default_rng(461).permutation(y[:N])
        mat = predict(x, other)
        first = np.einsum("nbi,bij->nbj", x, mat)
        second = np.einsum("nbj,bij->nbi", y, mat)
        models[name] = project(first), project(second)
        if name == "paired":
            u, s, vt = np.linalg.svd(mat)
            best = np.argsort(s.ravel())[::-1][:64]
            models["blocks"] = tuple(
                np.einsum("nbi,bij->nbj", v[N:], w).reshape(len(v) - N, -1)[:, best]
                for v, w in ((x, u), (y, vt.transpose(0, 2, 1)))
            )
    for pair in models.values():
        for view in pair:
            assert view.shape == (1000, 64) and np.isfinite(view).all() and view.std(0).min() > 1e-5
    return {name: np.column_stack(pair) for name, pair in models.items()}


def evaluate(item):
    name, x = item
    r = W.read((x, Y))
    return dict(model=name, mean=np.mean(r), **dict(zip(NAMES, r)))


if __name__ == "__main__":
    models = represent()
    labels()
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(evaluate, models.items()))
    save("linear.csv", rows)
    print("All five representations passed the checks.")
