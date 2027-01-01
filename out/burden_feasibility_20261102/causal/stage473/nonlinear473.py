"""Repeat stage 462's nonlinear anatomy comparison, all learned counts and four random controls at the main counts."""

from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

import data473 as D
import read420 as A
import score260


def read(z, folds, y, held, w, boot):
    m = (y - y.mean(0)) / y.std(0)
    pred = np.empty_like(m)
    grid = score260.GRIDS["wide"]
    for fit, test in folds:
        # Per-fold scaling as in stage 462. No labels used for the projection.
        x = (z - z[fit].mean(0)) / (z[fit].std(0) + 1e-12)
        kernel = A.Q.kernel_of(x @ x.T, z.shape[1], fit, test, grid)
        pred[test] = score260.kprime_columns(kernel, m[fit], grid["ridge"])[0]
    return D.scores(m[held], pred[held], w, boot)


def main():
    start = time.time()
    held, y, w, folds, at, rows = D.people()
    boot = np.vstack([np.full(held.sum(), 1 / held.sum()), D.resamples(int(held.sum()))])
    codes = D.encode(at, rows)
    old = np.load(D.HERE.parent / "stage462/back/groups.npz")

    def run(n, task, k, draw):
        x, z, d, _, _ = D.design(codes[n], rows, held, task)
        if k:
            q = D.basis(d, draw)[:, : k * (d.shape[1] // 512)]
            z -= (z @ q) @ q.T
        if task == "motion":
            z = np.hstack([z, codes[n]["adni", "flair"]])
        result = read(z, folds, y, held, w, boot)
        assert np.isfinite(result).all()
        if k == 0:
            ref = np.array(
                [
                    old[D.MODELS[n[0]] + "|side|" + a][D.L.SEEDS.index(n[1]), 0]
                    for a in ("whole|all", "own|all", "own|faint")
                ]
            )
            gap = np.max(abs(result[0] - ref))
            print("Reproduction", *n, round(time.time() - start, 1), gap, flush=True)
            assert gap < 0.0001, (n, result[0], ref)
        return result

    with ThreadPoolExecutor(max_workers=6) as pool:

        def batch(args):
            out = np.stack(list(pool.map(lambda a: run(*a), args)))
            return out.reshape(len(D.MODELS), len(D.L.SEEDS), -1, *out.shape[1:])

        saved = {"intact": batch([(n, "scanner", 0, None) for n in D.NETS])}
        for task, k in D.MAIN.items():
            for label, grid in (("main", [(k, None)]), ("random", [(k, i) for i in range(4)])):
                saved[task + "_" + label] = batch([(n, task, j, r) for n in D.NETS for j, r in grid])
                print(task, label, "done", round(time.time() - start, 1), flush=True)
                np.savez(D.HERE / "nonlinear.npz", **saved)
        for task, k in D.MAIN.items():
            saved[task + "_other"] = batch([(n, task, j, None) for n in D.NETS for j in D.KS if j != k])
            print(task, "sweep done", round(time.time() - start, 1), flush=True)
            np.savez(D.HERE / "nonlinear.npz", **saved)
    print("Nonlinear complete", flush=True)


if __name__ == "__main__":
    main()
