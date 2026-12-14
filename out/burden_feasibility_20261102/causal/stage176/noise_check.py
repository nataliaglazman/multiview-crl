"""Stage 176's noise check, run before its rules: what the decoded-map statistics give on pure noise and how much
effect they need, at ADNI's sample sizes, in a linear-Gaussian stand-in.

Images x = L f + e (p voxels, smooth loadings L over a 20-dimensional factor f, voxel noise e outside the code). The
code is z = f + small noise, and the decoder is exact (its Jacobian is L), so this is the best case for the decoder.
A variable X moves the image through the code (beta, on f) and, optionally, outside it (gamma, on e). The adjustment
covariates are left out: Freedman-Lane permutation of X's residual is the same computation on residuals.

Statistics:
- same-sample agreement: corr(L delta, M_vox) on all subjects (delta: the code's regression on X; M_vox: each voxel's);
- cross-half agreement: corr(L delta_A, M_vox_B), A and B disjoint halves, median over splits;
- the image's own cross-half agreement corr(M_vox_A, M_vox_B), the ceiling.

    python noise_check.py [--reps 200]
"""

import argparse

import numpy as np

UNITS = 20
VOXELS = 4000
SPLITS = 20


def world(rng, n, partial, outside, code_share=0.7):
    """n subjects; X explains `partial` of the code's variance along one direction and `outside` of one voxel pattern
    outside the code. The code holds code_share of the image's variance, as the 20-unit decoders roughly do."""
    grid = np.linspace(0, 1, VOXELS)
    centres = rng.uniform(0, 1, UNITS)
    L = np.exp(-((grid[None, :] - centres[:, None]) ** 2) / (2 * 0.03**2)) * rng.normal(1, 0.3, (UNITS, 1))
    L /= np.sqrt((L**2).sum(1, keepdims=True))
    x = rng.normal(size=n)
    w = rng.normal(size=UNITS)
    w /= np.linalg.norm(w)
    f = rng.normal(size=(n, UNITS))
    f += np.sqrt(partial / (1 - partial + 1e-12)) * x[:, None] * w[None, :] if partial > 0 else 0
    signal = f @ L
    noise_scale = np.sqrt(signal.var(0).mean() * (1 - code_share) / code_share)
    e = rng.normal(scale=noise_scale, size=(n, VOXELS))
    if outside > 0:
        pattern = np.sin(grid * 37.0) * noise_scale
        e += np.sqrt(outside / (1 - outside)) * x[:, None] * pattern[None, :]
    images = signal + e
    z = f + rng.normal(scale=0.1, size=f.shape)
    return x, z, images, L


def slope(y, x):
    xc = x - x.mean()
    return (xc @ (y - y.mean(0))) / (xc @ xc)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def statistics(rng, x, z, images, L):
    same = corr(slope(z, x) @ L, slope(images, x))
    cross, ceiling = [], []
    n = len(x)
    for _ in range(SPLITS):
        order = rng.permutation(n)
        a, b = order[: n // 2], order[n // 2:]
        cross.append(0.5 * (corr(slope(z[a], x[a]) @ L, slope(images[b], x[b]))
                            + corr(slope(z[b], x[b]) @ L, slope(images[a], x[a]))))
        ceiling.append(corr(slope(images[a], x[a]), slope(images[b], x[b])))
    return same, float(np.median(cross)), float(np.median(ceiling))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=200)
    args = parser.parse_args()
    rng = np.random.default_rng(176)
    print(f"{'n':>5} {'partial':>8} {'outside':>8} | same-sample r (median, 95%) | cross-half r (median, 95%) | "
          f"ceiling r (median) | cross-half above the null's 95% point")
    for n in (860, 1400):
        null = None
        for partial, outside in ((0, 0), (0.005, 0), (0.01, 0), (0.02, 0), (0.05, 0), (0.2, 0), (0, 0.02)):
            rows = np.array([statistics(rng, *world(rng, n, partial, outside)) for _ in range(args.reps)])
            if partial == 0 and outside == 0:
                null = np.quantile(rows[:, 1], 0.95)
            above = float((rows[:, 1] > null).mean())
            print(f"{n:>5} {partial:>8} {outside:>8} | {np.median(rows[:, 0]):+.3f} {np.quantile(rows[:, 0], .95):+.3f}"
                  f"              | {np.median(rows[:, 1]):+.3f} {np.quantile(rows[:, 1], .95):+.3f}"
                  f"             | {np.median(rows[:, 2]):+.3f}             | {above:.2f}", flush=True)


if __name__ == "__main__":
    main()
