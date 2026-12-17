"""Post hoc to stage 150 (16 Dec 2026; described, not a rule): can memorised T1-FLAIR agreement among training
subjects inflate ADNI's TwoNN width?

Every ADNI TwoNN (stages 107-109, 113, 114, 127, 150) reads stage 107's route (`adni_purepy.py`): the views' mean m over
1,412 subjects, 1,016 of them in the network's training split. Stage 188 later found the codes memorise: whole-code
cross-view agreement .96 on training subjects, .81 on new ones. Here: stage 108's generator (D latents on W sine
features, view noise .025) plus a per-subject fingerprint that both views share on training rows and that each view
draws independently on new rows, a share phi of code variance in k_mem directions. Synthetic only, no ADNI data.

    python causal/stage150/posthoc150_memo_twonn.py > causal/stage150/posthoc150_memo_twonn.log
"""

import sys

import numpy as np

sys.path[:0] = [
    "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage108",
    "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage107",
]
import twonn_calibration as T  # noqa: E402
import width_estimators as WE  # noqa: E402

N_FIT, N_READ = 1016, 396
N = N_FIT + N_READ


def cross_view_r2(a, b):
    """Linear cross-view agreement: share of b's variance predicted from a by least squares (in-sample, n >> W)."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    coef, *_ = np.linalg.lstsq(a, b, rcond=None)
    return 1 - ((b - a @ coef) ** 2).sum() / (b**2).sum()


def draw(d, units, phi, k_mem, noise_ratio, rng, law="uniform", sigma=1.5):
    sds = np.full(d, T.SD)
    x = T.codes(N, sds, units, law, sigma, noise_ratio, rng)  # (2, N, units): content + view noise
    if phi > 0:
        content_var = x.var(1).sum(1).mean()
        proj = rng.normal(0, 1, (k_mem, units))
        shared = rng.normal(0, 1, (N_FIT, k_mem)) @ proj  # training rows: one fingerprint for both views
        own = [rng.normal(0, 1, (N_READ, k_mem)) @ proj for _ in range(2)]  # new rows: each view its own
        scale = np.sqrt(phi / (1 - phi) * content_var / (shared.var(0).sum()))
        for v in range(2):
            x[v, :N_FIT] += scale * shared
            x[v, N_FIT:] += scale * own[v]
    fit, read = WE.standardize(x[:, :N_FIT], x[:, N_FIT:])
    both = np.concatenate([fit, read], axis=1)
    m, e = (both[0] + both[1]) / 2, (both[0] - both[1]) / 2
    return {
        "twonn_all": WE.twonn(m),
        "twonn_new": WE.twonn(m[N_FIT:]),
        "twonn_train": WE.twonn(m[:N_FIT]),
        "noise_all": float(np.trace(np.cov(e.T)) / np.trace(np.cov(m.T))),
        "agree_train": cross_view_r2(both[0, :N_FIT], both[1, :N_FIT]),
        "agree_new": cross_view_r2(both[0, N_FIT:], both[1, N_FIT:]),
    }


def main():
    rng = np.random.default_rng(20261216)
    draws = 5
    print("D  W   phi  k_mem | TwoNN all  new-only  train-only | noise(all) | agree train / new")
    for d in (8, 12):
        for units in (32, 64):
            for phi, k_mem in ((0.0, 0), (0.15, 3), (0.15, 10), (0.15, 32), (0.05, 10)):
                rows = [draw(d, units, phi, max(k_mem, 1), 0.025, rng) for _ in range(draws)]
                mean = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
                print(
                    f"{d:<2d} {units:<3d} {phi:.2f} {k_mem:>5d} | {mean['twonn_all']:9.2f} {mean['twonn_new']:9.2f} "
                    f"{mean['twonn_train']:11.2f} | {mean['noise_all']:10.3f} | {mean['agree_train']:.2f} / "
                    f"{mean['agree_new']:.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
