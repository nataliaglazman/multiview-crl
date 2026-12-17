"""Simulated 32-unit two-view codes: k shared latents through one random nonlinear map (both views), plus independent
view noise; at ADNI's sizes. Prints the paper's width rule's linear count and agreement profile, to match ADNI's boxes
(median 25 kept; agreement .91 / .84 / .80 / .73 at directions 1 / 3 / 5 / 10)."""
import sys
import numpy as np
D = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102"
sys.path[:0] = [D, "/home/ng24/projects/multiview-crl"]
import adni_width as W  # noqa: E402

N_TR, N_HO, UNITS = 1121, 431, 32


def world(k, scale, noise, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((N_TR + N_HO, k))
    a1, b1 = rng.standard_normal((k, 64)) * scale / np.sqrt(k), rng.standard_normal(64)
    a2 = rng.standard_normal((64, UNITS)) / 8
    f = np.tanh(np.tanh(z @ a1 + b1) @ a2 * 3)
    f = (f - f.mean(0)) / f.std(0)
    views = [f + noise * rng.standard_normal(f.shape) for _ in range(2)]
    return [np.stack([v[:N_TR] for v in views]), np.stack([v[N_TR:] for v in views])]


def profile(tr, ho):
    W.set_held(N_TR)
    _, _, _, _, info = W.unseen_variates(tr, ho, np.random.default_rng(0))
    a = info["unseen_agreement"]
    return info["kept"], [round(a[i], 2) for i in (0, 2, 4, 9, 19, 24)]


if __name__ == "__main__":
    for k in (4, 8, 16):
        for scale in (1.0, 2.0, 4.0):
            for noise in (0.3, 0.5, 0.7):
                print(k, scale, noise, *profile(*world(k, scale, noise, 0)), flush=True)
