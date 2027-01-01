"""Stage 384: the reader on products between people gives stage 371's own reader's predictions, with fewer and with more numbers than people, at the study's sizes; and the scaling of the covariates.
No real data."""
import numpy as np
import panel_check
import read384 as Q
import score260
import code_to_code as T

g, r = score260.GRIDS["wide"], np.random.default_rng(1)
n, z = 982, r.standard_normal((982, 20))
y = z @ r.standard_normal((20, 30)) / 20**0.5 + np.tanh(z[:, :5] @ r.standard_normal((5, 30))) + r.standard_normal((n, 30))
out = T.fold_list(n)[0]
fit = np.setdiff1d(np.arange(n), out)
for p in (300, 512, 1024, 2560):
    x = z @ r.standard_normal((20, p)) / 20**0.5 + r.standard_normal((n, p))
    a, b = T.standardize(x[fit], x[out])
    old, best, first = score260.kprime_columns(panel_check.LooKernel(a, b, gammas=g["gammas"], alphas=g["alphas"]), y[fit], g["ridge"])
    s = (x - x[fit].mean(0)) / (x[fit].std(0) + 1e-12)
    new, best2, first2 = score260.kprime_columns(Q.kernel_of(s @ s.T, p, fit, out, g), y[fit], g["ridge"])
    gap = np.abs(old - new).max()
    print(p, "numbers: largest difference", f"{gap:.1e}", "same settings", bool((best == best2).all() and np.allclose(first, first2)))
    assert gap < 1e-5
