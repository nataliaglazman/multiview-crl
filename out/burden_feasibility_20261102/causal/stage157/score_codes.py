"""Stage 131's scoring (rules in HANDOFF section 6, written 4 Dec about 17:29, before any result): stage 105's
adni_anchors.score, unchanged (the copy pinned here, 0965ed0), on the 2 mm and 3 mm codes.

adni_anchors.predict imports panel_check for its kernel readout. The cluster has no panel_check.py (and its imports
reach ten more modules), so this installs a stand-in module holding panel_check.LooKernel and its two helpers, copied
unchanged; test_stage131.py checks it gives the PC's panel_check predictions to 1e-10.

    python score_codes.py OUT.json --anchors CSV --manifest CSV --codes LABEL=EXPORT ...

Only aggregates are written (adni_anchors.score's report: R2, intervals, counts, site accuracies).
"""

import sys
import types

import numpy as np

GAMMAS = (0.25, 0.5, 1.0)  # pool_check.GAMMAS
ALPHAS = (0.01, 0.1, 1.0)  # pool_check.ALPHAS


def standardized(train, test):
    mean, sd = train.mean(0), train.std(0) + 1e-12
    return (train - mean) / sd, (test - mean) / sd


def rbf(a, b, gamma):
    sq = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
    return np.exp(-gamma * np.maximum(sq, 0.0))


class LooKernel:
    """Least squares on the standardized code, then RBF kernel ridge on its residual (sklearn's KernelRidge
    parametrization), the (gamma, alpha) setting chosen per target by leave-one-out error on the training rows. The
    kernel's eigendecomposition is computed once per code and reused for every target."""

    def __init__(self, x_train, x_test, gammas=GAMMAS, alphas=ALPHAS):
        x_train, x_test = standardized(x_train, x_test)
        self.design_train = np.column_stack([np.ones(len(x_train)), x_train])
        self.design_test = np.column_stack([np.ones(len(x_test)), x_test])
        self.alphas = alphas
        self.kernels = {}
        for g in gammas:
            lam, vec = np.linalg.eigh(rbf(x_train, x_train, g / x_train.shape[1]))
            self.kernels[g] = (np.maximum(lam, 0.0), vec, rbf(x_test, x_train, g / x_train.shape[1]))

    def predict(self, y_train):
        coef = np.linalg.lstsq(self.design_train, y_train, rcond=None)[0]
        resid = y_train - self.design_train @ coef
        best = None
        for g, (lam, vec, _) in self.kernels.items():
            proj, sq = vec.T @ resid, vec**2
            for a in self.alphas:
                shrink = lam / (lam + a)
                loo = (resid - vec @ (shrink[:, None] * proj)) / (1 - sq @ shrink)[:, None]
                err = float((loo**2).sum())
                if best is None or err < best[0]:
                    best = (err, g, a)
        _, g, a = best
        lam, vec, k_test = self.kernels[g]
        beta = vec @ ((vec.T @ resid) / (lam + a)[:, None])
        return self.design_test @ coef + k_test @ beta, (g, a)


def install():
    """Make ``import panel_check`` give this stand-in, unless a real panel_check is importable."""
    try:
        import panel_check  # noqa: F401

        return "real"
    except ImportError:
        stub = types.ModuleType("panel_check")
        stub.LooKernel, stub.standardized, stub.rbf = LooKernel, standardized, rbf
        stub.GAMMAS, stub.ALPHAS = GAMMAS, ALPHAS
        sys.modules["panel_check"] = stub
        return "stand-in"


if __name__ == "__main__":
    print("panel_check:", install(), flush=True)
    import adni_anchors

    sys.argv = [sys.argv[0], "score"] + sys.argv[1:]
    sys.exit(adni_anchors.main())
