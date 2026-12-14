"""Stage 175's readout (panel_check.LooKernel: unpenalized least squares, then RBF kernel ridge on the residual) on
synthetic codes at the real n (710 train, 272 held out). The target depends on 3 of the code's units; the other units
are pure noise, so any fall in held-out R2 from 20 to 64 to 512 units is the readout's, not the code's. K' is the same
readout with ridge (RidgeCV, leave-one-out) in place of the least-squares stage (stage 177's fix)."""
import sys

import numpy as np
from sklearn.linear_model import RidgeCV

# panel_check's own source for standardized, rbf and LooKernel (its import chain needs the training stack)
_src = open("out/burden_feasibility_20261102/panel_check.py").read()
_ns = {"np": np, "GAMMAS": (0.25, 0.5, 1.0), "ALPHAS": (0.01, 0.1, 1.0)}  # pool_check's values
exec(_src[_src.index("def standardized("):_src.index("def inverse_root(")], _ns)


class P:
    LooKernel = _ns["LooKernel"]

RIDGE = np.logspace(-3, 3, 13)  # adni_anchors.RIDGE_ALPHAS


class KPrime(P.LooKernel):
    def predict(self, y):
        ridge = RidgeCV(alphas=RIDGE, alpha_per_target=True).fit(self.design_train[:, 1:], y)
        fit_tr = np.asarray(ridge.predict(self.design_train[:, 1:])).reshape(len(y), -1)
        fit_te = np.asarray(ridge.predict(self.design_test[:, 1:])).reshape(len(self.design_test), -1)
        resid = y - fit_tr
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
        return fit_te + k_test @ beta, (g, a)


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def target(z, kind, rng):
    if kind == "null":
        s = np.zeros(len(z))
    elif kind == "linear":
        s = z[:, 0] + 0.5 * z[:, 1] - 0.5 * z[:, 2]
    else:
        s = np.sin(2 * z[:, 0]) + z[:, 1] * z[:, 2]
    if kind == "null":
        return rng.standard_normal(len(z))
    s = (s - s.mean()) / s.std()
    return s * np.sqrt(0.2) + rng.standard_normal(len(z)) * np.sqrt(0.8)  # true R2 = .20


if __name__ == "__main__":
    n_tr, n_he, reps = 710, 272, 4
    print("true R2: 0 (null) or .20 (linear / nonlinear in 3 units); mean held-out R2 over", reps, "draws")
    for dist in ("gaussian", "student-t 3 df"):
        for kind in ("null", "linear", "nonlinear"):
            row = []
            for p in (20, 64, 512):
                got = {"K": [], "K'": []}
                for r in range(reps):
                    rng = np.random.default_rng(1000 * r + p)
                    z = rng.standard_normal((n_tr + n_he, p)) if dist == "gaussian" else rng.standard_t(3, (n_tr + n_he, p))
                    y = target(z, kind, rng)
                    for name, cls in (("K", P.LooKernel), ("K'", KPrime)):
                        m = cls(z[:n_tr], z[n_tr:])
                        got[name].append(r2(y[n_tr:], m.predict(y[:n_tr, None])[0][:, 0]))
                row.append(f"p={p:>3}: K {np.mean(got['K']):+.3f}  K' {np.mean(got[chr(75)+chr(39)]):+.3f}")
            print(f"{dist:>15} {kind:>9} | " + " | ".join(row))
