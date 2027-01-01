"""patch374.read on the graphics card: the same reader, many columns at once (a test holds it equal to stage 260's)."""
import numpy as np
import torch
import patch374 as P


def read(code, y, dev="cuda", splits=None, block=4096):
    import score260 as R
    g = R.GRIDS["wide"]; t = lambda a: torch.as_tensor(np.asarray(a, np.float64), device=dev)
    out = np.empty(y.shape)
    for tr, te in splits or P.folds(len(code)):
        a, b = t(code[tr]), t(code[te]); m, s = a.mean(0), a.std(0, unbiased=False) + 1e-12; a, b = (a - m) / s, (b - m) / s
        d2 = lambda u, v: ((u**2).sum(1)[:, None] + (v**2).sum(1)[None] - 2 * u @ v.T).clamp_min(0)
        kern = []
        for c in g["gammas"]:
            lam, vec = torch.linalg.eigh(torch.exp(-c / a.shape[1] * d2(a, a))); kern.append((lam.clamp_min(0), vec, vec**2, torch.exp(-c / a.shape[1] * d2(b, a)) @ vec))
        am = a.mean(0); u, sv, vt = torch.linalg.svd(a - am, full_matrices=False); n = len(a); al = list(g["ridge"])
        for i in range(0, y.shape[1], block):
            yy = t(y[tr][:, i : i + block]); ym = yy.mean(0); yy = yy - ym; uy = u.T @ yy
            errs = []
            for r in al:
                f = sv**2 / (sv**2 + r); errs.append((((yy - u @ (f[:, None] * uy)) / (1 - (u**2) @ f - 1 / n)[:, None]) ** 2).sum(0))
            r = t(al)[torch.stack(errs).argmin(0)]; f = sv[:, None] ** 2 / (sv[:, None] ** 2 + r)
            resid = yy - u @ (f * uy); first = (b - am) @ (vt.T @ ((sv[:, None] / (sv[:, None] ** 2 + r)) * uy))
            best, pick = torch.full((yy.shape[1],), torch.inf, dtype=torch.float64, device=dev), torch.zeros_like(first)
            for lam, vec, sq, kt in kern:
                proj = vec.T @ resid
                for q in g["alphas"]:
                    h = lam / (lam + q); e = (((resid - vec @ (h[:, None] * proj)) / (1 - sq @ h)[:, None]) ** 2).sum(0); w = e < best
                    if w.any():
                        best = torch.where(w, e, best); pick[:, w] = kt @ (proj[:, w] / (lam + q)[:, None])
            out[te, i : i + block] = (first + pick + ym).cpu().numpy()
    return out


if __name__ == "__main__":
    import time
    r = np.random.default_rng(0); z = r.standard_normal((1000, 10)); y = np.tanh(z @ r.standard_normal((10, 400))) * r.uniform(0, 2, 400) + r.standard_normal((1000, 400))
    t = time.time(); a = P.read(z, y); t1 = time.time(); b = read(z, y); t2 = time.time(); r2 = lambda p: 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    print("cpu %.1f s, gpu %.1f s; largest gap in a prediction %.1e, in R2 %.1e" % (t1 - t, t2 - t1, abs(a - b).max(), abs(r2(a) - r2(b)).max()))
    y = np.repeat(y, 24, 1); t = time.time(); read(z, y); print("9,600 columns %.1f s" % (time.time() - t))
