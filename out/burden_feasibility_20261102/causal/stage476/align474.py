"""Stage 474 (RULES.md): how well do T1's and FLAIR's codes agree, what do they read, and can a finished code be aligned without labels?
  python align474.py test | codes | read [jobs] | answer
Codes (a row a person) and what is made of them stay in /data/natalia/stage474; everything printed or in results/ is of groups."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
sys.path.insert(0, str(C / "stage471"))
O, SEEDS, VIEWS = Path("/data/natalia/stage474"), (42, 1, 2), ("t1", "flair")
OLD = {"tunedcon": "tunedcon", "tunedauto": "tuned"}  # stage 439's names
HERS = ("one", "plain", "untrained", "big", "small", "auto")  # stage 471's kinds
KINDS = {k: SEEDS for k in (*HERS, "cross", "detail", *OLD)} | {"otherdetail": (42,), "shareddetail": (42,)}
TIED = ("one", "big", "cross", "detail", "tunedcon", "otherdetail", "shareddetail")  # trained so that number j means the same in both codes
NETS = [(k, s) for k, v in KINDS.items() for s in v]
LAMS, TOP = np.logspace(-4, 2, 25), 64
# path -> how strongly the code is changed, from little to much
PATHS = {"trip": (.1, .25, .5, 1, 2, 4), "loud": (.25, .5, 1, 2, 4, 8, 16), "agree": (256, 128, 64, 32, 16), "strong": (256, 128, 64, 32, 16), "random": (256, 128, 64)}
FULL, LINE, SORTED = ("big", "cross"), .015, (128, 64, 32)


def cov(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return a.T @ b / len(a)


def scaled(x, rows):
    x = x.astype(np.float64)
    return (x - x[rows].mean(0)) / (x[rows].std(0) + 1e-12)


# ---- the step without labels
class Step:
    """Straight lines from T1's code to FLAIR's and back, fitted on the training people; each line's penalty is the one that guesses
    the new people of the fit best (naive: the one that guesses left-out training people best). Then a code is changed along a path."""

    def __init__(self, z, train, new, naive=False):
        self.z, s, c = z, [cov(a[train], a[train]) for a in z], cov(z[0][train], z[1][train])
        eig, self.lam, half, back = [np.linalg.eigh(x) for x in s], [], [], []
        for v, (e, u) in enumerate(eig):
            e, g, err = np.maximum(e, 0), u.T @ (c if v == 0 else c.T), []
            for lam in LAMS:
                w, rows = u @ (g / (e + lam)[:, None]), train if naive else new
                a, b = z[v][rows], z[1 - v][rows]
                miss = (b - b.mean(0)) - (a - a.mean(0)) @ w
                if naive:
                    p = (a - a.mean(0)) @ u
                    miss = miss / (1 - 1 / len(a) - (p**2 / (e + lam)).sum(1) / len(a))[:, None]
                err.append((miss**2).sum())
            self.lam.append(float(LAMS[int(np.argmin(err))]))
            half.append(u / np.sqrt(e + self.lam[v]) @ u.T)
            back.append(u * np.sqrt(e + self.lam[v]) @ u.T)
        u, self.rho, vt = np.linalg.svd(half[0] @ c @ half[1])
        self.scores, self.patterns = [half[0] @ u, half[1] @ vt.T], [u.T @ back[0], vt @ back[1]]
        self.eig, self.half, self.back = [(np.maximum(e, 0)[::-1], u[:, ::-1]) for e, u in eig], half, back

    def change(self, path, much, shared=False):
        """The two changed codes; shared: FLAIR's in T1's numbers, half of each trip."""
        out = []
        for v, z in enumerate(self.z):
            a, p = self.scores[v], self.patterns[0 if shared else v]
            if path == "trip":
                w = np.minimum(self.rho, 1) ** (2 * much)
            elif path == "agree":
                w = (np.arange(len(self.rho)) < much) * 1.0
            elif path == "random":
                q = np.linalg.qr(np.random.default_rng([474, v]).normal(size=self.half[v].shape))[0][:, :much]
                a, p, w = self.half[v] @ q, q.T @ self.back[v], np.ones(much)
            else:
                e, u = self.eig[v]
                a, p, w = u, u.T, (np.arange(len(e)) < much) * 1.0 if path == "strong" else (e / (e + self.lam[v])) ** (2 * much)
            out.append((z @ a * w) @ p)
        return out


# ---- agreement
def guess(x, y, fit, new):
    """read420.ridge: each column of y from x, the penalty by leaving one person of the fit out."""
    import read420 as A

    return A.ridge(x @ x.T, y, fit, new)


def agreement(codes, fit, new):
    """Per new person: misses and spread of each code guessed from the other, all numbers scaled alike, and for the 64 strongest directions."""
    out = np.empty((2, 2, 2, len(new)))
    z = [scaled(c, fit) for c in codes]
    for v in range(2):
        y = z[v]
        _, s, vt = np.linalg.svd(y[fit], full_matrices=False)
        n = min(TOP, int((s > s[0] * 1e-6).sum()))
        for i, t in enumerate((y, y @ (vt[:n].T / s[:n]) * len(fit) ** .5)):
            g = guess(z[1 - v], t, fit, new)
            out[i, v] = ((t[new] - g) ** 2).mean(1), ((t[new] - t[fit].mean(0)) ** 2).mean(1)
    return out


# ---- the paper's reader on a changed code
def gram(z, fit):
    z = scaled(z, fit)
    return z @ z.T


def reading(p, w, m, k, wide):
    import read420 as A

    import bias304 as F

    return F.unread(w, m[p.held], A.predicted(p, k, np.full(5, float(wide)), m)[p.held])


def swapped(p, w, m, codes_by_fold, a, b):
    """Reader fitted on scan a's codes, used on scan b's codes of the people left out."""
    import score260
    import read384 as Q

    import bias304 as F

    grid, pred, n = score260.GRIDS["wide"], np.zeros(m.shape), len(m)
    for (fit, out), codes in zip(p.folds, codes_by_fold):
        x = np.vstack([scaled(codes[a], fit), scaled(codes[b], fit)])
        pred[out], *_ = score260.kprime_columns(Q.kernel_of(x @ x.T, 512.0, fit, n + out, grid), m[fit], grid["ridge"])
    return F.unread(w, m[p.held], pred[p.held])


def points(kind, seed):
    """What is made of this network's codes: (path, how much), and whether each scan is read alone too."""
    if kind in FULL:
        return [("untouched", 0), *((q, x) for q, v in PATHS.items() for x in v if kind == "big" or q in ("trip", "loud")), *([("naive", 1)] if kind == "big" else [])]
    return [("untouched", 0), ("trip", 1)]


def one(kind, seed, p, code=None, folder=None, just=None):
    """Everything of one network; group sums a resample and, for agreement, sums a person (kept in /data)."""
    import read420 as A

    import bias304 as F

    path = (folder or O / "parts") / f"{kind}_{seed}.npz"
    if path.exists():
        return
    code = np.load(O / f"local/{kind}_{seed}.npz")["clean"] if code is None else code
    w, m, train, new = F.weights(int(p.held.sum()), p.seed), A.scaled(p), np.flatnonzero(~p.held), np.flatnonzero(p.held)
    at, z, out = np.full(len(p.held), -1), [scaled(c, train) for c in code], {}
    at[new] = np.arange(len(new))
    steps = {}
    for name, naive in (("step", False), ("naive", True)):
        if naive and kind != "big":
            continue
        steps[name] = [Step(z, train, np.intersect1d(new, fit), naive) for fit, _ in p.folds]
        out[f"{name}|lam"], out[f"{name}|rho"] = np.array([s.lam for s in steps[name]]), np.array([s.rho for s in steps[name]])
    # how strongly each pair of directions agrees in new people who were not used, against the training people
    r = lambda s, rows: np.array([np.corrcoef(a, b)[0, 1] for a, b in zip((z[0][rows] @ s.scores[0]).T, (z[1][rows] @ s.scores[1]).T)])
    out["pairs|new"], out["pairs|training"] = (np.mean([r(s, rows(o)) for s, (_, o) in zip(steps["step"], p.folds)], 0) for rows in (lambda o: np.intersect1d(new, o), lambda o: train))
    for q, x in just or points(kind, seed):
        made = [list(z)] * 5 if q == "untouched" else [s.change("trip" if q == "naive" else q, x) for s in steps["naive" if q == "naive" else "step"]]
        name = f"{q}|{x}"
        far = np.empty((2, 2, 2, len(new)))
        for (fit, o), c in zip(p.folds, made):
            t = np.intersect1d(new, o)
            far[..., at[t]] = agreement(c, np.intersect1d(new, fit), t)
        out[f"{name}|agree"] = far
        k = [np.stack([gram(c[v], fit) for (fit, _), c in zip(p.folds, made)]) for v in range(2)]
        out[f"{name}|side"] = reading(p, w, m, k[0] + k[1], 1024)
        if q in ("untouched", "trip"):
            out[f"{name}|T1"], out[f"{name}|FLAIR"] = reading(p, w, m, k[0], 512), reading(p, w, m, k[1], 512)
        if kind in TIED and q == "untouched":
            out[f"{name}|T1 to FLAIR"], out[f"{name}|FLAIR to T1"] = swapped(p, w, m, made, 0, 1), swapped(p, w, m, made, 1, 0)
        if q == "trip" and x == 1:
            both = [s.change("trip", .5, shared=True) for s in steps["step"]]
            out[f"{name}|T1 to FLAIR"], out[f"{name}|FLAIR to T1"] = swapped(p, w, m, both, 0, 1), swapped(p, w, m, both, 1, 0)
        if q == "agree" and x in SORTED:  # the directions cut off, and both parts beside each other
            rest = [[a - b for a, b in zip(z, c)] for c in made]
            k2 = [np.stack([gram(c[v], fit) for (fit, _), c in zip(p.folds, rest)]) for v in range(2)]
            out[f"rest {x}|side"], out[f"both parts {x}|side"] = reading(p, w, m, k2[0] + k2[1], 1024), reading(p, w, m, k[0] + k[1] + k2[0] + k2[1], 2048)
    assert all(np.isfinite(x).all() for x in out.values())
    np.savez(path, **out)
    print("READ", kind, seed, flush=True)


# ---- stage 471's two measures as they were, for the gate and the paper
def as_before(kind, seed, p):
    path = O / f"before/{kind}_{seed}.npz"
    if path.exists():
        return
    import proxy471 as X

    code, fit, new, out = np.load(O / f"local/{kind}_{seed}.npz")["clean"].astype(np.float64), np.flatnonzero(~p.held), np.flatnonzero(p.held), {}
    for v, name in ((0, "T1 to FLAIR"), (1, "FLAIR to T1")):  # .68 / .54 / .46 is the first
        a, b = scaled(code[v], fit), scaled(code[1 - v], fit)
        g = guess(a, b, fit, new)
        out[f"A|{name}"] = np.stack([((b[new] - g) ** 2).sum(1), ((b[new] - b[new].mean(0)) ** 2).sum(1)])
        unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
        out[f"found|{name}"] = (unit(g) @ unit(b[new]).T).argmax(1) == np.arange(len(new))
        c = unit(a[new] - a[new].mean(0)) @ unit(b[new] - b[new].mean(0)).T
        out[f"found without a line|{name}"] = c.argmax(1) == np.arange(len(new))
    a, b = (scaled(c, fit)[new] for c in code)
    out["number by number"] = np.array([np.corrcoef(x, y)[0, 1] for x, y in zip(a.T, b.T)])
    folds = [new[np.random.default_rng(471).permutation(len(new)) % 10 == f] for f in range(10)]
    for v in range(2):
        miss, spread = np.empty(len(p.held)), np.empty(len(p.held))
        for f in folds:
            t = np.setdiff1d(new, f)
            z = X.scaled(code[1 - v], t)
            i, j = X.errors(z @ z.T, X.leading(X.scaled(code[v], t), t), t, f)
            miss[f], spread[f] = i.mean(1), j.mean(1)
        out[f"B|{v}"] = np.stack([miss[new], spread[new]])
    np.savez(path, **out)


# ---- codes
def network(kind, seed, view):
    import look471 as L
    import score439 as S
    import torch
    import warm

    if kind in HERS:
        return L.network(kind, seed, view)
    if kind in OLD:
        net, residual = S.network(OLD[kind], seed, view)
        assert residual is None
        return net
    s, p = torch.load(O / f"nets/{kind}_{seed}.pt", map_location="cpu"), "encoder." if view == "t1" else "encoder_v1."
    assert s["step"] == 20000
    net = warm.FlatEncoder(1, 96, 512)
    net.load_state_dict({k.removeprefix(p): v for k, v in s["model"].items() if k.startswith(p)})
    return net.net.eval()


def codes():
    import look471 as L
    import torch

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    p, at = L.rows_of()
    out = {n: np.empty((2, len(at), 512), np.float32) for n in NETS}
    for v, view in enumerate(VIEWS):
        bank, nets = np.load(L.L / f"scan_{view}.npy", mmap_mode="r"), {n: network(*n, view).cuda() for n in NETS}
        with torch.no_grad():
            for i in range(0, len(at), 16):
                j = slice(i, min(i + 16, len(at)))
                x = torch.from_numpy(np.asarray(bank[at[j]], np.float32)).cuda()[:, None]
                for n, net in nets.items():
                    out[n][v, j] = net(x).cpu().numpy()
        print(view, "done", flush=True)
    (O / "local").mkdir(mode=0o700, exist_ok=True)
    for (k, s), x in out.items():
        assert np.isfinite(x).all()
        np.savez(O / f"local/{k}_{s}.npz", clean=x)


def read(jobs):
    from joblib import Parallel, delayed

    import align474 as me
    import look471 as L

    p = L.people()
    for f in ("parts", "before"):
        (O / f).mkdir(exist_ok=True)
    Parallel(n_jobs=jobs)([delayed(me.as_before)(*n, p) for n in NETS])
    print("BEFORE DONE", flush=True)
    Parallel(n_jobs=jobs)([delayed(me.one)(*n, p) for n in sorted(NETS, key=lambda n: n[0] not in FULL)])
    print("READ DONE", flush=True)


if __name__ == "__main__":
    import align474 as me

    a = sys.argv[1]
    if a == "answer":
        import answer474

        answer474.answer()
    else:
        {"codes": me.codes, "read": lambda: me.read(int((sys.argv[2:] or [6])[0]))}[a]()
