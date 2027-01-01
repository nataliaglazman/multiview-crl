"""Stage 311 (rules in causal/stage311/NOTES.md, written 22 Dec 2026 11:45, before this code or any result): the split of
a 1 mm code into what the 2 mm codes predict (coarse), what the other 1 mm model adds (both), what only its own model's
other training runs add (only) and the rest. Shared by the simulation (sim311.py) and the scorer (score311.py), so both
run the same code.

Everything returned is an aggregate over people, except the predicted parts Q, which the scorer keeps on the cluster.
"""

import itertools

import numpy as np
from scipy.linalg.blas import dsymm
from scipy.linalg.lapack import dpotrf, dpotri

SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
GRID = ((1 / 64, 1 / 16, 0.25, 1.0), (0.03, 0.3, 3.0, 30.0))  # the RBF's gamma times 1 / width; the penalty
GRID207 = ((0.25, 1.0, 4.0), (0.03, 0.3, 3.0))  # stage 188's and 207's (gate R)
FOLDS, SPLIT_SEED = 5, 188
BOOT, BOOT_SEED = 1000, 311
N_DIR = 3
RES, RES_BLOCK = 192, 96  # the 1 mm bank's edge, and its 2 mm blocks
GRID_1MM, ORIGIN_MM = (181, 217, 181), (-90.0, -126.0, -72.0)  # adni_bank.py: the scans' grid before its centre box
EPS_DETAIL = 1e-3


# --- the reader ----------------------------------------------------------------------------------------------------


def fold_labels(n, k=FOLDS, seed=SPLIT_SEED):
    """Stage 188's folds."""
    labels = np.arange(n) % k
    np.random.default_rng(seed).shuffle(labels)
    return labels


def standardized(fit, *others):
    mean, sd = fit.mean(0), fit.std(0) + 1e-12
    return [(a - mean) / sd for a in (fit, *others)]


def square_distance(a, b):
    return np.maximum((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T, 0.0)


def predict(x, y, x_new, labels, grid=GRID):
    """Stage 188's shared_part: y's part that x predicts by RBF kernel ridge, training rows out of fold (the grid point
    with the least out-of-fold error, the first one on ties), new rows from a fit on all training rows. Each fit centres
    y on its own rows. Same numbers as fitting every fold: with A = (K + penalty)^-1 the residual of a held fold F is
    A_FF^-1 (A y)_F, and the centring enters through the same formula for a column of ones."""
    n, k = y.shape
    order = np.argsort(labels, kind="stable")
    edges = np.concatenate([[0], np.cumsum(np.bincount(labels))])
    xo, yo = x[order], y[order]
    width = x.shape[1]
    d, d_new = square_distance(xo, xo), square_distance(x_new, xo)
    rhs = np.asfortranarray(np.column_stack([yo, np.ones(n)]))
    total = yo.sum(0)
    best = None
    for g in grid[0]:
        kernel = np.exp(-g / width * d)
        for a in grid[1]:
            m = np.asfortranarray(kernel)
            m.flat[:: n + 1] += a
            m, info = dpotrf(m, lower=1, overwrite_a=1)
            if info != 0:
                raise np.linalg.LinAlgError(f"dpotrf {info}")
            m, _ = dpotri(m, lower=1, overwrite_c=1)
            coef = dsymm(1.0, m, rhs, side=0, lower=1)
            oof = np.empty_like(yo)
            for lo, hi in zip(edges[:-1], edges[1:]):
                block = np.tril(m[lo:hi, lo:hi])
                block = block + np.tril(block, -1).T
                e = np.linalg.solve(block, coef[lo:hi])
                mu = (total - yo[lo:hi].sum(0)) / (n - (hi - lo))
                oof[lo:hi] = (yo[lo:hi] - e[:, :k]) - np.outer(1.0 - e[:, k], mu) + mu
            err = float(((yo - oof) ** 2).sum())
            if best is None or err < best[0]:
                best = (err, g, a, oof, coef)
    _, g, a, oof, coef = best
    mu = yo.mean(0)
    new = np.exp(-g / width * d_new) @ (coef[:, :k] - np.outer(coef[:, k], mu)) + mu
    out = np.empty_like(oof)
    out[order] = oof
    return out, new, (g, a)


# --- shares and their resamples ------------------------------------------------------------------------------------


def ss(r):
    return float(((r - r.mean(0)) ** 2).sum())


def resample_counts(n, b=BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(b)]).astype(np.float64)


def ss_boot(r, counts):
    n = counts.sum(1)
    s1, s2 = counts @ r, counts @ (r**2)
    return (s2 - s1**2 / n[:, None]).sum(1)


class Target:
    """One code (one seed, one scan): z on the training and new people, standardized on the training people. Steps take
    away what a set of partners predicts; every step's share is of z's variance among the new people."""

    def __init__(self, z, labels, counts, grid=GRID):
        self.z, self.labels, self.counts, self.grid = z, labels, counts, grid
        self.total, self.total_boot = ss(z[1]), ss_boot(z[1], counts)

    def step(self, left, x):
        """left: (training, new) what is left over; x: (training, new) partners. Returns the share, its resamples, the
        predicted part, the new remainder and the grid point."""
        q_tr, q_new, hyper = predict(x[0], left[0], x[1], self.labels, self.grid)
        rest = (left[0] - q_tr, left[1] - q_new)
        share = (ss(left[1]) - ss(rest[1])) / self.total
        boot = (ss_boot(left[1], self.counts) - ss_boot(rest[1], self.counts)) / self.total_boot
        return {"share": share, "boot": boot, "part": (q_tr, q_new), "left": rest, "hyper": hyper}


def join(codes, picks, v):
    """picks: [(kind, seed, or (kind, seed, 'other scan'))]: their codes side by side, (training, new)."""
    out = []
    for i in (0, 1):
        out.append(np.hstack([codes[p[0]][p[1]][i][v if len(p) == 2 else 1 - v] for p in picks]))
    return tuple(out)


def others_away(t, codes, v, coarse, both):
    """Coarse, then both, then a second look at all of them together. Returns the two shares and the remainder."""
    first = t.step(t.z, join(codes, coarse, v))
    return others_after(t, codes, v, first, coarse, both)


def others_after(t, codes, v, first, coarse, both):
    second = t.step(first["left"], join(codes, both, v))
    third = t.step(second["left"], join(codes, coarse + both, v))
    return {"coarse": (first["share"], first["boot"]),
            "both": (second["share"] + third["share"], second["boot"] + third["boot"]),
            "second_look": (third["share"], third["boot"]), "left": third["left"], "first": first,
            "hyper": [first["hyper"], second["hyper"], third["hyper"]]}


def study(codes, kind, other, coarse_kinds, seed, v, labels, counts, bridge=None, control=True, wide=None,
          cross_scan=True):
    """Everything read for one target. codes: kind -> seed -> (training (views, n, units), new (views, m, units)), each
    unit standardized on the training people. Returns (numbers: name -> (share, resamples)), the 'only' part and the
    grid points."""
    rest = [s for s in SEEDS if s != seed]
    t = Target((codes[kind][seed][0][v], codes[kind][seed][1][v]), labels, counts)
    coarse = [(k, s) for k in coarse_kinds for s in rest]
    o = others_away(t, codes, v, coarse, [(other, s) for s in rest])
    only = t.step(o["left"], join(codes, [(kind, s) for s in rest], v))
    zero = (1 - o["coarse"][0] - o["both"][0] - only["share"], 1 - o["coarse"][1] - o["both"][1] - only["boot"])
    out = {"coarse": o["coarse"], "both": o["both"], "second_look": o["second_look"],
           "only": (only["share"], only["boot"]), "rest": zero}
    if bridge is not None:
        b = t.step(o["left"], join(codes, [(bridge, s) for s in rest], v))
        out["bridge"] = (b["share"], b["boot"])
    if cross_scan:
        c = t.step(o["left"], join(codes, [(kind, s, "other scan") for s in rest], v))
        out["only_from_other_scan"] = (c["share"], c["boot"])
    if control:
        after = {"after_other": [], "after_own": []}
        for a, b in itertools.permutations(rest):
            for name, k in (("after_other", other), ("after_own", kind)):
                r = others_after(t, codes, v, o["first"], coarse, [(k, a)])
                e = t.step(r["left"], join(codes, [(kind, b)], v))
                after[name].append((e["share"], e["boot"]))
        for name, pairs in after.items():
            out[name] = (float(np.mean([p[0] for p in pairs])), np.mean([p[1] for p in pairs], 0))
        out["excess"] = tuple(x - y for x, y in zip(out["after_other"], out["after_own"]))
    if wide:
        w = others_away(t, codes, v, coarse + [(k, s) for k in wide for s in rest], [(other, s) for s in rest])
        e = t.step(w["left"], join(codes, [(kind, s) for s in rest], v))
        out["coarse_wide"], out["both_wide"], out["only_wide"] = w["coarse"], w["both"], (e["share"], e["boot"])
    return out, only["part"], o["hyper"] + [only["hyper"]]


def over_seeds(per):
    """per: {(seed, view): (share, resamples)} -> (the median over seeds of the mean over views, the same in every
    resample, each seed's value)."""
    seeds = sorted({s for s, _ in per}, key=SEEDS.index)
    views = sorted({v for _, v in per})
    point = [float(np.mean([per[(s, v)][0] for v in views])) for s in seeds]
    boot = [np.mean([per[(s, v)][1] for v in views], 0) for s in seeds]
    return float(np.median(point)), np.median(boot, 0), point


def interval(boot):
    return [float(x) for x in np.percentile(boot, [2.5, 97.5])]


# --- the rules' words ----------------------------------------------------------------------------------------------


def rule_1a(point, lo, f, line):
    if point < line:
        return "no"
    return "yes" if lo > f else "unresolved"


def rule_1(point, lo, f, line, excess_lo):
    a = rule_1a(point, lo, f, line)
    if a != "yes":
        return a
    return "yes" if excess_lo > 0 else "not more than another run would miss"


def rule_2(d, lo, hi, margin=0.02):
    if d >= margin:
        return "contrastive" if lo > 0 else "unresolved"
    if d <= -margin:
        return "autoencoder" if hi < 0 else "unresolved"
    return "about the same"


def rule_3(rho, lo, hi):
    if rho >= 0.5 and lo > 0.2:
        return "mostly the training"
    if rho <= 0.2 and hi < 0.5:
        return "mostly the network"
    return "part, or unresolved"


# --- directions ----------------------------------------------------------------------------------------------------


def directions(parts, n_dir=N_DIR):
    """parts: seed -> (training (n, units), new (m, units)), one model and scan. The seeds' parts side by side, their
    top principal components fitted on the training people. Returns scores (n + m, n_dir), unit variance on the training
    people, each direction's share of the parts' variance (new people), per seed the correlation between that seed's
    contribution and the other seeds' (new people), and those contributions (they add up to the scores)."""
    p_tr = np.hstack([parts[s][0] for s in SEEDS])
    p_new = np.hstack([parts[s][1] for s in SEEDS])
    mu = p_tr.mean(0)
    lam, vec = np.linalg.eigh((p_tr - mu).T @ (p_tr - mu) / len(p_tr))
    vec = vec[:, ::-1][:, :n_dir]
    vec = vec * np.sign(vec[np.abs(vec).argmax(0), np.arange(n_dir)])
    x = np.vstack([p_tr, p_new]) - mu
    scores = x @ vec
    new = np.arange(len(p_tr), len(x))
    share = scores[new].var(0) / x[new].var(0).sum()
    edges = np.cumsum([0] + [parts[s][0].shape[1] for s in SEEDS])
    pieces = [x[:, a:b] @ vec[a:b] for a, b in zip(edges[:-1], edges[1:])]
    agree = np.array([[np.corrcoef(p[new, d], (scores - p)[new, d])[0, 1] for d in range(n_dir)] for p in pieces])
    sd = scores[: len(p_tr)].std(0)
    return scores / sd, share, agree, [p / sd for p in pieces]


# --- the scans -----------------------------------------------------------------------------------------------------


def pool2(x):
    """Sums over 2 x 2 x 2 blocks of the last three axes."""
    x = x[..., ::2, :, :] + x[..., 1::2, :, :]
    x = x[..., :, ::2, :] + x[..., :, 1::2, :]
    return x[..., :, :, ::2] + x[..., :, :, 1::2]


def standard_volume(image):
    """residual.standard over the whole box: zero outside the brain, z-scored inside it. Returns (volume, brain)."""
    image = np.asarray(image, dtype=np.float32)
    brain = image != 0
    inside = image[brain].astype(np.float64)
    out = np.where(brain, (image - np.float32(inside.mean())) / np.float32(inside.std()), np.float32(0))
    return out, brain


def block_maps(volume, brain):
    """Per 2 mm block: the mean of its brain voxels (brightness) and the log of their variance (fine detail), and how
    many of its eight voxels are brain."""
    c = pool2(brain.astype(np.float32))
    k = np.maximum(c, 1.0)
    mean = pool2(volume) / k
    var = np.maximum(pool2(volume**2) / k - mean**2, 0.0)
    return mean, np.log(var + EPS_DETAIL), c


def block_to_mni(ijk):
    """The centre of a 2 mm block of the 1 mm bank in MNI mm (adni_bank.centre_box: 181 is padded by 5, 217 cropped by
    12)."""
    out = []
    for i, n, o in zip(ijk, GRID_1MM, ORIGIN_MM):
        shift = (RES - n) // 2 if n < RES else -((n - RES) // 2)  # box index = scan index + shift
        out.append(o + (2 * i + 0.5) - shift)
    return tuple(float(x) for x in out)


class Correlation:
    """Running sums for the correlation of every block with every column, people added in chunks."""

    def __init__(self, blocks, columns):
        self.n, self.sx, self.sxx = 0, np.zeros(blocks), np.zeros(blocks)
        self.su, self.suu, self.sxu = np.zeros(columns), np.zeros(columns), np.zeros((blocks, columns))

    def add(self, x, u):
        x, u = np.asarray(x, dtype=np.float64), np.asarray(u, dtype=np.float64)
        self.n += len(x)
        self.sx += x.sum(0)
        self.sxx += (x**2).sum(0)
        self.su += u.sum(0)
        self.suu += (u**2).sum(0)
        self.sxu += x.T @ u

    def plus(self, other):
        out = Correlation(len(self.sx), len(self.su))
        for k in ("n", "sx", "sxx", "su", "suu", "sxu"):
            setattr(out, k, getattr(self, k) + getattr(other, k))
        return out

    def r(self):
        cov = self.sxu - np.outer(self.sx, self.su) / self.n
        vx = np.maximum(self.sxx - self.sx**2 / self.n, 1e-12)
        vu = np.maximum(self.suu - self.su**2 / self.n, 1e-12)
        return (cov / np.sqrt(np.outer(vx, vu))).T


def peaks(vol, mask, n=5, sep=4):
    """The n blocks with the largest |r|, at least sep blocks apart: [(block, MNI mm, r)]."""
    a = np.where(mask, np.abs(vol), 0.0)
    grid, out = np.indices(vol.shape), []
    for _ in range(n):
        idx = np.unravel_index(int(np.argmax(a)), vol.shape)
        if a[idx] <= 0:
            break
        out.append(([int(x) for x in idx], [round(x, 1) for x in block_to_mni(idx)], float(vol[idx])))
        a[sum((g - i) ** 2 for g, i in zip(grid, idx)) <= sep**2] = 0.0
    return out


def crop_at(vol, block, edge=64):
    """An edge^3 box of a 1 mm volume centred on a 2 mm block, moved inside the volume where it would leave it."""
    lo = [int(np.clip(2 * b + 1 - edge // 2, 0, RES - edge)) for b in block]
    return vol[tuple(slice(i, i + edge) for i in lo)], lo
