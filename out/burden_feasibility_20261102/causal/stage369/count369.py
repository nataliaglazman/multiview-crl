"""Stage 369, the second count (check 7): the numbers that decide, worked out again with separately written code (nothing imported from hip369, adni360, core360 or the older readers).

  python count369.py WORK RESULT.json [--jobs 16] [--out TXT]

From WORK it takes the table, the groups, the two codes, which 400 people each draw took and the noise of the noisy copies. It reads the volume from the codes itself (both readers, same people held out), splits the difference with least
squares, and finds differences with an ordinary t test instead of shuffled groups.
"""
import argparse
import json
import os
from multiprocessing import get_context
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from scipy import linalg, stats
from scipy.spatial.distance import cdist

CODES = {"C2|T1": [f"C2_T1_{s}" for s in ("42", "1", "2")], "R1|both": [f"R1_both_{s}" for s in ("42", "1", "2")]}
COMPARE = {"APOE4 carriers": ("group_apoe4", ("group_age", "group_male")), "amyloid": ("group_amyloid", ("group_age", "group_male", "group_apoe4"))}
G = {}


def z1(x):
    return (x - x.mean(0)) / x.std(0)


def volume_and_rest():
    names, t = [str(n) for n in G["names"]], z1(G["table"].astype(float))
    of = lambda *c: sum(t[:, names.index(f"ST{k}")] for k in c)  # noqa: E731
    v = z1(of("29SV", "88SV"))
    near = [of("12SV", "71SV"), of("24TA", "83TA")]
    far = [of("154SV", "152SV"), of("37SV", "96SV"), of("61SV", "120SV", "53SV", "112SV", "16SV", "75SV", "42SV", "101SV"), of("32TA", "91TA", "40TA", "99TA", "58TA", "117TA", "26TA", "85TA"),
           of("56TA", "115TA", "55TA", "114TA", "15TA", "74TA"), of("57TA", "116TA", "31TA", "90TA", "59TA", "118TA", "52TA", "111TA"), of("35TA", "94TA", "23TA", "82TA", "38TA", "97TA", "48TA", "107TA"), of("128SV"),
           t[:, names.index("ST37SV")] - t[:, names.index("ST96SV")]]
    one = np.ones(len(v))
    fit = lambda cols: (lambda a: a @ np.linalg.lstsq(a, v, rcond=None)[0])(np.column_stack([one, *map(z1, cols)]))  # noqa: E731
    p, q = fit(far), fit(far + near)
    return v, p, q - p, v - q


def loo_line(x, y, xh, penalties, centre=True):
    """Ridge on x with the penalty that predicts best when one row at a time is left out: normal equations in the smaller of the two forms."""
    mx, my = x.mean(0), y.mean()
    a, b, best = x - mx, y - my, None
    gram = a @ a.T if a.shape[0] <= a.shape[1] else a.T @ a
    for lam in penalties:
        inv = linalg.inv(gram + lam * np.eye(len(gram)))
        hat = gram @ inv if a.shape[0] <= a.shape[1] else a @ inv @ a.T
        left = (b - hat @ b) / (1 - np.diag(hat) - 1 / len(b))
        e = (left**2).mean()
        if best is None or e < best[0]:
            w = a.T @ (inv @ b) if a.shape[0] <= a.shape[1] else inv @ (a.T @ b)
            best = (e, w)
    return x @ best[1] + my - mx @ best[1], (xh - mx) @ best[1] + my


def straight(x, y, xh):
    s = x.std(0)
    ok = s > 1e-9
    a, b = (x[:, ok] - x[:, ok].mean(0)) / s[ok], (xh[:, ok] - x[:, ok].mean(0)) / s[ok]
    lam, v = linalg.eigh(a.T @ a)
    v = v[:, np.argsort(-lam)[:128]]
    a, b = a @ v, b @ v
    return loo_line(a, y, b, (a**2).sum() / 3 * 10.0 ** np.array([-4.5, -4, -3.5, -3, -2.5, -2, -1.5, -1]))[1]


def curved(x, y, xh):
    m, s = x.mean(0), x.std(0) + 1e-12
    a, b = (x - m) / s, (xh - m) / s
    first, there = loo_line(a, y, b, np.logspace(-3, 5, 17))
    left, best = y - first, None
    blocks = [slice(i, i + 32) for i in range(0, a.shape[1], 32)]
    dist = [(cdist(a[:, c], a[:, c], "sqeuclidean"), cdist(b[:, c], a[:, c], "sqeuclidean")) for c in blocks]
    whole = sum(d[0] for d in dist), sum(d[1] for d in dist)
    for g in 2.0 ** np.arange(-4, 3):
        for one in (True, False):
            k = np.exp(-g / a.shape[1] * whole[0]) if one else sum(np.exp(-g / 32 * d[0]) for d in dist) / len(dist)
            for ridge in 10.0 ** np.arange(-3, 3):
                inv = linalg.inv(k + ridge * np.eye(len(k)))
                beta = inv @ left
                e = ((beta / np.diag(inv)) ** 2).sum()
                if best is None or e < best[0]:
                    best = (e, g, one, beta)
    _, g, one, beta = best
    k = np.exp(-g / a.shape[1] * whole[1]) if one else sum(np.exp(-g / 32 * d[1]) for d in dist) / len(dist)
    return there + k @ beta


def read(task):
    key, split = task
    x, y, n = G[f"x_{key}"].astype(float), G["v"], len(G["v"])
    order, out = np.random.default_rng([369, 0, split]).permutation(n), np.empty((2, n))
    for h in np.array_split(order, 5):
        f = np.ones(n, bool)
        f[h] = False
        out[0, h], out[1, h] = straight(x[f], y[f], x[h]), curved(x[f], y[f], x[h])
    return key, out


def ols(y, t, c):
    """(coefficient of the group, spread left, t test's p)"""
    a = np.column_stack([t, np.ones(len(t)), c])
    inv = np.linalg.inv(a.T @ a)
    b = inv @ (a.T @ y)
    df = len(t) - a.shape[1]
    s = np.sqrt(((y - a @ b) ** 2).sum() / df)
    return b[0], s, 2 * stats.t.sf(abs(b[0]) / s / np.sqrt(inv[0, 0]), df)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work"), p.add_argument("result"), p.add_argument("--jobs", type=int, default=16), p.add_argument("--out")
    a = p.parse_args()
    with np.load(Path(a.work) / "data.npz") as d:
        G.update({k: d[k] for k in ("table", "names", "group_age", "group_male", "group_apoe4", "group_amyloid", *(f"x_{k}" for v in CODES.values() for k in v))})
    r = json.loads(Path(a.result).read_text())
    draws = np.load(Path(a.work) / "draws.npz")
    v, rest, near, own = volume_and_rest()
    G["v"] = v
    got = {}
    with get_context("fork").Pool(a.jobs) as pool:
        for key, out in pool.imap_unordered(read, [(k, s) for c in CODES.values() for k in c for s in range(r["splits"])]):
            got[key] = got.get(key, 0) + out / r["splits"]
    lines, size, hits = [], [], []

    def line(what, mine, theirs, found=False):
        (hits if found else size).append(abs(mine - theirs))
        lines.append(f"  {what:75s} {mine:+.4f}  the program {theirs:+.4f}")

    v_at, use = 2, {}  # the hippocampus is the third measure
    for c, ks in CODES.items():
        r2 = np.mean([[1 - ((v - got[k][q]) ** 2).mean() / v.var() for q in (0, 1)] for k in ks], 0)
        use[c] = int(r2[1] > r2[0])
        same = ("line", "curve")[use[c]] == r["reader"][c][v_at]
        lines.append(f"  {c}: R2 line {r2[0]:.4f}, curve {r2[1]:.4f}; the reader used is {'the same' if same else 'ANOTHER ONE'}")
        size.append(0.0 if same else 9.0)
        for q in (0, 1):
            line(f"{c}: R2 of V, {('line', 'curve')[q]}", r2[q], r["held"]["all"][c]["point"][q][v_at])
    for g, (what, given) in COMPARE.items():
        y, cov = G[what], np.column_stack([G[k] for k in given])
        ok = np.isfinite(y) & np.isfinite(cov).all(1)
        t = (y > 0).astype(float)
        e = r["groups"][g]
        assert ok.sum() == e["people"]
        whole = ols(v[ok], t[ok], cov[ok])
        way = np.sign(whole[0])
        for i, (n, part) in enumerate((("rest", rest), ("neighbours", near), ("own", own))):
            line(f"{g}: share of {n}", ols(part[ok], t[ok], cov[ok])[0] / whole[0], e["all"]["share"]["point"][i])
        line(f"{g}: d of V", way * whole[0] / whole[1], e["all"]["d V"]["point"][v_at])
        who, noise = draws[f"people_{g}"], draws[f"noise_{g}"]
        yes = lambda x, k: (lambda o: o[2] <= 0.05 and np.sign(o[0]) == way)(ols(x, t[k], cov[k]))  # noqa: E731
        line(f"{g}: V found", np.mean([yes(v[k], k) for k in who]), e["found"]["V"][v_at], True)
        for c, ks in CODES.items():
            q, d1, d2, f1, f2 = use[c], [], [], [], []
            for k in ks:
                x = got[k][q]
                b, s, _ = ols(x[ok], t[ok], cov[ok])
                corr = np.corrcoef(x[ok], v[ok])[0, 1] ** 2
                spread = np.sqrt(v[ok].var() * (1 / corr - 1))
                d1.append(way * b / s), d2.append(way * whole[0] / np.hypot(whole[1], spread))
                f1.append(np.mean([yes(x[j], j) for j in who])), f2.append(np.mean([yes(v[j] + spread * u, j) for j, u in zip(who, noise)]))
            line(f"{g}, {c}: d of the reading", np.mean(d1), e["all"]["d reading"][c]["point"][q][v_at])
            line(f"{g}, {c}: d of the noisy copy", np.mean(d2), e["all"]["d copy"][c]["point"][q][v_at])
            line(f"{g}, {c}: reading found", np.mean(f1), np.mean([z[q][v_at] for z in e["found"]["reading"][c]]), True)
            line(f"{g}, {c}: noisy copy found", np.mean(f2), np.mean([z[q][v_at] for z in e["found"]["copy"][c]]), True)
    good = max(size) <= 0.01 and max(hits) <= 0.03
    lines.append(f"CHECK 7 {'passes' if good else 'FAILS'}: shares, R2 and d differ by at most {max(size):.4f} (allowed .01), found by at most {max(hits):.4f} (allowed .03)")
    text = "SECOND COUNT\n" + "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="", flush=True)


if __name__ == "__main__":
    main()
