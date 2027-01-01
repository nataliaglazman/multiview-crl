"""Stage 303, second script: the main numbers again, without cost303.py, scikit-learn or the shared simulator.

    python recheck303.py        about a minute on 6 workers -> out/recheck.txt

1. A random 1,500 of the 36,000 saved estimates, simulated and estimated again in plain NumPy from the code files.
2. The numbers of R1, R2 and R3 from the saved table, by taking rows and columns one by one, with other random draws. The S1 seeds of 8
   and 10 units are drawn apart here, where cost303.py draws them together.
3. The 90 rows of result.json (one per code and scan) against the saved table, and R2 with the price that the rules quoted (.068 / .655)."""

import csv
import json
import multiprocessing as mp
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

np.seterr(all="ignore")  # the Mac's maths library raises false alarms in products; every result is checked to be finite
H = Path(__file__).resolve().parent
NAME = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos{}_abl_codebatch_predict1_c{}_20k_a100_s{}.npz"
FILES = {"s1_c8": ("_s279s1", 8), "s1_c10": ("_s279s1", 10), "main_c8": ("_s279m", 8), "main_c10": ("", 10)}


def study(z, t, drives):
    a, b, c = [np.random.default_rng(s) for s in np.random.SeedSequence(t).spawn(5)[:3]]
    sign, tab = a.choice((-1.0, 1.0), size=7), b.standard_normal((3, len(z)))
    w = np.array([tab[0], 0.6 * tab[0] + 0.8 * tab[1], tab[2]]).T
    u, e = c.random(len(z)), c.standard_normal(len(z))
    part = (z - z.mean(0)) / z.std(0) * sign
    total = part.sum(1)
    if not drives:
        part = part[:, :6]
    index = (part.sum(1) - (total.mean() if drives else 0)) / total.std() + (w[:, 0] + w[:, 1]) / 3.2**0.5
    treated = u < 0.1 + 0.8 / (1 + np.exp(-index))
    return w, treated, index + 0.5 * w[:, 2] + e + treated


def effect(w, treated, y, own, code):
    """Doubly robust: who is treated (logistic) and each arm's outcome (ridge), both on x and 128 kernel features, five folds."""
    x, n = np.c_[w, own, code], len(y)
    k = x.shape[1] - code.shape[1]
    prob, out = np.empty(n), np.empty((2, n))
    order = np.random.RandomState(0).permutation(n)
    for f in range(5):
        test = np.zeros(n, bool)
        test[order[f * n // 5 : (f + 1) * n // 5]] = True
        m, s = x[~test].mean(0), x[~test].std(0)
        s[k:] = np.sqrt((s[k:] ** 2).mean())
        q = (x - m) / s
        base = q[~test][np.random.RandomState(f).permutation(n - test.sum())[:128]]
        kernel = lambda a: np.exp(-((a**2).sum(1)[:, None] + (base**2).sum(1) - 2 * a @ base.T) / x.shape[1])
        lam, v = np.linalg.eigh(kernel(base))
        g = np.c_[q, kernel(q) @ (v / np.sqrt(np.maximum(lam, 1e-12))) @ v.T, np.ones(n)]
        pen = np.r_[np.ones(g.shape[1] - 1), 0]
        tr, a = g[~test], treated[~test].astype(float)
        beta = np.zeros(g.shape[1])
        for _ in range(50):  # Newton's method until it stands still
            p = 1 / (1 + np.exp(-tr @ beta))
            step = np.linalg.solve((tr * (p * (1 - p))[:, None]).T @ tr + np.diag(pen), tr.T @ (p - a) + pen * beta)
            beta -= step
            if np.abs(step).max() < 1e-10:
                break
        prob[test] = 1 / (1 + np.exp(-g[test] @ beta))
        for arm in (0, 1):
            r = tr[a == arm]
            out[arm, test] = g[test] @ np.linalg.solve(r.T @ r + np.diag(pen), r.T @ y[~test][a == arm])
    prob = np.clip(prob, 0.025, 0.975)
    score = out[1] - out[0] + np.where(treated, (y - out[1]) / prob, -(y - out[0]) / (1 - prob))
    return score.mean() - 1


def again(row):
    condition, given, group, seed, scan, task, saved = row
    d = np.load(H.parent / NAME.format(*FILES[group], seed), allow_pickle=False)
    z = d["z_content"].astype(float)
    w, treated, y = study(z, int(task), condition == "on")
    return effect(w, treated, y, z[:, 6:7] if given == "1" else z[:, :0], d["emb_view1" if scan == "T1" else "emb_view2"].astype(float)) - float(saved)


def main():
    with (H / "out/codes.csv").open() as f:
        rows = [tuple(r.values())[:7] for r in csv.DictReader(f)]
    assert len(rows) == 36000 == len({r[:6] for r in rows})
    pick = np.random.default_rng(1).choice(len(rows), 1500, replace=False)
    with mp.get_context("spawn").Pool(6) as p:
        gap = np.array(p.map(again, [rows[i] for i in pick], chunksize=25))
    assert np.isfinite(gap).all()
    L = [f"1. 1,500 estimates made again in plain NumPy: largest difference {abs(gap).max():.1e}, mean {gap.mean():+.1e}"]

    seeds = {g: sorted({int(r[3]) for r in rows if r[2] == g}) for g in FILES}
    e = {(c, k, g, v): np.full((len(seeds[g]), 100), np.nan) for c in ("on", "off") for k in "01" for g in FILES for v in ("T1", "FLAIR")}
    for c, k, g, s, v, t, x in rows:
        e[c, k, g, v][seeds[g].index(int(s)), int(t)] = float(x)
    o = {}
    with (H / "out/controls.csv").open() as f:
        for r in csv.DictReader(f):
            o.setdefault((r["condition"], r["arm"]), np.full(100, np.nan))[int(r["task"])] = float(r["error"])
    un = json.loads((H / "out/unread.json").read_text())
    left = o["on", "six"] - o["on", "seven"] - o["off", "six"] + o["off", "seven"]
    share, saved = un["not_predicted_by_the_six_others"], json.loads((H / "out/result.json").read_text())
    rng, worst = np.random.default_rng(2), 0.0
    D = [{**{g: rng.integers(len(seeds[g]), size=len(seeds[g])) for g in ("s1_c8", "s1_c10", "main_c10")}, "t": rng.integers(100, size=100)} for _ in range(4000)]
    for d in D:
        d["main_c8"] = d["s1_c8"]  # pairs at 8 units
    whole = {**{g: np.arange(len(seeds[g])) for g in FILES}, "t": np.arange(100)}
    word = lambda lo, hi: "inside .02" if -0.02 < lo and hi < 0.02 else "above 0" if lo > 0 else "neither"

    def line(name, f, old):
        nonlocal worst
        x, (lo, hi) = f(whole), np.percentile([f(d) for d in D], [2.5, 97.5])
        worst = max(worst, abs(x - old[0]))
        L.append(f"   {name:34s} {x:+.4f} [{lo:+.4f}, {hi:+.4f}] {word(lo, hi)}; first script {old[0]:+.4f} [{old[1]:+.4f}, {old[2]:+.4f}] {word(*old[1:])}")

    L.append(f"2. Saved table, 4,000 other draws. Price {left.mean() / share:.4f} = {left.mean():.4f} / {share:.4f}")
    for v in ("T1", "FLAIR"):
        old, u = saved["rules"][v], {g: np.array([1 - (1 - un["codes"][f"{g} {s} {v}"]["unread"][6]) for s in seeds[g]]) for g in FILES}
        take = lambda c, k, g, d: e[c, k, g, v][d[g]][:, d["t"]].mean()
        for n in (8, 10):
            gap_ = lambda c, k, d, n=n: take(c, k, f"s1_c{n}", d) - take(c, k, f"main_c{n}", d)
            line(f"R1 {v} {n} units: G (on)", lambda d: gap_("on", "0", d), old[f"G_on_{n}"])
            line(f"R1 {v} {n} units: D", lambda d: gap_("on", "0", d) - gap_("off", "0", d), old[f"D_{n}"])
            line(f"R3 {v} {n} units: D, given", lambda d: gap_("on", "1", d) - gap_("off", "1", d), old[f"D_given_{n}"])
        gone = lambda d: np.mean([take("on", "0", g, d) - take("on", "1", g, d) - take("off", "0", g, d) + take("off", "1", g, d) for g in ("s1_c8", "s1_c10")])
        rule = lambda d: left[d["t"]].mean() / share * np.mean([u[g][d[g]].mean() for g in ("s1_c8", "s1_c10")])
        line(f"R2 {v}: C", gone, old["C"])
        line(f"R2 {v}: price x U", rule, old["rule_for_C"])
        line(f"R2 {v}: C minus rule", lambda d: gone(d) - rule(d), old["C_minus_rule"])
    L.append(f"   largest difference between the two scripts' means {worst:.1e}")
    off_by = []
    for r in saved["codes"]:
        g, s = r["code"].rsplit("_s", 1)
        m = {(c, k): e[c, k, g, r["scan"]][seeds[g].index(int(s))].mean() for c in ("on", "off") for k in "01"}
        off_by += [r["bias_on"] - m["on", "0"], r["bias_off"] - m["off", "0"], r["bias_on_given"] - m["on", "1"], r["bias_off_given"] - m["off", "1"]]
    L.append(f"3. result.json: {len(saved['codes'])} rows, {len({r['code'] for r in saved['codes']})} codes; largest difference from the table {max(map(abs, off_by)):.1e}")
    for g in FILES:
        for v in ("T1", "FLAIR"):
            c = (e["on", "0", g, v] - e["on", "1", g, v] - e["off", "0", g, v] + e["off", "1", g, v]).mean()
            q = left.mean() / share * np.mean([un["codes"][f"{g} {s} {v}"]["unread"][6] for s in seeds[g]])
            L.append(f"   {g:8s} {v:5s} goes when the true value is given {c:.4f}, price x unread share {q:.4f}, difference {c - q:+.4f}")
    for v in ("T1", "FLAIR"):
        un6 = {g: np.array([un["codes"][f"{g} {s} {v}"]["unread"][6] for s in seeds[g]]) for g in FILES}
        f = lambda d: np.mean([(e["on", "0", g, v] - e["on", "1", g, v] - e["off", "0", g, v] + e["off", "1", g, v])[d[g]][:, d["t"]].mean() - 0.068 / 0.655 * un6[g][d[g]].mean() for g in ("s1_c8", "s1_c10")])
        lo, hi = np.percentile([f(d) for d in D], [2.5, 97.5])
        L.append(f"   R2 {v} with the quoted price .104: C minus rule {f(whole):+.4f} [{lo:+.4f}, {hi:+.4f}] {word(lo, hi)}")
    (H / "out/recheck.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
