"""Stage 244's simulation (rules in causal/stage244/NOTES.md; synthetic only, no ADNI data).

Stage 108's generator through stage 113's module (via stage 242's noise242, whose TwoNN fast paths are checked against
stage 107's estimators), at ADNI's design: 1,412 subjects, the first 1,016 the training split, each view standardized
on them, everything read on the last 396. A world draws its subjects once (D shared latents, one of stage 150's four
bank-like conditions in turn); its three seeds and five widths share them; each seed and width gets its own sine map
and its own disagreement, sized to ADNI's held-out median noise ratio at that width (stage 242).

World types (the disagreement): E even noise (the calibrations' model; the null), U uneven views (even noise, one view
three times the other's variance), F few directions (independent noise confined to 10 random directions), S smooth
(each view adds its own sine map of the same latents), H half (half E's noise, half S's maps, by variance).

Per code, on the held-out subjects: dv = max(TwoNN(m + e), TwoNN(m - e)) - TwoNN(m); PR(e) (participation ratio);
R_N (each subject's e predicted by the mean e of its k nearest subjects in m; k = 5, 10, 20); described: TwoNN of
each view and of e, PR(m), e's components for 90%, the gain share, the realized noise ratio, and per width the
Spearman correlation of the subjects' disagreement lengths between seed pairs.

    python noise244.py worlds --type E --dims 5 7 --worlds 40 --out sim/worlds_E_a.json
    python noise244.py cuts sim/ --summary sim/cuts.txt --json sim/cuts.json
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage242"))
import noise242 as N242  # noqa: E402

T, WE = N242.T, N242.WE
N, N_FIT, N_READ = N242.N, N242.N_FIT, N242.N_READ
CONDITIONS = N242.CONDITIONS
WIDTHS = (32, 64, 128, 512, 1024)
SEEDS = 3
TYPES = ("E", "U", "F", "S", "H")  # a type keeps its index here in every RNG key
E_DIMS, ALT_DIMS = (5, 7, 10, 16), (10, 16)
FEW, UNEVEN = 10, 3.0
NEIGHBOURS = (5, 10, 20)
NU = {int(u): float(c["input_noise_ratio"])
      for u, c in json.loads((HERE.parent / "stage242/run/read.json").read_text())["calibrations"]["held"].items()}
HELD = np.arange(N_FIT, N)


def participation(x):
    """(trace C)^2 / trace(C^2) of the rows' covariance, from the Gram matrix (the same value)."""
    xc = x - x.mean(0)
    g = xc @ xc.T
    return float(np.trace(g) ** 2 / (g * g).sum())


def neighbour_r2(dist, e, k):
    d = dist.copy()
    np.fill_diagonal(d, np.inf)
    near = np.argpartition(d, k, axis=1)[:, :k]
    pred = e[near].mean(1)
    return float(1 - ((e - pred) ** 2).sum() / ((e - e.mean(0)) ** 2).sum())


def components_90(x):
    xc = x - x.mean(0)
    lam = np.clip(np.linalg.eigvalsh(xc @ xc.T)[::-1], 0, None)
    return int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.90) + 1)


def gain_share(m, e):
    mc, ec = m - m.mean(0), e - e.mean(0)
    b = (mc * ec).sum(0) / np.maximum((mc * mc).sum(0), 1e-300)
    return float(((b * b) * (mc * mc).sum(0)).sum() / (ec * ec).sum())


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def views(kind, c, units, d, sigma, nu, rng):
    """The shared sine map f and each view's disagreement of the given kind, sized before standardizing so that
    trace cov(e) / trace cov(m) is about nu (exactly so for E, as stage 108's codes); matched() then rescales it."""
    sds = [T.SD] * d
    w = rng.normal(0, T.phase_scale(sds, sigma), (d, units))
    f = np.sin(c @ w + rng.uniform(0, 2 * np.pi, units))
    target = nu / (1 - nu) * f.var(0).sum()  # the disagreement's trace, as stage 108's codes set it

    def noise(share, weights=(1.0, 1.0)):
        s2 = 4 * share * target / (units * sum(weights))  # trace cov(e) = units (s2 w1 + s2 w2) / 4
        return [np.sqrt(s2 * wv) * rng.standard_normal((N, units)) for wv in weights]

    def smooth(share):
        g = [np.sin(c @ rng.normal(0, T.phase_scale(sds, sigma), (d, units)) + rng.uniform(0, 2 * np.pi, units))
             for _ in range(2)]
        a = np.sqrt(share * target / ((g[0] - g[1]) / 2).var(0).sum())
        return [a * gv for gv in g]

    if kind == "E":
        parts = noise(1.0)
    elif kind == "U":
        parts = noise(1.0, (1.0, UNEVEN))
    elif kind == "F":
        q, _ = np.linalg.qr(rng.standard_normal((units, FEW)))
        s = np.sqrt(2 * target / FEW)  # each view's trace s^2 FEW, so trace cov(e) = s^2 FEW / 2
        parts = [s * rng.standard_normal((N, FEW)) @ q.T for _ in range(2)]
    elif kind == "S":
        parts = smooth(1.0)
    elif kind == "H":
        parts = [a + b for a, b in zip(noise(0.5), smooth(0.5))]
    else:
        raise ValueError(kind)
    return f, parts


def matched(f, parts, target):
    """Rescale the disagreement so that the held-out subjects' measured noise ratio (after standardizing on the
    training rows, as stage 107 measures it) equals target to 5e-4. Returns m and e over all rows."""
    lam = 1.0
    for _ in range(12):
        m, e = N242.m_e(np.stack([f + lam * p for p in parts]))
        nu = N242.ratio(m[HELD], e[HELD])
        if abs(nu - target) < 5e-4:
            return m, e
        lam *= np.sqrt((target / (1 - target)) / (nu / (1 - nu)))
    raise RuntimeError(f"noise ratio {nu:.4f} did not reach {target:.4f}")


def code_stats(m, e):
    m, e = m[HELD], e[HELD]
    x1, x2 = m + e, m - e
    rows = np.arange(N_READ)
    dist_m = N242.distance_matrix(m)
    t_m = N242.twonn_rows(dist_m, rows)
    t_1 = N242.twonn_rows(N242.distance_matrix(x1), rows)
    t_2 = N242.twonn_rows(N242.distance_matrix(x2), rows)
    out = {"t_m": t_m, "t_1": t_1, "t_2": t_2, "dv": max(t_1, t_2) - t_m, "dv_mean": (t_1 + t_2) / 2 - t_m,
           "t_e": N242.twonn_rows(N242.distance_matrix(e), rows), "pr_e": participation(e),
           "pr_m": participation(m), "k90_e": components_90(e), "gain": gain_share(m, e), "nu": N242.ratio(m, e)}
    for k in NEIGHBOURS:
        out[f"rn{k}"] = neighbour_r2(dist_m, e, k)
    return out, np.sqrt((e * e).sum(1))


def worlds(kind, dims, n_worlds, out):
    ti = TYPES.index(kind)
    results = []
    for d in dims:
        for wi in range(n_worlds):
            law, sigma = CONDITIONS[wi % len(CONDITIONS)]
            c = T.latents(N, [T.SD] * d, law, np.random.default_rng([2440, ti, d, wi]))  # subjects, shared
            per_width = {}
            for units in WIDTHS:
                rng = np.random.default_rng([2441, units, ti, d, wi])
                stats, lengths = zip(*(code_stats(*matched(*views(kind, c, units, d, sigma, NU[units], rng),
                                                           NU[units])) for _ in range(SEEDS)))
                per_width[str(units)] = {
                    "seeds": list(stats),
                    "size_spearman": [spearman(lengths[a], lengths[b]) for a, b in ((0, 1), (0, 2), (1, 2))],
                }
            results.append({"type": kind, "d": d, "law": law, "sigma": sigma, "world": wi, "widths": per_width})
        print(f"{kind} D {d}: {n_worlds} worlds done", flush=True)
    Path(out).write_text(json.dumps({"type": kind, "nu": NU, "worlds": results}) + "\n")


def load(directory):
    rows = []
    for p in sorted(Path(directory).glob("worlds_*.json")):
        rows += json.loads(p.read_text())["worlds"]
    return rows


def per_width_median(world, key):
    return {int(u): statistics.median(s[key] for s in v["seeds"]) for u, v in world["widths"].items()}


def pooled(world, pr_e):
    dv = per_width_median(world, "dv")
    pr = per_width_median(world, "pr_e")
    rn = per_width_median(world, "rn10")
    return {"s_v": statistics.median(dv.values()),
            "s_p": statistics.median(pr[u] / pr_e[u] for u in WIDTHS),
            "s_n": statistics.median(rn.values())}


def verdicts(p, cut):
    return {"rule1": "not even noise" if p["s_v"] <= cut["v_lo"] else
            "more than even noise" if p["s_v"] >= cut["v_hi"] else "as even noise",
            "rule2": "fewer directions" if p["s_p"] <= cut["p_lo"] else "as spread",
            "rule3": "tied to the person" if p["s_n"] >= cut["n_hi"] else "not shown"}


def cuts(directory, summary=None, out_json=None):
    rows = load(directory)
    e_rows = [w for w in rows if w["type"] == "E"]
    assert len(e_rows) == len(E_DIMS) * 40, len(e_rows)
    pr_e = {u: statistics.median(s["pr_e"] for w in e_rows for s in w["widths"][str(u)]["seeds"]) for u in WIDTHS}
    for w in rows:
        w["pooled"] = pooled(w, pr_e)
    q = lambda vals, p: float(np.quantile(np.array(vals), p))  # noqa: E731
    stat = {k: [w["pooled"][k] for w in e_rows] for k in ("s_v", "s_p", "s_n")}
    by_d = {d: {k: [w["pooled"][k] for w in e_rows if w["d"] == d] for k in stat} for d in E_DIMS}
    cut = {"v_lo": q(stat["s_v"], .05), "v_hi": q(stat["s_v"], .95), "p_lo": q(stat["s_p"], .05),
           "n_hi": q(stat["s_n"], .95)}
    rate = lambda d, name: {  # noqa: E731
        "v_lo": np.mean([v <= cut["v_lo"] for v in by_d[d]["s_v"]]),
        "v_hi": np.mean([v >= cut["v_hi"] for v in by_d[d]["s_v"]]),
        "p_lo": np.mean([v <= cut["p_lo"] for v in by_d[d]["s_p"]]),
        "n_hi": np.mean([v >= cut["n_hi"] for v in by_d[d]["s_n"]])}[name]
    moved = []
    for name, key, p, pick in (("v_lo", "s_v", .05, min), ("v_hi", "s_v", .95, max), ("p_lo", "s_p", .05, min),
                               ("n_hi", "s_n", .95, max)):
        if any(rate(d, name) > .10 for d in E_DIMS):
            cut[name] = pick(q(by_d[d][key], p) for d in E_DIMS)
            moved.append(name)
    # Correction 1 (17 Dec, before any ADNI read): rule 3's cut is 0, not the E worlds' 95th percentile, which called
    # the U and F worlds' plain noise "tied" (R_N under independent noise sits within .003 of -.1).
    cut["n_hi_e95"], cut["n_hi"] = cut["n_hi"], 0.0
    lines = [
        "Stage 244 simulation: pooled statistics over 32-1,024 units (S_V: larger single view minus m, TwoNN; "
        "S_P: PR(e) / PR_E; S_N: neighbour R2, k = 10), held-out protocol, ADNI's held-out noise ratios",
        "noise ratio per width: " + ", ".join(f"{u}: {NU[u]:.3f}" for u in WIDTHS),
        "PR_E (median PR(e) over the E worlds) per width: " + ", ".join(f"{u}: {pr_e[u]:.1f}" for u in WIDTHS),
        "",
        f"cuts from the {len(e_rows)} E worlds (D {', '.join(map(str, E_DIMS))} pooled): S_V not even noise <= "
        f"{cut['v_lo']:+.3f}, more than even noise >= {cut['v_hi']:+.3f}; S_P fewer directions <= {cut['p_lo']:.3f}; "
        f"S_N tied to the person >= {cut['n_hi']:+.3f} (correction 1; the E worlds' 95th percentile {cut['n_hi_e95']:+.3f} "
        "withdrawn)" + (f"; moved to the most conservative D: {moved}" if moved
                        else "; none moved (every D's false-call rate <= .10)"),
        "E false-call rates per D (not even / more / fewer directions / tied): " + "; ".join(
            f"D {d}: {rate(d, 'v_lo'):.2f} / {rate(d, 'v_hi'):.2f} / {rate(d, 'p_lo'):.2f} / {rate(d, 'n_hi'):.2f}"
            for d in E_DIMS),
        "",
        "type D | worlds | rule 1: not even / as even / more | rule 2: fewer | rule 3: tied | S_V median [5%, 95%] | "
        "S_P median | S_N median | realized nu (median) | gain share | size Spearman | k90(e) at 512 | TwoNN(e) at 512",
    ]
    power = {}
    for kind in TYPES:
        for d in sorted({w["d"] for w in rows if w["type"] == kind}):
            g = [w for w in rows if w["type"] == kind and w["d"] == d]
            v = [verdicts(w["pooled"], cut) for w in g]
            share = lambda rule, val: float(np.mean([x[rule] == val for x in v]))  # noqa: E731
            power[f"{kind}{d}"] = {"rule1_not_even": share("rule1", "not even noise"),
                                   "rule2_fewer": share("rule2", "fewer directions"),
                                   "rule3_tied": share("rule3", "tied to the person")}
            sv = [w["pooled"]["s_v"] for w in g]
            allseeds = lambda key, u=None: [s[key] for w in g for uu, x in w["widths"].items()  # noqa: E731
                                            if u is None or uu == str(u) for s in x["seeds"]]
            spear = [r for w in g for x in w["widths"].values() for r in x["size_spearman"]]
            lines.append(
                f"{kind}  {d:>2d} | {len(g):>3d} | {share('rule1', 'not even noise'):.2f} / "
                f"{share('rule1', 'as even noise'):.2f} / {share('rule1', 'more than even noise'):.2f} | "
                f"{share('rule2', 'fewer directions'):.2f} | {share('rule3', 'tied to the person'):.2f} | "
                f"{statistics.median(sv):+.2f} [{q(sv, .05):+.2f}, {q(sv, .95):+.2f}] | "
                f"{statistics.median(w['pooled']['s_p'] for w in g):.3f} | "
                f"{statistics.median(w['pooled']['s_n'] for w in g):+.3f} | {statistics.median(allseeds('nu')):.3f} | "
                f"{statistics.median(allseeds('gain')):.4f} | {statistics.median(spear):+.3f} "
                f"[{q(spear, .05):+.3f}, {q(spear, .95):+.3f}] | {statistics.median(allseeds('k90_e', 512)):.0f} | "
                f"{statistics.median(allseeds('t_e', 512)):.1f}")
    gate = {
        "rule1": all(power[f"S{d}"]["rule1_not_even"] >= .80 for d in ALT_DIMS)
        and all(power[f"U{d}"]["rule1_not_even"] <= .10 for d in ALT_DIMS),
        "rule2": all(power[f"F{d}"]["rule2_fewer"] >= .80 for d in ALT_DIMS),
        "rule3": all(power[f"S{d}"]["rule3_tied"] >= .80 for d in ALT_DIMS)
        and all(power[f"{k}{d}"]["rule3_tied"] <= .10 for k in ("U", "F") for d in ALT_DIMS),
    }
    lines += ["", "gate P (power >= .80 against the main alternative at D 10 and 16; rule 1 also U's false rate <= .10; "
              "rule 3 also U's and F's false rates <= .10, correction 1): "
              + ", ".join(f"{k} {'passes' if v else 'FAILS (described only)'}" for k, v in gate.items())]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary:
        Path(summary).write_text(text)
    if out_json:
        Path(out_json).write_text(json.dumps({"cuts": cut, "moved": moved, "pr_e": {str(u): pr_e[u] for u in WIDTHS},
                                              "nu": {str(u): NU[u] for u in WIDTHS}, "power": power, "gate": gate},
                                             indent=1) + "\n")
    return cut, pr_e, power, gate


def self_check():
    N242.self_check()
    rng = np.random.default_rng(244)
    x = rng.standard_normal((300, 40))
    cov = np.cov(x.T)
    assert abs(participation(x) - np.trace(cov) ** 2 / np.trace(cov @ cov)) < 1e-6 * participation(x)
    e = rng.standard_normal((N_READ, 64))
    m = rng.standard_normal((N_READ, 64))
    r = neighbour_r2(N242.distance_matrix(m), e, 10)
    assert -0.2 < r < 0.0, r  # independent of m: about -1/k
    c = T.latents(N, [T.SD] * 10, "uniform", rng)
    for kind in TYPES:
        m_all, e_all = matched(*views(kind, c, 128, 10, 0.75, 0.2, rng), 0.2)
        assert abs(N242.ratio(m_all[HELD], e_all[HELD]) - 0.2) < 5e-4, kind
    print("noise244 self-check passes")


def convention(out):
    """Described: stage 108's sizing (the generator's ratio set to the measured one, as stages 150 and 242 calibrate)
    against sizing by the measured ratio. Per width and condition, even-noise codes at D 7 (the curves' bottom) and
    16: the held-out subjects' measured ratio and TwoNN on m, two draws, beside ADNI's held-out readings."""
    codes = json.loads((HERE.parent / "stage242/run/score.json").read_text())["codes"]
    lines = ["width condition        D | measured nu: stage 108's sizing / matched | held-out TwoNN: stage 108's "
             "sizing / matched | ADNI held-out TwoNN (s42 / s1 / s2)"]
    for units in WIDTHS:
        adni = " / ".join(f"{codes[f'2mm_c{units}_s{s}']['held']['twonn']:.2f}" for s in ("42", "1", "2"))
        for ci, (law, sigma) in enumerate(CONDITIONS):
            for d in (7, 16):
                nus, ts = {"input": [], "matched": []}, {"input": [], "matched": []}
                for draw in range(2):
                    rng = np.random.default_rng([2442, units, ci, d, draw])
                    c = T.latents(N, [T.SD] * d, law, rng)
                    f, parts = views("E", c, units, d, sigma, NU[units], rng)
                    for name, (m, e) in (("input", N242.m_e(np.stack([f + p for p in parts]))),
                                         ("matched", matched(f, parts, NU[units]))):
                        nus[name].append(N242.ratio(m[HELD], e[HELD]))
                        ts[name].append(N242.twonn_rows(N242.distance_matrix(m[HELD]), np.arange(N_READ)))
                mean = statistics.fmean
                lines.append(f"{units:>5d} {law + '|' + str(sigma):<15s} {d:>2d} | {mean(nus['input']):.3f} / "
                             f"{mean(nus['matched']):.3f} | {mean(ts['input']):6.2f} / {mean(ts['matched']):6.2f} | "
                             f"{adni}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    Path(out).write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worlds")
    w.add_argument("--type", required=True, choices=TYPES)
    w.add_argument("--dims", type=int, nargs="+", required=True)
    w.add_argument("--worlds", type=int, required=True)
    w.add_argument("--out", required=True)
    c = sub.add_parser("cuts")
    c.add_argument("directory")
    c.add_argument("--summary")
    c.add_argument("--json")
    sub.add_parser("check")
    v = sub.add_parser("convention")
    v.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "worlds":
        worlds(a.type, a.dims, a.worlds, a.out)
    elif a.cmd == "cuts":
        cuts(a.directory, a.summary, a.json)
    elif a.cmd == "convention":
        convention(a.out)
    else:
        self_check()


if __name__ == "__main__":
    main()
