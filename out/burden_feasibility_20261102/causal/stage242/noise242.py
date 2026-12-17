"""Stage 242's null and power simulation (rules in causal/stage242/NOTES.md; synthetic only, no ADNI data).

Stage 108's generator, through stage 113's calibration module exactly as stage 150 uses it, at ADNI's design: 1,016
training-split and 396 held-out subjects, each view standardized on the training rows (stage 107). A world draws one
set of subjects (D shared latents) and three seeds' codes of it at each width; each seed may add a memorised
fingerprint (stage 188): one per subject shared by both views on training rows, drawn apart on held-out rows, a share
phi of code variance in k directions, independent across seeds.

Per code: T_ho (TwoNN on the 396 held-out), T_tr (mean TwoNN over R random 396-subject training subsets), T_pool
(stage 150's reading, all 1,412), noise ratios, and calibrated widths W_ho and W_pool from tables of clean codes built
on the same generator (held-out and pooled protocols; linear in noise between grid levels, stage 150's inversion).

    python noise242.py table --units 32 --out sim/table_32.json
    python noise242.py worlds --units 32 --worlds 8 --out sim/worlds_32.json
    python noise242.py read sim/ --summary sim/summary.txt
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage113"), str(HERE.parent / "stage108"), str(HERE.parent / "stage107")]
import calibration as C113  # noqa: E402  (stage 113's module; T is stage 108's twonn_calibration)

T = C113.T
WE = T.WE

N_FIT, N_READ = T.N_FIT, T.N - T.N_FIT  # 1,016 and 396
N = T.N
R = 20  # training subsets per code
SEEDS = 3
CONDITIONS = list(dict.fromkeys((law, sigma) for law, sigma, _ in C113.bank_like()))
ALL_DIMS = (7, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40)  # stage 150's
NOISE_GRID = (0.03, 0.06, 0.10, 0.15, 0.22)
TABLE_DRAWS = 4
TRUE_DIMS = (10, 14)
VIEW_NOISE = 0.06  # input ratio for the worlds' codes (ADNI's 2 mm codes measure .040-.084, stage 150)
SCENARIOS = {  # name: (phi, k)
    "null": (0.0, 0),
    "phi.05k10": (0.05, 10),
    "phi.15k3": (0.15, 3),
    "phi.15k10": (0.15, 10),
    "phi.15k32": (0.15, 32),
}


def m_e(x):
    fit, read = WE.standardize(x[:, :N_FIT], x[:, N_FIT:])
    both = np.concatenate([fit, read], axis=1)
    return (both[0] + both[1]) / 2, (both[0] - both[1]) / 2


def ratio(m, e):
    """Stage 107's noise ratio, trace cov(e) / trace cov(m), as sums of column variances (the same value)."""
    return float(e.var(0, ddof=1).sum() / m.var(0, ddof=1).sum())


def distance_matrix(m):
    sq = (m * m).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * m @ m.T, 0.0)
    return np.sqrt(d2)


def twonn_rows(dist, rows):
    """Stage 107's TwoNN on the subjects ``rows``, neighbours within them, from a precomputed distance matrix."""
    sub = dist[np.ix_(rows, rows)].copy()
    np.fill_diagonal(sub, np.inf)
    near = np.maximum(np.partition(sub, 1, axis=1)[:, :2], 1e-12)
    near.sort(1)
    return float((len(rows) - 1) / np.log(near[:, 1] / near[:, 0]).sum())


def self_check():
    """The fast paths equal stage 107's estimators on one code (TwoNN to 1e-6, noise ratio to 1e-9)."""
    rng = np.random.default_rng(242)
    x = T.codes(N, [T.SD] * 12, 64, "gaussian", 0.75, 0.06, rng)
    m, e = m_e(x)
    dist = distance_matrix(m)
    held = np.arange(N_FIT, N)
    assert abs(twonn_rows(dist, np.arange(N)) - WE.twonn(m)) < 1e-6
    assert abs(twonn_rows(dist, held) - WE.twonn(m[held])) < 1e-6
    assert abs(ratio(m, e) - float(np.trace(np.cov(e.T)) / np.trace(np.cov(m.T)))) < 1e-9
    assert abs(ratio(m, e) - T.measure(x, N_FIT, subsets=False)["noise_ratio"]) < 1e-9


def dims_for(units):
    return tuple(d for d in ALL_DIMS if d <= units)


def table(units, out):
    """Mean TwoNN of clean codes, read pooled (all) and held-out (last 396), per condition, noise level and D."""
    rows = {}
    for ci, (law, sigma) in enumerate(CONDITIONS):
        for ni, noise in enumerate(NOISE_GRID):
            for di, d in enumerate(dims_for(units)):
                pool, held, nu_pool, nu_held = [], [], [], []
                for draw in range(TABLE_DRAWS):
                    rng = np.random.default_rng([242, units, ci, ni, di, draw])
                    x = T.codes(N, [T.SD] * d, units, law, sigma, noise, rng)
                    m, e = m_e(x)
                    dist = distance_matrix(m)
                    pool.append(twonn_rows(dist, np.arange(N)))
                    held.append(twonn_rows(dist, np.arange(N_FIT, N)))
                    nu_pool.append(ratio(m, e))
                    nu_held.append(ratio(m[N_FIT:], e[N_FIT:]))
                rows[f"{law}|{sigma}|{noise}|{d}"] = {
                    "pool": float(np.mean(pool)), "held": float(np.mean(held)),
                    "nu_pool": float(np.mean(nu_pool)), "nu_held": float(np.mean(nu_held)),
                }
        print(f"table W {units}: condition {law} {sigma} done", flush=True)
    Path(out).write_text(json.dumps({"units": units, "rows": rows}, indent=1) + "\n")


def interpolate_dimension(dimensions, curve, reading):  # stage 150's, unchanged in effect
    for index, value in enumerate(curve):
        if value >= reading:
            if index == 0:
                return float(dimensions[0]) if value == reading else None
            x0, x1 = dimensions[index - 1], dimensions[index]
            y0, y1 = curve[index - 1], value
            return float(x1) if y1 == y0 else float(x0 + (reading - y0) * (x1 - x0) / (y1 - y0))
    return None


def calibrated(tab, units, protocol, noise, reading):
    """Median over conditions of the inverse, each curve linear in noise between the grid levels around ``noise``."""
    grid = np.array(NOISE_GRID)
    noise = float(np.clip(noise, grid[0], grid[-1]))
    hi = int(np.searchsorted(grid, noise))
    hi = min(max(hi, 1), len(grid) - 1)
    lo = hi - 1
    w = (noise - grid[lo]) / (grid[hi] - grid[lo])
    dims = dims_for(units)
    inverses = []
    for law, sigma in CONDITIONS:
        curve = [
            (1 - w) * tab[f"{law}|{sigma}|{grid[lo]}|{d}"][protocol] + w * tab[f"{law}|{sigma}|{grid[hi]}|{d}"][protocol]
            for d in dims
        ]
        inverses.append(interpolate_dimension(dims, curve, reading))
    return statistics.median(inverses) if all(v is not None for v in inverses) else None


def code_stats(x, rng):
    m, e = m_e(x)
    dist = distance_matrix(m)
    t_tr, nu_tr = [], []
    for _ in range(R):
        rows = rng.choice(N_FIT, N_READ, replace=False)
        t_tr.append(twonn_rows(dist, rows))
        nu_tr.append(ratio(m[rows], e[rows]))
    return {
        "t_pool": twonn_rows(dist, np.arange(N)), "t_ho": twonn_rows(dist, np.arange(N_FIT, N)),
        "t_tr": float(np.mean(t_tr)), "t_fit": twonn_rows(dist, np.arange(N_FIT)),
        "nu_pool": ratio(m, e), "nu_ho": ratio(m[N_FIT:], e[N_FIT:]), "nu_tr": float(np.mean(nu_tr)),
    }


def add_fingerprint(x, phi, k, rng):
    if phi <= 0:
        return x
    content_var = x.var(1).sum(1).mean()
    proj = rng.normal(0, 1, (k, x.shape[2]))
    shared = rng.normal(0, 1, (N_FIT, k)) @ proj
    own = [rng.normal(0, 1, (N_READ, k)) @ proj for _ in range(2)]
    scale = np.sqrt(phi / (1 - phi) * content_var / shared.var(0).sum())
    x = x.copy()
    for v in range(2):
        x[v, :N_FIT] += scale * shared
        x[v, N_FIT:] += scale * own[v]
    return x


def worlds(units, n_worlds, out, scenarios=None, dims=None):
    results = []
    for si, (name, (phi, k)) in enumerate(SCENARIOS.items()):  # si stays each scenario's index in SCENARIOS
        if scenarios and name not in scenarios:
            continue
        for d in dims or TRUE_DIMS:
            for wi in range(n_worlds):
                law, sigma = CONDITIONS[wi % len(CONDITIONS)]
                rng = np.random.default_rng([2420, units, si, d, wi])
                world_rng = np.random.default_rng([2421, si, d, wi])  # subjects shared across widths
                c = T.latents(N, [T.SD] * d, law, world_rng)
                seeds = []
                for s in range(SEEDS):
                    w = rng.normal(0, T.phase_scale([T.SD] * d, sigma), (d, units))
                    f = np.sin(c @ w + rng.uniform(0, 2 * np.pi, units))
                    noise = np.sqrt(2 * VIEW_NOISE * f.var(0).sum() / ((1 - VIEW_NOISE) * units))
                    x = np.stack([f + noise * rng.standard_normal((N, units)) for _ in range(2)])
                    x = add_fingerprint(x, phi, min(k, units) if k else 1, rng)
                    seeds.append(code_stats(x, rng))
                results.append({"scenario": name, "phi": phi, "k": k, "d": d, "law": law, "sigma": sigma,
                                "world": wi, "seeds": seeds})
            print(f"worlds W {units}: {name} D {d} done", flush=True)
    Path(out).write_text(json.dumps({"units": units, "worlds": results}, indent=1) + "\n")


def per_width(world, tab, units):
    """Stage 242's per-width statistics for one world: medians over the three seeds."""
    seeds = world["seeds"]
    nu_ho = statistics.median(s["nu_ho"] for s in seeds)
    nu_pool = statistics.median(s["nu_pool"] for s in seeds)
    d_m = statistics.median(s["t_tr"] - s["t_ho"] for s in seeds)
    w_ho = [calibrated(tab, units, "held", nu_ho, s["t_ho"]) for s in seeds]
    w_pool = [calibrated(tab, units, "pool", nu_pool, s["t_pool"]) for s in seeds]
    pairs = [a - b for a, b in zip(w_ho, w_pool) if a is not None and b is not None]
    return {
        "d_m": d_m,
        "d_h": statistics.median(pairs) if len(pairs) == len(seeds) else None,  # gate R: every seed readable
        "w_ho": statistics.median([v for v in w_ho if v is not None]) if any(v is not None for v in w_ho) else None,
        "w_pool": statistics.median([v for v in w_pool if v is not None]) if any(v is not None for v in w_pool) else None,
        "d_nu": statistics.median(s["nu_ho"] - s["nu_tr"] for s in seeds),
        "nu_ho": nu_ho, "nu_pool": nu_pool,
    }


def read(directory, summary=None):
    directory = Path(directory)
    tables = {json.loads(p.read_text())["units"]: json.loads(p.read_text())["rows"] for p in directory.glob("table_*.json")}
    lines = ["Stage 242 noise simulation (synthetic; per width, medians over three seeds)", ""]
    stats = {}
    for p in sorted(directory.glob("worlds_*.json")):
        blob = json.loads(p.read_text())
        units = blob["units"]
        if units not in tables:
            continue
        for wd in blob["worlds"]:
            key = (wd["scenario"], wd["d"], wd["world"])
            stats.setdefault(key, {})[units] = per_width(wd, tables[units], units)
    widths = sorted({u for v in stats.values() for u in v})
    null_m = [v[u]["d_m"] for (s, _, _), v in stats.items() if s == "null" for u in v]
    null_h = [abs(v[u]["d_h"]) for (s, _, _), v in stats.items() if s == "null" for u in v if v[u]["d_h"] is not None]
    m_m = float(np.quantile(null_m, 0.95)) if null_m else float("nan")
    m_h = float(np.quantile(null_h, 0.95)) if null_h else float("nan")
    lines.append(f"null: Delta_M per width n={len(null_m)}: mean {np.mean(null_m):+.3f}, sd {np.std(null_m):.3f}, "
                 f"95th pct {m_m:+.3f}; |Delta_H| 95th pct {m_h:.3f} (n={len(null_h)})")
    lines.append("")
    lines.append("scenario  D | W | Delta_M mean [5%, 95%] | share >= m_M | W_ho mean | W_pool mean | Delta_H mean | "
                 "share <= -m_H | Delta_nu mean")
    all_dims = sorted({dd for (_, dd, _) in stats})
    for scen in SCENARIOS:
        for d in all_dims:
            for u in widths:
                rows = [v[u] for (s, dd, _), v in stats.items() if s == scen and dd == d and u in v]
                if not rows:
                    continue
                dm = np.array([r["d_m"] for r in rows])
                dh = np.array([r["d_h"] for r in rows if r["d_h"] is not None])
                who = [r["w_ho"] for r in rows if r["w_ho"] is not None]
                wpo = [r["w_pool"] for r in rows if r["w_pool"] is not None]
                lines.append(
                    f"{scen:<10s}{d:>2d} | {u:>4d} | {dm.mean():+.2f} [{np.quantile(dm, .05):+.2f}, {np.quantile(dm, .95):+.2f}]"
                    f" | {np.mean(dm >= m_m):.2f} | {np.mean(who) if who else float('nan'):.2f} ({len(who)}/{len(rows)})"
                    f" | {np.mean(wpo) if wpo else float('nan'):.2f} | {dh.mean() if len(dh) else float('nan'):+.2f}"
                    f" | {np.mean(dh <= -m_h) if len(dh) else float('nan'):.2f}"
                    f" | {np.mean([r['d_nu'] for r in rows]):+.3f}"
                )
    both = [(v[widths[0]]["d_m"], v[widths[-1]]["d_m"]) for (s, _, _), v in stats.items()
            if s == "null" and len(widths) > 1 and all(u in v for u in (widths[0], widths[-1]))]
    if len(both) > 2:
        r = np.corrcoef(np.array(both).T)[0, 1]
        lines += ["", f"null: correlation of Delta_M between W {widths[0]} and W {widths[-1]} within worlds: {r:+.2f}"]
    for u in widths:
        own = [v[u]["d_m"] for (s, _, _), v in stats.items() if s == "null" and u in v]
        own_h = [abs(v[u]["d_h"]) for (s, _, _), v in stats.items() if s == "null" and u in v and v[u]["d_h"] is not None]
        lines.append(f"null at W {u}: Delta_M 95th pct {np.quantile(own, .95):+.3f} (n={len(own)}), |Delta_H| 95th pct "
                     f"{np.quantile(own_h, .95) if own_h else float('nan'):.3f}")
    lines += ["", "rule verdicts per world (all five widths of one world, margins above; share of worlds)",
              "scenario  D | rule M: wider / none / held-out wider / unresolved | rule H: high / stands / low / unresolved"
              " | worlds"]
    for scen in SCENARIOS:
        for d in all_dims:
            vm, vh = [], []
            for (s, dd, _), v in stats.items():
                if s != scen or dd != d or len(v) < len(widths):
                    continue
                dm = [v[u]["d_m"] for u in widths]
                dh = [v[u]["d_h"] for u in widths if v[u]["d_h"] is not None]
                need = max(len(widths) - 1, 1)
                vm.append("wider" if sum(x >= m_m for x in dm) >= need else "none" if sum(abs(x) < m_m for x in dm) >= need
                          else "held" if sum(x <= -m_m for x in dm) >= need else "unresolved")
                vh.append("incomplete" if len(dh) < need else "high" if sum(x <= -m_h for x in dh) >= need
                          else "stands" if sum(abs(x) < m_h for x in dh) >= need
                          else "low" if sum(x >= m_h for x in dh) >= need else "unresolved")
            if vm:
                share = lambda vs, k: sum(x == k for x in vs) / len(vs)  # noqa: E731
                lines.append(f"{scen:<10s}{d:>2d} | " + " / ".join(f"{share(vm, k):.2f}" for k in ("wider", "none", "held", "unresolved"))
                             + " | " + " / ".join(f"{share(vh, k):.2f}" for k in ("high", "stands", "low", "unresolved"))
                             + f" (incomplete {share(vh, 'incomplete'):.2f}) | {len(vm)}")
    lines += ["", "calibration readability: smallest rise over conditions from D = 16 to D = 20 (stage 150's bar: 1.5), "
                  "pooled / held-out, per noise level " + " / ".join(str(x) for x in NOISE_GRID)]
    for u in sorted(tables):
        if 16 not in dims_for(u) or 20 not in dims_for(u):
            continue
        rises = {p: [min(tables[u][f"{law}|{sigma}|{nz}|20"][p] - tables[u][f"{law}|{sigma}|{nz}|16"][p]
                         for law, sigma in CONDITIONS) for nz in NOISE_GRID] for p in ("pool", "held")}
        lines.append(f"W {u:>4d}: pooled " + " / ".join(f"{x:.2f}" for x in rises["pool"])
                     + " | held-out " + " / ".join(f"{x:.2f}" for x in rises["held"]))
    lines += ["", f"margins: m_M = {m_m:.3f} (one-sided 95th pct of the null's per-width Delta_M), "
                  f"m_H = {m_h:.3f} (95th pct of the null's per-width |Delta_H|)"]
    text = "\n".join(lines) + "\n"
    print(text)
    if summary:
        Path(summary).write_text(text)
    return {"m_M": m_m, "m_H": m_h}


ALL_WIDTHS, WIDE = (32, 64, 128, 512, 1024), (128, 512, 1024)
MARGIN_DIMS = (14, 16)  # the true widths nearest ADNI's pooled reading (15-16); correction 1


def pooled(v):
    """Correction 1's statistics for one world: S_M over all five widths, S_H and the widths over the three widest."""
    def agg(key, widths, need):
        xs = [v[u][key] for u in widths if u in v and v[u][key] is not None]
        return statistics.median(xs) if len(xs) >= need else None
    return {"s_m": agg("d_m", ALL_WIDTHS, 5), "s_h": agg("d_h", WIDE, 2), "w_ho": agg("w_ho", WIDE, 2),
            "w_pool": agg("w_pool", WIDE, 2), "d_nu": agg("d_nu", ALL_WIDTHS, 5)}


def margins(directory, summary=None):
    directory = Path(directory)
    tables = {json.loads(p.read_text())["units"]: json.loads(p.read_text())["rows"] for p in directory.glob("table_*.json")}
    stats = {}
    for p in sorted(directory.glob("worlds_*.json")):
        blob = json.loads(p.read_text())
        for wd in blob["worlds"]:
            stats.setdefault((wd["scenario"], wd["d"], wd["world"]), {})[blob["units"]] = per_width(
                wd, tables[blob["units"]], blob["units"])
    rows = [{"scenario": s, "d": d, **pooled(v)} for (s, d, _), v in stats.items() if all(u in v for u in ALL_WIDTHS)]
    null = [r for r in rows if r["scenario"] == "null" and r["d"] in MARGIN_DIMS]
    s_m = np.array([r["s_m"] for r in null])
    s_h = np.array([r["s_h"] for r in null if r["s_h"] is not None])
    m_lo, m_hi = float(np.quantile(s_m, 0.05)), float(np.quantile(s_m, 0.95))
    h_lo, h_hi = float(np.quantile(s_h, 0.05)), float(np.quantile(s_h, 0.95))
    lines = [
        "Stage 242 correction 1: pooled statistics (S_M = median over 32-1,024 units of the per-width Delta_M; S_H = "
        "median over the readable of 128, 512, 1,024 units of the per-width Delta_H, at least 2)",
        "",
        f"cuts from the null at D = {', '.join(map(str, MARGIN_DIMS))}, its 5th and 95th percentiles: S_M {m_lo:+.3f} / "
        f"{m_hi:+.3f} (n {len(s_m)}; mean {s_m.mean():+.3f}, sd {s_m.std(ddof=1):.3f}); S_H {h_lo:+.3f} / {h_hi:+.3f} "
        f"(n {len(s_h)}; mean {s_h.mean():+.3f}, sd {s_h.std(ddof=1):.3f}); for reference, the 95th pct of |S_H| "
        f"{float(np.quantile(np.abs(s_h), 0.95)):.3f}",
        "",
        "scenario  D | worlds | M: wider / held-out wider / not shown | H: high / stands / low / incomplete | "
        "W_ho  W_pool (means over readable worlds) | Delta_nu mean (sd)",
    ]
    for scen in SCENARIOS:
        for d in sorted({r["d"] for r in rows}):
            g = [r for r in rows if r["scenario"] == scen and r["d"] == d]
            if not g:
                continue
            m = [("wider" if r["s_m"] >= m_hi else "held" if r["s_m"] <= m_lo else "not") for r in g]
            h = [("incomplete" if r["s_h"] is None else "high" if r["s_h"] <= h_lo else "low" if r["s_h"] >= h_hi
                  else "stands") for r in g]
            who = [r["w_ho"] for r in g if r["w_ho"] is not None]
            wpo = [r["w_pool"] for r in g if r["w_pool"] is not None]
            nu = np.array([r["d_nu"] for r in g])
            share = lambda vs, k: sum(x == k for x in vs) / len(vs)  # noqa: E731
            lines.append(
                f"{scen:<10s}{d:>2d} | {len(g):>3d} | " + " / ".join(f"{share(m, k):.2f}" for k in ("wider", "held", "not"))
                + " | " + " / ".join(f"{share(h, k):.2f}" for k in ("high", "stands", "low", "incomplete"))
                + f" | {np.mean(who) if who else float('nan'):5.2f} {np.mean(wpo) if wpo else float('nan'):5.2f}"
                + f" | {nu.mean():+.3f} ({nu.std(ddof=1):.3f})"
            )
    text = "\n".join(lines) + "\n"
    print(text)
    if summary:
        Path(summary).write_text(text)
    return {"s_m": (m_lo, m_hi), "s_h": (h_lo, h_hi)}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("table")
    a.add_argument("--units", type=int, required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("worlds")
    b.add_argument("--units", type=int, required=True)
    b.add_argument("--worlds", type=int, default=8)
    b.add_argument("--out", required=True)
    b.add_argument("--scenarios", help="comma-separated names from SCENARIOS (default all)")
    b.add_argument("--dims", help="comma-separated true widths D (default TRUE_DIMS)")
    c = sub.add_parser("read")
    c.add_argument("directory")
    c.add_argument("--summary")
    e = sub.add_parser("margins")
    e.add_argument("directory")
    e.add_argument("--summary")
    args = parser.parse_args()
    self_check()
    if args.cmd == "table":
        table(args.units, args.out)
    elif args.cmd == "worlds":
        worlds(args.units, args.worlds, args.out, args.scenarios and args.scenarios.split(","),
               args.dims and [int(x) for x in args.dims.split(",")])
    elif args.cmd == "margins":
        margins(args.directory, args.summary)
    else:
        read(args.directory, args.summary)


if __name__ == "__main__":
    main()
