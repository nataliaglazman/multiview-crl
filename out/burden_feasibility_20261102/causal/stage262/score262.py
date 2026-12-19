"""Stage 262's scorer (rules in causal/stage262/NOTES.md, written 18 Dec 12:34 before this code or any result): does
E512's held-out TwoNN width keep rising as new people are added?

  python score262.py score OUT.json --adni DIR [--jobs N]        # cluster, CPU: aggregates only
  python score262.py rules SCORE [--summary TXT] [--json JSON]   # PC

The route is stage 107's as stage 244 read it, in numpy: adni_purepy's kept same-visit subjects; each view standardized
on the kept training subjects (population SD); m the views' mean, e half their difference. New people: ADNI's kept
validation and test subjects, then every row of stage 246's extra bank (export262.py's codes), each row's cohort from
the extra bank's manifest (score246.sources_of, copied). TwoNN is stage 107's estimator on m (stage 244's twonn_rows).
The worlds: stage 108's sine maps in noise242's four law-phase conditions (noise244's generator, copied) and stage
221's tanh maps at curvatures 1, 2 and 4 (posthoc221_world's map, copied, as stage 239 used it), UNITS units, stage
244's F disagreement in r random directions, rescaled to E512's noise ratio; r is the value whose pilot world's PR(e)
is nearest E512's. test_score262.py checks each copy against its original.

Run with PYTHONPATH=<stage262>:<stage244>:. Everything written is an aggregate over people.
"""

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import score244 as S244

AP = S244.AP
SEEDS = (42, 1, 2)
DRAWS, DRAW_SEED = 50, 262
CURVE_N = (250, 500, 1000)
G_FROM = 500  # G = T(all) - T(G_FROM), one of CURVE_N
POOLED_N = 200  # rule K: the pooled draw and each cohort's
COHORTS = ("ADNI", "SABRE", "EPAD", "PREVENTAD")  # rule K's four; POPPY is described
SOURCES = ("ADNI", "SABRE", "EPAD", "PREVENTAD", "POPPY")
ADNI_FOLDERS = ("ADNI_MRI", "ADNI2_Baseline")
SABRE_N = (250, 500)  # and all of SABRE
ADNI_N = (250,)  # and all of ADNI
DIMS = (10, 15, 20, 30, 45)
REF, SEPARATE, STANDS = 15, (15, 30), (10, 15, 20)
WORLDS = 20
UNITS = 512
FAMILIES = ("sine", "tanh")
CONDITIONS = (("uniform", 0.75), ("uniform", 1.5), ("gaussian", 0.75), ("gaussian", 1.5))  # noise242.CONDITIONS
CURVATURES = (1.0, 2.0, 4.0)  # stage 239's conditions for stage 221's tanh worlds
SD = 1 / np.sqrt(3)  # stage 108's latent SD
HIDDEN, TANH_GAIN = 64, 3.0  # posthoc221_world's map
PILOT = (15, 0)  # the world that sets r: D = 15, world 0
GATE_G = {42: 15.362298710631501, 1: 16.441549215127182, 2: 14.262536036592977}  # stage244/run/score.json, held t_m
GATE_G_TOL = 1e-6
K_MARGIN = 2.0
C512 = "stage150/c512/exports/adni_n4_96_codebatch_predict1_c512_20k_j3_s{}.npz"
CODES = "stage262/codes/E512_s{}.npz"
EXTRA = "stage246/extra"
MANIFEST, ANCHORS = "bank_n4_64/manifest.csv", "stage105/anchors.csv"


# --- the route and the measures (cluster) --------------------------------------------------------------------------


def sources_of(extra):
    """score246.sources_of, copied: each kept row's source, in row order (ADNI's folders are one)."""
    with open(Path(extra) / "bank" / "manifest.csv", newline="") as f:
        kept = sorted((int(r["row"]), r["folder"]) for r in csv.DictReader(f) if int(r["row"]) >= 0)
    if [r for r, _ in kept] != list(range(len(kept))):
        raise SystemExit(f"{extra}/bank/manifest.csv: the kept rows are not 0..{len(kept) - 1}")
    out = ["ADNI" if f in ADNI_FOLDERS else f for _, f in kept]
    unknown = sorted(set(out) - set(SOURCES))
    if unknown:
        raise SystemExit(f"unknown sources in the extra bank: {unknown}")
    return out


def standardize(fit, *others):
    """stage107/width_estimators.standardize, copied: per view, by the fitting rows' mean and population SD."""
    mean, sd = fit.mean(1, keepdims=True), fit.std(1, keepdims=True)
    sd = np.where(sd > 0, sd, 1.0)
    return [(x - mean) / sd for x in (fit, *others)]


def m_e(x, n_fit):
    """noise242.m_e with the number of fitting rows given: x (2, n, d), fitting rows first."""
    fit, read = standardize(x[:, :n_fit], x[:, n_fit:])
    both = np.concatenate([fit, read], axis=1)
    return (both[0] + both[1]) / 2, (both[0] - both[1]) / 2


def rows_of(path, keep, extra=False):
    """(2, n, d): the kept training subjects, the kept validation and test subjects, then (extra) every extra row, each
    in its file's order (stage 244's load's order); and the counts."""
    parts, counts = [], {}
    with np.load(path) as d:
        for s in ("train", "val", "test"):
            mask = np.array([i in keep for i in d[f"ids_{s}"].astype(str)])
            parts.append(np.asarray(d[f"code_{s}"], dtype=np.float64)[:, mask])
            counts[s] = int(mask.sum())
        if extra:
            parts.append(np.asarray(d["code_extra"], dtype=np.float64))
            counts["extra"] = int(parts[-1].shape[1])
    return np.concatenate(parts, axis=1), counts


def draws(size, n, k=None, seed=DRAW_SEED):
    rng = np.random.default_rng([seed, size, n])
    return [np.sort(rng.choice(size, n, replace=False)) for _ in range(DRAWS if k is None else k)]


def t_at(dist, pool, n):
    """TwoNN on n of the rows in pool: the median over DRAWS draws, or all of pool once if n is not smaller."""
    pool = np.asarray(pool)
    if n >= len(pool):
        return S244.twonn_rows(dist, pool)
    return float(np.median([S244.twonn_rows(dist, pool[d]) for d in draws(len(pool), n)]))


def measure(x, n_fit, labels):
    """One seed's measures on the new people (rows after n_fit)."""
    m, e = m_e(x, n_fit)
    mr, er = m[n_fit:], e[n_fit:]
    labels = np.asarray(labels)
    dist = S244.distance_matrix(mr)
    every = np.arange(len(mr))
    out = {"n": int(len(mr)), "T": {str(n): t_at(dist, every, n) for n in CURVE_N},
           "T_pooled": t_at(dist, every, POOLED_N), "nu": S244.ratio(mr, er), "pr_e": S244.participation(er)}
    out["T"]["all"] = S244.twonn_rows(dist, every)
    cohorts = {}
    for c in SOURCES:
        r = np.where(labels == c)[0]
        if len(r) < 3:
            continue
        rec = {"n": int(len(r)), "nu": S244.ratio(mr[r], er[r]), "pr_e": S244.participation(er[r]),
               "T_all": S244.twonn_rows(dist, r)}
        if c in COHORTS:
            rec["T_pooled_n"] = t_at(dist, r, POOLED_N)
        if c in ("SABRE", "ADNI"):
            rec["curve"] = {str(n): t_at(dist, r, n) for n in (SABRE_N if c == "SABRE" else ADNI_N)}
        cohorts[c] = rec
    out["cohorts"] = cohorts
    return out


# --- the worlds (cluster) --------------------------------------------------------------------------------------------


def latents(n, sds, law, rng):
    """stage108/twonn_calibration.latents, copied."""
    sds = np.asarray(sds, dtype=float)
    if law == "gaussian":
        return rng.standard_normal((n, len(sds))) * sds
    return rng.uniform(-1, 1, (n, len(sds))) * sds * np.sqrt(3)


def phase_scale(sds, sigma):
    """stage108/twonn_calibration.phase_scale, copied."""
    return sigma / np.sqrt((np.asarray(sds, dtype=float) ** 2).sum())


def few(f, nu, r, rng):
    """noise244.views' F disagreement with r directions in place of 10: independent noise in r random directions per
    view, sized before standardizing (matched() rescales it)."""
    units = f.shape[1]
    target = nu / (1 - nu) * f.var(0).sum()
    q, _ = np.linalg.qr(rng.standard_normal((units, r)))
    s = np.sqrt(2 * target / r)
    return [s * rng.standard_normal((len(f), r)) @ q.T for _ in range(2)]


def sine_views(c, units, d, sigma, nu, r, rng):
    """noise244.views for its F type (r directions), copied: the same draws in the same order."""
    w = rng.normal(0, phase_scale([SD] * d, sigma), (d, units))
    f = np.sin(c @ w + rng.uniform(0, 2 * np.pi, units))
    return f, few(f, nu, r, rng)


def tanh_map(n, d, units, curvature, rng):
    """posthoc221_world.world's shared map, copied (the same draws in the same order), standardized per unit."""
    z = rng.standard_normal((n, d))
    a1, b1 = rng.standard_normal((d, HIDDEN)) * curvature / np.sqrt(d), rng.standard_normal(HIDDEN)
    a2 = rng.standard_normal((HIDDEN, units)) / 8
    f = np.tanh(np.tanh(z @ a1 + b1) @ a2 * TANH_GAIN)
    return (f - f.mean(0)) / f.std(0)


def world_views(family, d, wi, n, nu, r, units=None):
    units = UNITS if units is None else units
    rng = np.random.default_rng([2620, FAMILIES.index(family), d, wi])
    if family == "sine":
        law, sigma = CONDITIONS[wi % len(CONDITIONS)]
        c = latents(n, [SD] * d, law, np.random.default_rng([2621, d, wi]))
        return sine_views(c, units, d, sigma, nu, r, rng)
    f = tanh_map(n, d, units, CURVATURES[wi % len(CURVATURES)], rng)
    return f, few(f, nu, r, rng)


def matched(f, parts, target, n_fit):
    """noise244.matched with the fitting rows given: the disagreement rescaled until the new rows' measured noise ratio
    (after standardizing on the fitting rows) is target within 5e-4. m and e over all rows."""
    lam = 1.0
    for _ in range(12):
        m, e = m_e(np.stack([f + lam * p for p in parts]), n_fit)
        nu = S244.ratio(m[n_fit:], e[n_fit:])
        if abs(nu - target) < 5e-4:
            return m, e
        lam *= np.sqrt((target / (1 - target)) / (nu / (1 - nu)))
    raise RuntimeError(f"noise ratio {nu:.4f} did not reach {target:.4f}")


def pilot_pr(family, r, n_fit, n_read, nu):
    d, wi = PILOT
    m, e = matched(*world_views(family, d, wi, n_fit + n_read, nu, r), nu, n_fit)
    return S244.participation(e[n_fit:])


def choose_r(family, target, n_fit, n_read, nu):
    """The r in 1..UNITS whose pilot world's PR(e) is nearest target (PR(e) rises with r: bisection for the first r at
    or above target, then the nearer of it and the one below; a tie goes to the smaller r)."""
    seen = {}

    def pr(r):
        if r not in seen:
            seen[r] = pilot_pr(family, r, n_fit, n_read, nu)
        return seen[r]

    lo, hi = 1, UNITS
    while lo < hi:
        mid = (lo + hi) // 2
        if pr(mid) < target:
            lo = mid + 1
        else:
            hi = mid
    best = min((x for x in (lo - 1, lo) if 1 <= x <= UNITS), key=lambda x: (abs(pr(x) - target), x))
    return best, {str(k): v for k, v in sorted(seen.items())}


def world_stats(task):
    family, d, wi, n_fit, n_read, nu, r, n_sabre = task
    m, e = matched(*world_views(family, d, wi, n_fit + n_read, nu, r), nu, n_fit)
    mr, er = m[n_fit:], e[n_fit:]
    dist = S244.distance_matrix(mr)
    every = np.arange(n_read)
    t = {str(n): t_at(dist, every, n) for n in CURVE_N}
    t["all"] = S244.twonn_rows(dist, every)
    t["sabre_250"], t["sabre_all"] = t_at(dist, every, SABRE_N[0]), t_at(dist, every, n_sabre)
    return {"family": family, "d": d, "world": wi, "T": t, "G": t["all"] - t[str(G_FROM)],
            "G_S": t["sabre_all"] - t["sabre_250"], "nu": S244.ratio(mr, er), "pr_e": S244.participation(er)}


def seed_median(e512, get):
    return float(np.median([get(v) for v in e512.values()]))


def score(out, adni, jobs=1):
    root, path = Path(adni), Path(out)
    keep = AP.same_visit_subjects(root / MANIFEST, root / ANCHORS)
    result = {"keep": len(keep), "settings": {"draws": DRAWS, "draw_seed": DRAW_SEED, "curve_n": list(CURVE_N),
                                               "pooled_n": POOLED_N, "dims": list(DIMS), "worlds": WORLDS,
                                               "units": UNITS, "pilot": list(PILOT)}}
    result["gate_g"] = {}
    for s in SEEDS:
        x, counts = rows_of(root / C512.format(s), keep)
        m, _ = m_e(x, counts["train"])
        held = m[counts["train"]:]
        result["gate_g"][str(s)] = {"t_m": S244.twonn_rows(S244.distance_matrix(held), np.arange(len(held))),
                                    "counts": counts}
        print(f"gate G c512 seed {s}: held-out TwoNN {result['gate_g'][str(s)]['t_m']:.10f} ({counts})", flush=True)
    labels_extra = sources_of(root / EXTRA)
    result["gate_x"], result["e512"] = {}, {}
    for s in SEEDS:
        p = root / CODES.format(s)
        if not p.exists():
            continue
        result["gate_x"][str(s)] = json.loads(p.with_suffix(".json").read_text())
        x, counts = rows_of(p, keep, extra=True)
        if counts["extra"] != len(labels_extra):
            raise SystemExit(f"{p.name}: {counts['extra']} extra codes for {len(labels_extra)} manifest rows")
        labels = ["ADNI"] * (counts["val"] + counts["test"]) + labels_extra
        rec = {"counts": counts, **measure(x, counts["train"], labels)}
        result["e512"][str(s)] = rec
        print(f"E512 seed {s}: {rec['n']} new people; T {json.dumps({k: round(v, 3) for k, v in rec['T'].items()})}; "
              f"nu {rec['nu']:.4f}; PR(e) {rec['pr_e']:.1f}; cohorts "
              f"{json.dumps({c: v['n'] for c, v in rec['cohorts'].items()})}", flush=True)
    path.write_text(json.dumps(result, indent=1))
    if not result["e512"]:
        raise SystemExit("no E512 codes")
    e512 = result["e512"]
    nu, pr = seed_median(e512, lambda v: v["nu"]), seed_median(e512, lambda v: v["pr_e"])
    first = next(iter(e512.values()))
    n_fit, n_read = first["counts"]["train"], first["n"]
    n_sabre = first["cohorts"]["SABRE"]["n"]
    chosen = {f: choose_r(f, pr, n_fit, n_read, nu) for f in FAMILIES}
    for f, (r, seen) in chosen.items():
        print(f"worlds {f}: r {r} (pilot PR(e) {seen[str(r)]:.2f} against E512's {pr:.2f}; tried {sorted(map(int, seen))})",
              flush=True)
    tasks = [(f, d, wi, n_fit, n_read, nu, chosen[f][0], n_sabre) for f in FAMILIES for d in DIMS for wi in range(WORLDS)]
    if jobs > 1:
        with Pool(jobs) as pool:
            rows = list(pool.imap(world_stats, tasks))
    else:
        rows = [world_stats(t) for t in tasks]
    result["worlds"] = {"nu": nu, "pr_e_target": pr, "n_fit": n_fit, "n_read": n_read, "n_sabre": n_sabre,
                        "r": {f: v[0] for f, v in chosen.items()}, "pilot": {f: v[1] for f, v in chosen.items()},
                        "rows": rows}
    for f in FAMILIES:
        for d in DIMS:
            sel = [w for w in rows if w["family"] == f and w["d"] == d]
            print(f"worlds {f} D {d}: T(all) median {np.median([w['T']['all'] for w in sel]):.2f}, G median "
                  f"{np.median([w['G'] for w in sel]):+.2f}", flush=True)
    path.write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) -------------------------------------------------------------------------------------------------


def range95(vals):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def inside(x, r):
    return r[0] <= x <= r[1]


def by_dim(rows, family, get):
    return {d: [get(w) for w in rows if w["family"] == family and w["d"] == d] for d in DIMS}


def gate_c(rows, t_key, g_key):
    out = {}
    for f in FAMILIES:
        t, g = by_dim(rows, f, lambda w: w["T"][t_key]), by_dim(rows, f, lambda w: w[g_key])
        med = [float(np.median(t[d])) for d in DIMS]
        ra, rb = range95(g[SEPARATE[0]]), range95(g[SEPARATE[1]])
        ordered, separate = all(a < b for a, b in zip(med, med[1:])), ra[1] < rb[0] or rb[1] < ra[0]
        out[f] = {"medians": med, "ordered": ordered, "G_ranges": [ra, rb], "separate": separate,
                  "passes": ordered and separate}
    return out


def r262(t_e, g_e, rows, t_key, g_key):
    c = gate_c(rows, t_key, g_key)
    out = {"t": t_e, "g": g_e, "keys": [t_key, g_key], "gate_c": c}
    if not all(v["passes"] for v in c.values()):
        return {**out, "word": "unmeasured at this number of people"}
    t_rng = {f: {d: range95(v) for d, v in by_dim(rows, f, lambda w: w["T"][t_key]).items()} for f in FAMILIES}
    g_rng = {f: {d: range95(v) for d, v in by_dim(rows, f, lambda w: w[g_key]).items()} for f in FAMILIES}
    q = {f: float(np.percentile(by_dim(rows, f, lambda w: w[g_key])[REF], 97.5)) for f in FAMILIES}
    out.update(q975_ref=q, t_ranges=t_rng, g_ranges=g_rng)
    if all(g_e > q[f] for f in FAMILIES):
        dims = sorted({d for f in FAMILIES for d in DIMS if inside(t_e, t_rng[f][d]) and inside(g_e, g_rng[f][d])})
        return {**out, "word": "the ceiling", "width": dims if dims else "above 45"}
    stands = all(inside(g_e, g_rng[f][REF]) and any(inside(t_e, t_rng[f][d]) for d in STANDS) for f in FAMILIES)
    return {**out, "word": "about 15 stands" if stands else "unclear"}


def gates(sc):
    g = {s: sc["gate_g"].get(str(s), {}).get("t_m") for s in SEEDS}
    gate_g = all(g[s] is not None and abs(g[s] - GATE_G[s]) <= GATE_G_TOL for s in SEEDS)
    x = {s: sc["gate_x"].get(str(s), {}).get("gate_x", {}).get("passes", False) for s in SEEDS}
    return {"G": gate_g, "G_values": g, "X": x, "T": all(x.values()) and all(str(s) in sc["e512"] for s in SEEDS)}


def rule_k(e512):
    pooled = seed_median(e512, lambda v: v["T_pooled"])
    own = {c: seed_median(e512, lambda v, c=c: v["cohorts"][c]["T_pooled_n"]) for c in COHORTS}
    diff = pooled - float(np.mean(list(own.values())))
    return {"pooled": pooled, "cohorts": own, "diff": diff, "word": "cohorts add" if diff >= K_MARGIN else
            "cohorts do not add"}


def rules(score_path, summary_path=None, json_path=None):
    sc = json.loads(Path(score_path).read_text())
    g = gates(sc)
    e512, w = sc["e512"], sc["worlds"]
    v = {"gates": g}
    lines = ["Stage 262: does E512's held-out TwoNN keep rising as new people are added? (rules in "
             "causal/stage262/NOTES.md)",
             f"kept same-visit subjects {sc['keep']}; new people {w['n_read']} (fitting rows {w['n_fit']}); draws "
             f"{sc['settings']['draws']} per point (seed {DRAW_SEED}); values are the seeds' medians", "",
             f"gate G (stage 244's c512 held-out TwoNN within {GATE_G_TOL}): {'passes' if g['G'] else 'FAILS'} ("
             + ", ".join(f"s{s} {'missing' if x is None else f'{x:.7f}'} (stage 244 {GATE_G[s]:.7f})"
                         for s, x in g["G_values"].items()) + ")",
             "gate X (recomputed E512 against stage 251's exports): " + ", ".join(
                 f"s{s} {'passes' if ok else 'FAILS'}" for s, ok in g["X"].items()),
             f"gate T (all three seeds pass X): {'passes' if g['T'] else 'FAILS'}", ""]
    t = {n: seed_median(e512, lambda r, n=n: r["T"][n]) for n in [*map(str, CURVE_N), "all"]}
    g_e = t["all"] - t[str(G_FROM)]
    k = rule_k(e512)
    lines.append("E512: T(n) = " + ", ".join(f"{n} {t[n]:.2f}" for n in t) + f"; G = T(all) − T({G_FROM}) = {g_e:+.2f}")
    lines.append(f"   noise: ν {w['nu']:.4f}, PR(e) {w['pr_e_target']:.1f}; worlds' r: {w['r']}")
    if not (g["G"] and g["T"]):
        lines.append("NOT READ: a gate fails")
        v["reading"] = "not read (a gate fails)"
    else:
        lines.append(f"RULE K: pooled T({POOLED_N}) {k['pooled']:.2f} − the four cohorts' mean "
                     f"{np.mean(list(k['cohorts'].values())):.2f} = {k['diff']:+.2f} → {k['word'].upper()} ("
                     + ", ".join(f"{c} {x:.2f}" for c, x in k["cohorts"].items()) + ")")
        if k["word"] == "cohorts add":
            t_s = seed_median(e512, lambda r: r["cohorts"]["SABRE"]["T_all"])
            g_s = t_s - seed_median(e512, lambda r: r["cohorts"]["SABRE"]["curve"][str(SABRE_N[0])])
            res = r262(t_s, g_s, w["rows"], "sabre_all", "G_S")
            lines.append(f"   the pooled curve's rise is cohort-raised; R262 reads the SABRE curve: T_S(all) {t_s:.2f}, "
                         f"G_S {g_s:+.2f}")
        else:
            res = r262(t["all"], g_e, w["rows"], "all", "G")
        for f, c in res["gate_c"].items():
            lines.append(f"gate C, {f}: medians of T by D {DIMS}: " + ", ".join(f"{x:.2f}" for x in c["medians"])
                         + f" ({'in order' if c['ordered'] else 'NOT in order'}); G 95% ranges D {SEPARATE[0]} "
                         f"[{c['G_ranges'][0][0]:+.2f}, {c['G_ranges'][0][1]:+.2f}], D {SEPARATE[1]} "
                         f"[{c['G_ranges'][1][0]:+.2f}, {c['G_ranges'][1][1]:+.2f}] "
                         f"({'separate' if c['separate'] else 'overlap'}) → {'passes' if c['passes'] else 'FAILS'}")
        word = res["word"] + (f" (width: {res['width']})" if "width" in res else "")
        lines += ["", f"R262: {word.upper()}"]
        v.update(rule_k=k, r262=res, reading=word)
    lines += ["", "described:"]
    for c in SOURCES:
        vals = [r["cohorts"][c] for r in e512.values() if c in r["cohorts"]]
        if vals:
            extra = ""
            if "curve" in vals[0]:
                extra = "; curve " + ", ".join(f"{n} {np.median([x['curve'][n] for x in vals]):.2f}"
                                               for n in vals[0]["curve"])
            lines.append(f"   {c} ({vals[0]['n']} people): T(all) {np.median([x['T_all'] for x in vals]):.2f}; ν "
                         f"{np.median([x['nu'] for x in vals]):.4f}; PR(e) {np.median([x['pr_e'] for x in vals]):.1f}"
                         + extra)
    for s, r in e512.items():
        lines.append(f"   seed {s}: T " + ", ".join(f"{n} {x:.2f}" for n, x in r["T"].items())
                     + f"; ν {r['nu']:.4f}; PR(e) {r['pr_e']:.1f}")
    for f in FAMILIES:
        for d in DIMS:
            sel = [x for x in w["rows"] if x["family"] == f and x["d"] == d]
            lines.append(f"   worlds {f} D {d}: T(all) {np.median([x['T']['all'] for x in sel]):.2f} "
                         f"[{range95([x['T']['all'] for x in sel])[0]:.2f}, {range95([x['T']['all'] for x in sel])[1]:.2f}]"
                         f"; G {np.median([x['G'] for x in sel]):+.2f}; G_S {np.median([x['G_S'] for x in sel]):+.2f}; "
                         f"PR(e) {np.median([x['pr_e'] for x in sel]):.1f}; ν {np.median([x['nu'] for x in sel]):.4f}")
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    if json_path:
        Path(json_path).write_text(json.dumps(v, indent=1, default=str))
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    s.add_argument("--adni", required=True)
    s.add_argument("--jobs", type=int, default=1)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--summary")
    r.add_argument("--json")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a.adni, a.jobs)
    else:
        rules(a.score, a.summary, a.json)


if __name__ == "__main__":
    main()
