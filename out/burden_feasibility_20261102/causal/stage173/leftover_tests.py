"""Stage 147 (rules in HANDOFF section 6, written 7 Dec about 13:13, before this code ran and before any result): tested
directly and with known power, does the contrastive-only content carry any clinical label?

    python leftover_tests.py score OUT.json --exports DIR --ae64 NPZ --ae16 NPZ --scans CSV --manifest CSV
        --demographics CSV --apoe CSV --plasma CSV --mmse CSV --tables DIR               # cluster, CPU: aggregates only
    python leftover_tests.py rules SCORE.json --stage143 JSON --stage146 JSON [--summary TXT]        # PC

The content is stage 143's (its pinned name_content.py): per view, the part of seed 42's code that both autoencoders
cannot predict and seeds 1 and 2 can, cross-fitted over all subjects; the two views side by side, reduced to their top
K principal directions, L. The base is the top 10 principal components of both autoencoders' codes. Per target: the
partial R2 of L given the base, Freedman-Lane permutations, Benjamini-Hochberg across targets, and a spike-in power
check on the real data. Prognosis: a Cox model of conversion and precision-weighted slopes of decline. Targets come
from stage 142's and stage 146's pinned code. Run from the repo root with PYTHONPATH=<stage147>[:<stage90>]:
out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import added_value as V
import code_to_code as T
import more_labels as M
import name_content as N

VIEWS = ("T1", "FLAIR")
Y, PARTNERS, AES = M.Y, M.PARTNERS, M.AES
K, K_DESCRIBED, BASE_PCS = 5, (3, 10), 10
PERMS, SPIKE_DRAWS, SPIKE_PERMS = 2000, 100, 500
LEVELS = (0.01, 0.02, 0.03, 0.05)
POWER, ALPHA, Q = 0.80, 0.05, 0.05
MDE_OK, MDE_POOR = 0.03, 0.05
SEED = 147
CLINICAL = ("mmse", "ptau217", "ab42_40", "nfl", "gfap", "diagnosis", "age")
FROM_146 = M.FAMILIES["tau and CSF"] + M.FAMILIES["neuropsychology"] + M.FAMILIES["traits"]
TARGETS = CLINICAL + FROM_146
PROGNOSIS = ("conversion_cox", "cdrsb_decline", "adas13_decline")
YEARS = 5.0


# --- the content and the base --------------------------------------------------------------------------------------


def top_scores(x, k):
    xc = x - x.mean(0)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    return xc @ vt[:k].T, float((s[:k] ** 2).sum() / (s**2).sum())


def build(reps, ids):
    """The content per view (stage 143's), L at each K, and the base, for all subjects (training, then held-out)."""
    all_ids = np.concatenate(ids).astype(str)
    y = N.stacked(reps[Y])
    e = np.concatenate([N.stacked(reps[a]) for a in AES], axis=2)
    partners = np.concatenate([N.stacked(reps[p]) for p in PARTNERS], axis=2)
    folds = T.fold_list(len(all_ids))
    contents, shares = [], {}
    for v, view in enumerate(VIEWS):
        yz, pb, pa = N.content(y[v], e[v], partners[v], folds)
        contents.append(pa - pb)
        shares[view] = T.pooled(yz, pa) - T.pooled(yz, pb)
    both = np.concatenate(contents, axis=1)
    ls = {k: top_scores(both, k) for k in (K,) + K_DESCRIBED}
    ae = np.concatenate([e[v] for v in range(len(VIEWS))], axis=1)
    ae = (ae - ae.mean(0)) / (ae.std(0) + 1e-12)
    base, _ = top_scores(ae, BASE_PCS)
    return all_ids, ls, base, shares


# --- the linear test ---------------------------------------------------------------------------------------------


def residualizer(base):
    q, _ = np.linalg.qr(np.column_stack([np.ones(len(base)), base]))
    return lambda m: m - q @ (q.T @ m)


def statistic(res, rl_pinv, rl, r):
    """Partial R2 of L for each column of r (r: the target's base residual(s), re-residualized)."""
    r = res(r)
    fit = rl @ (rl_pinv @ r)
    return (fit**2).sum(0) / (r**2).sum(0)


def linear_test(y, base, l, perms=PERMS, rng=None):
    """Partial R2 of L given the base and its Freedman-Lane permutation p."""
    rng = rng or np.random.default_rng(SEED)
    res = residualizer(base)
    ry, rl = res(y[:, None])[:, 0], res(l)
    pinv = np.linalg.pinv(rl)
    obs = float(statistic(res, pinv, rl, ry[:, None])[0])
    idx = np.stack([rng.permutation(len(y)) for _ in range(perms)], axis=1)
    null = statistic(res, pinv, rl, ry[idx])
    return {"partial_r2": obs, "p": float((1 + (null >= obs).sum()) / (perms + 1)), "n": int(len(y))}


def power(y, base, l, levels=LEVELS, draws=SPIKE_DRAWS, perms=SPIKE_PERMS, rng=None):
    """Per level: the share of draws in which a known signal of that true partial R2, added to the target's permuted
    base residual, is detected at p < ALPHA; and the minimum detectable level."""
    rng = rng or np.random.default_rng(SEED + 1)
    res = residualizer(base)
    ry, rl = res(y[:, None])[:, 0], res(l)
    pinv = np.linalg.pinv(rl)
    out = {}
    for level in levels:
        hits = 0
        for _ in range(draws):
            w = rng.normal(size=l.shape[1])
            z = rl @ (w / np.linalg.norm(w))
            noise = ry[rng.permutation(len(ry))]
            c = np.sqrt(level / (1 - level) * noise.var() / z.var())
            target = noise + c * z
            obs = statistic(res, pinv, rl, target[:, None])[0]
            idx = np.stack([rng.permutation(len(y)) for _ in range(perms)], axis=1)
            null = statistic(res, pinv, rl, res(target[:, None])[:, 0][idx])
            hits += (1 + (null >= obs).sum()) / (perms + 1) < ALPHA
        out[str(level)] = hits / draws
    detected = [lv for lv in levels if out[str(lv)] >= POWER]
    return {"power": out, "mde": min(detected) if detected else None}


def bh(ps):
    """Benjamini-Hochberg q-values."""
    ps = np.asarray(ps, dtype=float)
    order = np.argsort(ps)
    q = ps[order] * len(ps) / np.arange(1, len(ps) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


# --- prognosis ---------------------------------------------------------------------------------------------------


def cox_fit(time, event, x, iters=50):
    """Cox proportional hazards by Newton-Raphson with Breslow ties: (coefficients, log partial likelihood)."""
    order = np.argsort(-time, kind="stable")  # descending: the risk set of each row is every row before it, plus ties
    t, d, x = time[order], event[order], x[order]
    beta = np.zeros(x.shape[1])

    def parts(b):
        eta = x @ b
        eta = eta - eta.max()
        w = np.exp(eta)
        s0 = np.cumsum(w)
        s1 = np.cumsum(w[:, None] * x, axis=0)
        s2 = np.cumsum(w[:, None, None] * x[:, :, None] * x[:, None, :], axis=0)
        last = np.searchsorted(-t, -t, side="right") - 1  # the last row tied with each time
        s0, s1, s2 = s0[last], s1[last], s2[last]
        ll = float(np.sum(d * (eta - np.log(s0))))
        grad = np.sum(d[:, None] * (x - s1 / s0[:, None]), axis=0)
        mean = s1 / s0[:, None]
        hess = -np.sum(d[:, None, None] * (s2 / s0[:, None, None] - mean[:, :, None] * mean[:, None, :]), axis=0)
        return ll, grad, hess

    ll, grad, hess = parts(beta)
    for _ in range(iters):
        step = np.linalg.solve(hess - 1e-9 * np.eye(len(beta)), grad)
        new = beta - step
        ll_new, g_new, h_new = parts(new)
        while ll_new < ll - 1e-10 and np.abs(step).max() > 1e-12:  # halve until the likelihood rises
            step /= 2
            new = beta - step
            ll_new, g_new, h_new = parts(new)
        converged = abs(ll_new - ll) < 1e-9
        beta, ll, grad, hess = new, ll_new, g_new, h_new
        if converged:
            break
    return beta, ll


def cox_test(time, event, covariates, l, perms=PERMS, rng=None):
    rng = rng or np.random.default_rng(SEED + 2)
    _, ll0 = cox_fit(time, event, covariates)
    beta, ll1 = cox_fit(time, event, np.column_stack([covariates, l]))
    obs = 2 * (ll1 - ll0)
    null = np.array([2 * (cox_fit(time, event, np.column_stack([covariates, l[rng.permutation(len(l))]]))[1] - ll0)
                     for _ in range(perms)])
    return {"lr": float(obs), "p": float((1 + (null >= obs).sum()) / (perms + 1)), "n": int(len(time)),
            "events": int(event.sum()), "l_coefficients": beta[-l.shape[1]:].tolist()}


def weighted_test(y, w, covariates, l, perms=PERMS, rng=None):
    """The linear test on precision-weighted rows (each row times sqrt(w), the intercept a column of sqrt(w))."""
    sw = np.sqrt(w)
    base = np.column_stack([sw, covariates * sw[:, None]])
    q, _ = np.linalg.qr(base)
    res = lambda m: m - q @ (q.T @ m)  # noqa: E731 (no separate intercept: sqrt(w) is the weighted one)
    ry, rl = res((y * sw)[:, None])[:, 0], res(l * sw[:, None])
    pinv = np.linalg.pinv(rl)
    obs = float(statistic(res, pinv, rl, ry[:, None])[0])
    rng = rng or np.random.default_rng(SEED + 3)
    idx = np.stack([rng.permutation(len(y)) for _ in range(perms)], axis=1)
    null = statistic(res, pinv, rl, ry[idx])
    return {"partial_r2": obs, "p": float((1 + (null >= obs).sum()) / (perms + 1)), "n": int(len(y))}


def prognosis_data(tables, main):
    """Per CN/MCI subject: the time to the first worse diagnosis within YEARS (or censoring at the last diagnosis),
    MCI at the scan, and the CDR-SB and ADAS13 slopes over YEARS with their precision and baseline value."""
    d = Path(tables)
    dx = M.rows_by_subject(d / M.TABLES["diagnosis"], ("EXAMDATE", "USERDATE"))
    cdr = M.rows_by_subject(d / M.TABLES["cdr"], ("VISDATE", "USERDATE"))
    adas = M.rows_by_subject(d / M.TABLES["adas"], ("VISDATE", "USERDATE"))
    out = {}
    for s, (t1, _) in main.items():
        rows = dx.get(s, [])
        base = M.nearest(rows, t1, 180, M.diagnosis)
        if base not in (1.0, 2.0):
            continue
        rec = {"mci": float(base == 2.0)}
        later = sorted(((when - t1).days / 365.25, M.diagnosis(r)) for when, r in rows)
        later = [(t, v) for t, v in later if v is not None and 0 < t <= YEARS]
        worse = [t for t, v in later if v > base]
        if worse:
            rec["time"], rec["event"] = worse[0], 1.0
        elif later:
            rec["time"], rec["event"] = later[-1][0], 0.0
        for name, table, col in (("cdrsb", cdr, "CDRSB"), ("adas13", adas, "TOTAL13")):
            get = lambda r, c=col: M.number(r.get(c))  # noqa: E731
            pts = [((when - t1).days / 365.25, get(r)) for when, r in table.get(s, [])]
            pts = [(t, v) for t, v in pts if v is not None and -90 / 365.25 <= t <= YEARS]
            baseline = M.nearest(table.get(s, []), t1, 180, get)
            if len(pts) >= 2 and baseline is not None:
                t = np.array([p[0] for p in pts])
                if t.max() - t.min() >= 1.0:
                    v = np.array([p[1] for p in pts])
                    rec[name] = {"slope": float(np.polyfit(t, v, 1)[0]), "weight": float(((t - t.mean()) ** 2).sum()),
                                 "baseline": float(baseline)}
        out[s] = rec
    return out


# --- score (cluster) -----------------------------------------------------------------------------------------------


def run(all_ids, ls, base, values, prognosis=None, spike=True, perms=PERMS, draws=SPIKE_DRAWS, spike_perms=SPIKE_PERMS):
    l = ls[K][0]
    at = {s: i for i, s in enumerate(all_ids)}
    report = {"targets": {}, "described": {f"K={k}": {} for k in K_DESCRIBED}, "age_sex": {}}
    for target in TARGETS:
        rows = np.array([at[s] for s in all_ids if target in values.get(s, {})], dtype=int)
        if len(rows) < 50:
            report["targets"][target] = None
            continue
        y = np.array([values[all_ids[i]][target] for i in rows])
        res = linear_test(y, base[rows], l[rows], perms)
        if spike:
            res.update(power(y, base[rows], l[rows], draws=draws, perms=spike_perms))
        report["targets"][target] = res
        for k in K_DESCRIBED:
            report["described"][f"K={k}"][target] = linear_test(y, base[rows], ls[k][0][rows], perms)
        cov = [i for i in rows if "age" in values[all_ids[i]] and "male" in values[all_ids[i]]]
        if target not in ("age",) and len(cov) >= 50:
            ya = np.array([values[all_ids[i]][target] for i in cov])
            extra = np.array([[values[all_ids[i]]["age"], values[all_ids[i]]["male"]] for i in cov])
            report["age_sex"][target] = linear_test(ya, np.column_stack([base[cov], extra]), l[cov], perms)
        print(f"{target}: n {res['n']}, partial R2 {res['partial_r2']:.4f}, p {res['p']:.4f}, mde {res.get('mde')}",
              flush=True)
    report["prognosis"] = {}
    if prognosis is not None:
        conv = [(at[s], r) for s, r in prognosis.items() if s in at and "time" in r]
        if len(conv) >= 50:
            idx = np.array([i for i, _ in conv])
            time = np.array([r["time"] for _, r in conv])
            event = np.array([r["event"] for _, r in conv])
            cov = np.column_stack([base[idx], [r["mci"] for _, r in conv]])
            report["prognosis"]["conversion_cox"] = cox_test(time, event, cov, l[idx], perms)
        for name in ("cdrsb", "adas13"):
            have = [(at[s], r[name]) for s, r in prognosis.items() if s in at and name in r]
            if len(have) >= 50:
                idx = np.array([i for i, _ in have])
                y = np.array([h["slope"] for _, h in have])
                w = np.array([h["weight"] for _, h in have])
                cov = np.column_stack([base[idx], [h["baseline"] for _, h in have]])
                report["prognosis"][f"{name}_decline"] = weighted_test(y, w, cov, l[idx], perms)
    tests = [(t, r["p"]) for t, r in report["targets"].items() if r] + \
            [(t, r["p"]) for t, r in report["prognosis"].items()]
    for (t, _), q in zip(tests, bh([p for _, p in tests])):
        (report["targets"].get(t) or report["prognosis"][t])["q"] = q
    return report


def score(out, a):
    codes = {Y: f"{a.exports}/{Y}.npz", **{p: f"{a.exports}/{p}.npz" for p in PARTNERS}, "ae64": a.ae64, "ae16": a.ae16}
    reps, ids = A.representations(codes, {}, [], None)
    import biomarker_graph as G

    main = G.main_subjects(a.scans, a.manifest)
    values, counts = M.targets(a.tables, main)
    clinical, _ = V.clinical(a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
    for s, row in clinical.items():
        values.setdefault(s, {}).update(row)
    all_ids, ls, base, shares = build(reps, ids)
    prognosis = prognosis_data(a.tables, main)
    report = run(all_ids, ls, base, values, prognosis)
    report.update({"shares": shares, "l_share": {f"K={k}": v[1] for k, v in ls.items()}, "counts146": counts,
                   "settings": {"k": K, "base_pcs": BASE_PCS, "perms": PERMS, "spike_draws": SPIKE_DRAWS,
                                "spike_perms": SPIKE_PERMS, "levels": LEVELS, "power": POWER, "alpha": ALPHA, "q": Q,
                                "years": YEARS},
                   "subjects": {"all": len(all_ids), "main": len(main)}})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdict_z(report):
    tests = [r for r in report["targets"].values() if r] + list(report["prognosis"].values())
    if any(r["q"] < Q for r in tests):
        return "the content carries label information", [t for t, r in {**report["targets"], **report["prognosis"]}.items()
                                                         if r and r["q"] < Q]
    mdes = [r.get("mde") for r in report["targets"].values() if r]
    mdes = [m if m is not None else 1.0 for m in mdes]
    if mdes and np.median(mdes) <= MDE_OK:
        return "none, to within the measured power", []
    return "none found, underpowered", [t for t, r in report["targets"].items() if r and (r.get("mde") or 1.0) > MDE_POOR]


def replicas(report, stage143, stage146):
    s143 = json.loads(Path(stage143).read_text())["ae64+ae16"]
    gaps = {v: abs(report["shares"][v] - s143[v]["share"]) for v in VIEWS}
    c146 = json.loads(Path(stage146).read_text())["counts"]
    same = all(report["counts146"].get(t) == n for t, n in c146.items())
    return {"shares": {"within": sum(g <= 0.005 for g in gaps.values()), "of": len(gaps), "largest": max(gaps.values())},
            "counts": same}


def rules(path, stage143, stage146, summary_path=None):
    rep = json.loads(Path(path).read_text())
    r = replicas(rep, stage143, stage146)
    ok = r["shares"]["within"] == r["shares"]["of"] and r["counts"]
    lines = ["== Stage 147: the contrastive-only content's own directions (K = 5) against every clinical label: partial "
             "R2 given the autoencoders' top 10 components, permutations, BH across targets, spike-in power",
             f"   replicas: stage 143's content shares {r['shares']['within']} of {r['shares']['of']} within .005 (largest "
             f"{r['shares']['largest']:.4f}); stage 146's subject counts {'equal' if r['counts'] else 'differ'}",
             f"   L (K = 5) holds {rep['l_share']['K=5']:.2f} of the content (K = 3 {rep['l_share']['K=3']:.2f}, "
             f"K = 10 {rep['l_share']['K=10']:.2f})"]
    for t, res in rep["targets"].items():
        if not res:
            lines.append(f"     {t}: too few subjects")
            continue
        k3, k10 = rep["described"]["K=3"][t], rep["described"]["K=10"][t]
        asx = rep["age_sex"].get(t)
        lines.append(f"     {t:<24} n {res['n']:>4}  partial R2 {res['partial_r2']:.4f}  p {res['p']:.4f}  q {res['q']:.3f}  "
                     f"MDE {res.get('mde')}  (K=3 p {k3['p']:.3f}; K=10 p {k10['p']:.3f}"
                     + (f"; +age,sex p {asx['p']:.3f}" if asx else "") + ")")
    for t, res in rep["prognosis"].items():
        stat = f"LR {res['lr']:.2f}, events {res['events']}" if "lr" in res else f"partial R2 {res['partial_r2']:.4f}"
        lines.append(f"     {t:<24} n {res['n']:>4}  {stat}  p {res['p']:.4f}  q {res['q']:.3f}")
    verdict, which = verdict_z(rep) if ok else ("not read", [])
    mdes = [x.get("mde") for x in rep["targets"].values() if x]
    lines.append(f"   median MDE over the linear targets: {np.median([m if m else 1.0 for m in mdes]):.2f}")
    lines.append(f"   Z: {verdict}" + (f" ({', '.join(which)})" if which else ""))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    v = {"replicas": ok, "Z": verdict, "which": which}
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    for name in ("exports", "ae64", "ae16", "scans", "manifest", "demographics", "apoe", "plasma", "mmse", "tables"):
        s.add_argument(f"--{name}", required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--stage143", required=True)
    r.add_argument("--stage146", required=True)
    r.add_argument("--summary", type=Path)
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.stage143, a.stage146, a.summary)


if __name__ == "__main__":
    main()
