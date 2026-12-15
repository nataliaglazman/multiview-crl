"""Stage 209 (rules in causal/stage209/NOTES.md, written 14 Dec about 14:05, before this code, its simulation or any
result): does any code add to FreeSurfer's table (with acquisition) in predicting the ASHS subfields, and does the
1 mm-only content add beyond three 2 mm codes? Stage 208's corrected design: the targets are not residualized; the
base (ridge on the table) and the code (stage 187's K' on the base's honest residuals) predict each held row together,
inside one cross-fit, against the base alone.

  python incremental209.py simulate OUT --null N --power N [--jobs J]                                     # PC
  python incremental209.py score OUT --adni DIR --tables DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster
  python incremental209.py rules SCORE --sim SIM [--summary TXT]                                          # PC

subfields208.py (stage 208's, 107333f0ee06) beside this file for matching, covariates and J/J'. Run with
PYTHONPATH=<stage209>:<stage187>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
Everything written is an aggregate over subjects.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import subfields208 as S8

SEEDS, VIEWS, SUBFIELDS, TAU = S8.SEEDS, S8.VIEWS, S8.SUBFIELDS, S8.TAU
INNER_FOLDS, INNER_SEED, RESAMPLE_SEED = 5, 209, 181
MIN_SUBJECTS, MIN_NULL, MIN_POWER, QUANTILE = 500, 60, 20, 95


def summary(point, samples):
    return S8.summary(point, samples)


# --- the statistic -----------------------------------------------------------------------------------------------------


def ridge_predict(xf, yf, xh):
    """Ridge on x standardized on the fitting rows, one penalty per target by leave-one-out."""
    from sklearn.linear_model import RidgeCV

    mean, sd = xf.mean(0), xf.std(0)
    sd[sd < 1e-8] = 1.0
    model = RidgeCV(alphas=S8.ALPHAS, alpha_per_target=True).fit((xf - mean) / sd, yf)
    return np.asarray(model.predict((xh - mean) / sd)).reshape(len(xh), yf.shape[1])


def honest_residuals(x, y, k=INNER_FOLDS, seed=INNER_SEED):
    """y minus the base's prediction, each row predicted by a fit without it (an inner k-fold split)."""
    r = np.zeros_like(y)
    for held in np.array_split(np.random.default_rng(seed).permutation(len(y)), k):
        fit = np.setdiff1d(np.arange(len(y)), held)
        r[held] = y[held] - ridge_predict(x[fit], y[fit], x[held])
    return r


def base_parts(base, y, folds):
    """The base's cross-fitted predictions, and per outer fold (fitting rows, held rows, the fitting rows' honest
    residuals), which every code's prediction reuses."""
    pb, parts = np.zeros_like(y), []
    for held in folds:
        fit = np.setdiff1d(np.arange(len(y)), held)
        pb[held] = ridge_predict(base[fit], y[fit], base[held])
        parts.append((fit, held, honest_residuals(base[fit], y[fit])))
    return pb, parts


def with_code(code, pb, parts):
    """The base's predictions plus K' on the code, fitted on each outer fold's honest residuals."""
    import code_to_code as T
    import recross as RC

    pc = pb.copy()
    for fit, held, r in parts:
        cf, ch = T.standardize(code[fit], code[held])
        pc[held] += RC.predict_k(cf, ch, r)["kernel"]
    return pc


def gains(reps, rows_tr, rows_he, base, y, folds, idx):
    """Per representation and view, each target's gain R2(base + code) - R2(base) and its resamples (paired); and the
    base's R2."""
    import adni_anchors as A

    pb, parts = base_parts(base, y, folds)
    r2b, bb = A.r2(y, pb), A.boot_r2(y, pb, idx)
    gain, gboot = {}, {}
    for lab, rep in reps.items():
        for v, view in enumerate(VIEWS):
            code = np.concatenate([np.asarray(rep[3][v], dtype=np.float64)[rows_tr],
                                   np.asarray(rep[4][v], dtype=np.float64)[rows_he]])
            pc = with_code(code, pb, parts)
            gain.setdefault(lab, {})[view] = {"kernel": A.r2(y, pc) - r2b}
            gboot[(lab, view)] = A.boot_r2(y, pc, idx) - bb
    return gain, gboot, r2b, bb


def gain_statistics(gain, gboot, k):
    """G per group (stage 208's statistics on the gains), each group's seeds, Delta, D and P."""
    st = S8.statistics(gain, gboot, np.arange(k))
    st["per_target"] = {g: [float(x) for x in np.median([S8.view_mean(gain, f"{g}_s{s}") for s in SEEDS], axis=0)]
                        for g in ("C2", "C1", "A2", "A1") if all(f"{g}_s{s}" in gain for s in SEEDS)}
    return st


def verdict_g(g, seeds, m):
    if g["point"] >= m and g["lo"] > 0 and min(seeds) > 0:
        return "adds"
    if g["point"] < m:
        return "adds nothing detectable"
    return "unresolved"


def reading(g2, g1, p):
    if "adds" in (g2, g1) and p == "carries":
        return "the codes hold MTL anatomy finer than FreeSurfer's table, and the 1 mm-only content is part of it"
    if "adds" in (g2, g1):
        return ("the codes hold MTL anatomy finer than FreeSurfer's table"
                + ("; the 1 mm-only content is not this anatomy" if p == "does not" else ""))
    if p == "does not" and g2 == g1 == "adds nothing detectable":
        return "no code adds to the table; the 1 mm-only content is not this anatomy"
    return "described as it comes"


# --- score (cluster, CPU) ----------------------------------------------------------------------------------------------


def block(reps, rows_tr, rows_he, y, base, k):
    import adni_anchors as A
    import code_to_code as T

    n = len(y)
    gain, gboot, r2b, _ = gains(reps, rows_tr, rows_he, base, y, T.fold_list(n),
                                A.boot_indices(n, seed=RESAMPLE_SEED))
    st = gain_statistics(gain, gboot, k)
    st["base_r2"] = [float(x) for x in r2b]
    st["base_mean"] = float(np.mean(r2b))
    return st


def score(out, a):
    import adni_anchors as A

    t0 = time.time()
    found = {f"{g}_s{s}": str(Path(a.adni) / p.format(s)) for g, p in S8.GROUPS.items() for s in SEEDS}
    reps, (ids_train, ids_held) = A.representations(found, {}, [], None)
    ids_train, ids_held = [str(s) for s in ids_train], [str(s) for s in ids_held]
    print(f"gate I passes: {len(reps)} codes, {len(ids_train)} training and {len(ids_held)} held-out subjects", flush=True)
    S8.add_joints(reps)
    all_ids = ids_train + ids_held
    scans = S8.bank_scans(a.anchors)
    table, acquisition = S8.covariates(np.array(all_ids), len(ids_train), a.anchors, a.freesurfer, a.manifest)
    ashs, counts, qc_levels = S8.match_ashs(Path(a.tables) / S8.ASHS_FILE, scans)
    tau, tau_counts = S8.match_tau(Path(a.tables) / S8.TAU_FILE, scans)
    result = {"subjects": {"ashs": counts, "ashs_qc_levels": qc_levels, "tau": tau_counts}}
    keep = [s for s in ashs if s in table and s in acquisition]
    rows_tr, rows_he, order = S8.rows_of(keep, ids_train, ids_held)
    result["subjects"]["subfields (ASHS, table, acquisition)"] = len(order)
    result["gate_S"] = len(order) >= MIN_SUBJECTS
    Path(out).write_text(json.dumps(result, indent=1))
    if not result["gate_S"]:
        raise SystemExit(f"gate S fails: {len(order)} subjects with subfields")
    y = np.array([ashs[s]["y"] for s in order])
    base = np.hstack([np.array([table[s] for s in order]), np.array([[ashs[s]["icv"]] for s in order]),
                      np.array([acquisition[s] for s in order])])
    result["subfields"] = block(reps, rows_tr, rows_he, y, base, len(SUBFIELDS))
    result["gate_B"] = result["subfields"]["base_mean"] > 0
    Path(out).write_text(json.dumps(result, indent=1))
    g = result["subfields"]
    print(f"subfields: base R2 {g['base_mean']:.3f}; G {json.dumps({k: round(v['point'], 4) for k, v in g['M'].items()})}"
          f"; P {g['P']['point']:+.4f}", flush=True)
    alone = S8.read_block({k: v for k, v in reps.items() if not k.startswith("J")}, rows_tr, rows_he, y,
                          len(SUBFIELDS), ("alone",))["alone"]
    result["alone"] = {"M": alone["M"], "per_target": alone["per_target"]}
    result["seconds"] = {"subfields": time.time() - t0}
    Path(out).write_text(json.dumps(result, indent=1))
    t1 = time.time()
    keep_t = [s for s in tau if s in table and s in acquisition]
    rows_tr, rows_he, order = S8.rows_of(keep_t, ids_train, ids_held)
    result["subjects"]["tau (tau, table, acquisition)"] = len(order)
    if len(order) >= 100:
        y = np.array([tau[s] for s in order])
        base = np.hstack([np.array([table[s] for s in order]), np.array([acquisition[s] for s in order])])
        result["tau"] = block(reps, rows_tr, rows_he, y, base, len(TAU))
    result["seconds"]["tau"] = time.time() - t1
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the simulation (PC) -----------------------------------------------------------------------------------------------

SIM_N, SIM_TRAIN, SIM_TABLE, SIM_ANATOMY, SIM_FINE = 778, 566, 200, 10, 4
SHARES = {"anatomy": 0.45, "fine": 0.25}  # of each target's variance; the rest is noise
POWER_P = (0.02, 0.05)  # the 1 mm codes hold the fine latents at these shares
POWER_G = 0.05  # every code holds them at this share


def add_share(z, t, share):
    return z + np.sqrt(share / (1 - share) * S8.ss(z) / S8.ss(t)) * t


def sim_data(rng, fine_1mm=0.0, fine_all=0.0, n=SIM_N, units=20, own=6):
    """reps (C2_s*, C1_s*, J_s*, J'_s*), the targets and the table."""
    a = rng.standard_normal((n, SIM_ANATOMY))
    f = rng.standard_normal((n, SIM_FINE))
    table = a @ rng.standard_normal((SIM_ANATOMY, SIM_TABLE)) + 0.5 * rng.standard_normal((n, SIM_TABLE))
    k = len(SUBFIELDS)
    g_a = S8.standardized_cols(np.tanh(a @ rng.standard_normal((SIM_ANATOMY, k)) / np.sqrt(SIM_ANATOMY) * 1.5))
    g_f = S8.standardized_cols(np.tanh(f @ rng.standard_normal((SIM_FINE, k)) / np.sqrt(SIM_FINE) * 1.5))
    y = (np.sqrt(SHARES["anatomy"]) * g_a + np.sqrt(SHARES["fine"]) * g_f
         + np.sqrt(1 - sum(SHARES.values())) * rng.standard_normal((n, k)))
    seen = [a + 0.3 * rng.standard_normal(a.shape) for _ in range(2)]
    x = rng.standard_normal((n, S8.SIM_EXTRA))
    x_seen = [x + 0.3 * rng.standard_normal(x.shape) for _ in range(2)]
    f_seen = [f + 0.3 * rng.standard_normal(f.shape) for _ in range(2)]
    reps = {}
    for res in ("C2", "C1"):
        sp = S8.SIM_SPREAD_1MM if res == "C1" else S8.SIM_SPREAD
        fine = fine_all + (fine_1mm if res == "C1" else 0.0)
        for s in SEEDS:
            w, h, b = S8.mixing(rng, SIM_ANATOMY, units), S8.mixing(rng, len(S8.PAIRS), units), S8.mixing(rng, own, units)
            wx, wf = S8.mixing(rng, S8.SIM_EXTRA, units), S8.mixing(rng, SIM_FINE, units)
            u = rng.standard_normal((n, own))
            views = []
            for v in range(2):
                z = (seen[v] @ w + 0.3 * S8.harmonics(seen[v]) @ h + sp * 0.6 * u @ b
                     + sp * 0.3 * rng.standard_normal((n, units)))
                if res == "C1":
                    z = add_share(z, x_seen[v] @ wx, S8.SIM_ADDED)
                if fine > 0:
                    z = add_share(z, f_seen[v] @ wf, fine)
                views.append(z)
            zz = np.stack(views)
            reps[f"{res}_s{s}"] = ("code", units, None, zz[:, :SIM_TRAIN], zz[:, SIM_TRAIN:])
    return S8.add_joints(reps), y, table


def sim_run(seed, fine_1mm=0.0, fine_all=0.0):
    import adni_anchors as A
    import code_to_code as T

    rng = np.random.default_rng(seed)
    reps, y, table = sim_data(rng, fine_1mm, fine_all, n=SIM_N)
    gain, gboot, r2b, _ = gains(reps, np.arange(SIM_TRAIN), np.arange(SIM_N - SIM_TRAIN), table, y,
                                T.fold_list(SIM_N), A.boot_indices(SIM_N, seed=RESAMPLE_SEED))
    st = gain_statistics(gain, gboot, len(SUBFIELDS))
    return {"seed": seed, "fine_1mm": fine_1mm, "fine_all": fine_all, "base": float(np.mean(r2b)), "G": st["M"],
            "G_seed": st["M_seed"], "P": st["P"], "delta": st["delta_F"]}


def margins(null):
    return {"m_G": float(np.percentile([max(r["G"]["C2"]["point"], r["G"]["C1"]["point"]) for r in null], QUANTILE)),
            "m_P": float(np.percentile([r["P"]["point"] for r in null], QUANTILE))}


def run_verdicts(r, m):
    seeds = lambda g: list(r["G_seed"][g].values())  # noqa: E731
    return (verdict_g(r["G"]["C2"], seeds("C2"), m["m_G"]), verdict_g(r["G"]["C1"], seeds("C1"), m["m_G"]),
            S8.verdict_p(r["P"], m["m_P"]))


def power_summary(sim):
    m, out = sim["margins"], {"null": {}}
    for r in sim["null"]:
        key = " / ".join(run_verdicts(r, m))
        out["null"][key] = out["null"].get(key, 0) + 1
    for p in POWER_P:
        rows = [r for r in sim["power"] if r["fine_1mm"] == p]
        out[f"P at {p}"] = {"runs": len(rows),
                            "carries": float(np.mean([run_verdicts(r, m)[2] == "carries" for r in rows])) if rows else None}
    rows = [r for r in sim["power"] if r["fine_all"] == POWER_G]
    out[f"G at {POWER_G}"] = {"runs": len(rows), "adds (C2 and C1)": float(np.mean(
        [run_verdicts(r, m)[:2] == ("adds", "adds") for r in rows])) if rows else None}
    return out


def simulate(out, n_null, n_power, jobs, seed=209):
    from joblib import Parallel, delayed, parallel_config

    t = time.time()
    plan = [(seed + i, 0.0, 0.0) for i in range(n_null)]
    plan += [(seed + 10000 * (k + 1) + i, p, 0.0) for k, p in enumerate(POWER_P) for i in range(n_power)]
    plan += [(seed + 90000 + i, 0.0, POWER_G) for i in range(n_power)]
    with parallel_config(backend="loky", inner_max_num_threads=2):
        runs = Parallel(n_jobs=jobs)(delayed(sim_run)(s, p1, pa) for s, p1, pa in plan)
    null = [r for r in runs if r["fine_1mm"] == 0 and r["fine_all"] == 0]
    result = {"n": SIM_N, "shares": SHARES, "null": null, "power": [r for r in runs if r not in null],
              "seconds": time.time() - t}
    result["margins"] = m = margins(null)
    result["power_summary"] = power_summary(result)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"m_G {m['m_G']:.4f}, m_P {m['m_P']:.4f}; null base R2 {np.mean([r['base'] for r in null]):.3f}, G C2 "
          f"{np.median([r['G']['C2']['point'] for r in null]):+.4f}, C1 {np.median([r['G']['C1']['point'] for r in null]):+.4f}"
          f", P {np.median([r['P']['point'] for r in null]):+.4f}; {result['power_summary']}", flush=True)
    return result


# --- the rules (PC) ----------------------------------------------------------------------------------------------------


def rules(score_path, sim_path, summary_path=None):
    sc, sim = json.loads(Path(score_path).read_text()), json.loads(Path(sim_path).read_text())
    fmt = S8.fmt
    lines = ["Stage 209 (rules in causal/stage209/NOTES.md)", f"subjects: {json.dumps(sc['subjects'])}"]
    result = {"verdict_G2": None, "verdict_G1": None, "verdict_P": None, "reading": None}
    ps = sim["power_summary"]
    runs = [ps[f"P at {p}"]["runs"] for p in POWER_P] + [ps[f"G at {POWER_G}"]["runs"]]
    if len(sim["null"]) < MIN_NULL or min(runs) < MIN_POWER:
        lines.append(f"GATE T FAILS ({len(sim['null'])} null runs, power runs {runs}): nothing is read")
        return S8.finish(lines, result, summary_path)
    m = sim["margins"]
    lines.append(f"simulation (n {sim['n']}): {len(sim['null'])} null runs, base R2 "
                 f"{np.mean([r['base'] for r in sim['null']]):.3f}; m_G {m['m_G']:.4f}, m_P {m['m_P']:.4f}")
    lines.append(f"  null verdicts (G2 / G1 / P): {ps['null']}")
    lines.append(f"  power: {json.dumps({k: v for k, v in ps.items() if k != 'null'})}")
    if not sc.get("gate_S"):
        lines.append("GATE S FAILS: nothing is read")
        return S8.finish(lines, result, summary_path)
    g = sc["subfields"]
    lines.append(f"gates I, S, T pass; base R2 (FreeSurfer's table, ASHS ICV, acquisition) mean {g['base_mean']:.3f}, "
                 f"per target {' '.join(f'{x:.2f}' for x in g['base_r2'])}")
    if not sc.get("gate_B"):
        lines.append("GATE B FAILS: the base reads the subfields at or below 0; nothing is read")
        return S8.finish(lines, result, summary_path)
    seeds = lambda k: list(g["M_seed"][k].values())  # noqa: E731
    v2, v1 = verdict_g(g["M"]["C2"], seeds("C2"), m["m_G"]), verdict_g(g["M"]["C1"], seeds("C1"), m["m_G"])
    vp = S8.verdict_p(g["P"], m["m_P"])
    result.update({"verdict_G2": v2, "verdict_G1": v1, "verdict_P": vp, "reading": reading(v2, v1, vp), "margins": m,
                   "G": g["M"], "P": g["P"]})
    lines.append("gain over the base, G: " + ", ".join(f"{k} {fmt(v)}" for k, v in g["M"].items()))
    lines.append("  per seed " + json.dumps({k: [round(x, 4) for x in v.values()] for k, v in g["M_seed"].items()}))
    lines.append(f"  P {fmt(g['P'])}; per 1 mm seed {json.dumps({k: round(v, 4) for k, v in g['P_seed'].items()})}")
    lines.append(f"RULE G, 2 mm: {v2.upper()}")
    lines.append(f"RULE G, 1 mm: {v1.upper()}")
    lines.append(f"RULE P: {vp.upper()}")
    lines.append(f"READING: {result['reading'].upper()}")
    lines.append("described:")
    lines.append(f"  delta (G C1 - G C2) {fmt(g['delta_F'])}; D 2mm {fmt(g['D']['2mm'])}, 1mm {fmt(g['D']['1mm'])}")
    lines.append(f"  gain per target ({', '.join(SUBFIELDS)}):")
    for k, v in g["per_target"].items():
        lines.append(f"    {k}: " + " ".join(f"{x:+.3f}" for x in v))
    if "alone" in sc:
        lines.append("  the code alone (R2, not adjusted): " + ", ".join(f"{k} {v['point']:.3f}"
                                                                       for k, v in sc["alone"]["M"].items()))
    if "tau" in sc:
        t = sc["tau"]
        lines.append(f"  tau ({sc['subjects'].get('tau (tau, table, acquisition)')} subjects): base R2 "
                     f"{' '.join(f'{x:.2f}' for x in t['base_r2'])}; G " + ", ".join(f"{k} {fmt(v)}" for k, v in t["M"].items())
                     + f"; P {fmt(t['P'])}")
    lines.append(f"  time: {json.dumps({k: round(v) for k, v in sc.get('seconds', {}).items()})} s")
    return S8.finish(lines, result, summary_path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("out")
    s.add_argument("--null", type=int, default=MIN_NULL)
    s.add_argument("--power", type=int, default=MIN_POWER)
    s.add_argument("--jobs", type=int, default=4)
    sc = sub.add_parser("score")
    sc.add_argument("out")
    for k in ("--adni", "--tables", "--anchors", "--freesurfer", "--manifest"):
        sc.add_argument(k, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--sim", required=True)
    r.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "simulate":
        simulate(a.out, a.null, a.power, a.jobs)
    elif a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.sim, a.summary)


if __name__ == "__main__":
    main()
