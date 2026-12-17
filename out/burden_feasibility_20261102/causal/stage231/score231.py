"""Stage 231 (rules in causal/stage231/NOTES.md, written 16 Dec 11:35, before this code, its simulation or any result):
stage 209 at 64 units. Does a 64-unit code add to FreeSurfer's table (with ASHS ICV and acquisition) in predicting the
ASHS subfields, and does the 64-unit 1 mm-only content add beyond three 64-unit 2 mm codes? Stage 209's pipeline
(incremental209.py 4c6585a134c4, subfields208.py 107333f0ee06, unchanged copies beside this file); only the code paths
and the simulation's width change. Stage 209's 20-unit groups are re-read in the same job (gate A) and W = G(64) - G(20)
is described with paired resamples.

  python score231.py simulate OUT --null N --power N [--jobs J]                                           # PC
  python score231.py score OUT --adni DIR --tables DIR --anchors CSV --freesurfer CSV --manifest CSV       # cluster
  python score231.py rules SCORE --sim SIM --score209 JSON [--summary TXT]                                # PC

Run with PYTHONPATH=<stage231>:<stage187>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
Everything written is an aggregate over subjects.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import incremental209 as I9
import subfields208 as S8

SEEDS, VIEWS, SUBFIELDS, TAU = S8.SEEDS, S8.VIEWS, S8.SUBFIELDS, S8.TAU
GROUPS64 = {"C2": "stage150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s{}.npz",
            "C1": "stage210/exports/adni_n4_192_codebatch_predict1_c64_20k_j6_s{}.npz",
            "A2": "stage175/ae96_u64_s{}/trained.npz",
            "A1": "stage180/ae192_u64_s{}/trained.npz"}
GROUPS20 = S8.GROUPS  # stage 209's
NARROW = "w20"  # label suffix of the 20-unit codes while loading
UNITS, OWN = 64, 19  # the simulation's width and its seed-specific units (stage 209's 6 of 20, scaled)
GATE_A = 0.0005
MIN_SUBJECTS = I9.MIN_SUBJECTS
ALONE_RUNS = 20  # null runs whose codes are also read alone (described)


# --- the statistic -----------------------------------------------------------------------------------------------------


def width_differences(gain64, gboot64, gain20, gboot20, k):
    """W = G(64) - G(20) per group, on the same subjects, folds and resamples (paired)."""
    import width as W

    out = {}
    for g in ("C2", "C1", "A2", "A1"):
        l64, l20 = [f"{g}_s{s}" for s in SEEDS], [f"{g}_s{s}" for s in SEEDS]
        if not (all(x in gain64 for x in l64) and all(x in gain20 for x in l20)):
            continue
        p64, s64 = W.per_measure(gain64, gboot64, l64)
        p20, s20 = W.per_measure(gain20, gboot20, l20)
        out[g] = S8.summary((p64[:k] - p20[:k]).mean(), (s64[:, :k] - s20[:, :k]).mean(1))
    return out


def split(reps):
    """The 64-unit codes and the 20-unit ones (suffix dropped), each with its J and J'."""
    wide = {k: v for k, v in reps.items() if NARROW not in k}
    narrow = {k.replace(NARROW, ""): v for k, v in reps.items() if NARROW in k}
    return S8.add_joints(wide), S8.add_joints(narrow)


def subfield_block(wide, narrow, rows_tr, rows_he, y, base):
    import adni_anchors as A
    import code_to_code as T

    n, k = len(y), y.shape[1]
    folds, idx = T.fold_list(n), A.boot_indices(n, seed=I9.RESAMPLE_SEED)
    g64, b64, r2b, _ = I9.gains(wide, rows_tr, rows_he, base, y, folds, idx)
    g20, b20, _, _ = I9.gains(narrow, rows_tr, rows_he, base, y, folds, idx)
    st64, st20 = I9.gain_statistics(g64, b64, k), I9.gain_statistics(g20, b20, k)
    for st in (st64, st20):
        st["base_r2"] = [float(x) for x in r2b]
        st["base_mean"] = float(np.mean(r2b))
    return st64, st20, width_differences(g64, b64, g20, b20, k)


# --- score (cluster, CPU) ----------------------------------------------------------------------------------------------


def score(out, a):
    import adni_anchors as A

    t0 = time.time()
    found = {f"{g}_s{s}": str(Path(a.adni) / p.format(s)) for g, p in GROUPS64.items() for s in SEEDS}
    found.update({f"{g}{NARROW}_s{s}": str(Path(a.adni) / p.format(s)) for g, p in GROUPS20.items() for s in SEEDS})
    reps, (ids_train, ids_held) = A.representations(found, {}, [], None)  # exits if any code's subjects differ
    ids_train, ids_held = [str(s) for s in ids_train], [str(s) for s in ids_held]
    units = sorted({(k, v[1]) for k, v in reps.items()})
    print(f"gate I passes: {len(reps)} codes in one subject order, {len(ids_train)} training and {len(ids_held)} "
          f"held-out subjects; widths {sorted({u for _, u in units})}", flush=True)
    wide, narrow = split(reps)
    all_ids = ids_train + ids_held
    scans = S8.bank_scans(a.anchors)
    table, acquisition = S8.covariates(np.array(all_ids), len(ids_train), a.anchors, a.freesurfer, a.manifest)
    ashs, counts, qc_levels = S8.match_ashs(Path(a.tables) / S8.ASHS_FILE, scans)
    tau, tau_counts = S8.match_tau(Path(a.tables) / S8.TAU_FILE, scans)
    result = {"gate_I": True, "units": {k: int(u) for k, u in units},
              "subjects": {"ashs": counts, "ashs_qc_levels": qc_levels, "tau": tau_counts}}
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
    result["subfields"], result["subfields_20"], result["W"] = subfield_block(wide, narrow, rows_tr, rows_he, y, base)
    result["gate_B"] = result["subfields"]["base_mean"] > 0
    Path(out).write_text(json.dumps(result, indent=1))
    g = result["subfields"]
    print(f"subfields: base R2 {g['base_mean']:.3f}; G {json.dumps({k: round(v['point'], 4) for k, v in g['M'].items()})}"
          f"; P {g['P']['point']:+.4f}", flush=True)
    alone = S8.read_block({k: v for k, v in wide.items() if not k.startswith("J")}, rows_tr, rows_he, y,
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
        result["tau"] = I9.block(wide, rows_tr, rows_he, y, base, len(TAU))
    result["seconds"]["tau"] = time.time() - t1
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the simulation (PC): stage 209's at 64 units ---------------------------------------------------------------------


def sim_run(seed, fine_1mm=0.0, fine_all=0.0, alone=False):
    import adni_anchors as A
    import code_to_code as T

    n, n_tr = I9.SIM_N, I9.SIM_TRAIN
    rng = np.random.default_rng(seed)
    reps, y, table = I9.sim_data(rng, fine_1mm, fine_all, n=n, units=UNITS, own=OWN)
    gain, gboot, r2b, _ = I9.gains(reps, np.arange(n_tr), np.arange(n - n_tr), table, y, T.fold_list(n),
                                   A.boot_indices(n, seed=I9.RESAMPLE_SEED))
    st = I9.gain_statistics(gain, gboot, len(SUBFIELDS))
    out = {"seed": seed, "fine_1mm": fine_1mm, "fine_all": fine_all, "base": float(np.mean(r2b)), "G": st["M"],
           "G_seed": st["M_seed"], "P": st["P"], "delta": st["delta_F"]}
    if alone:
        rows = S8.read_block({k: v for k, v in reps.items() if k[:2] in ("C2", "C1")}, np.arange(n_tr),
                             np.arange(n - n_tr), y, len(SUBFIELDS), ("alone",))["alone"]
        out["alone"] = {g: v["point"] for g, v in rows["M"].items()}
    return out


def simulate(out, n_null, n_power, jobs, seed=231):
    from joblib import Parallel, delayed, parallel_config

    t = time.time()
    plan = [(seed + i, 0.0, 0.0, i < ALONE_RUNS) for i in range(n_null)]
    plan += [(seed + 10000 * (k + 1) + i, p, 0.0, False) for k, p in enumerate(I9.POWER_P) for i in range(n_power)]
    plan += [(seed + 90000 + i, 0.0, I9.POWER_G, False) for i in range(n_power)]
    with parallel_config(backend="loky", inner_max_num_threads=2):
        runs = Parallel(n_jobs=jobs)(delayed(sim_run)(s, p1, pa, al) for s, p1, pa, al in plan)
    null = [r for r in runs if r["fine_1mm"] == 0 and r["fine_all"] == 0]
    result = {"n": I9.SIM_N, "units": UNITS, "own": OWN, "shares": I9.SHARES, "null": null,
              "power": [r for r in runs if r not in null], "seconds": time.time() - t}
    result["margins"] = m = I9.margins(null)
    result["power_summary"] = I9.power_summary(result)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"m_G {m['m_G']:.4f}, m_P {m['m_P']:.4f}; null base R2 {np.mean([r['base'] for r in null]):.3f}, G C2 "
          f"{np.median([r['G']['C2']['point'] for r in null]):+.4f}, C1 {np.median([r['G']['C1']['point'] for r in null]):+.4f}"
          f", P {np.median([r['P']['point'] for r in null]):+.4f}; {result['power_summary']}", flush=True)
    return result


# --- the rules (PC) ----------------------------------------------------------------------------------------------------


def reading(g2, g1, p):
    if "adds" in (g2, g1) and p == "carries":
        return ("width gives the codes room for MTL anatomy finer than FreeSurfer's table, and the 1 mm-only content "
                "is part of it")
    if "adds" in (g2, g1):
        return "width gives the codes room for MTL anatomy finer than FreeSurfer's table"
    if g2 == g1 == "adds nothing detectable" and p == "does not":
        return "width does not change stage 209's answer"
    return "described as it comes"


def gate_a(sc, sc209):
    """The 20-unit re-read against stage 209's score: each group's G and P within GATE_A."""
    old, new = sc209["subfields"], sc["subfields_20"]
    diffs = {g: abs(new["M"][g]["point"] - old["M"][g]["point"]) for g in ("C2", "C1", "A2", "A1")}
    diffs["P"] = abs(new["P"]["point"] - old["P"]["point"])
    return max(diffs.values()) <= GATE_A, diffs


def rules(score_path, sim_path, score209_path, summary_path=None):
    sc, sim = json.loads(Path(score_path).read_text()), json.loads(Path(sim_path).read_text())
    sc209 = json.loads(Path(score209_path).read_text())
    fmt = S8.fmt
    lines = ["Stage 231 (rules in causal/stage231/NOTES.md): stage 209 at 64 units", f"subjects: {json.dumps(sc['subjects'])}"]
    result = {"verdict_G2": None, "verdict_G1": None, "verdict_P": None, "reading": None}
    ps = sim["power_summary"]
    runs = [ps[f"P at {p}"]["runs"] for p in I9.POWER_P] + [ps[f"G at {I9.POWER_G}"]["runs"]]
    if sim.get("units") != UNITS or len(sim["null"]) < I9.MIN_NULL or min(runs) < I9.MIN_POWER:
        lines.append(f"GATE T FAILS (units {sim.get('units')}, {len(sim['null'])} null runs, power runs {runs}): "
                     "nothing is read")
        return S8.finish(lines, result, summary_path)
    m = sim["margins"]
    alone = [r["alone"] for r in sim["null"] if "alone" in r]
    lines.append(f"simulation (n {sim['n']}, {sim['units']} units, {sim['own']} seed-specific): {len(sim['null'])} null "
                 f"runs, base R2 {np.mean([r['base'] for r in sim['null']]):.3f}; m_G {m['m_G']:.4f}, m_P {m['m_P']:.4f}")
    if alone:
        lines.append("  the simulated codes alone (R2, median of " + f"{len(alone)} null runs): "
                     + ", ".join(f"{g} {np.median([a[g] for a in alone]):.3f}" for g in ("C2", "C1")))
    lines.append(f"  null verdicts (G2 / G1 / P): {ps['null']}")
    lines.append(f"  power: {json.dumps({k: v for k, v in ps.items() if k != 'null'})}")
    if not sc.get("gate_I") or not sc.get("gate_S"):
        lines.append("GATE I OR S FAILS: nothing is read")
        return S8.finish(lines, result, summary_path)
    ok, diffs = gate_a(sc, sc209)
    lines.append(f"gate A (the 20-unit re-read against stage 209's G and P, within {GATE_A}): "
                 f"{'passes' if ok else 'FAILS'} ({', '.join(f'{k} {v:.5f}' for k, v in diffs.items())})")
    result["gate_A"] = {"passes": ok, "diffs": diffs}
    if not ok:
        lines.append("GATE A FAILS: the pipeline does not reproduce stage 209; nothing is read")
        return S8.finish(lines, result, summary_path)
    g = sc["subfields"]
    lines.append(f"gates I, S, T, A pass; base R2 (FreeSurfer's table, ASHS ICV, acquisition) mean {g['base_mean']:.3f}, "
                 f"per target {' '.join(f'{x:.2f}' for x in g['base_r2'])}")
    if not sc.get("gate_B"):
        lines.append("GATE B FAILS: the base reads the subfields at or below 0; nothing is read")
        return S8.finish(lines, result, summary_path)
    seeds = lambda k: list(g["M_seed"][k].values())  # noqa: E731
    v2, v1 = I9.verdict_g(g["M"]["C2"], seeds("C2"), m["m_G"]), I9.verdict_g(g["M"]["C1"], seeds("C1"), m["m_G"])
    vp = S8.verdict_p(g["P"], m["m_P"])
    result.update({"verdict_G2": v2, "verdict_G1": v1, "verdict_P": vp, "reading": reading(v2, v1, vp), "margins": m,
                   "G": g["M"], "P": g["P"], "W": sc["W"]})
    lines.append("gain over the base at 64 units, G: " + ", ".join(f"{k} {fmt(v)}" for k, v in g["M"].items()))
    lines.append("  per seed " + json.dumps({k: [round(x, 4) for x in v.values()] for k, v in g["M_seed"].items()}))
    lines.append(f"  P {fmt(g['P'])}; per 1 mm seed {json.dumps({k: round(v, 4) for k, v in g['P_seed'].items()})}")
    lines.append(f"RULE G, 2 mm: {v2.upper()}")
    lines.append(f"RULE G, 1 mm: {v1.upper()}")
    lines.append(f"RULE P: {vp.upper()}")
    lines.append(f"READING: {result['reading'].upper()}")
    lines.append("described:")
    lines.append("  W = G(64) - G(20), paired: " + ", ".join(f"{k} {fmt(v)}" for k, v in sc["W"].items()))
    g20 = sc["subfields_20"]
    lines.append("  G at 20 units (this job): " + ", ".join(f"{k} {fmt(v)}" for k, v in g20["M"].items())
                 + f"; P {fmt(g20['P'])}")
    lines.append(f"  delta (G C1 - G C2) {fmt(g['delta_F'])}; D 2mm {fmt(g['D']['2mm'])}, 1mm {fmt(g['D']['1mm'])}")
    lines.append(f"  gain per target at 64 units ({', '.join(SUBFIELDS)}):")
    for k, v in g["per_target"].items():
        lines.append(f"    {k}: " + " ".join(f"{x:+.3f}" for x in v))
    if "alone" in sc:
        lines.append("  the 64-unit code alone (R2, not adjusted): " + ", ".join(
            f"{k} {v['point']:.3f}" for k, v in sc["alone"]["M"].items()))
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
    s.add_argument("--null", type=int, default=I9.MIN_NULL)
    s.add_argument("--power", type=int, default=I9.MIN_POWER)
    s.add_argument("--jobs", type=int, default=4)
    sc = sub.add_parser("score")
    sc.add_argument("out")
    for k in ("--adni", "--tables", "--anchors", "--freesurfer", "--manifest"):
        sc.add_argument(k, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--sim", required=True)
    r.add_argument("--score209", required=True)
    r.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "simulate":
        simulate(a.out, a.null, a.power, a.jobs)
    elif a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.sim, a.score209, a.summary)


if __name__ == "__main__":
    main()
