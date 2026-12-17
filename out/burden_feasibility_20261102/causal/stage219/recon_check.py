"""Stage 219 (rules in causal/stage219/NOTES.md, written 15 Dec before this code or any of its results): does stage 206's
reconstruction code R keep stage 131's contrastive content (rule K), and is its extra seed agreement in what T1 and
FLAIR share or in what is specific to each scan (rule H)? No training.

  python recon_check.py simulate OUT [--reps 200] [--checks 50] [--seed 219]      # PC: simulated codes, no ADNI data
  python recon_check.py score OUT --adni DIR                                       # cluster, CPU: aggregates only
  python recon_check.py rules SCORE --sim SIM [--summary TXT]                      # PC

The measure is stage 184's a through stage 205's copy of seed_stability.py (daf32adad324), settings unchanged; the codes
load through stage 205's batches.py (101e156ede24). A pair (i, j) is code i predicting code j, views read separately
and averaged. "Across views" pairs code i with code j's views swapped (j's label with "x" after its arm): i's T1 code
predicts j's FLAIR code and i's FLAIR its T1. Run with
PYTHONPATH=<stage219>:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
Everything written is an aggregate over subjects.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import batches as B
import seed_stability as S

SEEDS = (42, 1, 2)
RUN_C = "adni_n4_96_codebatch_predict1_c20_20k_j3_s{}"  # stage 131
RUN_R = "adni_n4_96_codebatch_predict1_c20_20k_j3_recon_s{}"  # stage 206
ARMS = ("C", "R", "AE")
SWAP = "x"
READOUT = "kernel"  # K', rule S's readout
GATE_R = {"C": 0.723885, "R": 0.774543}  # stage 205's score.json: the median same-view a, all subjects
GATE_TOL = 0.002
MARGIN_K = 0.03  # stage 184's null for D
MARGIN_G = 0.03
FLOOR_H = 0.03
POWER = 0.8  # the simulation's checks: each planted arm read right in at least this share of draws
SIM = {"n": 431, "seeds": 3, "units": 20, "curve": 0.3, "noise": 0.3, "boot": 300,
       "null": (13, 2, 5), "scan": (13, 4, 3), "content": (15, 2, 3)}  # (content, scan-specific, own) sources


# --- pairs ------------------------------------------------------------------------------------------------------------


def paths(root):
    root = Path(root)
    out = {f"C_s{s}": root / "stage131" / "exports" / f"{RUN_C.format(s)}.npz" for s in SEEDS}
    out.update({f"R_s{s}": root / "stage206" / "exports" / f"{RUN_R.format(s)}.npz" for s in SEEDS})
    out.update({f"AE_s{s}": root / "stage157" / f"ae96_u20_s{s}" / "trained.npz" for s in SEEDS})
    return out


def seed_of(label):
    return label.split("_s")[1]


def swapped(label):
    return f"{S.side_of(label)}{SWAP}_s{seed_of(label)}"


def members(labels, arm):
    return [k for k in labels if S.side_of(k) == arm]


def same_plan(labels):
    """C and R each onto every other C and R code; the autoencoders onto C, R and each other (same view)."""
    c, r, ae = members(labels, "C"), members(labels, "R"), members(labels, "AE")
    plan = {i: [j for j in c if j != i] + r for i in c}
    plan.update({i: c + [j for j in r if j != i] for i in r})
    plan.update({i: c + r + [j for j in ae if j != i] for i in ae})
    return plan


def cross_plan(labels, arms):
    """Each code onto the other seeds of its arm (same view: a_new) and every seed of its arm with the views swapped
    (another seed: s; itself: w)."""
    plan = {}
    for arm in arms:
        group = members(labels, arm)
        for i in group:
            plan[i] = [j for j in group if j != i] + [swapped(j) for j in group]
    return plan


def pick(pairs, boots, keep):
    keys = [k for k in pairs if keep(*k)]
    return {k: pairs[k] for k in keys}, {k: boots[k] for k in keys if k in boots}


def median_a(pairs, readout=READOUT, stat="a"):
    return float(np.median([S.view_mean(r, readout, stat) for r in pairs.values()]))


def described(pairs):
    vals = [S.view_mean(r, READOUT) for r in pairs.values()]
    return {"median": float(np.median(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "n": len(vals),
            "P": median_a(pairs, READOUT, "P"), "linear": median_a(pairs, "linear")}


def boot_median(boots):
    return np.median(np.stack(list(boots.values())), 0)


def ratio(num, den, b_num, b_den):
    """num / den with its interval from the shared resamples (num, den: points; b_*: per-resample values)."""
    point = num / den if abs(den) > 1e-9 else float("nan")
    samples = b_num / np.where(np.abs(b_den) > 1e-9, b_den, np.nan)
    lo, hi = np.nanpercentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def same_stats(pairs, boots):
    """Rule K's D_K, G, the kept share and gate R's medians from the same-view pairs over all subjects."""
    groups = {f"{a}->{b}": pick(pairs, boots, lambda i, j, a=a, b=b: S.side_of(i) == a and S.side_of(j) == b)
              for a, b in (("C", "C"), ("R", "C"), ("AE", "C"), ("C", "R"), ("R", "R"), ("AE", "R"), ("AE", "AE"))}
    out = {"groups": {k: described(p) for k, (p, _) in groups.items() if p}}
    out["D_K"] = S.compare(*groups["R->C"], *groups["C->C"], readout=READOUT)
    out["G"] = S.compare(*groups["C->C"], *groups["AE->C"], readout=READOUT)
    rc, cc, ac = (median_a(groups[k][0]) for k in ("R->C", "C->C", "AE->C"))
    brc, bcc, bac = (boot_median(groups[k][1]) for k in ("R->C", "C->C", "AE->C"))
    out["kappa"] = ratio(rc - ac, cc - ac, brc - bac, bcc - bac)
    out["gate"] = {"C": median_a(groups["C->C"][0]), "R": median_a(groups["R->R"][0])}
    return out


def cross_sets(pairs, boots, arm):
    """(a_new, s, w) pair sets of one arm, each (pairs, boots)."""
    sx = arm + SWAP
    a_new = pick(pairs, boots, lambda i, j: S.side_of(i) == arm and S.side_of(j) == arm)
    s = pick(pairs, boots, lambda i, j: S.side_of(i) == arm and S.side_of(j) == sx and seed_of(i) != seed_of(j))
    w = pick(pairs, boots, lambda i, j: S.side_of(i) == arm and S.side_of(j) == sx and seed_of(i) == seed_of(j))
    return {"a_new": a_new, "s": s, "w": w}


def cross_stats(pairs, boots, arms, x, ref):
    """Per arm a_new, s, w and a_new - s; rule H's delta_s and delta_new (x minus ref), with intervals from the shared
    resamples of the new subjects; and each other arm's deltas against ref, described."""
    sets = {arm: cross_sets(pairs, boots, arm) for arm in arms}
    out = {"arms": {}}
    for arm, st in sets.items():
        if not st["s"][0]:
            continue
        row = {k: described(p) for k, (p, _) in st.items()}
        gap = boot_median(st["a_new"][1]) - boot_median(st["s"][1])
        lo, hi = np.percentile(gap, [2.5, 97.5])
        row["scan_specific"] = {"point": row["a_new"]["median"] - row["s"]["median"], "lo": float(lo), "hi": float(hi)}
        out["arms"][arm] = row
    for arm in arms:
        if arm == ref or arm not in out["arms"]:
            continue
        key = "" if arm == x else f"_{arm}"
        out[f"delta_s{key}"] = S.compare(*sets[arm]["s"], *sets[ref]["s"], readout=READOUT)
        out[f"delta_new{key}"] = S.compare(*sets[arm]["a_new"], *sets[ref]["a_new"], readout=READOUT)
    return out


def with_swaps(codes):
    """{label: (2, n, d)} plus each code with its views swapped."""
    out = dict(codes)
    out.update({swapped(k): np.ascontiguousarray(v[::-1]) for k, v in codes.items()})
    return out


# --- the simulation (PC) ----------------------------------------------------------------------------------------------


def sim_codes(rng, sources, prefix, n=SIM["n"], seeds=SIM["seeds"], units=SIM["units"], curve=SIM["curve"],
              noise=SIM["noise"]):
    """{prefix_sK: (2, n, units)}: content shared by every seed and both views, scan-specific sources shared by every
    seed but drawn apart for each view, and each seed's own sources drawn apart for each of its views; each view a
    random rotation of the scaled sources (seed_stability.sim_group's), plus its curved terms and noise."""
    content, scan, own = sources
    if content + scan + own != units:
        raise ValueError(f"{sources} does not fill {units} units")
    z = rng.standard_normal((n, content))
    h = S.curves(z, rng)
    style = [rng.standard_normal((n, scan)) for _ in range(2)]
    out = {}
    for s in range(seeds):
        views = []
        for v in range(2):
            src = np.hstack([z, style[v], rng.standard_normal((n, own))])
            code = (src * rng.uniform(0.6, 1.4, units)) @ S.orthogonal(units, rng).T
            code = code + curve * h @ rng.standard_normal((h.shape[1], units)) / np.sqrt(h.shape[1])
            views.append(code + noise * rng.standard_normal((n, units)))
        out[f"{prefix}_s{s}"] = np.stack(views)
    return out


def sim_draw(rng, sources_b, folds, counts):
    """Arm A drawn as the null, arm B with sources_b; rule H's deltas (B minus A)."""
    codes = {**sim_codes(rng, SIM["null"], "A"), **sim_codes(rng, sources_b, "B")}
    pairs, boots, _ = S.plan_pairs(with_swaps(codes), cross_plan(list(codes), ("A", "B")), folds, counts,
                                   S.READOUTS)
    st = cross_stats(pairs, boots, ("A", "B"), "B", "A")
    return {"delta_s": st["delta_s"], "delta_new": st["delta_new"],
            "arms": {k: {m: v[m]["median"] for m in ("a_new", "s", "w")} for k, v in st["arms"].items()}}


def simulate(out, reps, checks, seed):
    rng = np.random.default_rng(seed)
    n = SIM["n"]
    folds, counts = S.fold_list(n), S.counts_of(n, boot=SIM["boot"])
    report = {"settings": {**SIM, "reps": reps, "checks": checks, "seed": seed}, "draws": {}}
    t0 = time.time()
    for name, sources, count in (("null", SIM["null"], reps), ("scan", SIM["scan"], checks),
                                 ("content", SIM["content"], checks)):
        report["draws"][name] = [sim_draw(rng, sources, folds, counts) for _ in range(count)]
        print(f"{time.time() - t0:6.0f}s {name}: {count} draws", flush=True)
        Path(out).write_text(json.dumps(report, indent=1))
    report["margin"] = margin_of(report)
    report["checks"] = check_rates(report, report["margin"])
    Path(out).write_text(json.dumps(report, indent=1))
    print(f"m_H {report['margin']['m_H']:.4f}; checks {json.dumps(report['checks'])}", flush=True)


def margin_of(sim):
    null = sim["draws"]["null"]
    q_s = float(np.percentile([abs(d["delta_s"]["point"]) for d in null], 95))
    q_new = float(np.percentile([abs(d["delta_new"]["point"]) for d in null], 95))
    return {"q95_abs_delta_s": q_s, "q95_abs_delta_new": q_new, "m_H": max(FLOOR_H, q_s)}


def check_rates(sim, margin):
    m = margin["m_H"]
    out = {}
    for name in ("null", "scan", "content"):
        reads = [verdict_h(d["delta_s"], d["delta_new"], m) for d in sim["draws"].get(name, [])]
        out[name] = {v: reads.count(v) / len(reads) for v in sorted(set(reads))} if reads else {}
    out["passes"] = (out["scan"].get("specific to each scan", 0.0) >= POWER
                     and out["content"].get("in the shared content", 0.0) >= POWER)
    return out


# --- the score (cluster) ----------------------------------------------------------------------------------------------


def score(out, adni):
    codes, missing, (n_train, n_new) = B.load(paths(adni))
    result = {"subjects": {"train": n_train, "new": n_new}, "missing": missing, "loaded": sorted(codes)}
    print(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new subjects", flush=True)
    Path(out).write_text(json.dumps(result, indent=1))
    if missing:
        print("gate T fails: missing codes; nothing scored", flush=True)
        return
    whole = {k: np.concatenate(v, axis=1) for k, v in codes.items()}
    n = n_train + n_new
    pairs, boots, _ = S.plan_pairs(whole, same_plan(list(whole)), S.fold_list(n), S.counts_of(n), S.READOUTS, log=True)
    result["same"] = same_stats(pairs, boots)
    result["pairs"] = S.flatten(pairs)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"same view: gate {json.dumps(result['same']['gate'])}; D_K {result['same']['D_K']}", flush=True)
    new = with_swaps({k: np.ascontiguousarray(v[1]) for k, v in codes.items()})
    pairs_n, boots_n, _ = S.plan_pairs(new, cross_plan(list(codes), ARMS), S.fold_list(n_new), S.counts_of(n_new),
                                       S.READOUTS, log=True)
    result["new"] = cross_stats(pairs_n, boots_n, ARMS, "R", "C")
    result["pairs_new"] = S.flatten(pairs_n)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"new subjects: delta_s {result['new']['delta_s']}; delta_new {result['new']['delta_new']}", flush=True)
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) ---------------------------------------------------------------------------------------------------


def verdict_k(d, margin=MARGIN_K):
    if d["point"] > -margin:
        return "keeps"
    if d["hi"] < 0:
        return "loses part"
    return "unresolved"


def g_holds(g, margin=MARGIN_G):
    return g["point"] >= margin and g["lo"] > 0


def verdict_h(ds, dn, m):
    if ds["point"] >= m and ds["lo"] > 0:
        return "in the shared content"
    if ds["point"] <= -m and ds["hi"] < 0:
        return "shared content displaced"
    if dn["point"] >= m and dn["lo"] > 0 and ds["point"] < m:
        return "specific to each scan"
    return "unresolved"


def reading(k, h):
    if k == "keeps" and h == "in the shared content":
        return ("R's gain is genuine: it holds C's content, and its seeds agree more on the content the scans "
                "share")
    if k == "keeps" and h == "specific to each scan":
        return "R holds C's content, but its extra agreement is scan-specific content added beside it"
    if k == "loses part":
        return "R trades part of C's content for agreement (H described)"
    return "described as it comes"


def fmt(d):
    return f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def rules(score_path, sim_path, summary_path=None):
    sc, sim = json.loads(Path(score_path).read_text()), json.loads(Path(sim_path).read_text())
    m = sim["margin"]["m_H"]
    lines = ["Stage 219: does R keep C's content (rule K), and where does its extra agreement lie (rule H)? "
             "(rules in causal/stage219/NOTES.md)",
             f"subjects {sc['subjects']}; missing {sc['missing'] or 'none'}",
             f"simulation: m_H {m:.4f} (95th percentile of |delta_s| between arms drawn alike "
             f"{sim['margin']['q95_abs_delta_s']:.4f}, floor {FLOOR_H}); checks {json.dumps(sim['checks'])}"]
    out = {"m_H": m, "sim_checks_pass": sim["checks"]["passes"]}
    gate_t = not sc["missing"] and len(sc["loaded"]) == 9 and "same" in sc and "new" in sc
    lines.append(f"gate T (nine codes, same subjects, both parts scored): {'passes' if gate_t else 'FAILS'}")
    gate_r = gate_t and all(abs(sc["same"]["gate"][x] - GATE_R[x]) <= GATE_TOL for x in GATE_R)
    if gate_t:
        lines.append(f"gate R (median same-view a against stage 205's, within {GATE_TOL}): "
                     f"{'passes' if gate_r else 'FAILS'} (C {sc['same']['gate']['C']:.6f} against {GATE_R['C']}, "
                     f"R {sc['same']['gate']['R']:.6f} against {GATE_R['R']})")
    if not sim["checks"]["passes"]:
        lines.append("the simulation's checks fail: rule H must be redesigned before ADNI is read")
    out.update({"gate_T": gate_t, "gate_R": gate_r})
    if gate_t and gate_r and sim["checks"]["passes"]:
        same, new = sc["same"], sc["new"]
        k = verdict_k(same["D_K"])
        g = g_holds(same["G"])
        h = verdict_h(new["delta_s"], new["delta_new"], m)
        out.update({"K": k, "G_holds": g, "H": h, "reading": reading(k, h)})
        gs = same["groups"]
        lines += ["",
                  f"RULE K: {k.upper()} (D_K = median a(R -> C) - median a(C -> another C) = {fmt(same['D_K'])}; "
                  f"R -> C {gs['R->C']['median']:.3f}, C -> C {gs['C->C']['median']:.3f})",
                  f"   G (C -> C minus AE -> C) {fmt(same['G'])}: {'holds' if g else 'does not hold'}"
                  + (" -- 'keeps' covers what the 20-unit autoencoder misses" if g else
                     " -- rule K says only whether R holds C's content"),
                  f"RULE H: {h.upper()} (new subjects; m_H {m:.3f}): delta_s (R - C) {fmt(new['delta_s'])}; "
                  f"delta_new (R - C) {fmt(new['delta_new'])}",
                  f"READING: {reading(k, h)}"]
    if "same" in sc:
        gs = sc["same"]["groups"]
        lines += ["", "described (same view, all subjects; median a, kernel K' [min-max]; P; ridge a):"]
        for key, d in gs.items():
            lines.append(f"   {key}: {d['median']:.3f} [{d['min']:.3f}-{d['max']:.3f}], n {d['n']}; P {d['P']:.3f}; "
                         f"ridge {d['linear']:.3f}")
        lines.append(f"   kept share kappa (R -> C minus AE -> C, over C -> C minus AE -> C) {fmt(sc['same']['kappa'])}")
    if "new" in sc:
        lines.append("described (new subjects; a_new same view, s across views and seeds, w across views within a "
                     "seed, a_new - s scan-specific):")
        for arm, row in sc["new"]["arms"].items():
            lines.append(f"   {arm}: a_new {row['a_new']['median']:.3f}, s {row['s']['median']:.3f}, w "
                         f"{row['w']['median']:.3f}, a_new - s {fmt(row['scan_specific'])}; P a_new "
                         f"{row['a_new']['P']:.3f}, s {row['s']['P']:.3f}, w {row['w']['P']:.3f}")
        for key in ("delta_s_AE", "delta_new_AE"):
            if key in sc["new"]:
                lines.append(f"   {key.replace('_AE', '')} (AE - C) {fmt(sc['new'][key])}")
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
        Path(summary_path).with_suffix(".json").write_text(json.dumps(out, indent=1))
    return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("simulate")
    q.add_argument("out")
    q.add_argument("--reps", type=int, default=200)
    q.add_argument("--checks", type=int, default=50)
    q.add_argument("--seed", type=int, default=219)
    q = sub.add_parser("score")
    q.add_argument("out")
    q.add_argument("--adni", required=True)
    q = sub.add_parser("rules")
    q.add_argument("score")
    q.add_argument("--sim", required=True)
    q.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "simulate":
        simulate(a.out, a.reps, a.checks, a.seed)
    elif a.cmd == "score":
        score(a.out, a.adni)
    else:
        rules(a.score, a.sim, a.summary)


if __name__ == "__main__":
    main()
