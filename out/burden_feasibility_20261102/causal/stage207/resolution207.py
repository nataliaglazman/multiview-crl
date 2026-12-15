"""Stage 207 (rules in causal/stage207/NOTES.md, written 14 Dec about 11:15, before this code, its simulation or any
result): does the 1 mm contrastive code hold content the 2 mm code does not?

For each target code (resolution, seed, view): W, what its own resolution's other two seeds predict of it; X, what the
other resolution's codes with the same two seed numbers predict; and the added share g, what the same-resolution seeds
predict of the target's remainder after X (stage 188's kernel readout, `memorisation.shared_part`, for every
prediction). A1 and A2 are the medians over seeds of g averaged over the views, for 1 mm and 2 mm targets.

  python resolution207.py calibrate OUT --runs N [--spreads ...]                          # PC, synthetic codes
  python resolution207.py simulate OUT --spread S --null N --power N [--jobs J]           # PC, synthetic codes
  python resolution207.py score OUT --adni DIR [--anchors CSV --freesurfer CSV --manifest CSV]   # cluster, CPU
  python resolution207.py rules SCORE --sim SIM --score188 SCORE [--summary TXT]          # PC

memorisation.py (stage 188's, ae0cecd5ed06) beside this file; the naming's label modules from stage 187's pinned
copies (PYTHONPATH=<stage207>:<stage187>). Everything written is an aggregate over subjects.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import memorisation as M

SEEDS = (42, 1, 2)
RES = ("1mm", "2mm")
VIEWS = ("T1", "FLAIR")
RUNS = {"1mm": "stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s{}.npz",
        "2mm": "stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{}.npz"}
RESAMPLES, RESAMPLE_SEED = 1000, 207
QUANTILE = 95
GATE_R = 0.005  # each 2 mm target's W against stage 188's cross-seed share
TARGET_W = 0.86  # stage 188's 2 mm cross-seed share (.857-.880), which the null's spread is set to reach
ADDED = (0.02, 0.05, 0.10)  # the power runs: extra 1 mm-only content, as a share of a 1 mm code's variance
DETECTED = 0.80
LEAK = 0.20  # amendment A2 (14 Dec, after the simulation, before any ADNI result): A1 leaks into A2 at .06-.14 of A1
MIN_NULL, MIN_POWER = 60, 20
EXTRA = 4  # the power runs' extra latents
ACQUISITION = ("site", "t1_protocol", "flair_protocol", "adni4_protocol", "phase", "field_strength")  # stage 143's
NAMING_ALPHAS = np.logspace(-3, 5, 17)  # stage 143's family readout
NAMING_SEED = 207


def other(res):
    return RES[1 - RES.index(res)]


# --- the statistic -----------------------------------------------------------------------------------------------------


def ss(r):
    """Centred sum of squares of r's rows, pooled over its columns."""
    return float(((r - r.mean(0)) ** 2).sum())


def added_share(z, e, q):
    """The share of z's variance that q explains of the remainder e: (ss(e) - ss(e - q)) / ss(z)."""
    return (ss(e) - ss(e - q)) / ss(z)


def resample_counts(n, b=RESAMPLES, seed=RESAMPLE_SEED):
    """(b, n): each row's multiplicity in each resample of the n new subjects."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(b)]).astype(np.float64)


def ss_boot(r, counts):
    """ss(r) in each resample."""
    n = counts.sum(1)
    s1, s2 = counts @ r, counts @ (r**2)
    return (s2 - s1**2 / n[:, None]).sum(1)


def partners(group, seeds, v):
    """(training, new): the seeds' codes in view v, concatenated, standardized on the training subjects."""
    return M.standardized(np.hstack([group[s][0][v] for s in seeds]), np.hstack([group[s][1][v] for s in seeds]))


def target(codes, res, seed, v, labels):
    """One target's W, X and g, the new subjects' rows the resamples need, and its added part Q (training out of
    fold, then new) with the target itself for the naming. codes: res -> seed -> (training (2, n, d), new (2, m, d))."""
    mine, theirs = codes[res], codes[other(res)]
    rest = [s for s in SEEDS if s != seed]
    z_tr, z_new = M.standardized(mine[seed][0][v], mine[seed][1][v])
    s_tr, s_new = partners(mine, rest, v)
    o_tr, o_new = partners(theirs, rest, v)
    _, w_new, hw = M.shared_part(s_tr, z_tr, s_new, labels)
    x_oof, x_new, hx = M.shared_part(o_tr, z_tr, o_new, labels)
    e_tr, e_new = z_tr - x_oof, z_new - x_new
    q_oof, q_new, hq = M.shared_part(s_tr, e_tr, s_new, labels)
    nums = {"W": M.pooled_r2(z_new, w_new), "X": M.pooled_r2(z_new, x_new), "g": added_share(z_new, e_new, q_new),
            "hyper": {"W": hw, "X": hx, "Q": hq}}
    rows = {"z": z_new, "zw": z_new - w_new, "zx": z_new - x_new, "e": e_new, "eq": e_new - q_new}
    return nums, rows, (np.vstack([q_oof, q_new]), np.vstack([z_tr, z_new]))


def boot_target(rows, counts):
    """W, X and g in each resample."""
    sz = ss_boot(rows["z"], counts)
    return {"W": 1 - ss_boot(rows["zw"], counts) / sz, "X": 1 - ss_boot(rows["zx"], counts) / sz,
            "g": (ss_boot(rows["e"], counts) - ss_boot(rows["eq"], counts)) / sz}


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def measure(codes, labels, counts, keep_parts=False):
    """Every target's numbers, and A1, A2 (each with its interval) and the mean W per resolution."""
    targets, boots, parts = {}, {}, {}
    for res in RES:
        for seed in SEEDS:
            for v, view in enumerate(VIEWS):
                key = f"{res}_s{seed}_{view}"
                nums, rows, part = target(codes, res, seed, v, labels)
                b = boot_target(rows, counts)
                nums["interval"] = {k: summary(nums[k], b[k]) for k in ("W", "X", "g")}
                targets[key], boots[key] = nums, b
                if keep_parts:
                    parts[key] = part
    a, point, samples = {}, {}, {}
    for res in RES:
        per_seed = lambda f: np.median(  # noqa: E731
            [np.mean([f(f"{res}_s{s}_{view}") for view in VIEWS], axis=0) for s in SEEDS], axis=0)
        point[res], samples[res] = per_seed(lambda k: targets[k]["g"]), per_seed(lambda k: boots[k]["g"])
        a[res] = {"A": summary(point[res], samples[res]),
                  "W": float(np.mean([targets[f"{res}_s{s}_{view}"]["W"] for s in SEEDS for view in VIEWS])),
                  "X": float(np.mean([targets[f"{res}_s{s}_{view}"]["X"] for s in SEEDS for view in VIEWS]))}
    difference = summary(point["1mm"] - point["2mm"], samples["1mm"] - samples["2mm"])  # described: A1 - A2, paired
    return {"targets": targets, "resolutions": a, "difference": difference}, parts


def verdict_r(a1, a2, g_star, leak=0.0):
    """Rule R. a1, a2: {"point", "lo", "hi"}. With leak > 0 (amendment A2), each side must exceed g* plus leak times
    the other side; leak 0 is the rule as first written."""
    big1 = a1["point"] >= g_star + leak * max(a2["point"], 0.0)
    big2 = a2["point"] >= g_star + leak * max(a1["point"], 0.0)
    if big1 and big2:
        return "they differ" if a1["lo"] > 0 and a2["lo"] > 0 else "unresolved"
    if big1:
        return "1 mm adds" if a1["lo"] > 0 else "unresolved"
    if big2:
        return "1 mm loses" if a2["lo"] > 0 else "unresolved"
    return "same content"


# --- the simulation (PC) -----------------------------------------------------------------------------------------------


def simulated_codes(rng, spread, added=0.0, n_train=M.N_TRAIN, n_new=M.N_VAL + M.N_TEST, units=M.UNITS, content=12,
                    own=6, view_noise=0.3, curve=0.3, own_scale=0.6, noise=0.3):
    """res -> seed -> (training (2, n_train, units), new (2, n_new, units)). Stage 188's generator with six seeds that
    hold one content (its "memorised" own part: one draw for both views among training subjects, independent among new
    ones). spread scales the own part and the noise together. With added > 0 the three 1 mm seeds also hold EXTRA
    latents the 2 mm seeds lack, scaled per seed and view to that share of the code's variance."""
    n = n_train + n_new
    c = rng.standard_normal((n, content))
    seen = [c + view_noise * rng.standard_normal((n, content)) for _ in range(2)]
    x = rng.standard_normal((n, EXTRA))
    x_seen = [x + view_noise * rng.standard_normal((n, EXTRA)) for _ in range(2)]
    codes = {res: {} for res in RES}
    for res in RES:
        for s in SEEDS:
            w, h, b = M.mixing(rng, content, units), M.mixing(rng, len(M.PAIRS), units), M.mixing(rng, own, units)
            wx = M.mixing(rng, EXTRA, units)
            u = rng.standard_normal((n, own))
            views = []
            for v in range(2):
                o = u.copy()
                if v == 1:
                    o[n_train:] = rng.standard_normal((n_new, own))
                z = (seen[v] @ w + curve * M.harmonics(seen[v]) @ h + spread * own_scale * o @ b
                     + spread * noise * rng.standard_normal((n, units)))
                if res == "1mm" and added > 0:
                    t = x_seen[v] @ wx
                    z = z + np.sqrt(added / (1 - added) * ss(z) / ss(t)) * t
                views.append(z)
            zz = np.stack(views)
            codes[res][s] = (zz[:, :n_train], zz[:, n_train:])
    return codes


def one_run(spread, added, seed, n_train=M.N_TRAIN, n_new=M.N_VAL + M.N_TEST):
    rng = np.random.default_rng(seed)
    codes = simulated_codes(rng, spread, added, n_train=n_train, n_new=n_new)
    out, _ = measure(codes, M.fold_labels(n_train), resample_counts(n_new))
    return {"seed": seed, "added": added, **out["resolutions"]}


def run_many(spread, jobs_list, jobs, threads=2):
    from joblib import Parallel, delayed, parallel_config

    with parallel_config(backend="loky", inner_max_num_threads=threads):
        return Parallel(n_jobs=jobs)(delayed(one_run)(spread, added, seed) for added, seed in jobs_list)


def calibrate(out, runs, spreads, jobs, seed=207):
    """The null's mean W at each spread (runs per spread)."""
    result = {}
    for sp in spreads:
        t = time.time()
        rows = run_many(sp, [(0.0, seed + 1000 * i) for i in range(runs)], jobs)
        w = {res: float(np.mean([r[res]["W"] for r in rows])) for res in RES}
        result[str(sp)] = {"W": w, "A": {res: [r[res]["A"]["point"] for r in rows] for res in RES}}
        print(f"spread {sp}: W 1mm {w['1mm']:.3f} 2mm {w['2mm']:.3f} ({time.time() - t:.0f} s)", flush=True)
        Path(out).write_text(json.dumps(result, indent=1))
    return result


def g_star(null_rows):
    return float(np.percentile([max(r["1mm"]["A"]["point"], r["2mm"]["A"]["point"]) for r in null_rows], QUANTILE))


def simulate(out, spread, n_null, n_power, jobs, seed=207):
    """The null (g*) and the power runs, written to OUT."""
    t = time.time()
    null = run_many(spread, [(0.0, seed + i) for i in range(n_null)], jobs)
    power = run_many(spread, [(a, seed + 100000 * (k + 1) + i) for k, a in enumerate(ADDED) for i in range(n_power)],
                     jobs)
    result = {"spread": spread, "null": null, "power": power, "seconds": time.time() - t}
    result["g_star"] = gs = g_star(null)
    result["power_summary"] = power_summary(result)
    result["power_summary_amended"] = power_summary(result, LEAK)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"g* {gs:.4f}; null W 1mm {np.mean([r['1mm']['W'] for r in null]):.3f} "
          f"2mm {np.mean([r['2mm']['W'] for r in null]):.3f}; {result['power_summary']}", flush=True)
    return result


def power_summary(sim, leak=0.0):
    gs = sim["g_star"]
    rates = {}
    for a in ADDED:
        rows = [r for r in sim["power"] if r["added"] == a]
        rates[str(a)] = {"runs": len(rows),
                         "adds": float(np.mean([verdict_r(r["1mm"]["A"], r["2mm"]["A"], gs, leak) == "1 mm adds"
                                                for r in rows])) if rows else None,
                         "A1": float(np.median([r["1mm"]["A"]["point"] for r in rows])) if rows else None}
    found = [a for a in ADDED if (rates[str(a)]["adds"] or 0) >= DETECTED]
    return {"rates": rates, "smallest_detected": min(found) if found else None}


# --- score (cluster, CPU) ----------------------------------------------------------------------------------------------


def load(paths):
    """seed -> (training (2, n, d), new (2, m, d)) and (training IDs, new IDs), after checking every seed has the same
    subjects in one order."""
    out, ids = {}, None
    for seed, path in paths.items():
        d = np.load(path)
        these = (d["ids_train"].astype(str), np.concatenate([d["ids_val"], d["ids_test"]]).astype(str))
        if ids is None:
            ids = these
        elif not (np.array_equal(ids[0], these[0]) and np.array_equal(ids[1], these[1])):
            raise SystemExit(f"gate I fails: {Path(path).name}'s subjects differ")
        new = np.concatenate([d["code_val"], d["code_test"]], axis=1)
        out[seed] = (np.asarray(d["code_train"], dtype=np.float64), np.asarray(new, dtype=np.float64))
    return out, ids


def load_all(root):
    codes, ids = {}, {}
    for res in RES:
        codes[res], ids[res] = load({s: Path(root) / RUNS[res].format(s) for s in SEEDS})
    if not all(np.array_equal(ids["1mm"][k], ids["2mm"][k]) for k in (0, 1)):
        raise SystemExit("gate I fails: the 1 mm and 2 mm exports hold different subjects or orders")
    return codes, ids["1mm"]


def families(all_ids, n_train, anchors, freesurfer, manifest):
    """name -> (rows into all_ids, matrix): anatomy (FreeSurfer's table with log icv) and acquisition, as stage 143's
    label_families builds them."""
    import adni_anchors as A
    import adni_audit as AU
    import own_parts as O
    import shared_measures as SM

    values, near, _ = A.load_anchors(anchors, manifest=manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(anchors, freesurfer)
    _, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, list(all_ids[:n_train]), list(all_ids[n_train:]), main)
    anatomy = {}
    for rows, x, offset in ((rows_tr, x_tr, 0), (rows_he, x_he, n_train)):
        for r, row in zip(rows.tolist(), x):
            s = all_ids[offset + r]
            anatomy[s] = np.concatenate([row, [np.log(raw[s][0])]])
    info, _ = AU.subjects(manifest, anchors)
    present = [s for s in all_ids if s in info]
    lab = AU.label_codes(info, present)
    acquisition = dict(zip(present, np.concatenate([AU.one_hot(*lab[k]) for k in ACQUISITION], 1)))
    return {name: aligned(table, all_ids) for name, table in (("anatomy", anatomy), ("acquisition", acquisition))}


def aligned(table, ids):
    rows = [i for i, s in enumerate(ids) if s in table]
    return np.array(rows, dtype=int), np.array([table[ids[i]] for i in rows], dtype=np.float64).reshape(len(rows), -1)


def family_pooled(y, x, k=5, seed=NAMING_SEED):
    """The pooled out-of-fold R2 of y's columns from x: ridge on x standardized on the fitting folds, one penalty by
    leave-one-out per fit."""
    from sklearn.linear_model import RidgeCV

    pred = np.zeros_like(y)
    for held in np.array_split(np.random.default_rng(seed).permutation(len(y)), k):
        fit = np.setdiff1d(np.arange(len(y)), held)
        mean, sd = x[fit].mean(0), x[fit].std(0)
        sd[sd < 1e-8] = 1.0
        model = RidgeCV(alphas=NAMING_ALPHAS).fit((x[fit] - mean) / sd, y[fit])
        pred[held] = model.predict((x[held] - mean) / sd)
    return M.pooled_r2(y, pred)


def naming(parts, fams):
    """Per target, each family's R2 of its added part Q and of the whole target."""
    out = {"subjects": {name: int(len(rows)) for name, (rows, _) in fams.items()}, "targets": {}}
    for key, (q, z) in parts.items():
        out["targets"][key] = {name: {"Q": family_pooled(q[rows], x), "whole": family_pooled(z[rows], x)}
                               for name, (rows, x) in fams.items()}
    return out


def score(out, a):
    t0 = time.time()
    codes, (ids_train, ids_new) = load_all(a.adni)
    n_train, n_new = len(ids_train), len(ids_new)
    print(f"gate I passes: six exports, {n_train} training and {n_new} new subjects in one order", flush=True)
    result = {"subjects": {"train": n_train, "new": n_new}, "folds": M.FOLDS, "split_seed": M.SPLIT_SEED,
              "resamples": RESAMPLES, "resample_seed": RESAMPLE_SEED}
    measured, parts = measure(codes, M.fold_labels(n_train), resample_counts(n_new), keep_parts=True)
    result.update(measured)
    result["seconds"] = {"measure": time.time() - t0}
    Path(out).write_text(json.dumps(result, indent=1))
    for res in RES:
        r = result["resolutions"][res]
        print(f"{res}: A {r['A']['point']:+.4f} [{r['A']['lo']:+.4f}, {r['A']['hi']:+.4f}]; mean W {r['W']:.3f}, "
              f"X {r['X']:.3f}", flush=True)
    if a.anchors:
        t1 = time.time()
        all_ids = np.concatenate([ids_train, ids_new])
        result["naming"] = naming(parts, families(all_ids, n_train, a.anchors, a.freesurfer, a.manifest))
        result["seconds"]["naming"] = time.time() - t1
        print(f"naming: {result['naming']['subjects']}", flush=True)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) ----------------------------------------------------------------------------------------------------


def gate_r(sc, score188):
    """Each 2 mm target's W against stage 188's cross-seed share: (passes, largest difference)."""
    ref = json.loads(Path(score188).read_text())["groups"]["contrastive_2mm"]["seeds"]
    diffs = [abs(sc["targets"][f"2mm_s{s}_{view}"]["W"] - ref[str(s)]["cross_seed"][v])
             for s in SEEDS for v, view in enumerate(VIEWS)]
    return max(diffs) <= GATE_R, float(max(diffs))


def fmt(s):
    return f"{s['point']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


def rules(score_path, sim_path, score188_path, summary_path=None):
    sc, sim = json.loads(Path(score_path).read_text()), json.loads(Path(sim_path).read_text())
    lines = [f"Stage 207 (rules in causal/stage207/NOTES.md): {sc['subjects']['train']} training and "
             f"{sc['subjects']['new']} new subjects; {sc['resamples']} resamples of the new subjects"]
    n_null = len(sim["null"])
    first, amended = power_summary(sim), power_summary(sim, LEAK)
    runs = [s["runs"] for s in amended["rates"].values()]
    if n_null < MIN_NULL or min(runs) < MIN_POWER:
        lines.append(f"THE SIMULATION IS TOO SMALL ({n_null} null runs, power runs {runs}): nothing is read")
        return finish(lines, {"verdict": None}, summary_path)
    gs = sim["g_star"]
    lines.append(f"simulation: spread {sim['spread']}, {n_null} null runs (mean W 1mm "
                 f"{np.mean([r['1mm']['W'] for r in sim['null']]):.3f}, 2mm "
                 f"{np.mean([r['2mm']['W'] for r in sim['null']]):.3f}); g* {gs:.4f}")
    null_reads = [verdict_r(r["1mm"]["A"], r["2mm"]["A"], gs, LEAK) for r in sim["null"]]
    lines.append(f"  null runs read 'same content' under rule R (amended, leak {LEAK}): "
                 f"{null_reads.count('same content')} of {n_null}")
    for a, s in amended["rates"].items():
        lines.append(f"  power, 1 mm-only content at {float(a):.2f}: '1 mm adds' in {s['adds']:.2f} of {s['runs']} runs "
                     f"(as first written {first['rates'][a]['adds']:.2f}; median A1 {s['A1']:+.4f})")
    lines.append(f"  smallest share detected in at least {DETECTED:.0%} of runs: {amended['smallest_detected']} (as "
                 f"first written {first['smallest_detected']})")
    ok_r, diff_r = gate_r(sc, score188_path)
    lines.append(f"gate I: passed in the job (one set of subjects in one order); gate R (2 mm W against stage 188's "
                 f"cross-seed share, within {GATE_R}): {'passes' if ok_r else 'FAILS'} (largest difference {diff_r:.4f})")
    result = {"g_star": gs, "gate_r": {"passes": ok_r, "largest": diff_r}}
    if not ok_r:
        lines.append("GATE R FAILS: nothing is read")
        result["verdict"] = None
        return finish(lines, result, summary_path)
    a1, a2 = sc["resolutions"]["1mm"]["A"], sc["resolutions"]["2mm"]["A"]
    result["verdict"] = v = verdict_r(a1, a2, gs, LEAK)
    result["verdict_first_written"] = v0 = verdict_r(a1, a2, gs)
    result["A1"], result["A2"] = a1, a2
    lines.append(f"A1 (1 mm-only content) {fmt(a1)}; A2 (2 mm-only content) {fmt(a2)}")
    lines.append(f"RULE R (amendment A2: each side against g* + {LEAK} x the other): {v.upper()}")
    lines.append(f"  rule R as first written (each side against g*): {v0}")
    lines.append("described:")
    if "difference" in sc:
        result["difference"] = sc["difference"]
        lines.append(f"  A1 - A2 (paired) {fmt(sc['difference'])}")
    for res in RES:
        r = sc["resolutions"][res]
        lines.append(f"  {res}: mean W {r['W']:.3f} (its own resolution's other seeds), mean X {r['X']:.3f} (the other "
                     f"resolution's codes)")
        for s in SEEDS:
            cells = [sc["targets"][f"{res}_s{s}_{view}"] for view in VIEWS]
            lines.append(f"    seed {s}: W {cells[0]['W']:.3f}/{cells[1]['W']:.3f}, X {cells[0]['X']:.3f}/"
                         f"{cells[1]['X']:.3f}, g {cells[0]['g']:+.4f}/{cells[1]['g']:+.4f} (T1/FLAIR)")
    if "naming" in sc:
        nm = sc["naming"]
        lines.append(f"  naming (pooled ridge R2, cross-fitted; subjects {nm['subjects']}):")
        result["naming"] = {}
        for res in RES:
            keys = [f"{res}_s{s}_{view}" for s in SEEDS for view in VIEWS]
            med = {fam: {part: float(np.median([nm["targets"][k][fam][part] for k in keys])) for part in ("Q", "whole")}
                   for fam in nm["subjects"]}
            g = float(np.median([sc["targets"][k]["g"] for k in keys]))
            result["naming"][res] = med | {"g": g}
            lines.append(f"    {res}: added part (median g {g:+.4f}): anatomy {med['anatomy']['Q']:.3f}, acquisition "
                         f"{med['acquisition']['Q']:.3f}; whole code: anatomy {med['anatomy']['whole']:.3f}, "
                         f"acquisition {med['acquisition']['whole']:.3f}")
    lines.append(f"  time: {json.dumps({k: round(v) for k, v in sc.get('seconds', {}).items()})} s")
    return finish(lines, result, summary_path)


def finish(lines, result, summary_path):
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
        Path(summary_path).with_suffix(".json").write_text(json.dumps(result, indent=1))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("out")
    c.add_argument("--runs", type=int, default=4)
    c.add_argument("--spreads", type=float, nargs="+", default=[1.0, 0.6, 0.4, 0.25])
    c.add_argument("--jobs", type=int, default=4)
    s = sub.add_parser("simulate")
    s.add_argument("out")
    s.add_argument("--spread", type=float, required=True)
    s.add_argument("--null", type=int, default=MIN_NULL)
    s.add_argument("--power", type=int, default=MIN_POWER)
    s.add_argument("--jobs", type=int, default=4)
    sc = sub.add_parser("score")
    sc.add_argument("out")
    sc.add_argument("--adni", required=True)
    sc.add_argument("--anchors")
    sc.add_argument("--freesurfer")
    sc.add_argument("--manifest")
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--sim", required=True)
    r.add_argument("--score188", required=True)
    r.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "calibrate":
        calibrate(a.out, a.runs, a.spreads, a.jobs)
    elif a.cmd == "simulate":
        simulate(a.out, a.spread, a.null, a.power, a.jobs)
    elif a.cmd == "score":
        if a.anchors and not (a.freesurfer and a.manifest):
            raise SystemExit("--anchors needs --freesurfer and --manifest")
        score(a.out, a)
    else:
        rules(a.score, a.sim, a.score188, a.summary)


if __name__ == "__main__":
    main()
