"""Stage 164 (rules in HANDOFF section 6, written 8 Dec about 18:40, before any of its code and before any result):
is the 2 mm autoencoder's NfL link (stage 159) scanner or age left over, or something one view holds?

    python nfl_check.py control OUT.json [--jobs 8]                 PC: the synthetic control S164 (answer known)
    python nfl_check.py control-real OUT.json STORED.json [--jobs 10]
                                                                    PC: option (b), 11 Dec: the real case only
    python nfl_check.py score OUT.json WORK156 --exports DIR --ae20 DIR --ae96 NPZ --floors DIR --bank DIR
        --manifest CSV --anchors CSV --freesurfer CSV --demographics CSV --apoe CSV --plasma CSV --mmse CSV
        --tables DIR [--jobs 16]                                    cluster, CPU: aggregates only
    python nfl_check.py rules [--adni SCORE.json] [--control CONTROL.json] [--summary TXT]

Stage 159's pipeline (its beyond_fs.py, pinned sha-identical) with one set Z also removed: each code column
residualized on acquisition and Z (stage 159's out-of-fold ridge), then its cross-fitted prediction from F with Z's
top components (at most 10 per set) beside age, sex and APOE4 in the kernel; L its top 5 directions. The base is
stage 159's strong base plus Z's columns in full (amended at build, before any ADNI result: Z's top 10 components left
a planted cell link in the toy), with NfL's prediction from F, the extra columns and Z's components. Rule E per set
against 20 row-shuffled copies of it; rule N overall. Run with PYTHONPATH=<stage164>[:<stage90>]:
out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. from the repo root.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import beyond_fs as B  # noqa: E402
import leftover_tests as L  # noqa: E402
import region_adni as RA  # noqa: E402

SEED = 164
TARGET = "nfl"
SETS = ("ACQX", "QC", "AGE", "ALL")
PARTS = ("SCAN", "POSMASK")  # QC in parts (described)
SHUFFLES = 20
MAX_PCS = 10
MIN_CELL = 8
EXPLAINS, HOLDS, P_LINK, NEED = 0.5, 0.75, 0.05, 2
KNOTS = (5, 27.5, 50, 72.5, 95)
CELLS = {"site x phase": ("site", "phase"), "T1 x FLAIR protocol": ("t1_protocol", "flair_protocol"),
         "field x phase": ("field_strength", "phase")}
MANIFEST_QC = ("mask_ml_t1", "mask_ml_flair", "cut_ml_t1", "cut_ml_flair", "mask_dice")
FAMILIES = ("AE20", "C20", "FLOOR", "AE96")
# stage 159's score.json (69df9d993bfe): NfL's partial R2 per arm and seed, and its counts (aggregates)
REF159 = {"AE20_s42": 0.057579035002701597, "AE20_s1": 0.05679684976221709, "AE20_s2": 0.057516160826442064,
          "AE96_s0": 0.05727371063157598, "C20_s42": 0.004472240401266397, "C20_s1": 0.020699977982706008,
          "C20_s2": 0.006136983933020308, "FLOOR_s42": 0.0193080423298955, "FLOOR_s1": 0.009995704622375687,
          "FLOOR_s2": 0.015211441881473435}
REF159_FACTS = {"kept": 792, "train": 573, "columns": 254, "acq_columns": 67, "nfl": 389}
REPLICA_TOL = 1e-9
SYN_DRAWS, SYN_NEED, SYN_N, SYN_ROWS = 10, 8, 792, 389


# --- the sets --------------------------------------------------------------------------------------------------------


def spline(x, pct=KNOTS):
    """Natural (restricted) cubic spline of x, knots at x's percentiles: x and len(pct) - 2 non-linear columns, linear
    beyond the outer knots."""
    x = np.asarray(x, np.float64)
    t = np.percentile(x, pct)
    k = len(t)

    def cube(u):
        return np.maximum(u, 0.0) ** 3

    cols = [x]
    for j in range(k - 2):
        cols.append((cube(x - t[j]) - cube(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
                     + cube(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2])) / (t[k - 1] - t[0]) ** 2)
    return np.column_stack(cols)


def age_set(extra):
    """AGE (9 columns) from the extra columns (age, sex, APOE4): age's spline (4), the spline x sex (4), age x APOE4."""
    extra = np.asarray(extra, np.float64)
    age, sex, apoe = extra[:, 0], extra[:, 1], extra[:, 2]
    s = spline(age)
    return np.column_stack([s, s * sex[:, None], age * apoe])


def cell_set(labels, min_cell=MIN_CELL):
    """ACQX: one-hots of each CELLS pair's cells with at least min_cell subjects (a rarer cell's subjects keep only
    their main-effect levels); with the counts per family."""
    blocks, counts = [], {}
    n = len(next(iter(labels.values())))
    for family, (a, b) in CELLS.items():
        keys = [f"{x}|{y}" for x, y in zip(labels[a], labels[b])]
        c = Counter(keys)
        kept = sorted(k for k, m in c.items() if m >= min_cell)
        index = {k: i for i, k in enumerate(kept)}
        x = np.zeros((n, len(kept)))
        for i, k in enumerate(keys):
            if k in index:
                x[i, index[k]] = 1.0
        blocks.append(x)
        counts[family] = {"cells": len(c), "kept": len(kept), "subjects_in_kept": int(x.sum())}
    return np.concatenate(blocks, axis=1), counts


def filled(x):
    """Missing values set to the column's median; with how many were set."""
    x = np.array(x, np.float64)
    bad = ~np.isfinite(x)
    med = np.nanmedian(x, axis=0)
    x[bad] = np.take(med, np.nonzero(bad)[1])
    return x, int(bad.sum())


def components(z, k=MAX_PCS):
    """Z's top principal components (of its standardized non-constant columns), standardized; at most k."""
    z = B.standardized(z)
    z = z[:, z.std(0) > 1e-9]
    q = min(k, int(np.linalg.matrix_rank(z - z.mean(0))))
    return B.standardized(L.top_scores(z, q)[0])


def make_sets(blocks):
    """{name: (raw columns, components)} for the blocks ACQX, QC, AGE (and the described SCAN, POSMASK), plus ALL:
    the three blocks side by side, with each block's own components (at most 10 each, so ACQX's many one-hots do not
    crowd out AGE)."""
    sets = {name: (z, components(z)) for name, z in blocks.items()}
    members = ("ACQX", "QC", "AGE")
    sets["ALL"] = (np.column_stack([blocks[m] for m in members]), np.column_stack([sets[m][1] for m in members]))
    return sets


# --- one set's removal and the tests ----------------------------------------------------------------------------------


class Removal:
    """Stage 159's removal with a set Z also removed (Z None: stage 159's exactly)."""

    def __init__(self, problem, z=None, pcs=None):
        self.p, self.z, self.pcs = problem, z, pcs
        self.extra = problem.extra if pcs is None else np.column_stack([problem.extra, pcs])

    def views(self, views):
        if self.z is None:
            return views
        cols = np.column_stack([self.p.acq, self.z])
        return {v: RA.residualized(y, cols) for v, y in views.items()}

    def ls(self, views, ks=(B.K,)):
        """{k: L's scores on every subject}, and the share of each view beyond F (and Z)."""
        ls, beyond = B.content(self.views(views), self.p.fs, self.extra, self.p.folds, ks)
        return {k: v[0] for k, v in ls.items()}, beyond

    def base(self, y, rows):
        """Stage 159's strong base on `rows` (y: the target on those rows), plus Z's columns in full (standardized;
        the residualizer drops dependent ones); the target's cross-fitted prediction from F, the extra columns and Z's
        components."""
        p = self.p
        parts = [p.pcs10[rows], p.acq[rows], p.extra[rows]]
        if self.z is not None:
            parts.append(B.standardized(self.z)[rows])
        parts.append(B.predict_from(p.fs[rows], self.extra[rows], y, B.T.fold_list(len(rows)))[:, None])
        return np.column_stack(parts)


def partial_r2(y, base, l):
    """Stage 147's statistic (linear_test's observed value), with no permutations."""
    res = B.residualizer(base)
    ry, rl = res(y[:, None])[:, 0], res(l)
    return float(L.statistic(res, np.linalg.pinv(rl), rl, ry[:, None])[0])


def test(y, base, l, perms=B.PERMS, spike=False):
    if not perms:
        return {"partial_r2": partial_r2(y, base, l), "n": int(len(y))}
    out = B.linear_test(y, base, l, perms, np.random.default_rng(SEED))
    if spike:
        out.update(B.power(y, base, l))
    return out


def l_task(problem, z, pcs, views, ks=(B.K,), leak=False):
    rem = Removal(problem, z, pcs)
    ls, beyond = rem.ls(views, ks)
    lk = B.leak(ls[B.K], problem.fs, rem.extra, problem.folds) if leak else None
    return ls, beyond, lk


def shuffle_task(problem, z, pcs, perm, arms, y, rows):
    """AE20's partial R2 per seed with Z's rows permuted (no permutation test)."""
    rem = Removal(problem, z[perm], pcs[perm])
    base = rem.base(y[rows], rows)
    return [partial_r2(y[rows], base, rem.ls(views)[0][B.K][rows]) for views in arms.values()]


def runner(jobs):
    if jobs <= 1:
        return lambda tasks: [f(*args) for f, args in tasks]
    from joblib import Parallel, delayed

    return lambda tasks: Parallel(n_jobs=jobs, backend="loky")(delayed(f)(*args) for f, args in tasks)


# --- the rules ---------------------------------------------------------------------------------------------------------


def rule_e(none_r2, with_r2, ps, shuffled):
    """none_r2, with_r2, ps: AE20's per seed; shuffled: per shuffle, AE20's per-seed partial R2."""
    ref = float(np.mean(none_r2))
    r = float(np.mean(with_r2)) / ref
    rs = [float(np.mean(s)) / ref for s in shuffled]
    hits = int(sum(p < P_LINK for p in ps))
    if r <= EXPLAINS and rs and r < min(rs) and hits <= 1:
        verdict = "explains"
    elif r >= HOLDS and hits >= NEED:
        verdict = "does not explain"
    else:
        verdict = "partly"
    return {"ratio": r, "shuffled": {"min": min(rs) if rs else None, "median": float(np.median(rs)) if rs else None,
                                     "all": rs},
            "partial_r2": list(map(float, with_r2)), "p": list(map(float, ps)), "hits": hits, "verdict": verdict}


def rule_n(e):
    ex = {k: e[k]["verdict"] == "explains" for k in SETS}
    if ex["ACQX"] or ex["QC"]:
        if ex["AGE"]:
            return "both"
        if ex["QC"] and not ex["ACQX"]:
            return "scanner (scan quality, or what the scan statistics carry)"
        return "scanner"
    if ex["AGE"]:
        return "age"
    if ex["ALL"]:
        return "jointly"
    if e["ALL"]["verdict"] == "does not explain":
        return "neither, as measured"
    return "unresolved"


def evaluate(problem, arms, sets, y, rows, run, shuffles=SHUFFLES, extra_arms=None, names=SETS):
    """The ruled core: AE20 (arms) with no set and with each set (2,000 permutations), the shuffled copies, rule E
    per set and rule N. extra_arms are scored beside it (described). Returns the report and every L computed."""
    every = dict(arms, **(extra_arms or {}))
    keys = [("none", lab) for lab in every] + [(s, lab) for s in names for lab in every]
    out = run([(l_task, (problem, *(sets[s] if s != "none" else (None, None)), every[lab], (3, B.K, 10), True))
               for s, lab in keys])
    ls = {k: o for k, o in zip(keys, out)}
    rng = np.random.default_rng(SEED + 1)
    perms = {s: [rng.permutation(problem.n) for _ in range(shuffles)] for s in names}
    shuffled = run([(shuffle_task, (problem, *sets[s], perm, arms, y, rows)) for s in names for perm in perms[s]])
    shuffled = {s: shuffled[i * shuffles:(i + 1) * shuffles] for i, s in enumerate(names)}
    bases = {s: Removal(problem, *(sets[s] if s != "none" else (None, None))).base(y[rows], rows)
             for s in ("none",) + tuple(names)}
    tests = run([(test, (y[rows], bases[s], ls[(s, lab)][0][B.K][rows], B.PERMS, False)) for s, lab in keys])
    cells = {k: t for k, t in zip(keys, tests)}
    report = {"sets": {}, "cells": {}}
    for s, lab in keys:
        report["cells"].setdefault(s, {})[lab] = dict(cells[(s, lab)], leak=ls[(s, lab)][2],
                                                      beyond_f=ls[(s, lab)][1])
    none_r2 = [cells[("none", lab)]["partial_r2"] for lab in arms]
    for s in names:
        report["sets"][s] = rule_e(none_r2, [cells[(s, lab)]["partial_r2"] for lab in arms],
                                   [cells[(s, lab)]["p"] for lab in arms], shuffled[s])
    report["none"] = {"partial_r2": none_r2, "p": [cells[("none", lab)]["p"] for lab in arms],
                      "found": int(sum(cells[("none", lab)]["p"] < P_LINK for lab in arms)) >= NEED}
    if all(s in report["sets"] for s in SETS):
        report["rule_n"] = rule_n(report["sets"])
    return report, ls, bases


# --- the synthetic control S164 ---------------------------------------------------------------------------------------

# set at build, before any ADNI result (HANDOFF's build notes): 15 sites, so most cells reach MIN_CELL; the age curve a
# hinge, max(age - .5, 0)^2, at .5 (exp(age) at .3 was often removed by stage 159's own kernel); the real link at .20,
# partial R2 about .06 as the rules say
# amended 11 Dec (option (b), the user's choice), before any ADNI result: the real link at .26, the rules' written
# fallback for a case the pipeline finds in fewer than 8 of 10 (it was .20, found 7 of 10 in the 8 Dec control)
SYN = {"sites": 15, "phases": 3, "units": 20, "latents": 8, "f_cols": 40, "noise": 0.3, "age_shape": "hinge",
       "code_cell": 0.3, "code_age": 0.5, "code_own": 0.7, "y_cell": 0.35, "y_age": 0.5, "y_real": 0.26}
CONTROL_BY_RULE_N = False  # rule N's verdict is described beside the checks, not ruled
# option (b): the real case passes if no set explains it in >= 8 of 10 (as first written: every set "does not explain")
REAL_CHECK = "no set explains"
UNRESOLVED_MEANS = "no set takes the link, but the test cannot confirm it stands beyond all of them"  # declared 11 Dec


def toy(case, draw, syn=SYN):
    """ADNI-shaped toy data for one case ('cell', 'age' or 'real') and draw: a Problem, AE20-like codes (3 seeds) and
    the sets. The code and the target share a scanner cell effect (cell), a convex age effect (age) or a direct link
    through a variable F does not measure (real; the cell and age effects are then in the code but not linked)."""
    rng = np.random.default_rng([SEED, ("cell", "age", "real").index(case), draw])
    n = SYN_N
    site = rng.integers(syn["sites"], size=n)
    phase = rng.choice(syn["phases"], size=n, p=[0.3, 0.4, 0.3])
    field_of = rng.integers(2, size=syn["sites"])
    field = np.where(phase == 0, field_of[site], 1)
    t1_of = rng.integers(4, size=(syn["sites"], syn["phases"]))
    flair_of = rng.integers(4, size=(syn["sites"], syn["phases"]))
    t1, flair = t1_of[site, phase], flair_of[site, phase]
    labels = {"site": site, "phase": phase, "field_strength": field, "t1_protocol": t1, "flair_protocol": flair}

    def onehot(v):
        return (v[:, None] == np.unique(v)[None, :]).astype(np.float64)

    acq = np.column_stack([onehot(v) for v in (site, phase, field, t1, flair)])
    cell = rng.standard_normal((syn["sites"], syn["phases"]))[site, phase]
    cell_y = rng.standard_normal((syn["sites"], syn["phases"]))[site, phase] if case == "real" else cell
    age = rng.standard_normal(n)
    sex = rng.integers(2, size=n).astype(np.float64)
    apoe = rng.choice(3, size=n, p=[0.6, 0.3, 0.1]).astype(np.float64)
    curve = np.maximum(age - 0.5, 0.0) ** 2 if syn.get("age_shape") == "hinge" else np.exp(1.5 * age)
    curve = (curve - curve.mean()) / curve.std()
    a = rng.standard_normal((n, syn["latents"]))
    a[:, 0] += 0.5 * age
    own = rng.standard_normal(n)
    f = a @ rng.standard_normal((syn["latents"], syn["f_cols"])) / np.sqrt(syn["latents"])
    f = f + syn["noise"] * rng.standard_normal(f.shape)
    fs = B.standardized(RA.residualized(f, acq))
    extra = B.standardized(np.column_stack([age, sex, apoe]))
    rows = np.sort(rng.choice(n, SYN_ROWS, replace=False))
    y = 0.3 * a[:, 0] + 0.3 * age + rng.standard_normal(n)
    if case == "cell":
        y = y + syn["y_cell"] * cell
    elif case == "age":
        y = y + syn["y_age"] * curve
    else:
        y = y + syn["y_real"] * own + syn["y_cell"] * cell_y
    target = np.full(n, np.nan)
    target[rows] = y[rows]
    problem = B.Problem(fs, extra, acq, {TARGET: target})
    arms = {}
    d = syn["units"]
    for s in range(3):
        views = {}
        for v in B.VIEWS:
            code = a @ rng.standard_normal((syn["latents"], d)) / np.sqrt(syn["latents"])
            code = code + syn["code_own"] * np.outer(own, rng.standard_normal(d) / 2)
            u, w = rng.standard_normal(d), rng.standard_normal(d)
            code = code + syn["code_cell"] * np.outer(cell, u) + syn["code_age"] * np.outer(curve, w)
            code = code + syn["noise"] * rng.standard_normal((n, d))
            views[v] = RA.residualized(code, acq)
        arms[f"AE20_s{s}"] = views
    blocks = {"ACQX": cell_set(labels)[0], "QC": rng.standard_normal((n, 17)), "AGE": age_set(extra)}
    return problem, arms, make_sets(blocks), target, rows


def toy_task(case, draw, shuffles=SHUFFLES):
    problem, arms, sets, y, rows = toy(case, draw)
    report, _, _ = evaluate(problem, arms, sets, y, rows, runner(1), shuffles)
    return {"case": case, "draw": draw, "none": report["none"],
            "sets": {s: {k: v for k, v in e.items() if k != "shuffled"} | {"shuffled_min": e["shuffled"]["min"]}
                     for s, e in report["sets"].items()},
            "rule_n": report["rule_n"]}


def control_verdict(recs):
    by = {c: [r for r in recs if r["case"] == c] for c in ("cell", "age", "real")}

    def v(r, s):
        return r["sets"][s]["verdict"]

    found = {c: sum(r["none"]["found"] for r in rs) for c, rs in by.items()}
    right = {"cell": sum(v(r, "ACQX") == "explains" and v(r, "AGE") != "explains" for r in by["cell"]),
             "age": sum(v(r, "AGE") == "explains" and v(r, "ACQX") != "explains" for r in by["age"]),
             "real": sum(all(v(r, s) == "does not explain" for s in SETS) for r in by["real"])}
    checks = {f"{c}: stage 159's pipeline finds the link in >= {SYN_NEED} of {SYN_DRAWS}": found[c] >= SYN_NEED
              for c in by}
    checks[f"cell: ACQX explains and AGE does not in >= {SYN_NEED}"] = right["cell"] >= SYN_NEED
    checks[f"age: AGE explains and ACQX does not in >= {SYN_NEED}"] = right["age"] >= SYN_NEED
    false = sum(any(v(r, s) == "explains" for s in SETS) for r in by["real"])
    if REAL_CHECK == "no set explains":
        checks[f"real: no set explains it in >= {SYN_NEED}"] = len(by["real"]) - false >= SYN_NEED
    else:
        checks[f"real: every set does not explain in >= {SYN_NEED}"] = right["real"] >= SYN_NEED
    verdicts = {c: {s: dict(Counter(v(r, s) for r in rs)) for s in SETS} for c, rs in by.items()}
    # described beside the rules as written: each case judged by rule N's own verdict, and false explanations
    planted = {"cell": "scanner", "age": "age", "real": "neither, as measured"}
    by_n = {c: sum(r["rule_n"] == planted[c] for r in rs) for c, rs in by.items()}
    checks_n = {f"{c}: stage 159's pipeline finds the link in >= {SYN_NEED} of {SYN_DRAWS}": found[c] >= SYN_NEED
                for c in by}
    checks_n.update({f"{c}: rule N reads '{planted[c]}' in >= {SYN_NEED}": by_n[c] >= SYN_NEED for c in by})
    out = {"passes_as_written": all(checks.values()), "checks": checks, "passes_by_rule_n": all(checks_n.values()),
           "checks_by_rule_n": checks_n, "rule_n_counts": {c: dict(Counter(r["rule_n"] for r in rs))
                                                            for c, rs in by.items()},
           "real_false_explanations": false, "found": found, "right": right, "verdicts": verdicts,
           "by_rule_n": CONTROL_BY_RULE_N, "real_check": REAL_CHECK}
    out["passes"] = out["passes_by_rule_n"] if CONTROL_BY_RULE_N else out["passes_as_written"]
    return out


def reverdict(path):
    """The control's verdict recomputed from its stored draws (after an amendment to how it is judged)."""
    report = json.loads(Path(path).read_text())
    report["control"] = control_verdict(report["draws"])
    Path(path).write_text(json.dumps(B.jsonable(report), indent=1))
    print("CONTROL", report["control"]["passes"], flush=True)


def control(out, jobs, draws=SYN_DRAWS):
    run = runner(jobs)
    recs = run([(toy_task, (c, d)) for c in ("cell", "age", "real") for d in range(draws)])
    report = {"stage": 164, "syn": SYN, "draws": recs, "control": control_verdict(recs)}
    Path(out).write_text(json.dumps(B.jsonable(report), indent=1))
    print("CONTROL", report["control"]["passes"], report["control"]["checks"], flush=True)
    return report


def control_real(out, stored, jobs, draws=SYN_DRAWS, task=None):
    """Option (b), 11 Dec: rerun only the real case at the amended SYN, judged with the stored cell and age draws.
    y_real enters only the real case's target and each draw's random stream is set by (case, draw), so the stored
    cell and age draws are what a full rerun would give, provided every other toy setting is the same."""
    old = json.loads(Path(stored).read_text())
    if {k: v for k, v in old["syn"].items() if k != "y_real"} != {k: v for k, v in SYN.items() if k != "y_real"}:
        raise SystemExit(f"{stored} ran on other toy settings: {old['syn']}")
    kept = [r for r in old["draws"] if r["case"] in ("cell", "age")]
    if sorted((r["case"], r["draw"]) for r in kept) != [(c, d) for c in ("age", "cell") for d in range(draws)]:
        raise SystemExit(f"{stored} lacks some of the cell and age draws 0-{draws - 1}")
    recs = kept + runner(jobs)([(task or toy_task, ("real", d)) for d in range(draws)])
    digest = hashlib.sha256(Path(stored).read_bytes()).hexdigest()[:12]
    report = {"stage": 164, "syn": SYN, "draws": recs, "control": control_verdict(recs),
              "amended": {"date": "11 Dec 2026", "option": "b", "rerun": "real", "y_real_before": old["syn"]["y_real"],
                          "kept": {"cases": ["cell", "age"], "from": str(stored), "sha256": digest}}}
    Path(out).write_text(json.dumps(B.jsonable(report), indent=1))
    print("CONTROL", report["control"]["passes"], report["control"]["checks"], flush=True)
    return report


# --- ADNI (cluster) ----------------------------------------------------------------------------------------------------


def inputs(a, work156):
    """Stage 159's adni_inputs (beyond_fs.py, pinned), with only the arms stage 164 reads, returning also the kept
    subjects and their scan labels. Checked against stage 159's counts and, through the replica, its NfL cells."""
    import added_value as V
    import adni_anchors as A
    import adni_audit as AU
    import biomarker_graph as BG
    import more_labels as ML
    import shared_measures as SM

    codes = {f"C20_s{s}": f"{a.exports}/{RA.EXPORT.format(s)}.npz" for s in B.SEEDS}
    for s in B.SEEDS:
        p = Path(a.ae20) / f"ae96_u20_s{s}" / "trained.npz"
        t = Path(a.ae20) / f"ae96_u20_s{s}" / "training.json"
        if p.exists() and t.exists() and all(json.loads(t.read_text())["views"][v]["stopped"] == "patience"
                                             for v in ("t1", "flair")):
            codes[f"AE20_s{s}"] = str(p)
    for s in B.SEEDS:
        p = Path(a.floors) / f"{RA.EXPORT.format(s)}.npz"
        if p.exists():
            codes[f"FLOOR_s{s}"] = str(p)
    codes["AE96_s0"] = a.ae96
    reps, (ids_tr, ids_he) = A.representations(codes, {}, [], None)
    all_ids = np.concatenate([ids_tr, ids_he]).astype(str)
    _, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    lobes = RA.lobe_codes(json.loads((HERE / "measure_names.json").read_text()))
    info, _ = AU.subjects(a.manifest, a.anchors)
    present = [s for s in all_ids if s in info]
    lab = AU.label_codes(info, present)
    import name_content as N

    acq_of = dict(zip(present, np.concatenate([AU.one_hot(*lab[k]) for k in N.ACQUISITION], 1)))
    s156 = [s for s in all_ids if s in near and s in raw and s in acq_of
            and np.isfinite(RA.measure_row(raw[s][0], raw[s][1], lobes)).all()]
    at = {s: i for i, s in enumerate(all_ids)}
    cache = np.load(Path(work156) / "inputs.npz")
    rows156 = np.array([at[s] for s in s156])
    gap = 0.0
    for s in B.SEEDS:
        mine = np.concatenate([np.asarray(reps[f"C20_s{s}"][3]), np.asarray(reps[f"C20_s{s}"][4])], axis=1)[:, rows156]
        gap = max(gap, float(np.abs(mine - cache[f"code__C20_s{s}"]).max()))
    clinical, _ = V.clinical(a.anchors, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
    main = BG.main_subjects(a.anchors, a.manifest)
    more, _ = ML.targets(a.tables, main)
    values = {s: {**clinical.get(s, {}), **more.get(s, {})} for s in set(clinical) | set(more)}
    names, table = B.whole_table(raw, cols, s156)
    keep = [i for i, s in enumerate(s156) if np.isfinite(table[s]).all()
            and all(k in values.get(s, {}) for k in ("age", "male", "apoe4"))]
    subjects = [s156[i] for i in keep]
    acq = np.array([acq_of[s] for s in subjects], np.float64)
    fs = B.standardized(RA.residualized(np.array([table[s] for s in subjects]), acq))
    extra = B.standardized(np.array([[values[s][k] for k in ("age", "male", "apoe4")] for s in subjects]))
    targets = {TARGET: np.array([values.get(s, {}).get(TARGET, np.nan) for s in subjects], np.float64)}
    rows = np.array([at[s] for s in subjects])

    def arm_views(label):
        both = np.concatenate([np.asarray(reps[label][3]), np.asarray(reps[label][4])], axis=1)[:, rows]
        return {v: RA.residualized(both[i].astype(np.float64), acq) for i, v in enumerate(B.VIEWS)}

    arms = {k: arm_views(k) for k in sorted(reps)}
    facts = {"kept": len(subjects), "train": int(sum(at[s] < len(ids_tr) for s in subjects)), "columns": len(names),
             "acq_columns": int(acq.shape[1]), "nfl": int(np.isfinite(targets[TARGET]).sum()),
             "stage156": len(s156), "stage156_rows_max_diff": gap, "arms": sorted(arms)}
    return B.Problem(fs, extra, acq, targets), arms, subjects, info, main, facts


def scan_qc(bank, wanted):
    """subject -> (6 scan statistics: noise, spread, skewness for T1 then FLAIR; 6 brain-mask centroid coordinates)."""
    import name_content as N
    import nuisance as NU

    wanted, out = set(wanted), {}
    for split in ("train", "val", "test"):
        ids = np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        vols = [np.load(Path(bank) / f"{split}_{v}.npy", mmap_mode="r") for v in NU.BANK_VIEWS]
        for i, s in enumerate(ids):
            if s in wanted:
                out[s] = (np.concatenate([NU.scan_stats(v[i]) for v in vols]),
                          np.array(sum((N.geometry_of(v[i])[1:] for v in vols), []), np.float64))
    return out


def adni_blocks(problem, subjects, info, bank, manifest):
    with open(manifest, newline="") as f:
        man = {m["subject"]: m for m in csv.DictReader(f)}

    def num(s, c):
        try:
            return float(man[s][c])
        except (KeyError, ValueError, TypeError):
            return np.nan

    labels = {k: [str(info[s][k]) for s in subjects] for k in ("site", "phase", "field_strength", "t1_protocol",
                                                                "flair_protocol")}
    acqx, cells = cell_set(labels)
    qc = scan_qc(bank, subjects)
    scan, n_scan = filled([qc[s][0] if s in qc else [np.nan] * 6 for s in subjects])
    pos, n_pos = filled([qc[s][1] if s in qc else [np.nan] * 6 for s in subjects])
    mask, n_mask = filled([[num(s, c) for c in MANIFEST_QC] for s in subjects])
    blocks = {"ACQX": acqx, "QC": np.column_stack([scan, pos, mask]), "AGE": age_set(problem.extra),
              "SCAN": scan, "POSMASK": np.column_stack([pos, mask])}
    facts = {"acqx_cells": cells, "acqx_columns": int(acqx.shape[1]), "qc_columns": 17, "age_columns": 9,
             "medians_set": {"scan statistics": n_scan, "centroids": n_pos, "manifest": n_mask},
             "bank_found": len(qc)}
    return blocks, labels, facts


def rank_normal(y):
    from scipy.stats import norm, rankdata

    return norm.ppf((rankdata(y) - 0.5) / len(y))


def kernel_r2(x, y, folds):
    """Cross-fitted R2 of y from x (stage 105's LooKernel)."""
    import panel_check

    pred = np.zeros(len(y))
    for held in folds:
        fit = np.setdiff1d(np.arange(len(y)), held)
        pred[held] = panel_check.LooKernel(x[fit], x[held]).predict(y[fit, None])[0][:, 0]
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def plasma_timing(plasma, main, subjects, rows, info):
    """For the NfL subjects: days between the plasma draw stage 159 used and the T1, and plasma phase against MRI
    phase (counts)."""
    import biomarker_graph as BG

    t1 = {s: main[s][0] for s in (subjects[i] for i in rows) if s in main}
    when = BG._date("EXAMDATE")
    best = {}
    with open(plasma, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            s = row.get("PTID", "")
            if s not in t1:
                continue
            d = when(row)
            if d is None or BG._plasma_values(row) is None:
                continue
            g = abs((d - t1[s]).days)
            if g <= BG.WINDOW and (s not in best or g < best[s][0]):
                best[s] = (g, (row.get("PHASE") or "").strip() or "none")
    gaps = np.array([g for g, _ in best.values()], np.float64)
    pairs = Counter(f"plasma {ph} / MRI {info[s]['phase']}" for s, (_, ph) in best.items())
    return {"n": len(best), "days": {"median": float(np.median(gaps)), "q1": float(np.percentile(gaps, 25)),
                                     "q3": float(np.percentile(gaps, 75)), "max": float(gaps.max())},
            "phases": dict(sorted(pairs.items()))}


def score(out, work156, a, jobs):
    run = runner(jobs)
    problem, arms_all, subjects, info, main, facts = inputs(a, work156)
    report = {"stage": 164, "facts": facts}
    replicas = {"facts": {k: facts[k] for k in REF159_FACTS}, "facts_ok": {k: facts[k] == v
                                                                           for k, v in REF159_FACTS.items()},
                "stage156_rows_ok": facts["stage156_rows_max_diff"] <= B.TOLERANCE}
    print(f"facts {facts}", flush=True)
    blocks, labels, bfacts = adni_blocks(problem, subjects, info, a.bank, a.manifest)
    report["sets"] = bfacts
    print(f"sets {bfacts}", flush=True)
    sets = make_sets(blocks)
    y, rows = problem.targets[TARGET], problem.rows(TARGET)
    ae = {k: v for k, v in arms_all.items() if k.startswith("AE20_")}
    other = {k: v for k, v in arms_all.items() if k.split("_s")[0] in ("C20", "FLOOR", "AE96")}
    core, ls, bases = evaluate(problem, ae, sets, y, rows, run, extra_arms=other, names=SETS + PARTS)
    replicas["nfl"] = {lab: {"mine": core["cells"]["none"][lab]["partial_r2"], "stage159": REF159[lab]}
                       for lab in REF159 if lab in core["cells"]["none"]}
    replicas["nfl_ok"] = (set(replicas["nfl"]) == set(REF159)
                          and all(abs(v["mine"] - v["stage159"]) <= REPLICA_TOL for v in replicas["nfl"].values()))
    replicas["ok"] = all(replicas["facts_ok"].values()) and replicas["stage156_rows_ok"] and replicas["nfl_ok"]
    report["replicas"] = replicas
    print(f"replicas {replicas}", flush=True)
    if not replicas["ok"]:
        report["stopped"] = "a replica fails: nothing is read"
        Path(out).write_text(json.dumps(B.jsonable(report), indent=1))
        print("REPLICA FAILS", flush=True)
        return
    report["core"] = {k: core[k] for k in ("none", "sets", "rule_n")}
    report["cells"] = core["cells"]
    print(f"rule E {[(s, core['sets'][s]['verdict'], round(core['sets'][s]['ratio'], 3)) for s in SETS]}; "
          f"rule N {core['rule_n']}", flush=True)
    described = {}
    # the ruled sets' K = 3 and K = 10, and AE20's spike-in MDE per set
    keyed = [(s, lab) for s in ("none",) + SETS for lab in ae]
    ks = run([(test, (y[rows], bases[s], ls[(s, lab)][0][k][rows], B.PERMS, False)) for s, lab in keyed
              for k in (3, 10)])
    described["K"] = {f"{s}|{lab}|K={k}": ks[2 * i + j] for i, (s, lab) in enumerate(keyed) for j, k in enumerate((3, 10))}
    mde = run([(B.power, (y[rows], bases[s], ls[(s, lab)][0][B.K][rows])) for s, lab in keyed])
    described["mde"] = {f"{s}|{lab}": m["mde"] for (s, lab), m in zip(keyed, mde)}
    print("described: K and MDE", flush=True)
    # the view split, without and with ALL
    split_keys = [(s, lab, v) for s in ("none", "ALL") for lab in ae for v in B.VIEWS]
    out_l = run([(l_task, (problem, *(sets[s] if s != "none" else (None, None)), {v: ae[lab][v]}))
                 for s, lab, v in split_keys])
    split = run([(test, (y[rows], bases[s], o[0][B.K][rows])) for (s, lab, v), o in zip(split_keys, out_l)])
    cells = {f"{s}|{lab}|{v}": t for (s, lab, v), t in zip(split_keys, split)}
    hits = {(s, v): sum(cells[f"{s}|{lab}|{v}"]["p"] < P_LINK for lab in ae) for s in ("none", "ALL") for v in B.VIEWS}

    def where(s):
        t1, fl = hits[(s, "T1")] >= NEED, hits[(s, "FLAIR")] >= NEED
        return "both" if t1 and fl else "FLAIR" if fl else "T1" if t1 else "neither alone"

    described["view_split"] = {"cells": cells, "none": where("none"), "ALL": where("ALL")}
    print(f"described: view split {described['view_split']['none']} / with ALL {described['view_split']['ALL']}",
          flush=True)
    # NfL as ranks, without and with ALL
    yr = np.full(problem.n, np.nan)
    yr[rows] = rank_normal(y[rows])
    rb = {s: Removal(problem, *(sets[s] if s != "none" else (None, None))).base(yr[rows], rows) for s in ("none", "ALL")}
    ranked = run([(test, (yr[rows], rb[s], ls[(s, lab)][0][B.K][rows])) for s in ("none", "ALL") for lab in ae])
    described["ranks"] = {f"{s}|{lab}": t for (s, lab), t in zip([(s, lab) for s in ("none", "ALL") for lab in ae],
                                                                    ranked)}
    # the largest acquisition stratum (phase and field strength), without any set
    strata = Counter(f"{labels['phase'][i]}|{labels['field_strength'][i]}" for i in rows)
    top, n_top = strata.most_common(1)[0]
    r_top = np.array([i for i in rows if f"{labels['phase'][i]}|{labels['field_strength'][i]}" == top])
    if len(r_top) >= B.MIN_ROWS:
        base_top = Removal(problem).base(y[r_top], r_top)
        st = run([(test, (y[r_top], base_top, ls[("none", lab)][0][B.K][r_top])) for lab in ae])
        described["stratum"] = {"stratum": top, "n": int(n_top), "cells": dict(zip(ae, st)), "strata": dict(strata)}
    else:
        described["stratum"] = {"stratum": top, "n": int(n_top), "note": "fewer than MIN_ROWS"}
    # which direction carries NfL, and how much of it each set's components predict
    dirs = {}
    for lab in ae:
        l5 = ls[("none", lab)][0][B.K]
        dirs[lab] = [{"partial_r2": partial_r2(y[rows], bases["none"], l5[rows][:, [j]]),
                      "from": {s: kernel_r2(sets[s][1], B.standardized(l5[:, [j]])[:, 0], problem.folds)
                               for s in ("ACQX", "QC", "AGE")}} for j in range(l5.shape[1])]
    described["directions"] = dirs
    described["plasma_timing"] = plasma_timing(a.plasma, main, subjects, rows, info)
    report["described"] = described
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(B.jsonable(report), indent=1))
    print("SCORE", out, flush=True)


# --- the summary ---------------------------------------------------------------------------------------------------------


def fmt(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def control_lines(c):
    v = c["control"]
    lines = [f"== The synthetic control S164 ({SYN_DRAWS} draws per case): "
             f"{'PASSES' if v['passes'] else 'FAILS'}"
             + (" (judged by rule N's verdict)" if v.get("by_rule_n") else "")]
    am = c.get("amended")
    if am:
        lines.append(f"   amended {am['date']}, option ({am['option']}): the real case rerun at y_real "
                     f"{c['syn']['y_real']} (was {am['y_real_before']}); the cell and age draws kept from "
                     f"{Path(am['kept']['from']).name} ({am['kept']['sha256']})")
    for k, ok in v["checks"].items():
        lines.append(f"   [{'x' if ok else ' '}] {k}")
    if v.get("real_check") == "no set explains":
        lines.append(f"   described (the real case's check as first written): every set 'does not explain' in "
                     f"{v['right']['real']} of {sum(1 for r in c['draws'] if r['case'] == 'real')}")
    if "checks_by_rule_n" in v:
        lines.append(f"   judged by rule N's verdict: {'passes' if v['passes_by_rule_n'] else 'fails'}")
        for k, ok in v["checks_by_rule_n"].items():
            lines.append(f"     [{'x' if ok else ' '}] {k}")
        lines.append(f"   rule N per case: {v['rule_n_counts']}; real-case draws with a false 'explains': "
                     f"{v['real_false_explanations']}")
    for case, per in v["verdicts"].items():
        lines.append(f"   {case}: " + "; ".join(f"{s} {dict(sorted(per[s].items()))}" for s in SETS))
    return lines


def adni_lines(s):
    lines = ["== ADNI at 2 mm (stage 159's subjects and pipeline)"]
    r = s.get("replicas", {})
    lines.append(f"   replicas: {'pass' if r.get('ok') else 'FAIL'} (facts {r.get('facts')}; NfL cells equal to "
                 f"stage 159's: {r.get('nfl_ok')})")
    if "stopped" in s:
        return lines + [f"   STOPPED: {s['stopped']}"]
    f = s["sets"]
    lines.append(f"   ACQX {f['acqx_columns']} columns {f['acqx_cells']}; QC 17, AGE 9; medians set {f['medians_set']}")
    c = s["core"]
    lines.append(f"   no set: AE20 partial R2 {[fmt(x) for x in c['none']['partial_r2']]}, p "
                 f"{[fmt(x, 4) for x in c['none']['p']]}")
    lines.append("   rule E (r = AE20's mean partial R2 with the set over without; shuffled: 20 row-permuted copies):")
    for name in SETS:
        e = c["sets"][name]
        lines.append(f"     {name}: {e['verdict'].upper()}  r {fmt(e['ratio'], 2)} (shuffled min "
                     f"{fmt(e['shuffled']['min'], 2)}, median {fmt(e['shuffled']['median'], 2)}); partial R2 "
                     f"{[fmt(x) for x in e['partial_r2']]}; p {[fmt(x, 4) for x in e['p']]}")
    lines.append(f"   rule N: {c['rule_n'].upper()}"
                 + (f" (declared 11 Dec: {UNRESOLVED_MEANS})" if c["rule_n"] == "unresolved" else ""))
    d = s["described"]
    lines.append("   described:")
    lines.append(f"     view split: {d['view_split']['none']} (with ALL: {d['view_split']['ALL']})")
    for k, t in d["view_split"]["cells"].items():
        lines.append(f"       {k}: {fmt(t['partial_r2'])} (p {fmt(t['p'], 4)})")
    for name in PARTS:
        e = c["sets"][name]
        lines.append(f"     QC part {name}: r {fmt(e['ratio'], 2)}, p {[fmt(x, 4) for x in e['p']]}")
    for fam in ("C20", "FLOOR", "AE96"):
        labs = sorted(k for k in s["cells"]["none"] if k.startswith(fam + "_"))
        for name in ("none",) + SETS:
            lines.append(f"     {fam} with {name}: " + ", ".join(
                f"{fmt(s['cells'][name][k]['partial_r2'])} (p {fmt(s['cells'][name][k]['p'], 3)})" for k in labs))
    lines.append("     NfL as ranks: " + ", ".join(f"{k} {fmt(t['partial_r2'])} (p {fmt(t['p'], 4)})"
                                                    for k, t in d["ranks"].items()))
    st = d["stratum"]
    if "cells" in st:
        lines.append(f"     largest stratum {st['stratum']} (n {st['n']}): " + ", ".join(
            f"{fmt(t['partial_r2'])} (p {fmt(t['p'], 4)})" for t in st["cells"].values()))
    lines.append("     K = 3 / 10: " + "; ".join(f"{k} {fmt(t['partial_r2'])} (p {fmt(t['p'], 3)})"
                                                for k, t in d["K"].items() if k.split("|")[0] in ("none", "ALL")))
    lines.append("     leak (F and the set predict L): " + ", ".join(
        f"{name} {fmt(np.mean([s['cells'][name][k]['leak'] for k in s['cells'][name] if k.startswith('AE20')]))}"
        for name in ("none",) + SETS))
    lines.append("     MDE: " + ", ".join(f"{k} {fmt(v, 2)}" for k, v in d["mde"].items()))
    for lab, ds in d["directions"].items():
        lines.append(f"     {lab} directions: " + "; ".join(
            f"{j + 1}: {fmt(x['partial_r2'])} [" + ", ".join(f"{k} {fmt(v, 2)}" for k, v in x["from"].items()) + "]"
            for j, x in enumerate(ds)))
    pt = d["plasma_timing"]
    lines.append(f"     plasma draw to T1: n {pt['n']}, median {fmt(pt['days']['median'], 0)} days (IQR "
                 f"{fmt(pt['days']['q1'], 0)}–{fmt(pt['days']['q3'], 0)}, max {fmt(pt['days']['max'], 0)}); "
                 f"{pt['phases']}")
    return lines


def rules(adni=None, control_path=None, summary=None):
    lines = ["Stage 164: is the 2 mm autoencoder's NfL link (stage 159) scanner or age left over? (rules in HANDOFF "
             "section 6)", ""]
    for path, fn, name in ((control_path, control_lines, "the synthetic control S164"), (adni, adni_lines, "ADNI")):
        if path and Path(path).exists():
            lines += fn(json.loads(Path(path).read_text())) + [""]
        else:
            lines += [f"== {name}: not run yet", ""]
    if summary:
        Path(summary).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return lines


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("control")
    c.add_argument("out")
    c.add_argument("--jobs", type=int, default=8)
    cr = sub.add_parser("control-real")
    cr.add_argument("out")
    cr.add_argument("stored")
    cr.add_argument("--jobs", type=int, default=10)
    s = sub.add_parser("score")
    s.add_argument("out")
    s.add_argument("work156")
    for k in ("exports", "ae20", "ae96", "floors", "bank", "manifest", "anchors", "freesurfer", "demographics", "apoe",
              "plasma", "mmse", "tables"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--jobs", type=int, default=16)
    rv = sub.add_parser("reverdict")
    rv.add_argument("control")
    r = sub.add_parser("rules")
    r.add_argument("--adni")
    r.add_argument("--control")
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "control":
        control(a.out, a.jobs)
    elif a.cmd == "control-real":
        control_real(a.out, a.stored, a.jobs)
    elif a.cmd == "reverdict":
        reverdict(a.control)
    elif a.cmd == "score":
        score(a.out, a.work156, a, a.jobs)
    else:
        rules(a.adni, a.control, a.summary)


if __name__ == "__main__":
    main()
