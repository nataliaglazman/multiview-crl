"""Stage 112 (rules in HANDOFF section 6, written 2 Dec 2026 about 16:10, before this code and any result): on real
scans, does adjusting for the code remove confounding that runs through anatomy, and does the method's chart keep it?

ADNI has no known causal model, so treatment and outcome are simulated on real data (the 24 Nov plan's E8d). Stage
105's FreeSurfer anchors Z (icv and five anchors residualized on it) and real covariates W (age at the T1's date, sex,
years of education, APOE4 alleles, from ADNIMERGE's baseline rows) drive them; the true effect is 1 for every subject.
Tasks: G, a seeded-sign equal-weight score over Z; O:j, one structure's own part (its residual on icv, the other four
and W, by RBF kernel ridge cross-fitted in 5 folds). Every adjustment set enters AIPW (estimate_ate, rbf learner;
linear described) beside W, on folds shared by the sets within a seed: W alone (the reference), Z (the oracle), and
for each pick and view its code, its untrained twin and its method chart; the image summary is described. The bias is
the mean over seeds of (estimate - 1); the share of confounding removed is 1 - bias / bias of W alone.
Main subjects: the held-out ones (validation plus test); every subject is described. Nothing per subject is written.

    python adni_confounding.py score OUT.json --anchors CSV --adnimerge CSV --codes LABEL=EXPORT...
        --floors LABEL=EXPORT... --charts DIR... [--bank DIR] [--manifest CSV] [--seeds 20] [--jobs 8]
    python adni_confounding.py read SCORE.json
    python adni_confounding.py smoke     # toy data in ADNI's layout: a check of the code, not of ADNI

Run from the repo root with
PYTHONPATH=out/burden_feasibility_20261102/stage90:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import csv
import json
import multiprocessing as mp
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, KFold

import adni_anchors as A
from eval.causal.effect_estimation import estimate_ate, make_folds

STRUCTURES = ("brain", "ventricle", "hippocampus", "thickness", "wmh")
COLUMNS = ("icv",) + STRUCTURES  # Z: icv as measured and the five residualized on it (asymmetry: no code reads it)
COVARIATES = ("age", "male", "education", "apoe4")
TASKS = ("G",) + tuple(f"O:{s}" for s in STRUCTURES)
SUBSETS = ("heldout", "all")  # the rules read the held-out subjects
LEARNERS = {"heldout": ("rbf", "linear"), "all": ("rbf",)}  # rbf decides; linear is described
SEEDS, FOLDS = 20, 5
EFFECT, CONFOUNDING, OVERLAP = 1.0, 1.0, 0.1  # simulate_tabular's defaults
GAIN = 0.10  # E1, E2: the code removes at least this much more than its untrained twin
E2_WORKS, E2_FAILS = 0.75, 0.50  # E2: the share of cells passing (15 and 10 of 20)
WITHIN, BEYOND = 0.05, 0.10  # E3: stage 105 H2's thresholds on the chart's loss against its parent
ORACLE = 0.80  # calibration: Z removes at least this much, or the task is too noisy to read at this sample size
RULED = (16, 20)  # the picks the rules read; the 32-unit pick is described
KINDS = ("code", "twin", "chart")
KGRID = {"alpha": [1e-2, 1e-1, 1.0], "gamma": [0.01, 0.03, 0.1, 0.3]}
STATE = {}  # the per-subset data the workers read (filled before the pool forks)


def parse_date(text):
    text = text.strip()
    if "/" in text:  # month/day/year
        month, day, year = (int(x) for x in text.split("/"))
        return date(year, month, day)
    return date.fromisoformat(text[:10])


def covariates(adnimerge, table):
    """subject -> W (age at the T1's date, male, years of education, APOE4 alleles), from each subject's ADNIMERGE
    baseline row, for the anchor table's subjects that have all four."""
    t1 = {}
    with open(table, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("t1_date"):
                t1[row["subject"]] = parse_date(row["t1_date"])
    out = {}
    with open(adnimerge, newline="") as f:
        for row in csv.DictReader(f):
            subject = row["PTID"]
            if row["VISCODE"] != "bl" or subject not in t1:
                continue
            try:
                age = float(row["AGE"]) + (t1[subject] - parse_date(row["EXAMDATE"])).days / 365.25
                w = np.array([age, {"Male": 1.0, "Female": 0.0}[row["PTGENDER"]], float(row["PTEDUCAT"]),
                              float(row["APOE4"])])
            except (KeyError, ValueError):
                continue
            if np.isfinite(w).all():
                out[subject] = w
    return out


def covariates_tables(demographics, apoe, table):
    """subject -> W as covariates() returns it, from ADNI's demographics table (PTGENDER 1 male, 2 female; PTDOB
    MM/YYYY; PTEDUCAT in years; negative codes missing) and APOE genotype table (GENOTYPE a/b, the 4 alleles counted).
    Each field takes the subject's last valid row. Age is the T1's date minus the 15th of the birth month."""
    t1 = {}
    with open(table, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("t1_date"):
                t1[row["subject"]] = parse_date(row["t1_date"])
    fields = {}
    with open(demographics, newline="") as f:
        for row in csv.DictReader(f):
            s = fields.setdefault(row["PTID"], {})
            if row["PTGENDER"] in ("1", "2"):
                s["male"] = 1.0 if row["PTGENDER"] == "1" else 0.0
            month_year = row["PTDOB"].strip().split("/")
            if len(month_year) == 2 and all(x.isdigit() for x in month_year):
                s["dob"] = date(int(month_year[1]), int(month_year[0]), 15)
            try:
                education = float(row["PTEDUCAT"])
            except ValueError:
                education = -1.0
            if education >= 0:
                s["education"] = education
    with open(apoe, newline="") as f:
        for row in csv.DictReader(f):
            alleles = row["GENOTYPE"].strip().split("/")
            if len(alleles) == 2 and all(a in ("2", "3", "4") for a in alleles):
                fields.setdefault(row["PTID"], {})["apoe4"] = float(alleles.count("4"))
    out = {}
    for subject, when in t1.items():
        s = fields.get(subject, {})
        if all(k in s for k in ("male", "dob", "education", "apoe4")):
            out[subject] = np.array([(when - s["dob"]).days / 365.25, s["male"], s["education"], s["apoe4"]])
    return out


def standardize(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(0)) / (x.std(0) + 1e-12)


def anatomy(values, ids_train, ids_held, rows_train, rows_held):
    """Z on the kept training and held-out rows: icv as measured, and the five structures residualized on icv by a
    line fitted on the kept training subjects (stage 105's main targets)."""
    cols = [A.ANCHORS.index(c) for c in COLUMNS]
    raw_train = np.stack([values[ids_train[i]][cols] for i in rows_train])
    raw_held = np.stack([values[ids_held[i]][cols] for i in rows_held])

    def design(raw):
        return np.column_stack([np.ones(len(raw)), raw[:, 0]])

    coef = np.linalg.lstsq(design(raw_train), raw_train[:, 1:], rcond=None)[0]
    return [np.column_stack([raw[:, 0], raw[:, 1:] - design(raw) @ coef]) for raw in (raw_train, raw_held)]


def own_parts(z, w, seed=0):
    """Each structure's residual on icv, the other four and W (standardized over these subjects): RBF kernel ridge,
    penalty and width by 3-fold CV, cross-fitted in FOLDS folds. Returns the residuals and each one's share of its
    structure's variance."""
    zs, ws = standardize(z), standardize(w)
    out = np.empty((len(z), len(STRUCTURES)))
    for j in range(len(STRUCTURES)):
        target = zs[:, 1 + j]
        others = np.column_stack([np.delete(zs, 1 + j, axis=1), ws])
        for fit, held in KFold(FOLDS, shuffle=True, random_state=seed).split(others):
            model = GridSearchCV(KernelRidge(kernel="rbf"), KGRID, cv=3).fit(others[fit], target[fit])
            out[held, j] = target[held] - model.predict(others[held])
    return out, (out.var(0) / zs[:, 1:].var(0)).tolist()


def score_of(x, signs):
    s = standardize(x) @ signs
    return (s - s.mean()) / s.std()


def scores(task, seed, z, u, w):
    """The image score (G: seeded signs over Z; O:j: U_j) and the covariate score (seeded signs over W). The signs
    depend on the seed alone, so every task and subset of a seed shares the covariate score's."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    z_signs = rng.choice((-1.0, 1.0), size=z.shape[1])
    w_signs = rng.choice((-1.0, 1.0), size=w.shape[1])
    image = score_of(z, z_signs) if task == "G" else standardize(u[:, STRUCTURES.index(task[2:])])
    return image, score_of(w, w_signs)


def simulate(image, cov, seed):
    """simulate_tabular's effect task on given scores: propensity OVERLAP + (1 - 2 OVERLAP) logistic(CONFOUNDING x
    (image + cov)), outcome that index plus EFFECT x treatment plus unit noise. The true effect is EFFECT for every
    subject. Returns treatment and outcome."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 112]))
    index = CONFOUNDING * (image + cov)
    propensity = OVERLAP + (1 - 2 * OVERLAP) / (1 + np.exp(-np.clip(index, -700, 700)))
    treatment = (rng.random(len(index)) < propensity).astype(int)
    return treatment, index + EFFECT * treatment + rng.standard_normal(len(index))


def job(task_key):
    subset, task, seed = task_key
    d = STATE[subset]
    image, cov = scores(task, seed, d["z"], d["u"], d["w"])
    treatment, outcome = simulate(image, cov, seed)
    folds = make_folds(treatment, FOLDS, seed)
    out = {}
    for learner in LEARNERS[subset]:
        for label, block in d["sets"].items():
            x = d["w"] if block is None else np.column_stack([d["w"], block])
            e = estimate_ate(treatment, outcome, x, folds, learner=learner, seed=seed, tabular_width=d["w"].shape[1])
            out[f"{learner}|{label}"] = (float(e["ate"]), float(e["ci_low"]), float(e["ci_high"]))
    return subset, task, seed, int(treatment.sum()), out


def adjustment_sets(reps, rows_train, rows_held, subset, z):
    """label -> block (None for W alone): the anchors, and per pick and view its code, untrained twin and method
    chart; the image summary per view when there is one. The anchors are standardized: estimate_ate gives an image
    block one common scale, and the raw anchors' units differ by orders of magnitude (112b's fix)."""
    sets = {"W": None, "anchors": standardize(z)}

    def rows(train, held, v):
        block = held[v][rows_held] if subset == "heldout" else np.concatenate([train[v][rows_train], held[v][rows_held]])
        return block.astype(np.float64)

    for units, (pick, k) in sorted(A.PICKS.items()):
        for kind, label in zip(KINDS, (pick, pick + A.UNTRAINED, A.chart_label(pick, k + 1))):
            if label in reps:
                _, _, _, train, held = reps[label]
                for v, view in enumerate(A.VIEWS):
                    sets[f"{units}/{kind}/{view}"] = rows(train, held, v)
    if "image" in reps:
        _, _, _, train, held = reps["image"]
        for v, view in enumerate(A.VIEWS):
            sets[f"image/{view}"] = rows(train, held, v)
    return sets


def score(out, anchor_csv, adnimerge, codes, floors, chart_dirs, bank, manifest=None, seeds=SEEDS, jobs=8,
          tables=None):
    values, near, identity = A.load_anchors(anchor_csv, manifest=manifest)
    cov = covariates(adnimerge, anchor_csv) if tables is None else covariates_tables(*tables, anchor_csv)
    reps, (ids_train, ids_held) = A.representations(codes, floors, chart_dirs, bank)
    cols = [A.ANCHORS.index(c) for c in COLUMNS]

    def keep(s):
        return s in near and s in values and s in cov and np.isfinite(values[s][cols]).all()

    rows_train = np.array([i for i, s in enumerate(ids_train) if keep(s)], dtype=int)
    rows_held = np.array([i for i, s in enumerate(ids_held) if keep(s)], dtype=int)
    z_train, z_held = anatomy(values, ids_train, ids_held, rows_train, rows_held)
    w_train = np.stack([cov[ids_train[i]] for i in rows_train])
    w_held = np.stack([cov[ids_held[i]] for i in rows_held])
    report = {
        "settings": {"seeds": seeds, "folds": FOLDS, "effect": EFFECT, "confounding": CONFOUNDING, "overlap": OVERLAP,
                     "columns": list(COLUMNS), "covariates": list(COVARIATES), "tasks": list(TASKS),
                     "learners": LEARNERS, "picks": {str(u): list(p) for u, p in A.PICKS.items()}},
        "identity": identity,
        "subjects": {"near": len(near), "with covariates": len(cov), "train": len(rows_train),
                     "heldout": len(rows_held)},
        "describe": {},
        "effects": {},
    }
    for subset in SUBSETS:
        z = z_held if subset == "heldout" else np.concatenate([z_train, z_held])
        w = w_held if subset == "heldout" else np.concatenate([w_train, w_held])
        u, own_share = own_parts(z, w)
        sets = adjustment_sets(reps, rows_train, rows_held, subset, z)
        STATE[subset] = {"z": z, "w": w, "u": u, "sets": sets}
        report["describe"][subset] = {
            "n": len(z),
            "own share of each structure": dict(zip(STRUCTURES, own_share)),
            "covariates": {c: {"mean": float(m), "sd": float(s)} for c, m, s in zip(COVARIATES, w.mean(0), w.std(0))},
            "sets": {k: (0 if b is None else int(b.shape[1])) for k, b in sets.items()},
        }
        print(f"{subset}: {len(z)} subjects, {len(sets)} adjustment sets; own shares "
              + " ".join(f"{s} {x:.2f}" for s, x in zip(STRUCTURES, own_share)), flush=True)
    todo = [(subset, task, seed) for subset in SUBSETS for task in TASKS for seed in range(seeds)]
    raw = {}
    with mp.get_context("fork").Pool(jobs) as pool:
        for i, (subset, task, seed, treated, est) in enumerate(pool.imap_unordered(job, todo), 1):
            for key, value in est.items():
                raw.setdefault(subset, {}).setdefault(task, {}).setdefault(key, []).append((seed, treated, *value))
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} tasks estimated", flush=True)
    for subset, tasks in raw.items():
        for task, cells in tasks.items():
            for key, rows in cells.items():
                rows = sorted(rows)
                err = np.array([r[2] - EFFECT for r in rows])
                covers = [r[3] <= EFFECT <= r[4] for r in rows]
                learner, label = key.split("|", 1)
                report["effects"].setdefault(subset, {}).setdefault(learner, {}).setdefault(task, {})[label] = {
                    "bias": float(err.mean()), "sd": float(err.std(ddof=1)) if len(err) > 1 else 0.0,
                    "mean_abs": float(np.abs(err).mean()), "coverage": float(np.mean(covers)), "seeds": len(err),
                    "treated": float(np.mean([r[1] for r in rows])),
                }
    for subset in report["effects"]:
        for learner in report["effects"][subset]:
            for task, cells in report["effects"][subset][learner].items():
                ref = cells["W"]["bias"]
                for cell in cells.values():
                    cell["removed"] = float(1 - cell["bias"] / ref) if abs(ref) > 1e-12 else None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


# --- the rules (from the aggregates) -------------------------------------------------------------------------------


def verdict(passes, cells, works, fails):
    return "works" if passes >= works * cells else "fails" if passes <= fails * cells else "unresolved"


def rules(report, subset="heldout", learner="rbf"):
    effects = report["effects"][subset][learner]
    calibrated = [t for t in TASKS if t in effects and (effects[t]["anchors"]["removed"] or 0) >= ORACLE]
    out = {"calibrated": calibrated, "uncalibrated": [t for t in TASKS if t in effects and t not in calibrated]}

    def share(task, units, kind, view):
        cell = effects[task].get(f"{units}/{kind}/{view}")
        return None if cell is None else cell["removed"]

    cells = []
    if "G" in calibrated:
        for units in RULED:
            for view in A.VIEWS:
                code, twin = share("G", units, "code", view), share("G", units, "twin", view)
                cells.append((units, view, code - twin))
        passes = sum(d >= GAIN for *_, d in cells)
        out["E1"] = {"passes": passes, "cells": len(cells), "gains": cells,
                     "verdict": "works" if passes == len(cells) else "fails" if passes <= len(cells) // 2 else
                     "unresolved"}
    else:
        out["E1"] = {"verdict": "unreadable: task G is not calibrated (a design failure)"}
    cells = []
    for task in calibrated:
        if task == "G":
            continue
        for units in RULED:
            for view in A.VIEWS:
                cells.append((task[2:], units, view, share(task, units, "code", view) - share(task, units, "twin", view)))
    passes = sum(d >= GAIN for *_, d in cells)
    out["E2"] = {"passes": passes, "cells": len(cells), "gains": cells,
                 "verdict": verdict(passes, len(cells), E2_WORKS, E2_FAILS) if cells else "unreadable"}
    cells = []
    for task in calibrated:
        for units in RULED:
            for view in A.VIEWS:
                chart, code = share(task, units, "chart", view), share(task, units, "code", view)
                cells.append((task, units, view, chart - code))
    worst = min((d for *_, d in cells), default=None)
    out["E3"] = {"cells": len(cells), "worst": worst, "within": sum(d >= -WITHIN for *_, d in cells),
                 "beyond": sum(d < -BEYOND for *_, d in cells), "changes": cells,
                 "verdict": "unreadable" if worst is None else "works" if worst >= -WITHIN else "fails"
                 if worst < -BEYOND else "unresolved"}
    return out


def read(path):
    report = json.loads(Path(path).read_text())
    s = report["subjects"]
    print(f"== Stage 112: simulated confounding through ADNI's anatomy ({report['settings']['seeds']} seeds; true effect "
          f"{EFFECT:g}); main: {s['heldout']} held-out subjects ({s['train']} training subjects described)")
    for subset in SUBSETS:
        d = report["describe"][subset]
        print(f"   {subset}: {d['n']} subjects; each structure's own share of its variance "
              + " ".join(f"{k} {v:.2f}" for k, v in d["own share of each structure"].items()))
    for subset, learners in report["effects"].items():
        for learner, tasks in learners.items():
            print(f"\n-- {subset}, learner {learner}: share of confounding removed (bias in brackets; W alone is the "
                  f"reference, its bias shown)")
            labels = [k for k in next(iter(tasks.values())) if k != "W"]
            print("   " + f"{'set':24s}" + "".join(f"{t:>14s}" for t in TASKS))
            print("   " + f"{'W alone (bias)':24s}" + "".join(f"{tasks[t]['W']['bias']:14.3f}" for t in TASKS))
            for label in labels:
                print("   " + f"{label:24s}" + "".join(
                    f"{tasks[t][label]['removed']:8.2f} ({tasks[t][label]['bias']:+.2f})" if label in tasks[t] else
                    f"{'':14s}" for t in TASKS))
            print("   coverage of the 95% interval, anchors: " + " ".join(
                f"{t} {tasks[t]['anchors']['coverage']:.2f}" for t in TASKS))
    r = rules(report)
    print(f"\ncalibration (the anchors remove at least {ORACLE:.2f}): calibrated {', '.join(r['calibrated']) or 'none'}"
          + (f"; left out {', '.join(r['uncalibrated'])}" if r["uncalibrated"] else ""))
    e1 = r["E1"]
    if "gains" in e1:
        print(f"E1, the code adjusts for anatomy (G; code minus twin >= {GAIN:.2f}): {e1['passes']} of {e1['cells']}: "
              f"{e1['verdict']} | " + " ".join(f"{u}/{v} {g:+.2f}" for u, v, g in e1["gains"]))
    else:
        print(f"E1: {e1['verdict']}")
    e2 = r["E2"]
    print(f"E2, it adjusts for single structures (O; code minus twin >= {GAIN:.2f}): {e2['passes']} of {e2['cells']}: "
          f"{e2['verdict']}")
    for task in (t for t in TASKS if t != "G"):
        row = [(u, v, g) for s, u, v, g in e2["gains"] if s == task[2:]]
        if row:
            print(f"   {task[2:]:12s} " + " ".join(f"{u}/{v} {g:+.2f}" for u, v, g in row))
    e3 = r["E3"]
    print(f"E3, the chart keeps it (chart minus parent; works if none below -{WITHIN:.2f}, fails if any below "
          f"-{BEYOND:.2f}): worst {e3['worst']:+.3f} over {e3['cells']} cells: {e3['verdict']}" if e3["worst"] is not None
          else f"E3: {e3['verdict']}")
    print("   " + " ".join(f"{t}:{u}/{v} {d:+.2f}" for t, u, v, d in sorted(e3["changes"], key=lambda c: c[3])[:6]))


# --- a check of the code on toy data in ADNI's layout --------------------------------------------------------------


def smoke(seeds=4, jobs=4):
    """Toy subjects: an anatomy latent drives the anchors (partly through age, sex and APOE4); the parent code holds
    the anatomy, its chart holds most of it, the twin holds head size alone. No ADNI data."""
    rng = np.random.default_rng(5)
    tmp = Path(tempfile.mkdtemp(prefix="s112_smoke_"))
    n = {"train": 500, "val": 120, "test": 120}
    ids, codes, floor, rows, merge = {}, {}, {}, [], []
    start = 0
    for split, k in n.items():
        ids[split] = [f"{(start + i) % 9:03d}_S_{start + i:04d}" for i in range(k)]
        start += k
        age = rng.normal(73, 7, k)
        male = rng.integers(0, 2, k)
        apoe = rng.choice([0, 1, 2], k, p=[0.54, 0.36, 0.10])
        educ = rng.normal(16, 3, k)
        icv = 0.8 * male + rng.normal(size=k)
        own = rng.normal(size=(k, 5))
        brain = 0.6 * icv - 0.04 * (age - 73) + own[:, 0]
        ventricle = 0.4 * icv + 0.05 * (age - 73) - 0.3 * brain + own[:, 1]
        hippocampus = 0.3 * icv - 0.05 * (age - 73) - 0.4 * apoe + 0.5 * brain + own[:, 2]
        thickness = -0.03 * (age - 73) + 0.3 * hippocampus + own[:, 3]
        wmh = 0.04 * (age - 73) + 0.3 * ventricle + own[:, 4]
        asym = rng.normal(size=k)
        anchors = np.column_stack([icv, brain, ventricle, hippocampus, thickness, wmh, asym])
        latent = np.column_stack([icv, brain, ventricle, hippocampus, thickness, wmh, rng.normal(size=(k, 6))])
        mix = np.random.default_rng(9).normal(size=(12, 12))
        codes[split] = np.stack([np.tanh(latent @ mix / 3) + 0.05 * rng.normal(size=(k, 12)) for _ in range(2)])
        floor[split] = np.stack([np.column_stack([icv + rng.normal(size=k), rng.normal(size=(k, 11))])
                                 for _ in range(2)])
        for s, a, ag, m, e, ap in zip(ids[split], anchors, age, male, educ, apoe):
            rows.append({"subject": s, "t1_date": "2010-06-01", "pair_gap_days": 5,
                         **{t: repr(float(v)) for t, v in zip(A.ANCHORS, a)}})
            merge.append({"PTID": s, "VISCODE": "bl", "EXAMDATE": "2009-06-01", "AGE": f"{ag - 1:.1f}",
                          "PTGENDER": "Male" if m else "Female", "PTEDUCAT": f"{e:.0f}", "APOE4": str(int(ap))})
    merge[3]["APOE4"] = ""  # a subject without APOE4 is left out
    with open(tmp / "anchors.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "t1_date", "pair_gap_days", *A.ANCHORS])
        writer.writeheader()
        writer.writerows(rows)
    with open(tmp / "adnimerge.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(merge[0]))
        writer.writeheader()
        writer.writerows(merge)
    for name, c in (("toy16", codes), ("toy16_floor", floor), ("toy20", codes), ("toy20_floor", floor)):
        arrays = {f"code_{sp}": c[sp].astype(np.float32) for sp in A.SPLITS}
        arrays.update({f"ids_{sp}": np.asarray(ids[sp]) for sp in A.SPLITS})
        np.savez(tmp / f"{name}.npz", **arrays, meta=json.dumps({}))
    (tmp / "charts").mkdir()
    held = np.concatenate([codes["val"], codes["test"]], axis=1)
    for pick, k in (("toy16", 7), ("toy20", 9)):
        np.savez(tmp / "charts" / f"{pick}_u{k + 1}.npz", code_train=codes["train"][:, :, : k + 1],
                 code_heldout=held[:, :, : k + 1], meta=json.dumps({"parent": pick, "units": k + 1}))
    A.PICKS = {16: ("toy16", 7), 20: ("toy20", 9)}
    score(tmp / "score.json", tmp / "anchors.csv", tmp / "adnimerge.csv",
          {"toy16": tmp / "toy16.npz", "toy20": tmp / "toy20.npz"},
          {"toy16": tmp / "toy16_floor.npz", "toy20": tmp / "toy20_floor.npz"}, [tmp / "charts"], None,
          seeds=seeds, jobs=jobs)
    read(tmp / "score.json")
    print("smoke folder", tmp)


def named(pairs):
    out = {}
    for item in pairs or ():
        label, path = item.split("=", 1)
        out[label] = Path(path)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--anchors", type=Path, required=True)
    s.add_argument("--adnimerge", type=Path, help="covariates from ADNIMERGE's baseline rows (stage 112)")
    s.add_argument("--tables", nargs=2, type=Path, metavar=("DEMOGRAPHICS", "APOE"),
                   help="covariates from ADNI's demographics and APOE genotype tables instead (stage 112b)")
    s.add_argument("--codes", nargs="+", required=True)
    s.add_argument("--floors", nargs="+", required=True)
    s.add_argument("--charts", nargs="+", type=Path, default=[])
    s.add_argument("--bank", type=Path)
    s.add_argument("--manifest", type=Path)
    s.add_argument("--seeds", type=int, default=SEEDS)
    s.add_argument("--jobs", type=int, default=8)
    r = sub.add_parser("read")
    r.add_argument("score", type=Path)
    k = sub.add_parser("smoke")
    k.add_argument("--seeds", type=int, default=4)
    k.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.cmd == "score":
        if (a.adnimerge is None) == (a.tables is None):
            p.error("give exactly one of --adnimerge and --tables")
        score(a.out, a.anchors, a.adnimerge, named(a.codes), named(a.floors), a.charts, a.bank, a.manifest, a.seeds,
              a.jobs, a.tables)
    elif a.cmd == "read":
        read(a.score)
    else:
        smoke(a.seeds, a.jobs)


if __name__ == "__main__":
    sys.exit(main())
