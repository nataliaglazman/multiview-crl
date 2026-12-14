"""Stage 174 (rules in causal/stage174/NOTES.md, written 10 Dec about 17:05, before this code ran and before any result):
diagnosis and MCI conversion classified from each code (AUC), contrastive against autoencoder at 3, 2 and 1 mm.

    python diagnosis.py score OUT.json --exports DIR --exports1 DIR --ae-dir157 DIR --ae64 NPZ --ae64s1 NPZ
        --ae64s2 NPZ --bank3 DIR --bank2 DIR --anchors CSV --manifest CSV --demographics CSV --apoe CSV --plasma CSV
        --mmse CSV --tables DIR                                                                   # cluster, CPU
    python diagnosis.py rules SCORE.json [--summary TXT]                                          # PC

Everything written is an aggregate over subjects. Run from the repo root with
PYTHONPATH=<stage174>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import code_to_code as T

VIEWS = ("T1", "FLAIR")
SEEDS = (42, 1, 2)
C3 = "adni_codebatch_predict1_c20_20k"
C2 = "adni_n4_96_codebatch_predict1_c20_20k_j3"
C1 = "adni_n4_192_codebatch_predict1_c20_20k_j6"
TASKS = ("cn_ad", "cn_mci", "mci_ad", "conversion")
YEARS = 3.0
MIN_CLASS = 40
OUTER, SEED, BOOT = 5, 174, 1000
BETTER, LEVEL, LEVEL_INTERVAL = 0.03, 0.01, 0.03  # rule X


# --- labels -------------------------------------------------------------------------------------------------------


def task_labels(values, prognosis, ids):
    """task -> {subject: 0 or 1}. Diagnosis at the scan from added_value.clinical (0 CN, 1 MCI, 2 AD); conversion: an
    MCI subject converts if dementia comes within YEARS, and is stable if followed YEARS without it."""
    out = {t: {} for t in TASKS}
    for s in ids:
        dx = values.get(s, {}).get("diagnosis")
        if dx is not None:
            for task, (neg, pos) in (("cn_ad", (0.0, 2.0)), ("cn_mci", (0.0, 1.0)), ("mci_ad", (1.0, 2.0))):
                if dx in (neg, pos):
                    out[task][s] = int(dx == pos)
        p = prognosis.get(s)
        if p and p.get("mci") == 1.0 and "time" in p:
            if p["event"] == 1.0 and p["time"] <= YEARS:
                out["conversion"][s] = 1
            elif p["time"] >= YEARS or (p["event"] == 1.0 and p["time"] > YEARS):
                out["conversion"][s] = 0
    return out


# --- the classifier -----------------------------------------------------------------------------------------------


def auc(y, score):
    """Mann-Whitney AUC (ties count half)."""
    from scipy.stats import rankdata

    r = rankdata(score)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_auc(y, score, idx):
    out = np.empty(len(idx))
    for b, i in enumerate(idx):
        yy = y[i]
        out[b] = auc(yy, score[i]) if 0 < yy.sum() < len(yy) else np.nan
    return out


def cross_scores(x, y, seed=SEED):
    """Out-of-fold decision scores of an L2 logistic regression on standardized x, its penalty chosen by inner 5-fold
    CV on AUC, over OUTER stratified folds."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold

    score = np.zeros(len(y))
    for fit, held in StratifiedKFold(OUTER, shuffle=True, random_state=seed).split(x, y):
        mean, sd = x[fit].mean(0), x[fit].std(0) + 1e-12
        model = LogisticRegressionCV(Cs=10, cv=5, scoring="roc_auc", max_iter=5000)
        model.fit((x[fit] - mean) / sd, y[fit])
        score[held] = model.decision_function((x[held] - mean) / sd)
    return score


def balanced_accuracy(y, score):
    pred = (score > 0).astype(int)
    return float(np.mean([(pred[y == c] == c).mean() for c in (0, 1)]))


def classify(features, labels, ids):
    """Per task and representation: AUC (with resamples, the same for every representation) and balanced accuracy;
    features: name -> (subjects, matrix) or name -> {view: matrix} with rows in ids order."""
    at = {s: i for i, s in enumerate(ids)}
    out, boots = {}, {}
    for task in TASKS:
        lab = labels[task]
        subjects = [s for s in ids if s in lab]
        y_all = np.array([lab[s] for s in subjects])
        if min(y_all.sum(), len(y_all) - y_all.sum()) < MIN_CLASS:
            out[task] = {"n": len(subjects), "positives": int(y_all.sum()), "read": False}
            continue
        idx = np.random.default_rng(SEED).integers(0, len(subjects), size=(BOOT, len(subjects)))
        out[task] = {"n": len(subjects), "positives": int(y_all.sum()), "read": True, "auc": {}, "balanced_accuracy": {}}
        for name, (rows_of, x) in features.items():
            keep = [i for i, s in enumerate(subjects) if s in rows_of]
            if len(keep) < len(subjects):  # references with missing subjects: read on their own subjects, no pairing
                sub = [subjects[i] for i in keep]
                yy = np.array([lab[s] for s in sub])
                if min(yy.sum(), len(yy) - yy.sum()) < MIN_CLASS:
                    continue
                sc = cross_scores(x[[rows_of[s] for s in sub]], yy)
                out[task]["auc"][name] = auc(yy, sc)
                out[task]["balanced_accuracy"][name] = balanced_accuracy(yy, sc)
                continue
            sc = cross_scores(x[[rows_of[s] for s in subjects]], y_all)
            out[task]["auc"][name] = auc(y_all, sc)
            out[task]["balanced_accuracy"][name] = balanced_accuracy(y_all, sc)
            boots[(task, name)] = boot_auc(y_all, sc, idx)
        print(f"{task}: {len(subjects)} subjects, {int(y_all.sum())} positive; read {len(out[task]['auc'])} "
              f"representations", flush=True)
    return out, boots


def summary(point, samples):
    samples = samples[np.isfinite(samples)]
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def deltas(out, boots, sides):
    res = {}
    for task, block in out.items():
        if not block.get("read"):
            continue
        res[task] = {}
        for side, (c_names, a_names) in sides.items():
            have_c = [c for c in c_names if (task, c) in boots]
            have_a = [a for a in a_names if (task, a) in boots]
            if not have_c or not have_a:
                continue
            c = float(np.median([block["auc"][x] for x in have_c]))
            a = float(np.median([block["auc"][x] for x in have_a]))
            cb = np.median([boots[(task, x)] for x in have_c], axis=0)
            ab = np.median([boots[(task, x)] for x in have_a], axis=0)
            res[task][side] = {"contrastive": c, "autoencoder": a, "delta": summary(c - a, cb - ab),
                               "seeds": {"contrastive": have_c, "autoencoder": have_a}}
    return res


# --- score (cluster) -----------------------------------------------------------------------------------------------


def representations(a):
    codes = {f"c3_s{s}": f"{a.exports}/{C3}_s{s}.npz" for s in SEEDS}
    codes.update({f"c2_s{s}": f"{a.exports}/{C2}_s{s}.npz" for s in SEEDS})
    codes.update({"ae3_s42": a.ae64, "ae3_s1": a.ae64s1, "ae3_s2": a.ae64s2})
    codes.update({f"ae2_s{s}": f"{a.ae_dir157}/ae96_u20_s{s}/trained.npz" for s in SEEDS})
    one_mm = [s for s in SEEDS if Path(f"{a.exports1}/{C1}_s{s}.npz").exists()]
    codes.update({f"c1_s{s}": f"{a.exports1}/{C1}_s{s}.npz" for s in one_mm})
    codes.update({f"ae1_s{s}": f"{a.ae_dir157}/ae192_u20_s{s}/trained.npz" for s in SEEDS})
    reps, ids = A.representations(codes, {}, [], a.bank3)
    reps["image3"] = reps.pop("image")
    s = A.image_scores(a.bank2)
    held = np.concatenate([s["ids_val"], s["ids_test"]])
    if not (np.array_equal(s["ids_train"], ids[0]) and np.array_equal(held, ids[1])):
        raise SystemExit("the 2 mm bank's subjects differ from the codes'")
    reps["image2"] = ("image", s["train"].shape[2], None, s["train"], np.concatenate([s["val"], s["test"]], axis=1))
    reps = T.with_reduced(dict(reps), [f"c3_s{s}" for s in SEEDS], k=14)
    return reps, ids, one_mm


def stacked(rep):
    return np.concatenate([np.asarray(rep[3], dtype=np.float64), np.asarray(rep[4], dtype=np.float64)], axis=1)


def sides_of(one_mm):
    return {"3mm": ([f"c3_s{s}@pc14" for s in SEEDS], [f"ae3_s{s}" for s in SEEDS]),
            "2mm": ([f"c2_s{s}" for s in SEEDS], [f"ae2_s{s}" for s in SEEDS]),
            "1mm": ([f"c1_s{s}" for s in one_mm], [f"ae1_s{s}" for s in SEEDS])}


def score(out, a):
    import added_value as V
    import biomarker_graph as G
    import leftover_tests as L

    reps, ids, one_mm = representations(a)
    all_ids = [str(s) for s in np.concatenate(ids)]
    at = {s: i for i, s in enumerate(all_ids)}
    values, _ = V.clinical(a.anchors, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
    prognosis = L.prognosis_data(a.tables, G.main_subjects(a.anchors, a.manifest))
    labels = task_labels(values, prognosis, all_ids)
    sides = sides_of(one_mm)
    features = {}
    for names in sides.values():
        for name in names[0] + names[1]:
            x = stacked(reps[name])  # (2 views, subjects, units)
            features[name] = (at, np.concatenate([x[0], x[1]], axis=1))
            for v, view in enumerate(VIEWS):
                features[f"{name}|{view}"] = (at, x[v])
    for name in ("image3", "image2"):
        x = stacked(reps[name])
        features[name] = (at, np.concatenate([x[0], x[1]], axis=1))
    anchors, _, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    fs = {s: v for s, v in anchors.items() if s in at and np.isfinite(v).all()}
    features["freesurfer_anchors"] = ({s: i for i, s in enumerate(fs)}, np.array(list(fs.values())))
    agesex = {s: [values[s]["age"], values[s]["male"]] for s in all_ids if "age" in values.get(s, {}) and "male" in values[s]}
    features["age_sex"] = ({s: i for i, s in enumerate(agesex)}, np.array(list(agesex.values()), dtype=np.float64))
    result, boots = classify(features, labels, all_ids)
    view_sides = {f"{res}|{view}": ([f"{c}|{view}" for c in cs], [f"{x}|{view}" for x in aes])
                  for res, (cs, aes) in sides.items() for view in VIEWS}
    report = {"one_mm_seeds": one_mm, "tasks": result, "X": deltas(result, boots, sides),
              "X_views": deltas(result, boots, view_sides),
              "counts": {t: {"n": len(labels[t]), "positives": int(sum(labels[t].values()))} for t in TASKS}}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdict(d):
    if d["point"] >= BETTER and d["lo"] > 0:
        return "contrastive classifies better"
    if d["point"] <= -BETTER and d["hi"] < 0:
        return "autoencoder classifies better"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "level"
    return "unresolved"


def verdict_x(x):
    vs = [verdict(cell["delta"]) for task in x.values() for cell in task.values()]
    if not vs:
        return "not read"
    if "contrastive classifies better" in vs and "autoencoder classifies better" not in vs:
        return "the contrastive code classifies better"
    if "autoencoder classifies better" in vs and "contrastive classifies better" not in vs:
        return "the autoencoder classifies better"
    if all(v == "level" for v in vs):
        return "level"
    return "mixed or unresolved"


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def rules(path, summary_path=None):
    rep = json.loads(Path(path).read_text())
    x = rep["X"]
    lines = ["== Stage 174: diagnosis and MCI conversion classified from each code (AUC, cross-fitted logistic "
             "regression, both views side by side)",
             "   counts: " + "; ".join(f"{t} {c['n']} ({c['positives']} positive)" for t, c in rep["counts"].items()),
             f"   1 mm contrastive seeds: {rep['one_mm_seeds']} ({'provisional' if len(rep['one_mm_seeds']) < 3 else 'all three'})",
             f"   X: {verdict_x(x)}"]
    v = {"X": verdict_x(x)}
    for task in TASKS:
        block = rep["tasks"][task]
        if not block.get("read"):
            lines.append(f"     {task}: not read ({block['n']} subjects, {block['positives']} positive)")
            continue
        for res, cell in x.get(task, {}).items():
            vd = verdict(cell["delta"])
            v[f"{task}_{res}"] = vd
            lines.append(f"     {task:<10} {res}: contrastive {cell['contrastive']:.3f} vs autoencoder "
                         f"{cell['autoencoder']:.3f}, ΔAUC {fmt(cell['delta'])} -> {vd}")
        refs = {k: block["auc"][k] for k in ("freesurfer_anchors", "age_sex", "image3", "image2") if k in block["auc"]}
        lines.append("       references: " + ", ".join(f"{k} {a:.3f}" for k, a in refs.items()))
        views = rep["X_views"].get(task, {})
        lines.append("       each view alone (contrastive vs autoencoder): " + "; ".join(
            f"{k} {c['contrastive']:.3f} vs {c['autoencoder']:.3f}" for k, c in views.items()))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    for name in ("exports", "exports1", "ae_dir157", "ae64", "ae64s1", "ae64s2", "bank3", "bank2", "anchors",
                 "manifest", "demographics", "apoe", "plasma", "mmse", "tables"):
        s.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.summary)


if __name__ == "__main__":
    main()
