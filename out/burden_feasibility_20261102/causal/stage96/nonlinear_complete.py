"""Stage 96 (rules in HANDOFF.md section 6, written before any result). No training.

A: the hold rule's two measures, the own-parts spectrum's last value and the ventricle-burden plane's worst direction,
read by its ridge readout (own_directions.explained) and by kernel ridge (RBF kernel; penalty and width chosen by 3-fold
CV inside each training fold), 5-fold on the 1,000 test subjects. B: stage 95's discovery with the non-linear decoder.

    python causal/stage96/nonlinear_complete.py check NEW.json OLD.json        # re-charts repeat their stage
    python causal/stage96/nonlinear_complete.py measure OUT.json --refs BUNDLE... --codes LABEL=PATH...
    python causal/stage96/nonlinear_complete.py summary A.json LINEAR_DECODER.json RBF_DECODER.json

PATH is a saved chart (chart_check.py --save: code_test, zc_test) or a bundle (causal_bundle.py: emb_view1/2, z_own). A
chart's own parts come from the reference bundle whose test subjects match its rows. Labels name their group by prefix:
cm (main-bank charts at |C| = 7), cq87 and cq92 (quarter-bank charts at |C| = 8), th and tf (8-unit codes trained
directly that hold and fail), c6 (6-unit quarter-bank charts), cpm and cpq (charts at |C| + 1), cm4 (the failing
parent's 7-unit chart).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, cross_val_predict

D = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(D))
import own_directions as O  # noqa: E402

COLUMNS = [0, 1, 2, 5, 6, 7, 8]  # bank.CAUSAL_FACTORS' keys: the chart file's zc_test columns that bundles keep
PAIR = [1, 2]  # ventricle and burden, in content_factor_names' order
GRID = {"alpha": [1e-3, 1e-2, 1e-1, 1.0], "gamma": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}
HOLD = 0.40
VIEWS = ("T1", "FLAIR")


def spectrum(targets, predicted):
    """R2 along the principal directions of the targets' space, best first (own_directions.explained's measure)."""
    whiten = np.linalg.inv(np.linalg.cholesky(np.atleast_2d(np.cov(targets.T))))
    residual = np.atleast_2d(np.cov((targets - predicted).T))
    return 1 - np.linalg.eigvalsh(whiten @ residual @ whiten.T)


def readouts(code, own):
    code, own = O.standardized(code), O.standardized(own)
    predicted = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3), code, own, cv=O.FOLDS)
    return {
        "linear": [float(O.explained(code, own)[0][-1]), float(O.explained(code, own[:, PAIR])[0][-1])],
        "kernel": [float(spectrum(own, predicted)[-1]), float(spectrum(own[:, PAIR], predicted[:, PAIR])[-1])],
    }


def load(path, refs):
    d = np.load(path, allow_pickle=True)
    if "code_test" in d.files:
        zc = d["zc_test"][:, COLUMNS]
        for ref in refs:
            if ref["z_content"].shape == zc.shape and np.allclose(ref["z_content"], zc, atol=1e-5):
                return d["code_test"][0], d["code_test"][1], ref["z_own"]
        raise ValueError(f"{path}: no reference bundle describes its test subjects")
    return d["emb_view1"], d["emb_view2"], d["z_own"]


def measure(out, refs, codes):
    refs = [np.load(r, allow_pickle=True) for r in refs]
    report = {}
    for pair in codes:
        label, path = pair.split("=", 1)
        t1, flair, own = load(path, refs)
        row = {"path": path}
        for key, code in zip(VIEWS, (t1, flair)):
            row[key] = readouts(np.asarray(code, np.float64), np.asarray(own, np.float64))
        for kind in ("linear", "kernel"):
            row[f"holds_{kind}"] = all(min(row[v][kind]) >= HOLD for v in VIEWS)
        report[label] = row
        print(f"{label:16s} linear last {row['T1']['linear'][0]:+.2f}/{row['FLAIR']['linear'][0]:+.2f} pair "
              f"{row['T1']['linear'][1]:+.2f}/{row['FLAIR']['linear'][1]:+.2f} {'holds' if row['holds_linear'] else 'fails'}"
              f" | kernel last {row['T1']['kernel'][0]:+.2f}/{row['FLAIR']['kernel'][0]:+.2f} pair "
              f"{row['T1']['kernel'][1]:+.2f}/{row['FLAIR']['kernel'][1]:+.2f} "
              f"{'holds' if row['holds_kernel'] else 'fails'}", flush=True)
    Path(out).write_text(json.dumps(report, indent=2))


def check(new_path, old_path, tol=0.02):
    new, old = json.loads(Path(new_path).read_text()), json.loads(Path(old_path).read_text())
    by_seed = {label.rsplit("_s", 1)[1]: row for label, row in old.items()}
    ok = True
    for label, row in sorted(new.items()):
        ref = by_seed[label.rsplit("_s", 1)[1]]["chart"]
        mine = row["chart"]
        gap = max(abs(mine["own_r2"][v][f] - ref["own_r2"][v][f]) for v in VIEWS for f in ref["own_r2"][v])
        same = mine["holds"] == ref["holds"] and gap <= tol
        ok &= same
        print(f"{label}: {'holds' if mine['holds'] else 'fails'} (before: {'holds' if ref['holds'] else 'fails'}), "
              f"largest own-part gap {gap:.3f}: {'repeats' if same else 'DIFFERS'}")
    print("check:", "passes" if ok else "FAILS, stop")
    return 0 if ok else 1


def summary(a_json, linear_json, rbf_json):
    a = json.loads(Path(a_json).read_text())

    def group(prefix):
        return {k: v for k, v in a.items() if k.split("_s")[0] == prefix}

    def counts(rows, kind):
        return sum(r[f"holds_{kind}"] for r in rows.values()), len(rows)

    print("A. Holds by each readout (both measures >= .40 in both views): linear / kernel")
    titles = [("cm", "main bank, charts at |C| = 7, parents hold"), ("cq87", "quarter bank, charts at |C| = 8 (stage 87)"),
              ("cq92", "quarter bank, charts at |C| = 8 (stage 92)"), ("th", "trained at 8 units, holders"),
              ("tf", "trained at 8 units, failures"), ("c6", "quarter bank, 6-unit charts (control)"),
              ("cpm", "main bank, charts at |C| + 1 = 8"), ("cpq", "quarter bank, charts at |C| + 1 = 9"),
              ("cm4", "main bank, 7-unit chart of the failing parent s4")]
    for prefix, title in titles:
        rows = group(prefix)
        if not rows:
            continue
        lo = [min(r[v]["linear"][0] for v in VIEWS) for r in rows.values()]
        ko = [min(r[v]["kernel"][0] for v in VIEWS) for r in rows.values()]
        print(f"  {title:50s} {counts(rows, 'linear')[0]:2d} / {counts(rows, 'kernel')[0]:2d} of {len(rows):2d}"
              f"   weaker view's last value: linear {min(lo):+.2f} to {max(lo):+.2f}, kernel {min(ko):+.2f} to {max(ko):+.2f}")
    charts = {**group("cm"), **group("cq87"), **group("cq92")}
    held, n = counts(charts, "kernel")
    a1 = "works" if held >= 16 else "fails" if held <= 12 else "unresolved"
    a2_n = counts(group("tf"), "kernel")[0]
    a3_n = counts(group("c6"), "kernel")[0]
    print(f"\nA1: {held} of {n} charts at |C| hold read non-linearly: {a1}")
    print(f"A2: {a2_n} of {len(group('tf'))} trained failures hold read non-linearly: {'works' if a2_n <= 1 else 'FAILS, A1 not read'}")
    print(f"A3: {a3_n} of {len(group('c6'))} 6-unit charts hold read non-linearly: {'works' if a3_n == 0 else 'FAILS, A1 not read'}")

    lin, rbf = (json.loads(Path(p).read_text())["summary"] for p in (linear_json, rbf_json))
    hold_parents = (42, 2, 3, 5, 36, 37, 38, 39, 40)
    groups = {"P10, 10-unit parents that hold": [f"p10_s{s}" for s in hold_parents],
              "C8, their 8-unit charts": [f"c8_s{s}" for s in hold_parents],
              "M8, trained at 8 units, holders": [f"m8_s{s}" for s in (2, 3, 5, 6, 10, 11, 12, 13)],
              "M8, trained at 8 units, failures": [f"m8_s{s}" for s in (42, 4, 7, 8, 9, 14, 15)]}

    def mean(table, names, view, key):
        return float(np.mean([table[f"{n} / {view}"][key] for n in names]))

    print("\nB. Discovery, means T1 / FLAIR: image-tabular F1 and PC F1, ridge decoder -> rbf decoder")
    for title, names in groups.items():
        cells = [" / ".join(f"{mean(t, names, v, key):.3f}" for v in VIEWS) for key in ("image_tabular_f1", "skeleton_f1")
                 for t in (lin, rbf)]
        print(f"  {title:34s} image-tabular {cells[0]} -> {cells[1]}   PC {cells[2]} -> {cells[3]}")
    gaps = {key: [mean(rbf, groups["M8, trained at 8 units, holders"], v, key)
                  - mean(rbf, groups["C8, their 8-unit charts"], v, key) for v in VIEWS]
            for key in ("image_tabular_f1", "skeleton_f1")}
    if all(abs(g) <= 0.02 for gs in gaps.values() for g in gs):
        b1 = "works"
    elif any(g >= 0.04 for gs in gaps.values() for g in gs):
        b1 = "fails"
    else:
        b1 = "unresolved"
    print(f"B1: holders minus charts, rbf decoder: image-tabular {gaps['image_tabular_f1'][0]:+.3f} / "
          f"{gaps['image_tabular_f1'][1]:+.3f}, PC {gaps['skeleton_f1'][0]:+.3f} / {gaps['skeleton_f1'][1]:+.3f}: {b1}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    c = sub.add_parser("check")
    c.add_argument("new")
    c.add_argument("old")
    m = sub.add_parser("measure")
    m.add_argument("out")
    m.add_argument("--refs", nargs="+", required=True)
    m.add_argument("--codes", nargs="+", required=True)
    s = sub.add_parser("summary")
    s.add_argument("a_json")
    s.add_argument("linear_json")
    s.add_argument("rbf_json")
    a = p.parse_args()
    if a.what == "check":
        sys.exit(check(a.new, a.old))
    if a.what == "measure":
        measure(a.out, a.refs, a.codes)
    else:
        summary(a.a_json, a.linear_json, a.rbf_json)


if __name__ == "__main__":
    main()
