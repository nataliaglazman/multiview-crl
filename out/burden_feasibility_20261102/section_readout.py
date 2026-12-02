"""Stage 91 (rules in HANDOFF section 6, written 30 Nov before this code and any result): where is the quarter bank's
section lost? No training.

For stage 87's fifteen runs (their 1,000 test subjects, the stored gauge, as every verdict), the lesion's section is
read from five sources per view:
  L  the code: 5-fold stratified logistic regression on the standardized code (section_check's readout, seed 0)
  N  the code: an RBF support-vector classifier over the same outer folds (C from 1, 10 and 100 by 3-fold CV inside
     each training fold; gamma "scale")
  P  TailCode's pooled vector after the gauge, the head's input: the better of the two classifiers
  G  the backbone's GAP: the better of the two classifiers
  M  first spatial moments of the trained backbone's map, read by logistic regression: the better of (a) TailCode's
     tail maps at t = 2, both signs, over the interior cells, and (b) the raw map over all cells
     (models.moment_pool.spatial_moments); coordinates in [-1, 1] per axis
Burden's own part is read from each source too (5-fold ridge), so a source that locates the lesion is also checked for
its volume.

    python section_readout.py export OUT_DIR             # GPU: every source of stage 87's runs (detect.json's rows)
    python section_readout.py score OUT.json EXPORT...   # CPU: accuracies and burden's own part
    python section_readout.py report OUT.json            # the check, the three steps, T and the description

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE87 = HERE / "causal" / "stage87"
TAIL_T = 2.0  # the lowest of TailCode's thresholds
SVM_C = (1, 10, 100)
YES, NO = 0.05, 0.02  # a step's gain: yes at .05 or more, no below .02
T_CAP, T_MARGIN = 0.95, 0.03  # the quarter bank's section threshold: min(.95, median best source - .03)
WIDE = "c10_scb"
THREADS = int(os.environ.get("THREADS", 3))


# --- pure pieces (tested) -----------------------------------------------------------------------------------------


def cell_coordinates(keep):
    """(cells, 3) coordinates in [-1, 1] of the kept cells of a flattened cubic map (C order: x, y, z = dims 2, 3, 4)."""
    keep = np.asarray(keep, dtype=bool)
    size = round(len(keep) ** (1 / 3))
    if size**3 != len(keep):
        raise ValueError(f"{len(keep)} cells is not a cube")
    idx = np.unravel_index(np.flatnonzero(keep), (size,) * 3)
    return np.stack(idx, 1).astype(np.float64) / ((size - 1) / 2) - 1


def tail_moments(z, coords, t=TAIL_T):
    """(B, C, cells) z-scores, (cells, 3) coordinates -> (B, 2 * C * 3): per channel, the mean over cells of
    ReLU(z - t) and of ReLU(-z - t), each times every coordinate. Linear in each tail map, so a channel's abnormal
    mass at one place gives mass * place."""
    import torch
    import torch.nn.functional as F

    return torch.cat([(tail @ coords) / z.shape[-1] for tail in (F.relu(z - t), F.relu(-z - t))], 1).flatten(1)


def step(gain):
    return "yes" if gain >= YES else "no" if gain < NO else "unresolved"


def threshold(best_per_code):
    return min(T_CAP, float(np.median(best_per_code)) - T_MARGIN)


def decision(s1, s2, s3, n_mean):
    if s3 == "yes":
        return "the backbone's map holds the section and TailCode's pooling drops it: tail moments get a training test"
    if s3 == "no" and s2 == "yes":
        return "the head or the loss drops the section; tail moments would not help; the lever is the loss (the user's call)"
    if s2 == "no" and s3 == "no" and n_mean >= T_CAP:
        return "the code already determines the section; only the evaluation's probe changes"
    return "none of the written cases: described; the user decides"


# --- readers --------------------------------------------------------------------------------------------------------


def logistic(x, y):
    import section_check

    return section_check.accuracy(x, y)


def svm(x, y):
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    inner = GridSearchCV(
        make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma="scale")),
        {"svc__C": list(SVM_C)},
        cv=StratifiedKFold(3, shuffle=True, random_state=0),
    )
    return float(cross_val_score(inner, x, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean())


def ridge_r2(x, y):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    pred = cross_val_predict(model, x, y, cv=KFold(5, shuffle=True, random_state=0))
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


# --- commands -------------------------------------------------------------------------------------------------------


def export(out_dir):
    import code_audit
    import pool_check
    import torch
    import warm

    from models.moment_pool import spatial_moments

    rows = json.loads((STAGE87 / "detect.json").read_text())["rows"]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = warm.pick_device()
    torch.set_num_threads(THREADS)
    for label, row in sorted(rows.items()):
        out = out_dir / f"{label}.npz"
        if out.exists():
            print("reuse", out.name, flush=True)
            continue
        run = HERE / "runs" / row["run"]
        report, model, pool, residual, step_ = code_audit.load_run(run, device, trained=True)
        a = report["args"]
        bank = warm.Bank(a["bank"], "test", a["t1key"], int(a.get("test_subjects", 1000)), residual)
        feats = warm.features(model, bank, device, pool=pool)
        model.eval(), pool.eval()
        coords = torch.tensor(cell_coordinates(pool.keep.cpu().numpy()), dtype=torch.float32, device=device)
        moments = {"tail_moments": [[], []], "raw_moments": [[], []]}
        with torch.no_grad():
            for start in range(0, len(bank), 32):
                h = model._encode(bank.images(np.arange(start, min(start + 32, len(bank))), device), 2, None)
                for view, part in enumerate(h.chunk(2)):
                    rows_ = part.flatten(2)[:, :, pool.keep]
                    z = (rows_ - pool.mean[view]) / (pool.var[view].sqrt() + 1e-6)
                    moments["tail_moments"][view].append(tail_moments(z, coords).cpu().numpy())
                    moments["raw_moments"][view].append(spatial_moments(part).cpu().numpy())
        arrays = {k: np.stack(feats[k]).astype(np.float32) for k in ("code", "gap", "pooled")}
        arrays.update(
            {k: np.stack([np.concatenate(v[i]) for i in range(2)]).astype(np.float32) for k, v in moments.items()}
        )
        stored = np.load(pool_check.POOL / f"{row['run']}.npz")
        check = {k: float(np.abs(arrays[k] - stored[f"{k}_test"]).max()) for k in ("code", "gap")}
        meta = {
            "label": label,
            "run": row["run"],
            "holds": row["holds"],
            "cell": row["cell"],
            "step": step_,
            "bank": a["bank"],
            "check": check,
        }
        np.savez_compressed(out, **arrays, meta=json.dumps(meta))
        print(
            f"EXPORT {label}: "
            + ", ".join(f"{k} {v.shape[-1]}" for k, v in arrays.items())
            + f"; |code - stage 87's export| {check['code']:.1e}, |GAP - export| {check['gap']:.1e}",
            flush=True,
        )
        del model, pool
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def score(out, paths):
    import section_check

    report = {}
    for path in sorted(paths):
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        labels = section_check.sections_of(np.load(section_check.REPO / meta["bank"] / "test_cells.npy", mmap_mode="r"))
        bundle = np.load(HERE / "causal" / f"{meta['run']}.npz")
        names = json.loads(str(bundle["meta"]))["content_factor_names"]
        burden = bundle["z_own"][:, names.index("burden")].astype(np.float64)
        row = {"meta": meta, "views": []}
        for v in range(2):
            x = {k: d[k][v].astype(np.float64) for k in ("code", "pooled", "gap", "tail_moments", "raw_moments")}
            acc = {
                "L": logistic(x["code"], labels),
                "N": svm(x["code"], labels),
                "P_logistic": logistic(x["pooled"], labels),
                "P_svm": svm(x["pooled"], labels),
                "G_logistic": logistic(x["gap"], labels),
                "G_svm": svm(x["gap"], labels),
                "M_tail": logistic(x["tail_moments"], labels),
                "M_raw": logistic(x["raw_moments"], labels),
                "M_tail_svm": svm(x["tail_moments"], labels),
                "M_raw_svm": svm(x["raw_moments"], labels),
            }
            acc["P"], acc["G"] = max(acc["P_logistic"], acc["P_svm"]), max(acc["G_logistic"], acc["G_svm"])
            acc["M"] = max(acc["M_tail"], acc["M_raw"])
            own = {k: ridge_r2(x[k], burden) for k in x}
            row["views"].append({"accuracy": acc, "burden_own_r2": own})
            print(
                f"{meta['label']} view {v}: "
                + " ".join(f"{k} {acc[k]:.3f}" for k in ("L", "N", "P", "G", "M"))
                + f" (M tail {acc['M_tail']:.3f}, raw {acc['M_raw']:.3f}); burden own "
                + " ".join(f"{k} {r:.2f}" for k, r in own.items()),
                flush=True,
            )
        report[meta["label"]] = row
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))


def report_text(path):
    report = json.loads(Path(path).read_text())
    stage87 = json.loads((STAGE87 / "sections.json").read_text())
    print("== Check: L against stage 87's sections.json, and the exports against stage 87's pool exports")
    worst_l = max(
        abs(r["views"][v]["accuracy"]["L"] - stage87[k]["accuracy"][v]) for k, r in report.items() for v in (0, 1)
    )
    worst_x = max(max(r["meta"]["check"].values()) for r in report.values())
    ok = worst_l <= 0.01 and worst_x <= 1e-4
    print(
        f"  largest |L - stage 87| {worst_l:.4f} (allowed .01); largest export difference {worst_x:.1e} (allowed 1e-4): "
        f"{'passes' if ok else 'FAILS: stop'}"
    )
    print(
        "\n== Section accuracy per view, T1 / FLAIR (chance .25); burden's own part (ridge) from code / pooled / moments"
    )
    for k, r in sorted(report.items()):
        acc = [r["views"][v]["accuracy"] for v in (0, 1)]
        own = [r["views"][v]["burden_own_r2"] for v in (0, 1)]
        cols = " ".join(f"{s} {acc[0][s]:.2f}/{acc[1][s]:.2f}" for s in ("L", "N", "P", "G", "M"))
        print(
            f"  {k:12s} {'holds' if r['meta']['holds'] else 'fails'}  {cols}  (M tail {acc[0]['M_tail']:.2f}/"
            f"{acc[1]['M_tail']:.2f}, raw {acc[0]['M_raw']:.2f}/{acc[1]['M_raw']:.2f})  burden own code "
            f"{own[0]['code']:.2f} pooled {own[0]['pooled']:.2f} tail-m {own[0]['tail_moments']:.2f} raw-m "
            f"{own[0]['raw_moments']:.2f} (T1)"
        )

    def mean(keys, source):
        return float(np.mean([report[k]["views"][v]["accuracy"][source] for k in keys for v in (0, 1)]))

    wide = [k for k, r in report.items() if r["meta"]["cell"] == WIDE]
    m = {s: mean(wide, s) for s in ("L", "N", "P", "G", "M", "M_tail", "M_raw")}
    s1, s2, s3 = step(m["N"] - m["L"]), step(m["P"] - m["N"]), step(m["M"] - m["P"])
    print(f"\n== The rules (means over the {len(wide)} 10-unit codes and both views)")
    print(
        f"  means: L {m['L']:.3f}  N {m['N']:.3f}  P {m['P']:.3f}  G {m['G']:.3f}  M {m['M']:.3f} "
        f"(tail {m['M_tail']:.3f}, raw {m['M_raw']:.3f})"
    )
    print(f"  step 1, the probe (N - L {m['N'] - m['L']:+.3f}): {s1}")
    print(f"  step 2, the head and loss (P - N {m['P'] - m['N']:+.3f}): {s2}")
    print(f"  step 3, the pooling (M - P {m['M'] - m['P']:+.3f}): {s3}")
    print(f"  what follows: {decision(s1, s2, s3, m['N'])}")
    best = [
        np.mean([max(report[k]["views"][v]["accuracy"][s] for s in ("L", "N", "P", "G", "M")) for v in (0, 1)])
        for k in wide
    ]
    t = threshold(best)
    holders = [k for k in wide if report[k]["meta"]["holds"]]
    passing = [k for k in holders if np.mean([report[k]["views"][v]["accuracy"]["N"] for v in (0, 1)]) >= t]
    print(
        f"\n== 'Complete' on the quarter bank from now on: holds and N >= T = min(.95, {np.median(best):.3f} - .03) "
        f"= {t:.3f}"
    )
    print(f"  stage 87's holders passing: {len(passing)} of {len(holders)} ({', '.join(passing) or 'none'})")
    print("\n== Described")
    for cells, name in (((WIDE,), "10-unit"), (("c8_scb",), "8-unit")):
        keys = [k for k, r in report.items() if r["meta"]["cell"] in cells]
        for group, members in (
            ("holders", [k for k in keys if report[k]["meta"]["holds"]]),
            ("failures", [k for k in keys if not report[k]["meta"]["holds"]]),
        ):
            if members:
                print(
                    f"  {name} {group} ({len(members)}): "
                    + "  ".join(f"{s} {mean(members, s):.3f}" for s in ("L", "N", "P", "G", "M"))
                )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("out_dir", type=Path)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("paths", nargs="+")
    r = sub.add_parser("report")
    r.add_argument("path")
    a = p.parse_args()
    if a.command == "export":
        export(a.out_dir)
    elif a.command == "score":
        score(a.out, a.paths)
    else:
        report_text(a.path)


if __name__ == "__main__":
    sys.exit(main())
