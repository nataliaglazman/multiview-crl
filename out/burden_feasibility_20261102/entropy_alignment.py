"""Stage 88 (no training; rules in HANDOFF section 6, written before this code and any result): InfoNCE's alignment
and entropy parts on the fixed bank's 8-unit codes, holders against failures.

The training's InfoNCE (temperature .1, cosine, each view's code standardized per unit over the batch, the other view's
codes as the negatives, both directions) is exactly the sum of an alignment part, -2 x the mean T1-FLAIR cosine / tau,
and an entropy part, the mean over rows and columns of log sum exp(cosine / tau); lower entropy part = subjects more
spread out. Both are read on each run's exported codes (stored gauge, causal/pool/) at three resolutions: code batches
as warm.py builds them (each subject and its 31 nearest neighbours in the code), uniform batches of 32 (the same
subjects for every code) and the whole set; next to the logged training loss over each run's last 2,000 steps.

    python entropy_alignment.py causal/stage88/entropy_alignment.json > causal/stage88/entropy_alignment.txt

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

import data.cluster_batches as cb

HERE = Path(__file__).resolve().parent
CAUSAL = HERE / "causal"
POOL = CAUSAL / "pool"
LOGS = HERE / "logs"
TAU = 0.1
BATCH = 32
LAST = 40  # logged 50-step averages: each run's last 2,000 steps
RULE_CELLS = ("e500", "e100", "cont", "red", "pca", "harm", "ae500")  # InfoNCE acts on the exported code
PROJECTOR_CELLS = ("proj64", "aproj64")  # InfoNCE acts on a head's output; no logs on the PC
CHART_SEEDS = (42, 2, 3, 4, 5)
SPLITS = ("train", "test")
RESOLUTIONS = ("code", "uniform", "whole")
STEP = re.compile(r"^step\s+(\d+) global (\S+)")
PREDICT = re.compile(r"\bpredict (\S+)")


def standardized_batches(z):
    """(..., batch, units): each unit standardized over the batch, as the trainer's standardize_contrastive_code."""
    return (z - z.mean(-2, keepdims=True)) / (z.std(-2, ddof=1, keepdims=True) + 1e-6)


def on_unit_sphere(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)


def parts(t1, flair, tau=TAU):
    """Alignment and entropy parts of the training's InfoNCE, on batches (..., batch, units) of the two views' codes,
    averaged over any leading batch axes. Their sum is the loss (both directions' cross-entropies)."""
    a = on_unit_sphere(standardized_batches(np.asarray(t1, dtype=np.float64)))
    b = on_unit_sphere(standardized_batches(np.asarray(flair, dtype=np.float64)))
    s = np.einsum("...id,...jd->...ij", a, b) / tau
    align = -2 * np.diagonal(s, axis1=-2, axis2=-1).mean(-1)
    entropy = logsumexp(s, axis=-1).mean(-1) + logsumexp(s, axis=-2).mean(-1)
    return float(np.mean(align)), float(np.mean(entropy))


def code_batches(code):
    """Each subject with its 31 nearest neighbours in the code, as warm.py rebuilds them: both views' codes
    concatenated and standardized (cb.nearest_neighbours)."""
    neighbours = cb.nearest_neighbours(np.concatenate(list(code), 1), BATCH - 1)
    return np.concatenate([np.arange(len(neighbours))[:, None], neighbours], 1)


def uniform_batches(n, count, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([rng.choice(n, BATCH, replace=False) for _ in range(count)])


def resolutions(code, uniform):
    """code: (2, N, units). The two parts and the loss at each resolution."""
    t1, flair = np.asarray(code[0], dtype=np.float64), np.asarray(code[1], dtype=np.float64)
    out = {}
    for name, index in (("code", code_batches(code)), ("uniform", uniform), ("whole", None)):
        align, entropy = parts(t1, flair) if index is None else parts(t1[index], flair[index])
        out[name] = {"align": align, "entropy": entropy, "loss": align + entropy}
    return out


def logged(run, last=LAST):
    """The mean of the run's last ``last`` logged 50-step training averages of InfoNCE (global) and the prediction
    term, or None without a log that long."""
    path = LOGS / f"{run}.log"
    if not path.exists():
        return None
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        m = STEP.match(line)
        if m:
            p = PREDICT.search(line)
            rows.append((int(m[1]), float(m[2]), float(p[1]) if p else np.nan))
    if len(rows) < last:
        return None
    rows = rows[-last:]
    g, p = float(np.mean([r[1] for r in rows])), float(np.mean([r[2] for r in rows]))
    return {"steps": [rows[0][0], rows[-1][0]], "global": g, "predict": p, "sum": g + p}


def inverse_root(m):
    lam, vec = np.linalg.eigh(m)
    return vec @ np.diag(1 / np.sqrt(np.maximum(lam, 1e-12))) @ vec.T


def canonical(code_train, code_test):
    """Canonical correlations between the views' codes, fitted on training subjects; each direction's correlation read
    on test subjects, in the training order (the last is the worst-aligned direction)."""
    out = []
    for split in (code_train, code_test):
        out.append([np.asarray(v, dtype=np.float64) for v in split])
    (x, y), (xt, yt) = out
    mx, sx, my, sy = x.mean(0), x.std(0) + 1e-12, y.mean(0), y.std(0) + 1e-12
    x, y, xt, yt = (x - mx) / sx, (y - my) / sy, (xt - mx) / sx, (yt - my) / sy
    wx, wy = inverse_root(x.T @ x / len(x)), inverse_root(y.T @ y / len(y))
    u, s, vt = np.linalg.svd(wx @ (x.T @ y / len(x)) @ wy)
    a, b = wx @ u, wy @ vt.T
    pa, pb = xt @ a, yt @ b
    test = [float(np.corrcoef(pa[:, k], pb[:, k])[0, 1]) for k in range(len(s))]
    return {"train": [float(v) for v in s], "test": test}


def two_nn_on_sphere(code):
    import intrinsic_dimension

    return [intrinsic_dimension.two_nn(intrinsic_dimension.on_sphere(np.asarray(v, dtype=np.float64))) for v in code]


def eight_unit_codes():
    """label -> cell, verdict and run, for stage 75's nine cells and stage 76 B's ten A100 codes."""
    import pool_check

    held = pool_check.verdicts()
    out = {}
    for arm in pool_check.ARMS:
        for seed in pool_check.SEEDS:
            label = f"c8_{arm}_s{seed}"
            out[label] = {"cell": arm, "holds": held[label], "run": pool_check.run_name(arm, seed)}
    for label, row in json.loads((CAUSAL / "stage76" / "new_seeds.json").read_text())["rows"].items():
        out[label] = {"cell": "ae500", "holds": bool(row["holds"]), "run": row["run"]}
    for row in out.values():
        row["path"] = POOL / f"{row['run']}.npz"
    return out


def chart_codes():
    """Stage 82b's 8-unit charts of the five 10-unit parents, and the parents; each chart holds where its parent
    holds (item 66)."""
    rows = json.loads((CAUSAL / "stage76" / "existing.json").read_text())["rows"]
    out = {}
    for seed in CHART_SEEDS:
        parent = rows[f"c10_e500_s{seed}"]
        out[f"c10_e500_s{seed}"] = {
            "cell": "c10 parent",
            "holds": bool(parent["holds"]),
            "run": parent["run"],
            "path": POOL / f"{parent['run']}.npz",
        }
        out[f"chart8_s{seed}"] = {
            "cell": "8-unit chart",
            "holds": bool(parent["holds"]),
            "run": None,
            "path": CAUSAL / "stage82" / "charts" / f"c10_s{seed}_u8.npz",
        }
    return out


def measure(row, uniform):
    z = np.load(row["path"], allow_pickle=True)
    code = {"train": z["code_train"], "test": z["code_test"]}
    out = {split: resolutions(code[split], uniform[split]) for split in SPLITS}
    out["logged"] = None if row["run"] is None else logged(row["run"])
    out["canonical"] = canonical(code["train"], code["test"])
    out["two_nn"] = two_nn_on_sphere(code["train"])
    out["units"] = int(code["train"].shape[-1])
    return out


MEASURES = {  # name -> (getter, what a lower value means)
    "A: whole-set alignment part (train)": (lambda m: m["train"]["whole"]["align"], "better aligned"),
    "E1: entropy part, code batches (train)": (lambda m: m["train"]["code"]["entropy"], "more spread"),
    "E2: entropy part, whole set (train)": (lambda m: m["train"]["whole"]["entropy"], "more spread"),
    "O: logged InfoNCE, last 2,000 steps": (lambda m: m["logged"] and m["logged"]["global"], "lower loss"),
    "alignment part, code batches (train)": (lambda m: m["train"]["code"]["align"], "better aligned"),
    "loss, code batches (train)": (lambda m: m["train"]["code"]["loss"], "lower loss"),
    "alignment part, uniform batches (train)": (lambda m: m["train"]["uniform"]["align"], "better aligned"),
    "entropy part, uniform batches (train)": (lambda m: m["train"]["uniform"]["entropy"], "more spread"),
    "loss, uniform batches (train)": (lambda m: m["train"]["uniform"]["loss"], "lower loss"),
    "loss, whole set (train)": (lambda m: m["train"]["whole"]["loss"], "lower loss"),
    "whole-set alignment part (test)": (lambda m: m["test"]["whole"]["align"], "better aligned"),
    "entropy part, code batches (test)": (lambda m: m["test"]["code"]["entropy"], "more spread"),
    "entropy part, whole set (test)": (lambda m: m["test"]["whole"]["entropy"], "more spread"),
    "loss, code batches (test)": (lambda m: m["test"]["code"]["loss"], "lower loss"),
    "loss, whole set (test)": (lambda m: m["test"]["whole"]["loss"], "lower loss"),
    "logged prediction term": (lambda m: m["logged"] and m["logged"]["predict"], "lower loss"),
    "logged InfoNCE + prediction": (lambda m: m["logged"] and m["logged"]["sum"], "lower loss"),
    "worst-aligned direction's canonical r (test)": (lambda m: m["canonical"]["test"][-1], "worse aligned"),
    "TwoNN on the sphere, mean of views (train)": (lambda m: float(np.mean(m["two_nn"])), "fewer dimensions"),
}
RULES = {
    "A: whole-set alignment part (train)": lambda p: (
        "supported (failures better aligned)" if p >= 0.75 else "contradicted" if p <= 0.25 else "mixed"
    ),
    "E1: entropy part, code batches (train)": lambda p: (
        "supported (cannot tell them apart)"
        if 0.30 <= p <= 0.70
        else "contradicted (tells them apart)" if p <= 0.20 or p >= 0.80 else "unresolved"
    ),
    "E2: entropy part, whole set (train)": lambda p: (
        "supported (holders more spread)" if p <= 0.25 else "contradicted" if p >= 0.50 else "unresolved"
    ),
    "O: logged InfoNCE, last 2,000 steps": lambda p: (
        "supported (does not prefer complete codes)"
        if p >= 0.40
        else "contradicted (prefers them: failures are worse optima)" if p <= 0.20 else "unresolved"
    ),
}


def paired(values, rows, cells):
    """Every within-cell (holder, failure) pair with both values: the share in which the failure's value is lower, and
    the paired differences (failure - holder)."""
    diffs = []
    for cell in cells:
        members = [k for k, r in rows.items() if r["cell"] == cell and values.get(k) is not None]
        holders = [k for k in members if rows[k]["holds"]]
        failures = [k for k in members if not rows[k]["holds"]]
        diffs += [values[f] - values[h] for h in holders for f in failures]
    diffs = np.asarray(diffs, dtype=np.float64)
    if not len(diffs):
        return {"pairs": 0}
    q1, median, q3 = np.percentile(diffs, [25, 50, 75])
    return {"pairs": len(diffs), "P": float((diffs < 0).mean()), "median": median, "q1": q1, "q3": q3}


def within_cell_sd(values, rows, cells):
    """The pooled within-cell SD over the cells' codes (holders and failures together): the spread between seeds."""
    var, dof = 0.0, 0
    for cell in cells:
        v = [values[k] for k, r in rows.items() if r["cell"] == cell and values.get(k) is not None]
        if len(v) > 1:
            var += np.var(v, ddof=1) * (len(v) - 1)
            dof += len(v) - 1
    return float(np.sqrt(var / dof)) if dof else float("nan")


def cell_means(values, rows, cell):
    out = {}
    for name, flag in (("holders", True), ("failures", False)):
        v = [values[k] for k, r in rows.items() if r["cell"] == cell and r["holds"] == flag and values.get(k) is not None]
        out[name] = (float(np.mean(v)), len(v)) if v else (None, 0)
    return out


def fmt(v, width=7):
    return f"{v:{width}.3f}" if isinstance(v, (int, float)) and v is not None else f"{'-':>{width}}"


def report(results, rows, chart_rows):
    lines = ["Stage 88: InfoNCE's alignment and entropy parts, 8-unit holders against failures (fixed bank)."]
    lines.append(
        "P = share of within-cell (holder, failure) pairs in which the failure's value is lower; diff = failure - "
        "holder (median [quartiles]); seed SD = pooled within-cell SD over the cells' codes."
    )
    summary = {}
    for title, cells in (("Rule cells (59 pairs expected)", RULE_CELLS), ("Projector cells (described)", PROJECTOR_CELLS)):
        lines += ["", title, f"{'measure':46s} {'lower =':16s} {'pairs':>5s} {'P':>6s} {'diff':>8s} {'[q1, q3]':>18s} "
                  f"{'seed SD':>8s}  verdict"]
        for name, (get, meaning) in MEASURES.items():
            values = {k: get(m) for k, m in results.items() if k in rows}
            s = paired(values, rows, cells)
            sd = within_cell_sd(values, rows, cells)
            verdict = RULES[name](s["P"]) if name in RULES and cells == RULE_CELLS and s["pairs"] else ""
            summary.setdefault(title, {})[name] = {**s, "seed_sd": sd, "verdict": verdict}
            if not s["pairs"]:
                lines.append(f"{name:46s} {meaning:16s} {0:5d}")
                continue
            lines.append(
                f"{name:46s} {meaning:16s} {s['pairs']:5d} {s['P']:6.2f} {s['median']:+8.3f} "
                f"[{s['q1']:+7.3f}, {s['q3']:+7.3f}] {sd:8.3f}  {verdict}"
            )
    keys = (
        ("A align", "A: whole-set alignment part (train)"),
        ("E1 ent code", "E1: entropy part, code batches (train)"),
        ("E2 ent whole", "E2: entropy part, whole set (train)"),
        ("O logged", "O: logged InfoNCE, last 2,000 steps"),
        ("loss code", "loss, code batches (train)"),
        ("cc worst", "worst-aligned direction's canonical r (test)"),
        ("TwoNN", "TwoNN on the sphere, mean of views (train)"),
    )
    lines += ["", "Per cell, holders / failures (means; n)"]
    lines.append(f"{'cell':10s} {'n':>5s} " + " ".join(f"{k:>17s}" for k, _ in keys))
    for cell in RULE_CELLS + PROJECTOR_CELLS + ("tau1",):
        parts_ = []
        n = None
        for _, name in keys:
            get = MEASURES[name][0]
            values = {k: get(m) for k, m in results.items() if k in rows}
            c = cell_means(values, rows, cell)
            n = n or f"{c['holders'][1]}/{c['failures'][1]}"
            parts_.append(f"{fmt(c['holders'][0])} /{fmt(c['failures'][0])}")
        lines.append(f"{cell:10s} {n:>5s} " + " ".join(f"{p:>17s}" for p in parts_))
    lines += ["", "Every code (train unless marked)"]
    head = ["holds", "A align", "E1 ent", "E2 ent", "code loss", "unif ent", "logged", "predict", "cc worst", "TwoNN"]
    lines.append(f"{'label':16s} {'cell':6s} " + " ".join(f"{h:>9s}" for h in head))
    for label, row in sorted(rows.items(), key=lambda kv: (kv[1]["cell"], kv[0])):
        m = results[label]
        lg = m["logged"] or {}
        vals = [
            m["train"]["whole"]["align"],
            m["train"]["code"]["entropy"],
            m["train"]["whole"]["entropy"],
            m["train"]["code"]["loss"],
            m["train"]["uniform"]["entropy"],
            lg.get("global"),
            lg.get("predict"),
            m["canonical"]["test"][-1],
            float(np.mean(m["two_nn"])),
        ]
        lines.append(
            f"{label:16s} {row['cell']:6s} {('yes' if row['holds'] else 'no'):>9s} " + " ".join(fmt(v, 9) for v in vals)
        )
    lines += ["", "Stage 82b's 8-unit charts and their 10-unit parents (described; charts not trained on InfoNCE)"]
    lines.append(f"{'label':16s} {'units':>5s} " + " ".join(f"{h:>9s}" for h in head))
    for label, row in chart_rows.items():
        m = results[label]
        lg = m["logged"] or {}
        vals = [
            m["train"]["whole"]["align"],
            m["train"]["code"]["entropy"],
            m["train"]["whole"]["entropy"],
            m["train"]["code"]["loss"],
            m["train"]["uniform"]["entropy"],
            lg.get("global"),
            lg.get("predict"),
            m["canonical"]["test"][-1],
            float(np.mean(m["two_nn"])),
        ]
        lines.append(
            f"{label:16s} {m['units']:5d} {('yes' if row['holds'] else 'no'):>9s} " + " ".join(fmt(v, 9) for v in vals)
        )
    return "\n".join(lines), summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows, chart_rows = eight_unit_codes(), chart_codes()
    missing = [k for k, r in {**rows, **chart_rows}.items() if not r["path"].exists()]
    if missing:
        raise SystemExit(f"missing exports: {missing}")
    uniform = {"train": uniform_batches(2000, 2000), "test": uniform_batches(1000, 1000)}
    results = {}
    for label, row in {**rows, **chart_rows}.items():
        results[label] = measure(row, uniform)
    text, summary = report(results, rows, chart_rows)
    print(text)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            {
                "rows": {k: {kk: str(vv) if isinstance(vv, Path) else vv for kk, vv in r.items()} for k, r in
                         {**rows, **chart_rows}.items()},
                "results": results,
                "summary": summary,
            },
            indent=1,
            default=float,
        )
    )


if __name__ == "__main__":
    main()
