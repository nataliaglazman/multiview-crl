"""Stage 148 part B (rules in HANDOFF section 6, written 7 Dec about 13:35, before this code ran and before any result):
stage 147's association under a strong base, with the roles swapped, with acquisition in the base, and a leak check.

    python swap_tests.py score OUT.json --exports DIR --ae64 NPZ --ae64s1 NPZ --ae64s2 NPZ --ae16 NPZ --scans CSV
        --manifest CSV --demographics CSV --apoe CSV --plasma CSV --mmse CSV --tables DIR      # cluster, CPU
    python swap_tests.py rules SCORE.json --stage143 JSON --stage147 JSON --training1 JSON --training2 JSON
        [--summary TXT]                                                                        # PC

Arms (each content is stage 143's construction over all subjects and stage 141's folds; L its top five directions):
C147 is stage 147's; C1 has one autoencoder as E; A1 swaps the roles (the 64^3 autoencoder seed 42 against the
contrastive seed 42 cut to 14 components, with autoencoder seeds 1 and 2 as partners); Cx is C1 with the 2 mm
contrastive seeds as partners. Bases: B10 (E's top 10 components), strong (plus the target's cross-fitted kernel
prediction from E), each with or without acquisition. The tests are stage 147's (its pinned leftover_tests.py). Run
from the repo root with PYTHONPATH=<stage148>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/
shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import added_value as V
import code_to_code as T
import leftover_tests as L
import more_labels as M
import name_content as N

VIEWS = ("T1", "FLAIR")
C = "adni_codebatch_predict1_c20_20k"
C2 = "adni_n4_96_codebatch_predict1_c20_20k_j3"
YC = f"{C}_s42"
ARMS = {
    "C147": {"y": YC, "e": ("ae64", "ae16"), "partners": (f"{C}_s1", f"{C}_s2")},
    "C1": {"y": YC, "e": ("ae64",), "partners": (f"{C}_s1", f"{C}_s2")},
    "A1": {"y": "ae64", "e": (f"{YC}@pc14",), "partners": ("ae64_s1", "ae64_s2")},
    "Cx": {"y": YC, "e": ("ae64",), "partners": ("2mm_s1", "2mm_s2")},
}
BASES = ("B10", "B10+acq", "strong", "strong+acq")
RULED = {("C147", "strong+acq"), ("C1", "strong+acq"), ("A1", "strong+acq")}
PERMS_RULED, PERMS_DESCRIBED = 2000, 1000
ACQUISITION = ("site", "t1_protocol", "flair_protocol", "adni4_protocol", "phase", "field_strength")
SURVIVE, SURVIVE_RATIO, VANISH = 10, 0.5, 2  # rule S
SPECIFIC_MIN, SPECIFIC_FACTOR, NOT_SPECIFIC = 5, 2.0, 0.75  # rule W
Q = 0.05
SEED = 148


# --- representations, contents and bases --------------------------------------------------------------------------


def representations(a):
    codes = {f"{C}_s{s}": f"{a.exports}/{C}_s{s}.npz" for s in (42, 1, 2)}
    codes.update({f"2mm_s{s}": f"{a.exports}/{C2}_s{s}.npz" for s in (1, 2)})
    codes.update({"ae64": a.ae64, "ae64_s1": a.ae64s1, "ae64_s2": a.ae64s2, "ae16": a.ae16})
    reps, ids = A.representations(codes, {}, [], None)
    reps = T.with_reduced(dict(reps), [YC], k=14)
    return reps, ids


def stacked_block(reps, labels):
    return np.concatenate([N.stacked(reps[k]) for k in labels], axis=2)


def standardized(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-12)


def arm_content(reps, arm, n):
    """L (top five directions of both views' contents), each view's content share, and E's codes (both views side by
    side, standardized)."""
    spec = ARMS[arm]
    y, e, p = N.stacked(reps[spec["y"]]), stacked_block(reps, spec["e"]), stacked_block(reps, spec["partners"])
    folds = T.fold_list(n)
    contents, shares = [], {}
    for v, view in enumerate(VIEWS):
        yz, pb, pa = N.content(y[v], e[v], p[v], folds)
        contents.append(pa - pb)
        shares[view] = T.pooled(yz, pa) - T.pooled(yz, pb)
    l, l_share = L.top_scores(np.concatenate(contents, axis=1), L.K)
    other = standardized(np.concatenate([e[v] for v in range(len(VIEWS))], axis=1))
    return l, l_share, shares, other


def kernel_prediction(x, y, seed=SEED):
    """y's cross-fitted kernel prediction from x (stage 105's readout, five folds)."""
    pred = np.zeros(len(y))
    for held in T.fold_list(len(y), seed=seed):
        fit = np.setdiff1d(np.arange(len(y)), held)
        pred[held] = A.predict(x[fit], x[held], y[fit, None])["kernel"][:, 0]
    return pred


def leak(l, other, seed=SEED):
    """How much of L the other codes predict: the pooled cross-fitted kernel R2 over L's directions."""
    pred = np.zeros(l.shape)
    lz = standardized(l)
    for held in T.fold_list(len(l), seed=seed):
        fit = np.setdiff1d(np.arange(len(l)), held)
        pred[held] = A.predict(other[fit], other[held], lz[fit])["kernel"]
    return T.pooled(lz, pred)


def acquisition_table(manifest, anchors, all_ids):
    import adni_audit as AU

    info, _ = AU.subjects(manifest, anchors)
    present = [s for s in all_ids if s in info]
    lab = AU.label_codes(info, present)
    x = np.concatenate([AU.one_hot(*lab[k]) for k in ACQUISITION], 1)
    return dict(zip(present, x))


# --- the tests per arm and base ------------------------------------------------------------------------------------


_CACHE = {}


def base_matrix(kind, rows, b10, other, y_for_strong, acq, all_ids, key=None):
    """The base for these rows, or None when a subject lacks acquisition. The strong part is cached by (E, outcome,
    rows), so arms sharing E and bases sharing rows fit it once."""
    parts = [b10[rows]]
    if kind.startswith("strong"):
        k = (key, rows.tobytes())
        if key is None or k not in _CACHE:
            _CACHE[k] = kernel_prediction(other[rows], y_for_strong)
        parts.append(_CACHE[k][:, None])
    if kind.endswith("+acq"):
        if any(all_ids[i] not in acq for i in rows):
            return None
        parts.append(np.stack([acq[all_ids[i]] for i in rows]))
    return np.column_stack(parts)


def arm_tests(arm, l, other, values, prognosis, acq, all_ids, kinds=BASES):
    b10, _ = L.top_scores(other, L.BASE_PCS)
    at = {s: i for i, s in enumerate(all_ids)}
    out = {}
    for kind in kinds:
        perms = PERMS_RULED if (arm, kind) in RULED else PERMS_DESCRIBED
        rng = np.random.default_rng(SEED)
        cell = {"targets": {}, "prognosis": {}}
        for target in L.TARGETS:
            rows = np.array([at[s] for s in all_ids if target in values.get(s, {})
                             and (not kind.endswith("+acq") or s in acq)], dtype=int)
            if len(rows) < 50:
                cell["targets"][target] = None
                continue
            y = np.array([values[all_ids[i]][target] for i in rows])
            base = base_matrix(kind, rows, b10, other, y, acq, all_ids, (ARMS[arm]["e"], target))
            cell["targets"][target] = L.linear_test(y, base, l[rows], perms, rng)
        conv = [(at[s], r) for s, r in prognosis.items() if s in at and "time" in r
                and (not kind.endswith("+acq") or s in acq)]
        if len(conv) >= 50:
            idx = np.array([i for i, _ in conv])
            event = np.array([r["event"] for _, r in conv])
            base = base_matrix(kind, idx, b10, other, event, acq, all_ids, (ARMS[arm]["e"], "event"))
            cov = np.column_stack([base, [r["mci"] for _, r in conv]])
            cell["prognosis"]["conversion_cox"] = L.cox_test(np.array([r["time"] for _, r in conv]), event, cov,
                                                             l[idx], perms, rng)
        for name in ("cdrsb", "adas13"):
            have = [(at[s], r[name]) for s, r in prognosis.items() if s in at and name in r
                    and (not kind.endswith("+acq") or s in acq)]
            if len(have) >= 50:
                idx = np.array([i for i, _ in have])
                y = np.array([h["slope"] for _, h in have])
                base = base_matrix(kind, idx, b10, other, y, acq, all_ids, (ARMS[arm]["e"], name))
                cov = np.column_stack([base, [h["baseline"] for _, h in have]])
                cell["prognosis"][f"{name}_decline"] = L.weighted_test(y, np.array([h["weight"] for _, h in have]),
                                                                       cov, l[idx], perms, rng)
        tests = [(t, r["p"]) for t, r in cell["targets"].items() if r] + \
                [(t, r["p"]) for t, r in cell["prognosis"].items()]
        for (t, _), q in zip(tests, L.bh([p for _, p in tests])):
            (cell["targets"].get(t) or cell["prognosis"][t])["q"] = q
        out[kind] = cell
        n_assoc = sum(q < Q for q in L.bh([p for _, p in tests])) if tests else 0
        print(f"{arm} {kind}: {n_assoc} of {len(tests)} associated", flush=True)
    return out


def score(out, a):
    reps, ids = representations(a)
    all_ids = np.concatenate(ids).astype(str)
    import biomarker_graph as G

    main = G.main_subjects(a.scans, a.manifest)
    values, _ = M.targets(a.tables, main)
    clinical, _ = V.clinical(a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
    for s, row in clinical.items():
        values.setdefault(s, {}).update(row)
    prognosis = L.prognosis_data(a.tables, main)
    acq = acquisition_table(a.manifest, a.scans, all_ids)
    report = {"arms": {}, "settings": {"arms": {k: {kk: list(vv) if isinstance(vv, tuple) else vv for kk, vv in v.items()}
                                                for k, v in ARMS.items()},
                                       "bases": BASES, "perms_ruled": PERMS_RULED, "perms_described": PERMS_DESCRIBED},
              "subjects": {"all": len(all_ids), "with_acquisition": len(acq)}}
    for arm in ARMS:
        l, l_share, shares, other = arm_content(reps, arm, len(all_ids))
        report["arms"][arm] = {"shares": shares, "l_share": l_share, "leak": leak(l, other),
                               "tests": arm_tests(arm, l, other, values, prognosis, acq, all_ids)}
        print(f"{arm}: shares {shares}, leak {report['arms'][arm]['leak']:.3f}", flush=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def associated(cell):
    return [t for t, r in {**cell["targets"], **cell["prognosis"]}.items() if r and r["q"] < Q]


def linear_mean(cell):
    """Rule W's m: the mean partial R2 over the linear targets (amended 13:38 from the median, before any data)."""
    vals = [r["partial_r2"] for r in cell["targets"].values() if r]
    return float(np.mean(vals)) if vals else 0.0


def stat_147(old, t):
    r = old["targets"].get(t) or old["prognosis"].get(t)
    return r


def verdict_s(rep, s147):
    old_assoc = [t for t, r in {**s147["targets"], **s147["prognosis"]}.items() if r and r["q"] < Q]
    cell = rep["arms"]["C147"]["tests"]["strong+acq"]
    kept = [t for t in old_assoc if (cell["targets"].get(t) or cell["prognosis"].get(t) or {}).get("q", 1) < Q]
    lin_old = [t for t in old_assoc if t in s147["targets"]]
    m_old = float(np.median([s147["targets"][t]["partial_r2"] for t in lin_old])) if lin_old else 0.0
    m_new = float(np.median([cell["targets"][t]["partial_r2"] for t in lin_old if cell["targets"].get(t)])) if lin_old else 0.0
    if len(kept) >= SURVIVE and m_new >= SURVIVE_RATIO * m_old:
        verdict = "survives"
    elif len(kept) <= VANISH:
        verdict = "vanishes"
    else:
        verdict = "partly"
    return verdict, {"of": len(old_assoc), "kept": kept, "median_147": m_old, "median_strong": m_new}


def verdict_w(rep):
    c, a = (rep["arms"][k]["tests"]["strong+acq"] for k in ("C1", "A1"))
    n_c, n_a = len(associated(c)), len(associated(a))
    m_c, m_a = linear_mean(c), linear_mean(a)
    if n_c == 0 and n_a == 0:
        verdict = "neither"
    elif n_c >= max(SPECIFIC_MIN, SPECIFIC_FACTOR * n_a) and m_c >= SPECIFIC_FACTOR * m_a:
        verdict = "specific"
    elif n_c >= 1 and n_a >= NOT_SPECIFIC * n_c and m_a >= NOT_SPECIFIC * m_c:
        verdict = "not specific"
    else:
        verdict = "partly"
    return verdict, {"n_C1": n_c, "n_A1": n_a, "m_C1": m_c, "m_A1": m_a}


def replicas(rep, s143, s147):
    old143 = json.loads(Path(s143).read_text())["ae64+ae16"]
    arm = rep["arms"]["C147"]
    share_ok = all(abs(arm["shares"][v] - old143[v]["share"]) <= 0.005 for v in VIEWS)
    cell, gaps = arm["tests"]["B10"], []
    for t, r in s147["targets"].items():
        if r:
            gaps.append(abs(cell["targets"][t]["partial_r2"] - r["partial_r2"]) <= 0.005)
    for t, r in s147["prognosis"].items():
        new = cell["prognosis"].get(t, {})
        gaps.append(abs(new.get("lr", 0) - r["lr"]) <= 0.05 if "lr" in r else
                    abs(new.get("partial_r2", 9) - r["partial_r2"]) <= 0.005)
    return {"shares": share_ok, "cells": f"{sum(gaps)} of {len(gaps)}", "ok": share_ok and all(gaps)}


def precondition_c(paths):
    return all(json.loads(Path(p).read_text())["views"][v]["stopped"] == "patience"
               for p in paths for v in ("t1", "flair"))


def rules(path, stage143, stage147, training1, training2, summary_path=None):
    rep = json.loads(Path(path).read_text())
    s147 = json.loads(Path(stage147).read_text())
    rp = replicas(rep, stage143, s147)
    c_ok = precondition_c([training1, training2])
    lines = ["== Stage 148: stage 147's association under a strong base, with the roles swapped, with acquisition",
             f"   replicas: stage 143's shares {'match' if rp['shares'] else 'differ'}; stage 147's statistics {rp['cells']}",
             f"   precondition C (the new 64^3 seeds stop on patience): {'holds' if c_ok else 'fails'}",
             f"   subjects: {rep['subjects']}"]
    for arm, block in rep["arms"].items():
        lines.append(f"   {arm}: content shares T1 {block['shares']['T1']:.3f} / FLAIR {block['shares']['FLAIR']:.3f}; L holds "
                     f"{block['l_share']:.2f}; the other codes predict {block['leak']:.3f} of L")
        for kind, cell in block["tests"].items():
            assoc = associated(cell)
            lines.append(f"     {kind:<11} {len(assoc):>2} associated; mean partial R2 {linear_mean(cell):.4f}: "
                         + ", ".join(assoc))
    s, s_info = verdict_s(rep, s147) if rp["ok"] else ("not read", {})
    w, w_info = verdict_w(rep) if (rp["ok"] and c_ok) else ("not read", {})
    lines.append(f"   S (C147, strong base and acquisition): {s} {s_info}")
    lines.append(f"   W (C1 against A1, strong base and acquisition): {w} {w_info}")
    lines.append("   per target, C147 / C1 / A1 under the strong base and acquisition (partial R2, q):")
    for t in list(L.TARGETS) + list(L.PROGNOSIS):
        cells = []
        for arm in ("C147", "C1", "A1"):
            cell = rep["arms"][arm]["tests"]["strong+acq"]
            r = cell["targets"].get(t) or cell["prognosis"].get(t)
            cells.append("n/a" if not r else (f"LR {r['lr']:.1f} q {r['q']:.3f}" if "lr" in r
                                              else f"{r['partial_r2']:.4f} q {r['q']:.3f}"))
        lines.append(f"     {t:<24} " + " | ".join(cells))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    v = {"replicas": rp["ok"], "C": c_ok, "S": s, "W": w}
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    for name in ("exports", "ae64", "ae64s1", "ae64s2", "ae16", "scans", "manifest", "demographics", "apoe", "plasma",
                 "mmse", "tables"):
        s.add_argument(f"--{name}", required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    for name in ("stage143", "stage147", "training1", "training2"):
        r.add_argument(f"--{name}", required=True)
    r.add_argument("--summary", type=Path)
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.stage143, a.stage147, a.training1, a.training2, a.summary)


if __name__ == "__main__":
    main()
