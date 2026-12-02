"""Collect the supervisor page's numbers from the stage reports into one JSON (no re-scoring)."""
import json
import sys
from pathlib import Path

import numpy as np

C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
S = C / "supervisor_20261125"
P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield"
FACTORS = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
VIEWS = ("T1", "FLAIR")
load = lambda p: json.loads((C / p).read_text())

CODES = {  # label: (stage, run name, short)
    "c24": ("stage49", f"{P}_predict1_c24_20k"),
    "c24_s2": ("stage49", f"{P}_predict1_c24_20k_s2"),
    "c24_noprediction": ("stage49", f"{P}_c24_20k"),
    "cb10": ("stage52", f"{P}_fixedpos_abl_codebatch_predict1_c10_20k"),
    "cb10_s2": ("stage52", f"{P}_fixedpos_abl_codebatch_predict1_c10_20k_s2"),
    "u10": ("stage52", f"{P}_fixedpos_predict1_c10_20k"),
    "u10_s2": ("stage52", f"{P}_fixedpos_predict1_c10_20k_s2"),
}
out = {"factors": FACTORS}

# 1. probes (own_variation.py): R2 of each factor (raw) and of its own part, ridge and boosted, trained and untrained
probes = {}
for label, (stage, run) in CODES.items():
    r = load(f"{stage}/own_variation.json")[run]
    probes[label] = {
        kind: {
            v: {
                "raw": r[kind][v.lower()]["code"]["raw"],
                "own": r[kind][v.lower()]["code"]["own"],
                "own_boosted": r[kind][v.lower()]["code_boosted"]["own"],
                "gap_own": r[kind][v.lower()]["gap"]["own"],
            }
            for v in VIEWS
        }
        for kind in ("trained", "untrained")
    }
    probes[label]["true_boosted"] = r["true_boosted"]
out["probes"] = probes

# 2. ATE + counterfactual (stage 55, one report over every code)
cf_arms = {"c24": "c24", "c24_s2": "c24_s2", "cb10": "fixed_codebatch", "cb10_s2": "fixed_codebatch_s2",
           "u10": "fixed_c10", "u10_s2": "fixed_c10_s2", "c24_gap": "c24_gap", "cb10_gap": "fixed_codebatch_gap",
           "c10_drawn": "c10", "c8_fixed": "fixed_c8"}
ate = {}
for learner, f in (("linear", "stage55/counterfactual.json"), ("rbf", "stage55/counterfactual_rbf.json")):
    rep = load(f)
    s = rep["summary"]
    cfs = rep["counterfactual"]["summary"]
    row = {k: {"bias": s[k]["bias"], "mae": s[k]["mae"], "coverage": s[k].get("coverage")}
           for k in ("unadjusted", "tabular", "oracle factors")}
    for k in ("tabular", "oracle factors", "oracle own parts"):
        if k in cfs:
            row.setdefault(k, {})["cf"] = {m: cfs[k][m]["dr_learner_r2"] for m in cfs[k]}
    for label, arm in cf_arms.items():
        for v in VIEWS:
            for suffix, kind in (("", "trained"), (" (untrained)", "untrained")):
                key = f"{arm} / {v}{suffix}"
                e = {"bias": s[key]["bias"], "mae": s[key]["mae"], "coverage": s[key].get("coverage")}
                if key in cfs:
                    e["cf"] = {m: cfs[key][m]["dr_learner_r2"] for m in cfs[key]}
                    e["regret"] = cfs[key]["image score"]["dr_learner_regret"]
                row[f"{label}|{v}|{kind}"] = e
    ate[learner] = row
# ablations of the 24-unit recipe (stage 49, linear)
s49 = load("stage49/tabular.json")["summary"]
ate["ablations"] = {lab: {v: s49[f"{lab} / {v}"]["bias"] for v in VIEWS}
                    for lab in ("recipe", "recipe_s2", "no_prediction", "no_residual", "no_jitter", "no_tails",
                                "code_batches")}
out["ate"] = ate

# 3a. discovery with all factors decoded (tabular.json; supervised ridge readout of the 7 factors)
disc = {}
for stage, labels in (("stage49", {"c24": "recipe", "c24_s2": "recipe_s2", "c24_noprediction": "no_prediction",
                                   "c24_noresidual": "no_residual", "c24_nojitter": "no_jitter"}),
                      ("stage52", {"cb10": "code_batches", "cb10_s2": "code_batches_s2", "u10": "recipe",
                                   "u10_s2": "recipe_s2"})):
    s = load(f"{stage}/tabular.json")["summary"]
    keys = ("skeleton_f1", "image_tabular_f1", "image_out_f1", "image_in_f1", "image_in_oriented",
            "image_out_oriented")
    disc.setdefault("oracle", {k: s["oracle factors"][k] for k in keys})
    for label, arm in labels.items():
        for v in VIEWS:
            for suffix, kind in (("", "trained"), (" (untrained)", "untrained")):
                disc[f"{label}|{v}|{kind}"] = {k: s[f"{arm} / {v}{suffix}"][k] for k in keys}
out["discovery_decoded_tab"] = disc

# 3b. image graph among the 7 decoded factors (discovery_decoded_view*.json; resampled PC vs the SCM)
graph = {}
for label, (stage, run) in CODES.items():
    for i, v in enumerate(VIEWS, 1):
        g = load(f"{stage}/discovery_decoded_view{i}.json")["graph_stability"]
        graph[f"{label}|{v}|trained"] = [g[run]["f1_mean"], g[run]["f1_std"]]
        graph[f"{label}|{v}|untrained"] = [g[f"{run} · floor"]["f1_mean"], g[f"{run} · floor"]["f1_std"]]
        graph["truth"] = [g["truth (ceiling)"]["f1_mean"], g["truth (ceiling)"]["f1_std"]]
out["image_graph"] = graph

# 3c. block content (factoriser, measured anchors brain/ventricle/thickness/temporal; 2,000 training subjects)
block = {}
for label, stage, run in (("cb10", "stage52", CODES["cb10"][1]), ("cb10_s2", "stage52", CODES["cb10_s2"][1]),
                          ("u10", "stage52", CODES["u10"][1]), ("u10_s2", "stage52", CODES["u10_s2"][1]),
                          ("c24", "stage48", CODES["c24"][1])):
    r = load(f"{stage}/measured_default.json")[run]
    t = r["trained"]
    block[label] = {
        "count": t["count"],
        "floor_count": r["floor"]["count"],
        "targets": t["target_names"],
        "views": {v: {"block_r2": t["views"][i]["block_r2"], "full_code_r2": t["views"][i]["full_code_r2"],
                      "names": t["views"][i]["names"]["cca"], "rotation_null_r": t["views"][i]["rotation_null_r"]}
                  for i, v in enumerate(VIEWS)},
    }
out["block_content"] = block

# 3d. block node with tabular variables (block_tabular.py, new)
bt = {}
for stage in ("stage52", "stage49"):
    f = C / f"supervisor_20261125/block_tabular_{stage}.json"
    if not f.exists():
        continue
    r = json.loads(f.read_text())
    bt[stage] = {"summary": r["summary"], "concealed": r["concealed"]}
    # recall by the concealed factor a tabular node is linked to
    by = {}
    for s in r["seeds"]:
        link = {"treatment": s["exposure_parent"], "outcome": s["outcome_parent"],
                "tabular_cause_1": [s["cause_targets"][0]], "tabular_cause_2": [s["cause_targets"][1]]}
        names = ["tabular_1", "tabular_2", "tabular_3", "tabular_cause_1", "tabular_cause_2", "treatment", "outcome"]
        for arm, a in s["arms"].items():
            found = {names[t] for t in a["block_tab_found"]}
            for node in s["truth_block_tab"]:
                for fac in link[node]:
                    if fac in r["concealed"]:
                        d = by.setdefault(arm, {}).setdefault(fac, [0, 0])
                        d[0] += node in found
                        d[1] += 1
    bt[stage]["recall_by_factor"] = by
    bt[stage]["n_truth"] = sum(len(s["truth_block_tab"]) for s in r["seeds"])
out["block_tabular"] = bt


# the best 8-unit code: stage 64's c8_e500_s3 (from-scratch recipe, code batches every 500, seed 3)
C8 = f"{P}_fixedpos_abl_codebatch_predict1_c8_20k_s3"
r = load(f"stage64/own_variation.json")[C8]
out["probes"]["c8"] = {kind: {v: {"raw": r[kind][v.lower()]["code"]["raw"], "own": r[kind][v.lower()]["code"]["own"],
                                  "own_boosted": r[kind][v.lower()]["code_boosted"]["own"],
                                  "gap_own": r[kind][v.lower()]["gap"]["own"]} for v in VIEWS}
                       for kind in ("trained", "untrained")}
for learner, f in (("linear", "counterfactual_c8.json"), ("rbf", "counterfactual_c8_rbf.json")):
    rep = json.loads((S / f).read_text())
    s_, cfs = rep["summary"], rep["counterfactual"]["summary"]
    for v in VIEWS:
        for suffix, kind in (("", "trained"), (" (untrained)", "untrained")):
            key = f"c8 / {v}{suffix}"
            e = {"bias": s_[key]["bias"], "mae": s_[key]["mae"], "coverage": s_[key].get("coverage")}
            if key in cfs:
                e["cf"] = {m: cfs[key][m]["dr_learner_r2"] for m in cfs[key]}
                e["regret"] = cfs[key]["image score"]["dr_learner_regret"]
            out["ate"][learner][f"c8|{v}|{kind}"] = e
    assert abs(s_["tabular"]["bias"] - out["ate"][learner]["tabular"]["bias"]) < 1e-9, "tasks differ from stage 55"
s64 = load("stage64/tabular.json")["summary"]
keys = ("skeleton_f1", "image_tabular_f1", "image_out_f1", "image_in_f1", "image_in_oriented", "image_out_oriented")
for v in VIEWS:
    for suffix, kind in (("", "trained"), (" (untrained)", "untrained")):
        out["discovery_decoded_tab"][f"c8|{v}|{kind}"] = {k: s64[f"c8_e500_s3 / {v}{suffix}"][k] for k in keys}
    g = load(f"stage64/discovery_decoded_view{VIEWS.index(v) + 1}.json")["graph_stability"]
    out["image_graph"][f"c8|{v}|trained"] = [g[C8]["f1_mean"], g[C8]["f1_std"]]
    out["image_graph"][f"c8|{v}|untrained"] = [g[f"{C8} · floor"]["f1_mean"], g[f"{C8} · floor"]["f1_std"]]
r = json.loads((S / "measured_default_c8.json").read_text())[C8]
t = r["trained"]
out["block_content"]["c8"] = {"count": t["count"], "floor_count": r["floor"]["count"], "targets": t["target_names"],
                              "views": {v: {"block_r2": t["views"][i]["block_r2"],
                                            "full_code_r2": t["views"][i]["full_code_r2"],
                                            "names": t["views"][i]["names"]["cca"],
                                            "rotation_null_r": t["views"][i]["rotation_null_r"]}
                                        for i, v in enumerate(VIEWS)}}
r = json.loads((S / "block_tabular_c8.json").read_text())
by = {}
for sd in r["seeds"]:
    link = {"treatment": sd["exposure_parent"], "outcome": sd["outcome_parent"],
            "tabular_cause_1": [sd["cause_targets"][0]], "tabular_cause_2": [sd["cause_targets"][1]]}
    names = ["tabular_1", "tabular_2", "tabular_3", "tabular_cause_1", "tabular_cause_2", "treatment", "outcome"]
    for arm, a in sd["arms"].items():
        found = {names[i] for i in a["block_tab_found"]}
        for node in sd["truth_block_tab"]:
            for fac in link[node]:
                if fac in r["concealed"]:
                    d_ = by.setdefault(arm, {}).setdefault(fac, [0, 0])
                    d_[0] += node in found
                    d_[1] += 1
out["block_tabular"]["c8"] = {"summary": r["summary"], "concealed": r["concealed"], "recall_by_factor": by,
                              "n_truth": sum(len(sd["truth_block_tab"]) for sd in r["seeds"])}

Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print("ok", list(out))
