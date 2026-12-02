"""data.json -> the compact numbers the page draws (means over seeds, ranges kept)."""
import json
import sys

import numpy as np

d = json.load(open(sys.argv[1]))
F = d["factors"]
V = ("T1", "FLAIR")
r3 = lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)
CODES = {"c24": ["c24", "c24_s2"], "cb10": ["cb10", "cb10_s2"], "u10": ["u10", "u10_s2"], "c8": ["c8"]}
page = {"factors": F}

# probes: per code, view, readout -> per factor [mean, min, max] trained; floor mean
probe = {}
for code, seeds in CODES.items():
    for v in V:
        for read in ("own", "raw", "own_boosted"):
            tr = np.array([d["probes"][s]["trained"][v][read] for s in seeds])
            fl = np.array([d["probes"][s]["untrained"][v][read] for s in seeds])
            probe[f"{code}|{v}|{read}"] = {
                "mean": [r3(x) for x in tr.mean(0)], "lo": [r3(x) for x in tr.min(0)],
                "hi": [r3(x) for x in tr.max(0)], "floor": [r3(max(x, 0)) for x in fl.mean(0)],
            }
page["probe"] = probe

# ATE bias per arm per learner: mean over seeds per view
ate = {}
for learner in ("linear", "rbf"):
    a = d["ate"][learner]
    rows = {"unadjusted": {v: a["unadjusted"]["bias"] for v in V}, "tabular": {v: a["tabular"]["bias"] for v in V},
            "oracle": {v: a["oracle factors"]["bias"] for v in V}}
    for code, seeds in (("c24", ["c24", "c24_s2"]), ("cb10", ["cb10", "cb10_s2"]), ("u10", ["u10", "u10_s2"]),
                        ("gap24", ["c24_gap"]), ("c8", ["c8"])):
        rows[code] = {v: float(np.mean([a[f"{s}|{v}|trained"]["bias"] for s in seeds])) for v in V}
        rows[code + "_seeds"] = {v: [a[f"{s}|{v}|trained"]["bias"] for s in seeds] for v in V}
    rows["floor"] = {v: float(np.mean([a[f"{s}|{v}|untrained"]["bias"] for s in ("c24", "c24_s2", "cb10",
                                                                                  "cb10_s2")])) for v in V}
    rows["floor_c8"] = {v: a[f"c8|{v}|untrained"]["bias"] for v in V}
    rows["floor_range"] = {v: [min(a[f"{s}|{v}|untrained"]["bias"] for s in ("c24", "c24_s2", "cb10", "cb10_s2")),
                               max(a[f"{s}|{v}|untrained"]["bias"] for s in ("c24", "c24_s2", "cb10", "cb10_s2"))]
                           for v in V}
    rows["coverage"] = {code: {v: float(np.mean([a[f"{s}|{v}|trained"]["coverage"] for s in seeds])) for v in V}
                        for code, seeds in (("c24", ["c24", "c24_s2"]), ("cb10", ["cb10", "cb10_s2"]), ("c8", ["c8"]))}
    ate[learner] = {k: ({kk: (r3(vv) if not isinstance(vv, list) else [r3(x) for x in vv]) for kk, vv in val.items()}
                        if k != "coverage" else {c: {v: r3(x) for v, x in m.items()} for c, m in val.items()})
                    for k, val in rows.items()}
page["ate"] = ate
page["ablations"] = {k: {v: r3(x) for v, x in val.items()} for k, val in d["ate"]["ablations"].items()}

# counterfactual: DR-learner R2 per modifier (image score + own parts), linear learner, mean over seeds and views
cf = {}
lin = d["ate"]["linear"]
mods = list(lin["tabular"]["cf"].keys())
cf["modifiers"] = mods
cf["tabular"] = [r3(lin["tabular"]["cf"][m]) for m in mods]
cf["oracle_factors"] = [r3(lin["oracle factors"]["cf"][m]) for m in mods]
cf["oracle_own"] = [r3(lin["oracle own parts"]["cf"][m]) for m in mods]
for code, seeds in (("c24", ["c24", "c24_s2"]), ("cb10", ["cb10", "cb10_s2"]), ("u10", ["u10", "u10_s2"]),
                    ("gap24", ["c24_gap"]), ("c8", ["c8"])):
    cf[code] = [r3(np.mean([lin[f"{s}|{v}|trained"]["cf"][m] for s in seeds for v in V])) for m in mods]
    cf[code + "_regret"] = r3(np.mean([lin[f"{s}|{v}|trained"]["regret"] for s in seeds for v in V]))
cf["floor_c8"] = [r3(np.mean([lin[f"c8|{v}|untrained"]["cf"][m] for v in V])) for m in mods]
cf["floor"] = [r3(np.mean([lin[f"{s}|{v}|untrained"]["cf"][m] for s in ("c24", "c24_s2", "cb10", "cb10_s2")
                           for v in V])) for m in mods]
page["cf"] = cf

# decoded discovery with tabular variables
dt = d["discovery_decoded_tab"]
keys = ("image_out_f1", "image_in_f1", "image_in_oriented", "skeleton_f1")
disc = {"oracle": {k: r3(dt["oracle"][k]) for k in keys}}
for code, seeds in (("c24", ["c24", "c24_s2"]), ("cb10", ["cb10", "cb10_s2"]), ("u10", ["u10", "u10_s2"]),
                    ("c24np", ["c24_noprediction"]), ("c8", ["c8"])):
    for v in V:
        disc[f"{code}|{v}"] = {k: r3(np.mean([dt[f"{s}|{v}|trained"][k] for s in seeds])) for k in keys}
        disc[f"{code}|{v}|floor"] = {k: r3(np.mean([dt[f"{s}|{v}|untrained"][k] for s in seeds])) for k in keys}
g = d["image_graph"]
disc["graph_truth"] = r3(g["truth"][0])
for code, seeds in (("c24", ["c24", "c24_s2"]), ("cb10", ["cb10", "cb10_s2"]), ("u10", ["u10", "u10_s2"]),
                    ("c24np", ["c24_noprediction"]), ("c8", ["c8"])):
    for v in V:
        disc[f"{code}|{v}"]["graph"] = r3(np.mean([g[f"{s}|{v}|trained"][0] for s in seeds]))
        disc[f"{code}|{v}|floor"]["graph"] = r3(np.mean([g[f"{s}|{v}|untrained"][0] for s in seeds]))
page["disc"] = disc

# block content
bc = {}
for label, b in d["block_content"].items():
    bc[label] = {"count": b["count"], "floor_count": b["floor_count"],
                 **{v: {"block_r2": [r3(x) for x in b["views"][v]["block_r2"][:3]],
                        "full_r2": [r3(x) for x in b["views"][v]["full_code_r2"][:3]]} for v in V}}
page["block_content"] = bc

# block node with tabular variables
bt = {}
for stage, s in d["block_tabular"].items():
    out = {"n_truth": s["n_truth"], "concealed": s["concealed"], "arms": {}, "recall": {}}
    for arm, row in s["summary"].items():
        out["arms"][arm] = {"p": r3(row["block_tab"]["precision"]), "r": r3(row["block_tab"]["recall"]),
                            "f1": r3(row["block_tab"]["f1"]), "fp": row["block_tab"]["fp"],
                            "tp": row["block_tab"]["tp"], "comps": r3(row["components_mean"]),
                            "anchor_f1": r3(row["anchor_tab"]["f1"])}
    out["recall"] = s["recall_by_factor"]
    bt[stage] = out
page["block_tab"] = bt
json.dump(page, open(sys.argv[2], "w"))
print(len(json.dumps(page)))
