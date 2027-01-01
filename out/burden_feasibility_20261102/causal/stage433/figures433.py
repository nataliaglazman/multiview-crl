"""Stage 433: the saved group numbers behind its graphs, for figures (read only; no per-person value).  python figures433.py"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
sys.path[:0] = [str(H.parent / "stage331"), str(H.parents[3])]
import pc331 as P  # noqa: E402

NODES = ["grey matter", "ventricle", "lesion load", "hippocampus", "entorhinal thickness", "thalamus", "frontal area"]
NAMES = {"contrastive": "contrastive", "autoencoder": "autoencoder", "contrastive_fine": "contrastive + fine detail", "autoencoder_fine": "autoencoder + fine detail",
         "contrastive_small": "contrastive + small matches, own scan", "autoencoder_small": "autoencoder + small matches, own scan"}
r = json.loads((H / "back/result.json").read_text())
truth = P.draw(np.random.default_rng(0).standard_normal((40, 7)), np.ones(40, bool), range(400))[1]  # who causes what depends on the seed alone
who = P.parents(truth)
n = np.array([np.bincount(who[:, i], minlength=7) for i in (0, 1)])
r3 = lambda v: [round(float(x), 3) for x in v]  # noqa: E731
out = {"nodes": NODES, "A": {"studies_as_cause_of_treatment": n[0].tolist(), "studies_as_cause_of_outcome": n[1].tolist(), "studies_with_a_true_link": n.sum(0).tolist(), "networks": {}}, "C": {}}
for k, name in NAMES.items():
    v = r["graph"]["sets"][name]["side"]
    share = np.array([v["link found"][x] for x in NODES])
    assert abs((share * n.sum(0)).sum() / 400 - v["found"]) < 1e-9, k
    out["A"]["networks"][k] = {"true_link_found": r3(share), "found_of_2": round(v["found"], 3), "false_per_study": round(v["false"], 3), "F1": round(v["F1"][0], 3), "F1_95": r3(v["F1"][1:]), "F1_seeds": r3(v["seeds"])}
with np.load(H.parent / "stage331/out/links.npz") as d:
    links, t = d["both_true"][0], d["truth"]
assert np.array_equal(t, truth)
f = P.f1(links, truth)["brain-table"]
assert abs(f[0].mean() - r["graph"]["measured values"][0]) < 1e-9
got, true = links[:, :7, 7:], (truth | truth.swapaxes(1, 2))[:, :7, 7:]
hit = np.array([got[true[:, q, 3:].any(1), q, 3:][true[true[:, q, 3:].any(1), q, 3:]].mean() for q in range(7)])
extra = got & ~true
i, j = np.triu_indices(7, 1)
out["A"]["networks"]["measured"] = {"true_link_found": r3(hit), "found_of_2": round(float(f[1].mean()), 3), "false_per_study": round(float(f[2].mean()), 3), "F1": round(float(f[0].mean()), 3), "F1_95": r3(r["graph"]["measured values"][1:]),
                                    "share_of_400_studies_with_any_false_link": r3(extra.any(2).mean(0)), "false_link_to_treatment_or_outcome": r3(extra[:, :, 3:].any(2).mean(0)), "false_link_to_the_three_table_variables": r3(extra[:, :, :3].any(2).mean(0))}
out["A"]["measured_links_among_the_seven"] = {f"{NODES[a]} - {NODES[b]}": round(float(links[:, a, b].mean()), 3) for a, b in zip(i, j)}
short = {"plasma p-tau217": "ptau217", "plasma Abeta42/40": "abeta4240", "plasma NfL": "nfl", "tau PET, entorhinal": "tau_ent", "tau PET, meta-temporal": "tau_meta"}
for title, b in r["nodes"].items():
    marker, which, adjust = title.split("; ")
    c = out["C"].setdefault({"new": "unseen", "all": "everyone"}[which] + ("" if adjust == "as in the paper" else ", age and sex out"), {})
    c[short[marker]] = {"people": b["people"], "measured": r3(b["FreeSurfer"]["share"]), **{k: r3(b[name]["share"]) for k, name in NAMES.items()}}
(H / "figures433.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, separators=(",", ":")))
