# Runs on the lab PC; prints a table of group results (R2 over people) as JSON. No per-person data is read or printed. Groups were set by anatomy before the leads were looked at.
import csv, json, statistics as st
B = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/"
lab, clin = {}, []
for r in csv.DictReader(open(B + "stage281/features.csv")):
    if r["family"] == "FreeSurfer whole": lab[r["name"]] = r["label"]
    elif not r["family"].startswith("FreeSurfer"): clin.append(r)
W = json.load(open(B + "stage304/quick/out/result.json"))["whole"]
def group(n):
    s = lab[n]
    if n.endswith("TA"): return "Cortex thickness"
    if n.endswith("SA"): return "Cortex surface area"
    if n.endswith("CV"): return "Cortex volume"
    if s == "WMHypoIntensities": return "White-matter lesions"
    if any(w in s for w in ("Ventricle", "Csf", "Choroid")): return "Ventricles and fluid"
    if any(w in s for w in ("Hippocampus", "Amygdala")): return "Hippocampus, amygdala"
    if "Callosum" in s: return "Corpus callosum"
    if "Cerebellum" in s: return "Cerebellum"
    if any(w in s for w in ("Cortical", "TotalGM", "SupraTentorial")) and s != "SubcorticalGM": return "Whole-brain totals"
    if any(w in s for w in ("Vessel", "Chiasm")): return "Vessels, optic chiasm"
    return "Deep grey, brainstem"
rows = []
for i, n in enumerate(W["names"]):
    rows.append(dict(name=n, label=lab[n], group=group(n), **{f"{w}_{k}": round(W[w][k][i], 4) for w in ("one", "T1", "FLAIR", "both") for k in ("R", "A", "delta", "lo", "hi")}))
json.dump(dict(fs=rows, clin=[dict(name=r["name"], label=r["label"], group=r["family"], R=float(r["R_stop"]), A=float(r["ae512"]), delta=float(r["delta"]), lo=float(r["lo"]), hi=float(r["hi"]), held=int(r["held"])) for r in clin]), __import__("sys").stdout)
