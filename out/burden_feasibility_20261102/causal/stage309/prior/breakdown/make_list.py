import collections as C, csv, json, re, statistics as st
d = json.load(open("breakdown.json")); m = st.mean
T = dict(acr="anterior corona radiata", alic="internal capsule, front limb", bcc="corpus callosum, body", cgc="cingulum, upper part", cgh="cingulum, hippocampal part", cp="cerebral peduncle", cst="corticospinal tract", ec="external capsule", fx="fornix", fxst="fornix crus / stria terminalis", gcc="corpus callosum, front", icp="lower cerebellar peduncle", mcp="middle cerebellar peduncle", ml="medial lemniscus", pcr="posterior corona radiata", pct="pontine crossing tract", plic="internal capsule, back limb", ptr="posterior thalamic radiation", rlic="internal capsule, behind the lentiform", scc="corpus callosum, back", scp="upper cerebellar peduncle", scr="superior corona radiata", sfo="superior fronto-occipital tract", slf="superior longitudinal tract", ss="sagittal stratum", tap="tapetum", unc="uncinate tract")
K = dict(fa="FA (how directional water movement is)", md="MD (how freely water moves)", ad="AD (movement along the tract)", rd="RD (movement across the tract)")
words = lambda s: re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s).replace(" vol", ", volume").replace(" thick", ", thickness").replace(" area", ", surface area").replace("WMHypo Intensities", "White-matter lesion load (FreeSurfer)")
def clear(x, k): return "contrastive" if x[k + "delta"] >= .05 and x[k + "lo"] > 0 else "autoencoder" if x[k + "delta"] <= -.05 and x[k + "hi"] < 0 else "no clear lead"
def cname(n):
    if n == "wmh_ucd": return "White-matter lesion volume (UC Davis)", "White-matter lesions"
    p = n.split("_")
    if p[0] in K and (len(p) == 1 or p[1] in T): return K[p[0]] + (", whole white matter" if len(p) == 1 else ", " + T[p[1]] + (", left" if p[-1] == "l" else ", right" if p[-1] == "r" else "")), "White-matter tracts (diffusion scans)"
    return n.replace("_", " "), None
G = {"fluids and PET": "Blood, spinal fluid and PET", "cognition and diagnosis": "Memory, thinking and diagnosis", "prognosis": "Later decline", "vascular and person": "Person and blood pressure", "hippocampal subfields": "Hippocampus parts (ASHS)"}
rows = []
for x in d["fs"]: rows.append([x["group"], words(x["label"]), x["one_R"], x["one_A"], clear(x, "one_"), x["T1_R"], x["FLAIR_R"], x["both_R"], x["both_A"], clear(x, "both_")])
for x in d["clin"]:
    n, g = cname(x["name"]); rows.append([g or G[x["group"]], n, x["R"], x["A"], clear(x, ""), None, None, None, None, "not run yet"])
order = ["White-matter lesions", "Hippocampus, amygdala", "Corpus callosum", "Ventricles and fluid", "Whole-brain totals", "Deep grey, brainstem", "Vessels, optic chiasm", "Cortex volume", "Cortex surface area", "Cortex thickness", "Cerebellum"] + ["White-matter tracts (diffusion scans)", "Memory, thinking and diagnosis", "Blood, spinal fluid and PET", "Hippocampus parts (ASHS)", "Person and blood pressure", "Later decline"]
assert {r[0] for r in rows} == set(order) and len(rows) == 253 + 155, (len(rows), {r[0] for r in rows} ^ set(order)); rows.sort(key=lambda r: (order.index(r[0]), -r[2]))
with open("contrastive_vs_autoencoder_every_feature.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["type", "feature", "one scan: contrastive R2", "one scan: autoencoder R2", "one scan: clear lead", "T1 alone: contrastive R2", "FLAIR alone: contrastive R2", "both scans: contrastive R2", "both scans: autoencoder R2", "both scans: clear lead"]); w.writerows([[f"{v:.3f}" if isinstance(v, float) else "" if v is None else v for v in r] for r in rows])
print("clear lead = at least .05 of R2, with the 95% interval on one side of 0"); chart = []
for g in order:
    z = [r for r in rows if r[0] == g]; f = [r for r in z if r[7] is not None]; o = z if not f else f; c1 = C.Counter(r[4] for r in o); c2 = C.Counter(r[9] for r in f); print(f"{g:38s} {len(o):3d} | one {m(r[2] for r in o):.3f}/{m(r[3] for r in o):.3f} clear {c1['contrastive']}-{c1['autoencoder']}" + (f" | both {m(r[7] for r in f):.3f}/{m(r[8] for r in f):.3f} clear {c2['contrastive']}-{c2['autoencoder']}" if f else " | both: not run"))
    if f and g != "Vessels, optic chiasm": chart += [{"type": g, "scans": "one scan", "lead": round(m(r[2] for r in f) - m(r[3] for r in f), 3)}, {"type": g, "scans": "both scans", "lead": round(m(r[7] for r in f) - m(r[8] for r in f), 3)}]
f = [r for r in rows if r[7] is not None]; print("all 253 | one clear", C.Counter(r[4] for r in f), "| both clear", C.Counter(r[9] for r in f)); cx = [r for r in f if r[0].startswith("Cortex")]; print("cortex", len(cx), "clear both", C.Counter(r[9] for r in cx), "| rest", len(f) - len(cx), C.Counter(r[9] for r in f if r not in cx)); print("others", C.Counter(r[4] for r in rows if r[7] is None)); print(json.dumps(chart))
