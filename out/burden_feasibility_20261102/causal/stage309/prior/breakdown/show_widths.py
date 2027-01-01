import collections as C, json, statistics as st
W = json.load(open("widths.json")); d = json.load(open("breakdown.json")); info = {x["name"]: x for x in d["fs"]}; m = st.mean
for i, n in enumerate(W["512"]["names"]): assert abs(W["512"]["both"]["R"][i] - info[n]["both_R"]) < 1e-3
order = ["White-matter lesions", "Hippocampus, amygdala", "Corpus callosum", "Ventricles and fluid", "Whole-brain totals", "Deep grey, brainstem", "Vessels, optic chiasm", "Cortex volume", "Cortex surface area", "Cortex thickness", "Cerebellum"]
def clear(b, i): return "C" if b["delta"][i] >= .05 and b["lo"][i] > 0 else "A" if b["delta"][i] <= -.05 and b["hi"][i] < 0 else "-"
def row(name, idx, k): return f"{name:24s} {len(idx):3d} | " + " | ".join(f"{w}: {m(W[w][k]['R'][i] for i in idx):.2f}/{m(W[w][k]['A'][i] for i in idx):.2f} ({m(W[w][k]['R'][i] - W[w][k]['A'][i] for i in idx):+.3f}) {sum(clear(W[w][k], i) == 'C' for i in idx)}-{sum(clear(W[w][k], i) == 'A' for i in idx)}" for w in ("512", "256", "128"))
names = W["512"]["names"]; assert all(W[w]["names"] == names for w in W)
for k in ("both", "one"):
    print(f"\n{k.upper()} scan(s): contrastive/autoencoder (lead) clear leads"); 
    for g in order: print(row(g, [i for i, n in enumerate(names) if info[n]["group"] == g], k))
    print(row("cortex, all areas", [i for i, n in enumerate(names) if info[n]["group"].startswith("Cortex")], k)); print(row("everything else", [i for i, n in enumerate(names) if not info[n]["group"].startswith("Cortex")], k)); print(row("ALL", range(len(names)), k))
print("\nclear leads with both scans at each width (label, type)")
for w in ("256", "128"):
    for s, t in (("C", "contrastive"), ("A", "autoencoder")): print(w, t, "; ".join(f"{info[n]['label']} {W[w]['both']['R'][i]:.2f}/{W[w]['both']['A'][i]:.2f}" for i, n in enumerate(names) if clear(W[w]["both"], i) == s))
S = {w: {s: {n for i, n in enumerate(names) if clear(W[w]["both"], i) == s} for s in "CA"} for w in W}
print("\nclear at all three widths: contrastive", [info[n]["label"] for n in S["512"]["C"] & S["256"]["C"] & S["128"]["C"]], "| autoencoder", [info[n]["label"] for n in S["512"]["A"] & S["256"]["A"] & S["128"]["A"]]); print("cortex among the autoencoder's:", {w: sum(info[n]["group"].startswith("Cortex") for n in S[w]["A"]) for w in S})
print("contrastive code with one scan (R2) by width, against its own 512:", {w: round(m(W[w]["one"]["R"]), 3) for w in W}, "| both", {w: round(m(W[w]["both"]["R"]), 3) for w in W}); print("autoencoder one:", {w: round(m(W[w]["one"]["A"]), 3) for w in W}, "| both", {w: round(m(W[w]["both"]["A"]), 3) for w in W}); print({w: W[w]["mean_both"] for w in W})
