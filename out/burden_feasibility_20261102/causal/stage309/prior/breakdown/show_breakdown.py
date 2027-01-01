import json, collections as C, statistics as st
d = json.load(open("breakdown.json")); F = d["fs"]; m = st.mean
def line(g, z, ways):
    out = [f"{g:24s} {len(z):3d}"]
    for w in ways: out.append(f"{w}: {m(x[w+'_R'] for x in z):.2f}/{m(x[w+'_A'] for x in z):.2f} ({m(x[w+'_delta'] for x in z):+.3f}) clear {sum(x[w+'_lo'] > 0 for x in z)}-{sum(x[w+'_hi'] < 0 for x in z)}")
    print(" | ".join(out))
g = C.defaultdict(list)
for x in F: g[x["group"]].append(x)
print("contrastive/autoencoder, mean R2; 'clear a-b' = clear leads contrastive-autoencoder")
for k, z in sorted(g.items(), key=lambda kv: -m(x["both_delta"] for x in kv[1])): line(k, z, ("one", "both", "T1", "FLAIR"))
line("ALL", F, ("one", "both", "T1", "FLAIR"))
print("\nclear leads with both scans"); 
for s, t in ((1, "contrastive"), (-1, "autoencoder")):
    z = sorted([x for x in F if (x["both_lo"] > 0 if s > 0 else x["both_hi"] < 0)], key=lambda x: -abs(x["both_delta"])); print(t, len(z), "; ".join(f"{x['label']} ({x['group'][:14]}) {x['both_R']:.2f}/{x['both_A']:.2f}" for x in z))
h = C.defaultdict(list)
for x in d["clin"]:
    k = x["group"]
    if k == "white matter": k = "white-matter wiring (diffusion)" if x["name"] != "wmh_ucd" else "lesion volume, UC Davis"
    h[k].append(x)
print("\none scan only, other features")
for k, z in h.items(): print(f"{k:32s} {len(z):3d} | {m(x['R'] for x in z):.2f}/{m(x['A'] for x in z):.2f} ({m(x['delta'] for x in z):+.3f}) | higher on {sum(x['delta'] > 0 for x in z)}; clear {sum(x['lo'] > 0 for x in z)}-{sum(x['hi'] < 0 for x in z)}")
z = d["clin"]; print("all other", len(z), "clear", sum(x["lo"] > 0 for x in z), "-", sum(x["hi"] < 0 for x in z))
