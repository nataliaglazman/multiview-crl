# Details for the write-up (group results only).
import json
d = json.load(open("out314/result.json")); t = json.load(open("s312/types.json")); c = d["cells"]; iv = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"; n = d["names"]
print("code - T1:", {m: iv(d["more"][m]["code - T1"]["average"]) for m in ("R", "R1", "A2", "A1", "A")})
print("code - side by width and model:", {m: iv(d["more"][m]["code - side"]["average"]) for m in d["more"]})
print("votes - side:", {m: iv(d["more"][m]["votes - side"]["average"]) for m in ("R", "A", "R1", "A1", "E", "P")})
print("only the loss differs, E (contrastive) and P (rebuilding), best way:", {s: (round(c["E"]["best"][s][0], 3), round(c["P"]["best"][s][0], 3)) for s in ("average", "faint third", "strong third", "own parts", "own parts, faint third", "White-matter lesions", "Hippocampus, amygdala", "Ventricles and fluid", "Whole-brain totals", "Deep grey, brainstem", "Cortex volume")})
print("joined, 768 units:", {m: {s: round(c[m]["joined"][s][0], 3) for s in ("average", "faint third", "own parts", "White-matter lesions", "UC Davis volume")} for m in ("mixed", "twoR", "twoA")})
kind = {x: g for g, v in t.items() for x in v}
for w in ("512", "256", "128", "64"):
    for tab in ("whole", "own"):
        r = d["leads"][w][tab]; a, b = {}, {}
        for x, e, lo, hi in zip(n, r["delta"], r["lo"], r["hi"]):
            if e >= .05 and lo > 0: a[kind[x]] = a.get(kind[x], 0) + 1
            if e <= -.05 and hi < 0: b[kind[x]] = b.get(kind[x], 0) + 1
        print(w, tab, "contrastive", sum(a.values()), a, "| autoencoder", sum(b.values()), b)
s = d["strength"]; own = {v: s[v]["own"] for v in ("T1", "FLAIR")}; av = d["sets"]["average"]; both = sum(1 for x in av if 0.5 < (max(own["T1"][n.index(x)], 1e-9) / max(own["FLAIR"][n.index(x)], 1e-9)) < 2)
print("of the 192: similar strength in both scans", both, "| mostly T1", len(d["sets"]["mostly in T1"]), "| mostly FLAIR", len(d["sets"]["mostly in FLAIR"]))
i = n.index("ST128SV"); print("lesion load strength T1, FLAIR (own part)", own["T1"][i], own["FLAIR"][i], "| whole measure", s["T1"]["whole"][i], s["FLAIR"]["whole"][i], "| chance 95%", sorted(s["T1 by chance"]["own"])[240], sorted(s["FLAIR by chance"]["own"])[240])
for g in ("faint third", "middle third", "strong third"): v = sorted(max(own["T1"][n.index(x)], own["FLAIR"][n.index(x)]) for x in d["sets"][g]); print(g, "strength range, %", [round(100 * v[k], 3) for k in (0, 32, 63)])
print("trained-on against new, code - side:", {m: (round(d["trained_on_people"][m]["code"] - d["trained_on_people"][m]["side"], 3), round(c[m]["code"]["average"][0] - c[m]["side"]["average"][0], 3)) for m in ("R", "R1", "A2", "A1", "E", "A", "P")})
print("ahead by width, faint third:", {w: iv(x["faint third"]) for w, x in d["ahead by width"].items()}); print("ahead by width, own parts:", {w: iv(x["own parts"]) for w, x in d["ahead by width"].items()})
print("A1 best - A best: average", round(c["A1"]["best"]["average"][0] - c["A"]["best"]["average"][0], 3), "faint", round(c["A1"]["best"]["faint third"][0] - c["A"]["best"]["faint third"][0], 3))
