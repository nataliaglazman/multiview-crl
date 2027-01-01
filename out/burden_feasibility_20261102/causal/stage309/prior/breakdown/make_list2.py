import csv, json, runpy, io, contextlib
with contextlib.redirect_stdout(io.StringIO()): G = runpy.run_path("make_list.py")  # same names, types and rule for a clear lead
W = json.load(open("widths.json")); d = json.load(open("breakdown.json")); at = {n: i for i, n in enumerate(W["512"]["names"])}; words, order = G["words"], G["order"]; rows = []
def lead(b, i=None):
    g = (lambda k: b[k][i]) if i is not None else (lambda k: b[k]); return "contrastive" if g("delta") >= .05 and g("lo") > 0 else "autoencoder" if g("delta") <= -.05 and g("hi") < 0 else "no clear lead"
f = lambda v: f"{v:.3f}"
for x in d["fs"]:
    i = at[x["name"]]; r = [x["group"], words(x["label"])]
    for w in ("512", "256", "128"):
        for k in ("both", "one"): b = W[w][k]; r += [f(b["R"][i]), f(b["A"][i]), lead(b, i)]
    rows.append(r)
for x in d["clin"]:
    n, g = G["cname"](x["name"]); r = [g or G["G"][x["group"]], n]
    if x["name"] == "wmh_ucd":
        for w in ("512", "256", "128"):
            for k in ("both", "one"): b = W[w]["wmh"][k]; r += [f(b["R"]), f(b["A"]), lead(b)]
    else: r += ["", "", "not run yet", f(x["R"]), f(x["A"]), lead(x)] + ["", "", "not run yet"] * 4
    rows.append(r)
rows.sort(key=lambda r: (order.index(r[0]), -float(r[5] or 0))); head = ["type", "feature"] + [f"{w} units, {k} scan{'s' if k == 'both' else ''}: {c}" for w in (512, 256, 128) for k in ("both", "one") for c in ("contrastive R2", "autoencoder R2", "clear lead")]
out = "contrastive_vs_autoencoder_every_feature.csv"
with open(out, "w", newline="") as h: w = csv.writer(h); w.writerow(head); w.writerows(rows)
import collections as C
for j, name in ((4, "512 both"), (7, "512 one"), (10, "256 both"), (13, "256 one"), (16, "128 both"), (19, "128 one")): print(name, dict(C.Counter(r[j] for r in rows if r[0] in order[:11] and "UC Davis" not in r[1])))
print(len(rows), "features;", {len(r) for r in rows}, len(head))
