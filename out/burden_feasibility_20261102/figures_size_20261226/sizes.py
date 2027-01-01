"""Run on the login node by ssh (standard library only): the median of every FreeSurfer measure over the study's people. Group numbers only, no person."""
import csv, json, statistics as st
a = {r["fs_imageuid"].split(".")[0]: r["subject"] for r in csv.DictReader(open("stage105/anchors.csv")) if r["fs_imageuid"]}
rows = {}
for r in csv.DictReader(open("stage138/freesurfer.csv")):
    u = (r.get("IMAGEUID") or "").split(".")[0]
    if u in a and r["PTID"] == a[u] and r.get("OVERALLQC") != "Fail": rows.setdefault(u, r)
out = {}
for c in next(iter(rows.values())):
    if c.startswith("ST") and c[2:3].isdigit() and c[-2:] in ("SV", "CV", "TA", "SA"):
        v = []
        for r in rows.values():
            try: x = float(r[c])
            except (TypeError, ValueError): continue
            if x > 0: v.append(x)
        if len(v) >= 100: out[c] = {"median": st.median(v), "people": len(v)}
print(json.dumps({"people": len(rows), "measures": out}))
