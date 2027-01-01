"""Before the job: counts only, standard Python (the login node has no numpy)."""
import ast, array, csv, gzip, json, math, re, struct, zipfile, collections, datetime
A = "/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni/"; SEGS = "/nfs/home/nglazman/data/ADNI_synthseg_segs_mni/"
CODES = [("ST37SV", "ST96SV"), ("ST30SV", "ST89SV"), ("ST127SV",), ("ST9SV",), ("ST61SV", "ST120SV"), ("ST16SV", "ST75SV"), ("ST53SV", "ST112SV"), ("ST42SV", "ST101SV"), ("ST29SV", "ST88SV"), ("ST12SV", "ST71SV"), ("ST1SV",), ("ST17SV", "ST76SV", "ST18SV", "ST77SV")]
def hd(b):
    n = int.from_bytes(b[8:10], "little"); return ast.literal_eval(b[10:10 + n].decode()), b[10 + n:]
z = zipfile.ZipFile(A + "stage384/local/people.npz"); P = {n[:-4]: hd(z.read(n)) for n in z.namelist()}
rows = array.array("q", P["rows"][1]); held = [x == 1 for x in P["held"][1]]; y = array.array("d", P["y"][1]); f_order = P["y"][0]["fortran_order"]
ids = []
for s in ("train", "val", "test"):
    h, b = hd(open(A + f"bank_n4_96/{s}_ids.npy", "rb").read()); w = int(h["descr"][2:]) * 4; ids += [b[i * w:(i + 1) * w].decode("utf-32-le").rstrip("\0") for i in range(h["shape"][0])]
names = [m["name"] for m in json.loads(MEASURES)["measures"]]; print("columns found:", all(names.count(c) == 1 for q in CODES for c in q), len(names), "y in Fortran order:", f_order)
at = lambda i, c: y[c * len(rows) + i] if f_order else y[i * 253 + c]
an = {r["subject"]: r for r in csv.DictReader(open(A + "stage105/anchors.csv"))}
print("people", len(rows), "held", sum(held), "in anchors", sum(ids[r] in an for r in rows)); info = [an[ids[r]] for r in rows]
def num(x):
    try: return float(x)
    except ValueError: return math.nan
print("without head size", sum(math.isnan(num(r["icv"])) for r in info), "icv not above 0:", sum(num(r["icv"]) <= 0 for r in info))
kinds = collections.Counter(r["field_strength"] + "|" + r["fsver"] for r, h in zip(info, held) if not h); print("kinds", dict(kinds), "kept", sum(c >= 10 for c in kinds.values()))
print("sizes all above 0:", all(sum(at(i, names.index(c)) for c in q) > 0 for i in range(len(rows)) for q in CODES))
fs = list(csv.DictReader(open(A + "stage138/freesurfer.csv", encoding="utf-8-sig"))); by = collections.defaultdict(list); im = {}
for r in fs: im.setdefault((r["PTID"], int(num(r["IMAGEUID"])) if r["IMAGEUID"] else 0), []).append(r)
same = none = 0
for i, r in enumerate(info):
    if held[i]: continue
    got = im.get((ids[rows[i]], int(num(r["fs_imageuid"]))), [])
    none += not got; same += any(abs(num(g["ST29SV"]) - at(i, names.index("ST29SV"))) < 1e-3 for g in got)
print("left hippocampus the same number in", same, "of", held.count(False), "training people; no such row for", none)
scored = {ids[r] for r, h in zip(rows, held) if h}
for r in fs:
    if r["PTID"] in scored or "fail" in (r["OVERALLQC"] or "").lower(): continue
    v = [sum(num(r[c]) for c in q) for q in CODES] + [num(r["ST10CV"])]
    if all(math.isfinite(x) and x > 0 for x in v): by[r["PTID"], r["FIELD_STRENGTH"], r["FSVER"]].append((datetime.date.fromisoformat(r["EXAMDATE"][:10]), r["IMAGEUID"], v))
for limit in (0, 200):
    n = 0
    for g in by.values():
        g = sorted(g, key=lambda q: (q[0], q[1]))
        n += any(a[1] != b[1] and (b[0] - a[0]).days <= limit and max(abs(math.log(p / q)) for p, q in zip(a[2], b[2])) > 0 for a, b in zip(g, g[1:]))
    print("pairs at most", limit, "days apart:", n)
    if n >= 60: break
import os
k = 0
for i in ids[1121:]:
    p = f"{SEGS}{i}/{i}_seg.nii.gz"
    if os.path.exists(p):
        h = gzip.open(p).read(348); k += 1
        print("map", k, struct.unpack("<8h", h[40:56])[1:4], [round(x, 3) for x in struct.unpack("<12f", h[280:328])], "sform", struct.unpack("<h", h[254:256])[0], "type", struct.unpack("<h", h[70:72])[0])
        if k == 3: break
