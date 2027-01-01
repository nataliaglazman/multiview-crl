"""Stage 459: the people table of the pack, rebuilt on the lab PC from its own copies of the study's tables (checksums as on the cluster). Prints counts only.   python people459.py WORK
WORK/people.npz has one row for each of the bank's 1,552 people, in the bank's order (train, val, test). It holds no participant ID, but values of single people: it stays on this PC."""
import csv, hashlib, json, re, sys, tempfile
from collections import Counter
from datetime import date
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parents[1]; root = here.parent; repo = root.parents[1]
sys.path[:0] = [str(here / f"stage{s}") for s in ("325", "322", "320", "263", "232", "226", "225", "179", "156", "187", "115")] + [str(root), str(repo / "out/regional_pilot_20261028/shim"), str(repo)]
import adni_anchors as A, adni_audit as AU, biomarker_graph as BG, graph322 as G, graph325 as M, more_labels as ML, own_parts as O, score232 as S232, shared_measures as SM  # noqa: E401,E402

W = Path(sys.argv[1]); SI = Path("/home/ng24/projects/siemens/data_adni"); ND = repo / "new_data_3"
man, anc, fsv = W / "qc/manifest.csv", W / "anchors.csv", SI / "freesurfer.csv"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]
want = {anc: "9b483b2b54c1", fsv: "c121d1fd11f4", SI / "upenn-plasma.csv": "97cbdc819ff1", SI / "mmse.csv": "448f5fd81875", ND / "UCBERKELEY_AMY_6MM_10Dec2026.csv": "177e839ba3cd", ND / "VITALS_10Dec2026.csv": "4d469f46290f", ND / "UCD_WMH_07Dec2026.csv": "b9fc8f383c5c"}
assert all(sha(p) == h for p, h in want.items()), "a table is not the study's"
parts = [np.load(W / f"bank_n4_96/{s}_ids.npy").astype(str) for s in ("train", "val", "test")]
assert [sha(W / f"bank_n4_96/{s}_ids.npy") for s in ("train", "val", "test")] == ["75fa26fdff79", "2c84afdfa704", "110f6930ec07"], "other people"
ids = np.concatenate(parts); n, ntr = len(ids), len(parts[0]); at = {s: i for i, s in enumerate(ids)}
say = lambda *x: print(*x, flush=True)

# the cluster's folder layout, links only, so that the study's own readers run unchanged
tmp = tempfile.TemporaryDirectory(dir=W); adni = Path(tmp.name)
def link(src, dst): (adni / dst).parent.mkdir(parents=True, exist_ok=True); (adni / dst).symlink_to(src)  # noqa: E302,E702
for a, b in (("adas.csv", "adas"), ("ARC Builder Jan 16 2026 (3).csv", "cdr"), ("ARC Builder FAQ Jan 16 2026.csv", "faq"), ("moca.csv", "moca"), ("neurobat.csv", "neurobat"), ("tau_pet.csv", "tau_pet")): link(SI / a, f"stage146/tables/{b}.csv")
link(SI / "mmse.csv", "stage115/mmse.csv"); link(SI / "upenn-plasma.csv", "stage115/upenn_plasma.csv"); link(ND / "UCBERKELEY_AMY_6MM_10Dec2026.csv", "stage173/tables/UCBERKELEY_AMY_6MM_10Dec2026.csv")

table = {r["subject"]: r for r in csv.DictReader(open(anc))}; mani = {r["subject"]: r for r in csv.DictReader(open(man)) if r["excluded"] == "0"}
same = {s for s in ids if s in table and (A.scan_name(table[s]["t1_file"]), A.scan_name(table[s]["flair_file"])) == (A.scan_name(mani[s]["t1_file"]), A.scan_name(mani[s]["flair_file"]))}
when = {s: BG.K.parse_date(table[s]["t1_date"]) for s in same if table[s]["t1_date"]}
say("the bank's people", n, "| scan table names the same two scans", len(same), "| T1 date known", len(when))

# age, sex, education, APOE4 (stage 112's reader, each field for itself)
f = {}
for r in csv.DictReader(open(SI / "demographics.csv")):
    s = f.setdefault(r["PTID"], {})
    if r["PTGENDER"] in ("1", "2"): s["male"] = float(r["PTGENDER"] == "1")
    my = r["PTDOB"].strip().split("/")
    if len(my) == 2 and all(x.isdigit() for x in my): s["dob"] = date(int(my[1]), int(my[0]), 15)
    e = ML.number(r["PTEDUCAT"])
    if e is not None and e >= 0: s["education"] = e
for r in csv.DictReader(open(SI / "apoe.csv")):
    x = r["GENOTYPE"].strip().split("/")
    if len(x) == 2 and all(q in ("2", "3", "4") for q in x): f.setdefault(r["PTID"], {})["apoe4"] = float(x.count("4"))
age = np.array([(when[s] - f[s]["dob"]).days / 365.25 if s in when and "dob" in f.get(s, {}) else np.nan for s in ids])
sex, edu, apoe = (np.array([f.get(s, {}).get(k, np.nan) for s in ids]) for k in ("male", "education", "apoe4"))

# head size: FreeSurfer's of the matched scan; else UC Davis's intracranial volume of the nearest visit within two years, put on FreeSurfer's scale
raw, cols, _ = SM.raw_measures(anc, fsv); icv = np.array([np.log(raw[s][0]) if s in raw and s in same else np.nan for s in ids])
ucd = ML.rows_by_subject(ND / "UCD_WMH_07Dec2026.csv", ("EXAMDATE",))
near = lambda s, v, w=730: G.nearest(ucd.get(s, []), when[s], -w, w, v)[0] if s in when else np.nan
tcv = np.array([near(s, lambda r: ML.positive_log(r["CEREBRUM_TCV"])) for s in ids], float)
b = np.isfinite(icv) & np.isfinite(tcv); fit = np.polyfit(tcv[b], icv[b], 1)
say("head size: FreeSurfer", int(np.isfinite(icv).sum()), "| UC Davis", int(np.isfinite(tcv).sum()), "| both", int(b.sum()), "correlation of the logs", round(float(np.corrcoef(icv[b], tcv[b])[0, 1]), 3))
head = np.where(np.isfinite(icv), icv, np.polyval(fit, tcv)); say("head size from UC Davis only", int((np.isfinite(head) & ~np.isfinite(icv)).sum()), "| none", int((~np.isfinite(head)).sum()))

# markers and cognition: stage 322's cohort (both scans at one visit, age, sex, education, APOE4), within two years, as stages 434 to 456 use them
main = BG.main_subjects(anc, man)
rows = np.array([i for i, s in enumerate(ids) if s in main and all(np.isfinite(v[i]) for v in (age, sex, edu, apoe))])
G.NEAR = 730; today, _, _, marks = G.tables(adni, [(ids[i], main[ids[i]][0]) for i in rows]); tested = np.isfinite(today).all(1)
names = ["NfL", "p-tau217", "Abeta42/40", "cognition", "APOE4 count", "amyloid PET", "tau PET"]; Y = np.full((n, 7), np.nan); mk = list(G.MARKERS)
for j, k in ((0, "nfl"), (1, "ptau217"), (2, "ab42_40"), (5, "amyloid"), (6, "tau")): Y[rows, j] = marks[:, mk.index(k)]
Y[rows[tested], 3] = S232.composite(today[tested], names=list(G.SCORES))[0]; Y[:, 4] = apoe
full = np.isfinite(Y[:, :4]).all(1); unseen = np.arange(n) >= ntr
say("stage 434's cohort", len(rows), "(1129 wanted) | all four", int(full.sum()), "(613 wanted) | of them seen by no network", int((full & unseen).sum()), "(177 wanted)")
assert (len(rows), int(full.sum()), int((full & unseen).sum())) == (1129, 613, 177), "other people than stage 456's"

# FreeSurfer measures: stage 371's table (log, beside head size, standardized on the training people), the ones stage 456's made-up markers use
values, close, _ = A.load_anchors(anc, manifest=man)
nm, rt, rh, xt, xh, _, _ = O.table(raw, cols, parts[0], np.concatenate(parts[1:]), {s for s in values if s in close})
yt, yh, _, _ = O.own(xt, xh, 0); fr = np.concatenate([rt, ntr + rh]); fy = np.vstack([yt, yh]); order = [c["name"] for c in json.loads((here / "stage371/measures371.json").read_text())["measures"]]; assert set(order) == set(nm) and len(fr) == 982
words = json.loads((here / "stage156/measure_names.json").read_text()); lab = {words[c]: c for c in order if c in words}
known = [lab[m] for m in json.loads((here / "stage361/score.json").read_text())["measures"]]
whole = ["ST154SV", "ST152SV", "ST37SV", "ST96SV"]; whole = [next(c for c in order if w in c) for w in whole] + [c for c in order if c.endswith("TA")]
use = list(dict.fromkeys(known + whole)); X = np.full((n, len(use)), np.nan); X[fr] = fy[:, [list(nm).index(c) for c in use]]
say("FreeSurfer: people", len(fr), "| measures with a known place", len(known), "| with the parts of the four whole-brain ones", len(use), "| of the 613 / 177 with FreeSurfer", int(np.isfinite(X[full]).all(1).sum()), "/", int(np.isfinite(X[full & unseen]).all(1).sum()))

# BMI, and the scanner: site and the scanner's maker, model and field strength (UC Davis's table, the visit nearest the T1; else the scan's protocol name)
vit = ML.rows_by_subject(ND / "VITALS_10Dec2026.csv", ("VISDATE", "USERDATE"))
def measure(what, unit, factor):
    def value(r): v = ML.number(r.get(what)); return None if not v or v < 0 or r.get(unit) not in ("1", "2") else v * (factor if r[unit] == "1" else 1.0)  # noqa: E702
    return value
got = lambda s, v, w: G.nearest(vit.get(s, []), when[s], -w, w, v)[0] if s in when else np.nan
kg = np.array([got(s, measure("VSWEIGHT", "VSWTUNIT", .45359237), 730) for s in ids], float); m_ = np.array([got(s, measure("VSHEIGHT", "VSHTUNIT", 2.54), 36500) for s in ids], float) / 100
bmi = kg / m_**2; bmi[(bmi < 12) | (bmi > 70)] = np.nan
def scanner(s):
    v = near(s, lambda r: " ".join(r[k].strip().upper() for k in ("MANUFACTURER", "MANUFACTURERSMODELNAME", "MAGNETICFIELDSTRENGTH")) if r["MANUFACTURERSMODELNAME"].strip() else None)
    return (s[:3], v, "model") if isinstance(v, str) else (s[:3], AU.family(mani[s]["t1_file"]), "protocol")
sc = [scanner(s) for s in ids]; say("scanner from", dict(Counter(x[2] for x in sc))); keys = sorted(set(sc)); r = np.random.default_rng(459).permutation(len(keys)); code = {k: f"g{r[i]:03d}" for i, k in enumerate(keys)}
grp = np.where(~unseen, "train", np.where(full & unseen, "unseen177", "other"))
np.savez(W / "people.npz", scanner=np.array([code[x] for x in sc]), age=age, sex=sex, head=head, education=edu, bmi=bmi, markers=Y, marker_names=np.array(names), measures=X, measure_names=np.array(use), group=grp)
ok = np.isfinite(age) & np.isfinite(sex) & np.isfinite(head); say("without age", int((~np.isfinite(age)).sum()), "| sex", int((~np.isfinite(sex)).sum()), "| head size", int((~np.isfinite(head)).sum()), "| any", int((~ok).sum()), dict(Counter(grp[~ok])))
say("with", {k: int(np.isfinite(v).sum()) for k, v in (("education", edu), ("BMI", bmi))}, "PEOPLE DONE")
