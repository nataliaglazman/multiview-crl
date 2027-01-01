"""Stage 324, design only: what was run on the login node (standard library) for direct.json: `python3 -I - adni < login324.py`.
Direct measurements by left-right pair of regions; prints counts and covariances over people (and over resamples of them), nothing a person.
PART 1: the people with tau PET, amyloid PET and FreeSurfer. Made by a generator, so the lists are written out."""
PART = 1
"""Counts only (standard library, login node): how many of the bank's people have age, sex, APOE4, today's ten scores, each biomarker,
and the ten scores again about two years later. Prints totals, never a person."""
import csv, math, re, sys
from collections import Counter
from datetime import date
from pathlib import Path
from statistics import median

A = Path(sys.argv[1])
csv.field_size_limit(10**7)


def parse_date(t):
    t = t.strip()
    if "/" in t:
        m, d, y = (int(x) for x in t.split("/"))
        return date(y, m, d)
    return date.fromisoformat(t[:10])


scan = lambda f: re.sub(r"(_brain_stripped|_brain)?\.nii\.gz$", ".nii.gz", f)
rows = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
table = {r["subject"]: r for r in rows(A / "stage105/anchors.csv")}
main = {}
for m in rows(A / "bank_n4_96/manifest.csv"):
    r = table.get(m["subject"])
    if str(m.get("excluded", "0")) not in ("0", "") or r is None or (scan(r["t1_file"]), scan(r["flair_file"])) != (scan(m["t1_file"]), scan(m["flair_file"])):
        continue
    if r["pair_gap_days"] == "" or int(float(r["pair_gap_days"])) > 30 or not r["t1_date"]:
        continue
    main[m["subject"]] = (parse_date(r["t1_date"]), m["split"], (m.get("group") or "").strip())


def number(t):
    try:
        v = float(t)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v >= 0 else None


def log(t):
    v = number(t)
    return math.log(v) if v else None


cov = {}
for r in rows(A / "stage112b/demographics.csv"):
    s = cov.setdefault(r["PTID"], {})
    if r["PTGENDER"] in ("1", "2"):
        s["male"] = r["PTGENDER"] == "1"
    if re.fullmatch(r"\d+/\d+", r["PTDOB"].strip()):
        s["dob"] = 1
for r in rows(A / "stage112b/apoe.csv"):
    al = r["GENOTYPE"].strip().split("/")
    if len(al) == 2 and all(a in "234" for a in al):
        cov.setdefault(r["PTID"], {})["apoe4"] = al.count("4")
base = {s for s in main if len(cov.get(s, {})) == 3}


def dated(path, cols):
    out = {}
    for r in rows(path):
        s = (r.get("PTID") or "").strip()
        if s not in main:
            continue
        for c in cols:
            if (r.get(c) or "").strip():
                try:
                    out.setdefault(s, []).append((parse_date(r[c]), r))
                except ValueError:
                    pass
                break
    return out


def near(rs, target, lo, hi, value):
    """The value nearest to `target` days after the T1, among visits lo..hi days after it."""
    best = None
    for gap, v in ((d, value(r)) for d, r in rs):
        if v is None or not lo <= gap <= hi:
            continue
        if best is None or abs(gap - target) < best[0]:
            best = (abs(gap - target), v, gap)
    return best and best[1:]


T = A / "stage146/tables"
V = ("VISDATE", "USERDATE")
get = lambda c: (lambda r: number(r.get(c)))
def ravlt(r):
    p = [number(r.get(f"AVTOT{i}")) for i in range(1, 6)]
    return sum(p) if None not in p else None
def mm(r):
    v = number(r.get("MMSCORE"))
    return v if v is not None and v <= 30 else None
nb = dated(T / "neurobat.csv", V)
SC = {"mmse": (dated(A / "stage115/mmse.csv", V), mm), "adas13": (dated(T / "adas.csv", V), get("TOTAL13")), "cdrsb": (dated(T / "cdr.csv", V), get("CDRSB")),
      "faq": (dated(T / "faq.csv", V), get("FAQTOTAL")), "moca": (dated(T / "moca.csv", V), get("MOCA")), "ravlt_immediate": (nb, ravlt), "ravlt_delayed": (nb, get("AVDEL30MIN")),
      "logical_memory_delayed": (nb, get("LDELTOTAL")), "animal_fluency": (nb, get("CATANIMSC")), "trails_b": (nb, lambda r: log(r.get("TRABSCOR")))}
days = {k: {s: [((d - main[s][0]).days, r) for d, r in v] for s, v in t.items()} for k, (t, _) in SC.items()}
AREAS = [('LeftEntorhinal', 'CTX_LH_ENTORHINAL_SUVR', 'ST24TA', 'ST24CV'), ('RightEntorhinal', 'CTX_RH_ENTORHINAL_SUVR', 'ST83TA', 'ST83CV'), ('LeftParahippocampal', 'CTX_LH_PARAHIPPOCAMPAL_SUVR', 'ST44TA', 'ST44CV'), ('RightParahippocampal', 'CTX_RH_PARAHIPPOCAMPAL_SUVR', 'ST103TA', 'ST103CV'), ('LeftFusiform', 'CTX_LH_FUSIFORM_SUVR', 'ST26TA', 'ST26CV'), ('RightFusiform', 'CTX_RH_FUSIFORM_SUVR', 'ST85TA', 'ST85CV'), ('LeftInferiorTemporal', 'CTX_LH_INFERIORTEMPORAL_SUVR', 'ST32TA', 'ST32CV'), ('RightInferiorTemporal', 'CTX_RH_INFERIORTEMPORAL_SUVR', 'ST91TA', 'ST91CV'), ('LeftMiddleTemporal', 'CTX_LH_MIDDLETEMPORAL_SUVR', 'ST40TA', 'ST40CV'), ('RightMiddleTemporal', 'CTX_RH_MIDDLETEMPORAL_SUVR', 'ST99TA', 'ST99CV'), ('LeftSuperiorTemporal', 'CTX_LH_SUPERIORTEMPORAL_SUVR', 'ST58TA', 'ST58CV'), ('RightSuperiorTemporal', 'CTX_RH_SUPERIORTEMPORAL_SUVR', 'ST117TA', 'ST117CV'), ('LeftTransverseTemporal', 'CTX_LH_TRANSVERSETEMPORAL_SUVR', 'ST62TA', 'ST62CV'), ('RightTransverseTemporal', 'CTX_RH_TRANSVERSETEMPORAL_SUVR', 'ST121TA', 'ST121CV'), ('LeftTemporalPole', 'CTX_LH_TEMPORALPOLE_SUVR', 'ST60TA', 'ST60CV'), ('RightTemporalPole', 'CTX_RH_TEMPORALPOLE_SUVR', 'ST119TA', 'ST119CV'), ('LeftInsula', 'CTX_LH_INSULA_SUVR', 'ST129TA', 'ST129CV'), ('RightInsula', 'CTX_RH_INSULA_SUVR', 'ST130TA', 'ST130CV'), ('LeftPosteriorCingulate', 'CTX_LH_POSTERIORCINGULATE_SUVR', 'ST50TA', 'ST50CV'), ('RightPosteriorCingulate', 'CTX_RH_POSTERIORCINGULATE_SUVR', 'ST109TA', 'ST109CV'), ('LeftIsthmusCingulate', 'CTX_LH_ISTHMUSCINGULATE_SUVR', 'ST34TA', 'ST34CV'), ('RightIsthmusCingulate', 'CTX_RH_ISTHMUSCINGULATE_SUVR', 'ST93TA', 'ST93CV'), ('LeftRostralAnteriorCingulate', 'CTX_LH_ROSTRALANTERIORCINGULATE_SUVR', 'ST54TA', 'ST54CV'), ('RightRostralAnteriorCingulate', 'CTX_RH_ROSTRALANTERIORCINGULATE_SUVR', 'ST113TA', 'ST113CV'), ('LeftCuneus', 'CTX_LH_CUNEUS_SUVR', 'ST23TA', 'ST23CV'), ('RightCuneus', 'CTX_RH_CUNEUS_SUVR', 'ST82TA', 'ST82CV'), ('LeftPericalcarine', 'CTX_LH_PERICALCARINE_SUVR', 'ST48TA', 'ST48CV'), ('RightPericalcarine', 'CTX_RH_PERICALCARINE_SUVR', 'ST107TA', 'ST107CV'), ('LeftLingual', 'CTX_LH_LINGUAL_SUVR', 'ST38TA', 'ST38CV'), ('RightLingual', 'CTX_RH_LINGUAL_SUVR', 'ST97TA', 'ST97CV'), ('LeftLateralOccipital', 'CTX_LH_LATERALOCCIPITAL_SUVR', 'ST35TA', 'ST35CV'), ('RightLateralOccipital', 'CTX_RH_LATERALOCCIPITAL_SUVR', 'ST94TA', 'ST94CV'), ('LeftInferiorParietal', 'CTX_LH_INFERIORPARIETAL_SUVR', 'ST31TA', 'ST31CV'), ('RightInferiorParietal', 'CTX_RH_INFERIORPARIETAL_SUVR', 'ST90TA', 'ST90CV'), ('LeftSuperiorParietal', 'CTX_LH_SUPERIORPARIETAL_SUVR', 'ST57TA', 'ST57CV'), ('RightSuperiorParietal', 'CTX_RH_SUPERIORPARIETAL_SUVR', 'ST116TA', 'ST116CV'), ('LeftSupramarginal', 'CTX_LH_SUPRAMARGINAL_SUVR', 'ST59TA', 'ST59CV'), ('RightSupramarginal', 'CTX_RH_SUPRAMARGINAL_SUVR', 'ST118TA', 'ST118CV'), ('LeftPrecuneus', 'CTX_LH_PRECUNEUS_SUVR', 'ST52TA', 'ST52CV'), ('RightPrecuneus', 'CTX_RH_PRECUNEUS_SUVR', 'ST111TA', 'ST111CV'), ('LeftPostcentral', 'CTX_LH_POSTCENTRAL_SUVR', 'ST49TA', 'ST49CV'), ('RightPostcentral', 'CTX_RH_POSTCENTRAL_SUVR', 'ST108TA', 'ST108CV'), ('LeftPrecentral', 'CTX_LH_PRECENTRAL_SUVR', 'ST51TA', 'ST51CV'), ('RightPrecentral', 'CTX_RH_PRECENTRAL_SUVR', 'ST110TA', 'ST110CV'), ('LeftSuperiorFrontal', 'CTX_LH_SUPERIORFRONTAL_SUVR', 'ST56TA', 'ST56CV'), ('RightSuperiorFrontal', 'CTX_RH_SUPERIORFRONTAL_SUVR', 'ST115TA', 'ST115CV'), ('LeftParsOpercularis', 'CTX_LH_PARSOPERCULARIS_SUVR', 'ST45TA', 'ST45CV'), ('RightParsOpercularis', 'CTX_RH_PARSOPERCULARIS_SUVR', 'ST104TA', 'ST104CV'), ('LeftParsTriangularis', 'CTX_LH_PARSTRIANGULARIS_SUVR', 'ST47TA', 'ST47CV'), ('RightParsTriangularis', 'CTX_RH_PARSTRIANGULARIS_SUVR', 'ST106TA', 'ST106CV'), ('LeftParsOrbitalis', 'CTX_LH_PARSORBITALIS_SUVR', 'ST46TA', 'ST46CV'), ('RightParsOrbitalis', 'CTX_RH_PARSORBITALIS_SUVR', 'ST105TA', 'ST105CV'), ('LeftLateralOrbitofrontal', 'CTX_LH_LATERALORBITOFRONTAL_SUVR', 'ST36TA', 'ST36CV'), ('RightLateralOrbitofrontal', 'CTX_RH_LATERALORBITOFRONTAL_SUVR', 'ST95TA', 'ST95CV'), ('LeftMedialOrbitofrontal', 'CTX_LH_MEDIALORBITOFRONTAL_SUVR', 'ST39TA', 'ST39CV'), ('RightMedialOrbitofrontal', 'CTX_RH_MEDIALORBITOFRONTAL_SUVR', 'ST98TA', 'ST98CV')]
import json
from statistics import NormalDist
out = {}
WINDOW = 365
near_row = lambda rs, when, ok: min(((abs((d - when).days), i, r) for i, (d, r) in enumerate(rs) if abs((d - when).days) <= WINDOW and ok(r)), default=(0, 0, None))[2]
tau_t, amy_t = dated(T / "tau_pet.csv", ("SCANDATE",)), dated(A / "stage173/tables/UCBERKELEY_AMY_6MM_10Dec2026.csv", ("SCANDATE",))
ok_tau = lambda r: (r.get("TRACER") or "").strip() == "FTP" and (r.get("qc_flag") or "").strip() == "2" and all(number(r.get(a[1])) for a in AREAS)
ok_amy = lambda r: (r.get("qc_flag") or "").strip() == "2" and all(number(r.get(a[1])) for a in AREAS)
fs = {}
for r in rows(A / "stage138/freesurfer.csv"):
    if r["PTID"] in main and table[r["PTID"]]["fs_imageuid"] and float(r["IMAGEUID"]) == float(table[r["PTID"]]["fs_imageuid"]): fs[r["PTID"]] = r
dob = {r["PTID"]: r["PTDOB"].strip() for r in rows(A / "stage112b/demographics.csv") if re.fullmatch(r"\d+/\d+", r["PTDOB"].strip())}
age = lambda s: (main[s][0] - date(int(dob[s].split("/")[1]), int(dob[s].split("/")[0]), 15)).days / 365.25
people = {}
for s in sorted(base):
    t, a, f = near_row(tau_t.get(s, []), main[s][0], ok_tau), near_row(amy_t.get(s, []), main[s][0], ok_amy), fs.get(s)
    if f is not None and not all(number(f.get(c)) for x in AREAS for c in x[2:]): f = None
    icv = number(table[s].get("icv")) if "icv" in table[s] else None
    people[s] = (t, a, f)
print(json.dumps({"counts": {"base": len(base), "tau": sum(v[0] is not None for v in people.values()), "amyloid": sum(v[1] is not None for v in people.values()), "freesurfer": sum(v[2] is not None for v in people.values()),
      "tau and freesurfer": sum(v[0] is not None and v[2] is not None for v in people.values()), "all three": sum(None not in v for v in people.values())}, "anchor columns": list(next(iter(table.values())))}))

import random, math, array
SHARE = {'LeftHippocampus': [0.0, 0.0, 0.314, 0.0, 0.04, 0.0, 0.0, 0.0, 0.0, 0.6443, 0.0, 0.0, 0.0018, 0.0, 0.0, 0.0], 'RightHippocampus': [0.0, 0.0, 0.2577, 0.0, 0.0, 0.0, 0.1782, 0.0, 0.0, 0.0, 0.5642, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftAmygdala': [0.0, 0.0, 0.0516, 0.0, 0.0, 0.0, 0.0, 0.0002, 0.0, 0.9483, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'RightAmygdala': [0.0, 0.0, 0.0391, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9609, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftCaudate': [0.0, 0.0036, 0.3966, 0.3176, 0.0, 0.0, 0.0, 0.2704, 0.0, 0.0105, 0.0, 0.0, 0.0, 0.0012, 0.0, 0.0], 'RightCaudate': [0.1091, 0.0, 0.4213, 0.0001, 0.0, 0.3557, 0.0, 0.0, 0.0, 0.0, 0.0919, 0.0001, 0.0, 0.0219, 0.0, 0.0], 'LeftPutamen': [0.0, 0.0003, 0.1754, 0.0325, 0.002, 0.0, 0.0, 0.1987, 0.0, 0.5911, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'RightPutamen': [0.0607, 0.0, 0.1436, 0.0, 0.0, 0.0131, 0.0005, 0.0, 0.0, 0.0, 0.7821, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftPallidum': [0.0, 0.0, 0.6611, 0.0, 0.0, 0.0, 0.0, 0.0035, 0.0, 0.3354, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'RightPallidum': [0.0035, 0.0, 0.4788, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5177, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftThalamus': [0.0, 0.0, 0.9998, 0.0, 0.0001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'RightThalamus': [0.0, 0.0, 0.9996, 0.0, 0.0, 0.0, 0.0003, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftAccumbensArea': [0.0, 0.0, 0.379, 0.3497, 0.0, 0.0, 0.0, 0.003, 0.0, 0.2679, 0.0, 0.0, 0.0, 0.0004, 0.0, 0.0], 'RightAccumbensArea': [0.0002, 0.0, 0.2056, 0.0012, 0.0, 0.0749, 0.0, 0.0, 0.0, 0.0, 0.716, 0.0, 0.0, 0.0021, 0.0, 0.0], 'LeftVentralDC': [0.0, 0.0, 0.9701, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0299, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'RightVentralDC': [0.0, 0.0, 0.9702, 0.0, 0.0, 0.0, 0.0001, 0.0, 0.0, 0.0, 0.0297, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftLateralVentricle': [0.0, 0.0063, 0.6166, 0.1209, 0.124, 0.0, 0.0, 0.0588, 0.0001, 0.0001, 0.0, 0.0, 0.0046, 0.0225, 0.0, 0.0462], 'RightLateralVentricle': [0.0221, 0.0002, 0.6313, 0.0071, 0.0, 0.1094, 0.1272, 0.0, 0.0149, 0.0, 0.0008, 0.0347, 0.0, 0.0521, 0.0, 0.0], 'LeftInferiorLateralVentricle': [0.0, 0.0, 0.0551, 0.0, 0.1632, 0.0, 0.0, 0.0, 0.0, 0.7812, 0.0, 0.0, 0.0005, 0.0, 0.0, 0.0], 'RightInferiorLateralVentricle': [0.0, 0.0, 0.0522, 0.0, 0.0, 0.0, 0.2392, 0.0, 0.0, 0.0, 0.7087, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftCerebellumCortex': [0.0, 0.0, 0.0299, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0205, 0.0029, 0.0, 0.0, 0.8932, 0.0, 0.0533, 0.0002], 'RightCerebellumCortex': [0.0, 0.0, 0.0226, 0.0, 0.0, 0.0, 0.0539, 0.0, 0.221, 0.0, 0.0001, 0.0, 0.0, 0.0, 0.7024, 0.0], 'LeftCerebellumWM': [0.0, 0.0, 0.0461, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0009, 0.0242, 0.0, 0.0, 0.857, 0.0, 0.0718, 0.0], 'RightCerebellumWM': [0.0, 0.0, 0.0146, 0.0, 0.0, 0.0, 0.0006, 0.0, 0.0279, 0.0, 0.0005, 0.0, 0.0, 0.0, 0.9563, 0.0], 'LeftEntorhinal': [0.0, 0.0, 0.0055, 0.0, 0.0, 0.0, 0.0, 0.0019, 0.0, 0.9926, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'RightEntorhinal': [0.0, 0.0, 0.0026, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9974, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftParahippocampal': [0.0, 0.0, 0.2952, 0.0, 0.003, 0.0, 0.0, 0.0, 0.0, 0.6637, 0.0, 0.0, 0.038, 0.0, 0.0, 0.0], 'RightParahippocampal': [0.0, 0.0, 0.264, 0.0, 0.0, 0.0, 0.0657, 0.0, 0.0, 0.0, 0.6237, 0.0, 0.0, 0.0, 0.0466, 0.0], 'LeftFusiform': [0.0, 0.0, 0.0078, 0.0, 0.012, 0.0, 0.0, 0.0, 0.0525, 0.2637, 0.0, 0.0, 0.644, 0.0, 0.0, 0.02], 'RightFusiform': [0.0, 0.0, 0.0094, 0.0, 0.0, 0.0, 0.3969, 0.0, 0.3091, 0.0, 0.2106, 0.0, 0.0, 0.0, 0.0739, 0.0], 'LeftInferiorTemporal': [0.0, 0.0, 0.0, 0.0, 0.1456, 0.0, 0.0, 0.0, 0.0, 0.501, 0.0, 0.0, 0.3525, 0.0, 0.0, 0.0009], 'RightInferiorTemporal': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6049, 0.0, 0.0, 0.0, 0.395, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftMiddleTemporal': [0.0, 0.0, 0.0, 0.0, 0.6151, 0.0, 0.0, 0.0007, 0.0, 0.3694, 0.0, 0.0, 0.0082, 0.0, 0.0, 0.0065], 'RightMiddleTemporal': [0.0001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7232, 0.0, 0.0002, 0.0, 0.2749, 0.0016, 0.0, 0.0, 0.0, 0.0], 'LeftSuperiorTemporal': [0.0, 0.0, 0.0008, 0.0, 0.6535, 0.0, 0.0, 0.0087, 0.0, 0.3368, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0001], 'RightSuperiorTemporal': [0.0276, 0.0, 0.0008, 0.0, 0.0, 0.0, 0.6427, 0.0, 0.0, 0.0, 0.3285, 0.0004, 0.0, 0.0, 0.0, 0.0], 'LeftTransverseTemporal': [0.0, 0.0, 0.0029, 0.0, 0.8905, 0.0, 0.0, 0.0076, 0.0, 0.0989, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'RightTransverseTemporal': [0.1959, 0.0, 0.0161, 0.0, 0.0, 0.0, 0.6307, 0.0, 0.0, 0.0, 0.1571, 0.0001, 0.0, 0.0, 0.0, 0.0], 'LeftTemporalPole': [0.0, 0.0, 0.0, 0.0001, 0.0, 0.0, 0.0, 0.0083, 0.0, 0.9916, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'RightTemporalPole': [0.0015, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9985, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftInsula': [0.0, 0.0, 0.0115, 0.0765, 0.096, 0.0, 0.0, 0.2423, 0.0, 0.5738, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'RightInsula': [0.1898, 0.0, 0.0138, 0.0, 0.0, 0.1004, 0.025, 0.0, 0.0, 0.0, 0.6709, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftPosteriorCingulate': [0.0, 0.2866, 0.251, 0.0006, 0.0, 0.0, 0.0, 0.0041, 0.0, 0.0, 0.0, 0.0007, 0.0, 0.4569, 0.0, 0.0], 'RightPosteriorCingulate': [0.0114, 0.1921, 0.2991, 0.0001, 0.0, 0.0001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0056, 0.0, 0.4917, 0.0, 0.0], 'LeftIsthmusCingulate': [0.0, 0.2577, 0.6607, 0.0, 0.0003, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0196, 0.0011, 0.0, 0.0, 0.0606], 'RightIsthmusCingulate': [0.0, 0.132, 0.6396, 0.0, 0.0, 0.0, 0.0041, 0.0, 0.0015, 0.0, 0.0, 0.2223, 0.0, 0.0, 0.0, 0.0005], 'LeftRostralAnteriorCingulate': [0.0, 0.0, 0.0, 0.8218, 0.0, 0.0, 0.0, 0.0001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1781, 0.0, 0.0], 'RightRostralAnteriorCingulate': [0.0, 0.0, 0.0001, 0.3456, 0.0, 0.4257, 0.0, 0.0, 0.0, 0.0, 0.0002, 0.0, 0.0, 0.2284, 0.0, 0.0], 'LeftCuneus': [0.0, 0.0, 0.0018, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2002, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.798], 'RightCuneus': [0.0, 0.0, 0.0088, 0.0, 0.0, 0.0, 0.0008, 0.0, 0.4056, 0.0, 0.0, 0.2694, 0.0, 0.0, 0.0, 0.3155], 'LeftPericalcarine': [0.0, 0.0, 0.0038, 0.0, 0.0004, 0.0, 0.0, 0.0, 0.3929, 0.0, 0.0, 0.0, 0.0029, 0.0, 0.0, 0.6], 'RightPericalcarine': [0.0, 0.0, 0.0242, 0.0, 0.0, 0.0, 0.0063, 0.0, 0.9335, 0.0, 0.0, 0.0175, 0.0, 0.0, 0.0, 0.0185], 'LeftLingual': [0.0, 0.0, 0.1511, 0.0, 0.0075, 0.0, 0.0, 0.0, 0.444, 0.0, 0.0, 0.0, 0.3041, 0.0, 0.0, 0.0933], 'RightLingual': [0.0, 0.0, 0.1726, 0.0, 0.0, 0.0, 0.0771, 0.0, 0.7271, 0.0, 0.0, 0.0002, 0.0, 0.0, 0.0191, 0.004], 'LeftLateralOccipital': [0.0, 0.0, 0.0, 0.0, 0.0499, 0.0, 0.0, 0.0, 0.0987, 0.0, 0.0, 0.0, 0.2099, 0.0, 0.0, 0.6415], 'RightLateralOccipital': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2415, 0.0, 0.5453, 0.0, 0.0, 0.2115, 0.0, 0.0, 0.0005, 0.0007], 'LeftInferiorParietal': [0.0, 0.0133, 0.0, 0.0, 0.4311, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5556], 'RightInferiorParietal': [0.0003, 0.0, 0.0, 0.0, 0.0, 0.0, 0.237, 0.0, 0.0001, 0.0, 0.0, 0.7625, 0.0, 0.0, 0.0, 0.0], 'LeftSuperiorParietal': [0.0, 0.4879, 0.0, 0.0, 0.0636, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0008, 0.0, 0.0, 0.0, 0.4477], 'RightSuperiorParietal': [0.0038, 0.011, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0004, 0.0, 0.0, 0.9848, 0.0, 0.0, 0.0, 0.0], 'LeftSupramarginal': [0.0, 0.016, 0.0002, 0.0, 0.9741, 0.0, 0.0, 0.0005, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0091], 'RightSupramarginal': [0.4706, 0.0, 0.0013, 0.0, 0.0, 0.0, 0.2504, 0.0, 0.0, 0.0, 0.0, 0.2777, 0.0, 0.0, 0.0, 0.0], 'LeftPrecuneus': [0.0, 0.2686, 0.0699, 0.0, 0.0012, 0.0, 0.0, 0.0, 0.0016, 0.0, 0.0, 0.0769, 0.0004, 0.0, 0.0, 0.5814], 'RightPrecuneus': [0.0, 0.0868, 0.1045, 0.0, 0.0, 0.0, 0.0063, 0.0, 0.0298, 0.0, 0.0, 0.7095, 0.0, 0.0, 0.0, 0.0631], 'LeftPostcentral': [0.0, 0.4903, 0.0, 0.0, 0.2932, 0.0, 0.0, 0.2143, 0.0, 0.0001, 0.0, 0.0003, 0.0, 0.0, 0.0, 0.0018], 'RightPostcentral': [0.6343, 0.1255, 0.0, 0.0, 0.0, 0.0, 0.0014, 0.0, 0.0, 0.0, 0.0001, 0.2386, 0.0, 0.0, 0.0, 0.0], 'LeftPrecentral': [0.0, 0.4056, 0.0, 0.0, 0.0052, 0.0, 0.0, 0.5868, 0.0, 0.0022, 0.0, 0.0002, 0.0, 0.0, 0.0, 0.0], 'RightPrecentral': [0.8287, 0.1412, 0.0, 0.0, 0.0, 0.0003, 0.0, 0.0, 0.0, 0.0, 0.0107, 0.0185, 0.0, 0.0006, 0.0, 0.0], 'LeftSuperiorFrontal': [0.0, 0.1585, 0.0014, 0.2772, 0.0, 0.0, 0.0, 0.053, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5098, 0.0, 0.0], 'RightSuperiorFrontal': [0.0497, 0.0564, 0.0016, 0.0401, 0.0, 0.2887, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0007, 0.0, 0.5627, 0.0, 0.0], 'LeftParsOpercularis': [0.0, 0.0009, 0.0, 0.0471, 0.0, 0.0, 0.0, 0.8774, 0.0, 0.0746, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'RightParsOpercularis': [0.4571, 0.0, 0.0, 0.0, 0.0, 0.3201, 0.0, 0.0, 0.0, 0.0, 0.2228, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftParsTriangularis': [0.0, 0.0, 0.0, 0.4453, 0.0, 0.0, 0.0, 0.5339, 0.0, 0.0208, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'RightParsTriangularis': [0.0296, 0.0, 0.0, 0.0, 0.0, 0.9376, 0.0, 0.0, 0.0, 0.0, 0.0328, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftParsOrbitalis': [0.0, 0.0, 0.0, 0.7684, 0.0, 0.0, 0.0, 0.0512, 0.0, 0.1804, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'RightParsOrbitalis': [0.0084, 0.0, 0.0, 0.0, 0.0, 0.8004, 0.0, 0.0, 0.0, 0.0, 0.1913, 0.0, 0.0, 0.0, 0.0, 0.0], 'LeftLateralOrbitofrontal': [0.0, 0.0, 0.0, 0.7078, 0.0, 0.0, 0.0, 0.0098, 0.0, 0.2818, 0.0, 0.0, 0.0, 0.0005, 0.0, 0.0], 'RightLateralOrbitofrontal': [0.0005, 0.0, 0.0, 0.0, 0.0, 0.6586, 0.0, 0.0, 0.0, 0.0, 0.3401, 0.0, 0.0, 0.0007, 0.0, 0.0], 'LeftMedialOrbitofrontal': [0.0, 0.0, 0.025, 0.8322, 0.0, 0.0, 0.0, 0.0025, 0.0, 0.1302, 0.0047, 0.0, 0.0, 0.0054, 0.0, 0.0], 'RightMedialOrbitofrontal': [0.0, 0.0, 0.0163, 0.3683, 0.0, 0.3422, 0.0, 0.0, 0.0, 0.0, 0.2678, 0.0, 0.0, 0.0054, 0.0, 0.0]}
ICV = next(c for c in ("ST10CV", "EstimatedTotalIntraCranialVol") if c in next(iter(fs.values())))
size = [sum(float(people[s][2][a[3]]) for s in people if people[s][2] is not None) / sum(v[2] is not None for v in people.values()) for a in AREAS]
S = [SHARE[a[0]] for a in AREAS]; home = [max(range(16), key=lambda r: S[i][r]) for i in range(len(AREAS))]; REG = sorted({home[i] for i in range(len(AREAS)) if S[i][home[i]] >= .5})
W = [[size[i] * S[i][r] for i in range(len(AREAS))] for r in REG]; W = [[w / sum(row) for w in row] for row in W]
print("regions", REG, "cortex mm3", [round(sum(size[i] * S[i][r] for i in range(len(AREAS)))) for r in REG])
dot = lambda w, v: sum(a * b for a, b in zip(w, v))

PAIRS = [(3, 5), (4, 6), (7, 0), (9, 10), (15, 11)]
STEM = [a[0][4:] for a in AREAS if a[0].startswith("Left")]; at = {a[0]: i for i, a in enumerate(AREAS)}
BOTH = [[(SHARE["Left" + s][l] + SHARE["Right" + s][r]) / 2 for s in STEM] for l, r in PAIRS]  # the same weights on both sides
half = [(size[at["Left" + s]] + size[at["Right" + s]]) / 2 for s in STEM]
WB = [[w * v for w, v in zip(row, half)] for row in BOTH]; WB = [[w / sum(row) for w in row] for row in WB]
def line(s, kind):
    t, a, f = people[s]; out = [age(s), float(cov[s]["male"]), float(cov[s]["apoe4"])]
    side = lambda v, w, h: sum(x * v[at[h + s]] for x, s in zip(w, STEM))
    pet = lambda r: [math.log(float(r[x[1]])) for x in AREAS]
    vol = [float(f[x[3]]) for x in AREAS] if kind != "pipeline" else [float(t[x[1].replace("SUVR", "VOLUME")]) for x in AREAS]
    V = [(side(vol, w, "Left"), side(vol, w, "Right")) for w in BOTH]; T = [(side(pet(t), w, "Left"), side(pet(t), w, "Right")) for w in WB]
    out += [math.log(l / r) for l, r in V] + [l - r for l, r in T] + [(l + r) / 2 for l, r in T]
    if kind == "three": A_ = [(side(pet(a), w, "Left"), side(pet(a), w, "Right")) for w in WB]; out += [l - r for l, r in A_] + [(l + r) / 2 for l, r in A_]
    return out
def ranks(col):
    if len(set(col)) <= 3: return col
    o = sorted(range(len(col)), key=lambda i: col[i]); z = [0.0] * len(col)
    for k, i in enumerate(o): z[i] = NormalDist().inv_cdf((k + 0.5) / len(col))
    return z
def cross(x, times):
    p = len(x[0]); use = [(m, r) for m, r in zip(times, x) if m]; n = sum(times); mu = [sum(m * r[j] for m, r in use) / n for j in range(p)]
    return [[sum(m * r[i] * r[j] for m, r in use) / n - mu[i] * mu[j] for j in range(i + 1)] for i in range(p)]
rnd = random.Random(324)
def report(word, use, kind, scale, boots):
    x = [line(s, kind) for s in use]; cols = list(zip(*x)); cols = [ranks(list(c)) if scale == "ranks" else c for c in cols]
    sd = [math.sqrt(sum((v - sum(c) / len(c)) ** 2 for v in c) / len(c)) for c in cols]; mu = [sum(c) / len(c) for c in cols]; x = [[(v - m) / d for v, m, d in zip(r, mu, sd)] for r in zip(*cols)]
    got = [cross(x, [1] * len(x))]
    for _ in range(boots):
        times = [0] * len(x)
        for _ in x: times[rnd.randrange(len(x))] += 1
        got.append(cross(x, times))
    print("BOOT " + word + " " + kind + " " + scale + " " + json.dumps({"n": len(x), "cov": [[[round(v, 5) for v in r] for r in m] for m in got]}))
import sys, time
t0 = time.time()
tf = [s for s, v in people.items() if v[0] is not None and v[2] is not None]; al = [s for s, v in people.items() if None not in v]
st = {s: (people[s][1].get("AMYLOID_STATUS") or "").strip() for s in al}
print("amyloid status", {k: sum(v == k for v in st.values()) for k in set(st.values())})

if PART == 0: report("all", tf, "two", "log", 200)
if PART == 1: report("all", al, "three", "log", 200)
if PART == 2: report("neg", [s for s in al if st[s] in ("0", "0.0")], "three", "log", 200); report("pos", [s for s in al if st[s] in ("1", "1.0")], "three", "log", 200)
if PART == 3: report("everyone", [s for s in people if people[s][0] is not None], "pipeline", "log", 200)
if PART == 4: report("near3y", [s for s in people if people[s][0] is not None], "pipeline", "log", 200)
print("SECONDS", round(time.time() - t0))
