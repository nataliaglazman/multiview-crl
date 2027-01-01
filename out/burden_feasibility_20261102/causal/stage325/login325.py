"""Stage 325, a second count on the login node, written apart from graph325.py (standard library only, one person at a time):

    ssh aicheadnode 'cd .../out/burden_feasibility_20261102 && python3 -I - adni' < login325.py > direct.json
    ssh aicheadnode 'cd .../out/burden_feasibility_20261102 && python3 -I - adni late' < login325.py > late.txt
    ssh aicheadnode 'cd .../out/burden_feasibility_20261102 && python3 -I - adni codes' < login325.py > codes.json

Prints totals over people, nothing per person: how many people there are, and the correlations of the nodes (APOE4, six biomarkers), age and
sex; the same with cognition for the people who have it; the same with FreeSurfer's log volumes for the people who have those. With "late"
(asked after the result): how the people with a biomarker one to two years from the scan differ from the others. With "codes" (for PC on
single regions): the correlations of the nodes, age and sex with the 16 regions' ten components, for each trained network, T1 and FLAIR.
"""
import csv
import json
import math
import random
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from statistics import NormalDist

A = Path(sys.argv[1])
csv.field_size_limit(10**7)
WINDOW, YEAR, SCORES_NEAR = 730, 365, 180


def rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def day(text):
    text = text.strip()
    if "/" in text:
        month, d, year = (int(v) for v in text.split("/"))
        return date(year, month, d)
    return date.fromisoformat(text[:10])


def num(text):
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v >= 0 else None


def ln(text):
    v = num(text)
    return math.log(v) if v else None


# --- who ---
same = lambda f: re.sub(r"(_brain_stripped|_brain)?\.nii\.gz$", ".nii.gz", f)  # noqa: E731
visit = {r["subject"]: r for r in rows(A / "stage105/anchors.csv")}
scan = {}
for m in rows(A / "bank_n4_96/manifest.csv"):
    r = visit.get(m["subject"])
    if (m.get("excluded") or "0") != "0" or r is None or same(r["t1_file"]) != same(m["t1_file"]) or same(r["flair_file"]) != same(m["flair_file"]):
        continue
    if r["pair_gap_days"] != "" and int(float(r["pair_gap_days"])) <= 30 and r["t1_date"]:
        scan[m["subject"]] = day(r["t1_date"])
in_bank = set()
for part in ("train", "val", "test"):
    raw = (A / f"bank_n4_96/{part}_ids.npy").read_bytes()
    body, wide = raw[raw.index(b"\n") + 1 :], re.search(rb"<U(\d+)", raw[:200])
    if wide:  # text of a fixed width, four bytes a letter
        size = 4 * int(wide[1])
        in_bank |= {body[i : i + size].decode("utf-32-le").rstrip("\0") for i in range(0, len(body), size)}
    else:  # pickled strings
        in_bank |= {x.decode() for x in re.findall(rb"\d{3}_S_\d{3,5}", body)}
who = {}
for r in rows(A / "stage112b/demographics.csv"):
    s = who.setdefault(r["PTID"], {})
    if r["PTGENDER"] in ("1", "2"):
        s["male"] = float(r["PTGENDER"] == "1")
    if re.fullmatch(r"\d+/\d+", r["PTDOB"].strip()):
        month, year = r["PTDOB"].strip().split("/")
        s["born"] = date(int(year), int(month), 15)
    try:
        if float(r["PTEDUCAT"]) >= 0:
            s["school"] = 1
    except ValueError:
        pass
for r in rows(A / "stage112b/apoe.csv"):
    alleles = r["GENOTYPE"].strip().split("/")
    if len(alleles) == 2 and set(alleles) <= {"2", "3", "4"}:
        who.setdefault(r["PTID"], {})["e4"] = alleles.count("4")
people = sorted(s for s in scan if s in in_bank and len(who.get(s, {})) == 4)


# --- values nearest the scan ---
def visits(path, *dates):
    out = {s: [] for s in people}
    for r in rows(path):
        s = (r.get("PTID") or "").strip()
        when = next((r[c] for c in dates if (r.get(c) or "").strip()), None)
        if s in out and when:
            try:
                out[s].append(((day(when) - scan[s]).days, r))
            except ValueError:
                pass
    return out


def near(table, value, most):
    got = {}
    for s, rs in table.items():
        for gap, r in rs:  # the first of two equally near ones
            v = value(r) if abs(gap) <= most and (s not in got or abs(gap) < got[s][0]) else None
            if v is not None:
                got[s] = (abs(gap), v)
    return {s: v for s, (_, v) in got.items()}


T = A / "stage146/tables"
blood, tau, amyloid = visits(A / "stage115/upenn_plasma.csv", "EXAMDATE"), visits(T / "tau_pet.csv", "SCANDATE"), visits(A / "stage173/tables/UCBERKELEY_AMY_6MM_10Dec2026.csv", "SCANDATE")


def centiloid(r):
    try:
        return float(r["CENTILOIDS"]) if r["qc_flag"].strip() == "2" else None
    except ValueError:
        return None


tau_ok = lambda r: r["TRACER"].strip() == "FTP" and r["qc_flag"].strip() == "2" and ln(r["META_TEMPORAL_SUVR"]) is not None  # noqa: E731
marks = [(amyloid, centiloid), (blood, lambda r: num(r["AB42_AB40_F"]) or None), (blood, lambda r: ln(r["pT217_F"])), (tau, lambda r: ln(r["META_TEMPORAL_SUVR"]) if tau_ok(r) else None),
         (blood, lambda r: ln(r["NfL_Q"])), (blood, lambda r: ln(r["GFAP_Q"]))]
found = [near(t, v, WINDOW) for t, v in marks]
six = [s for s in people if all(s in f for f in found)]
year = [near(t, v, YEAR) for t, v in marks]


def ranks(values):
    """Normal scores, ties at their middle rank."""
    order, out, i = sorted(range(len(values)), key=values.__getitem__), [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = NormalDist().inv_cdf(((i + j) / 2 + 0.5) / len(values))
        i = j + 1
    return out


def standard(v):
    mean = math.fsum(v) / len(v)
    size = math.sqrt(math.fsum((x - mean) ** 2 for x in v) / len(v))
    return [(x - mean) / size for x in v]


def table(columns):
    """The correlations of the columns (lists over people)."""
    z = [standard(c) for c in columns]
    return [[round(math.fsum(map(float.__mul__, a, b)) / len(a), 12) for b in z[: i + 1]] for i, a in enumerate(z)]


age = standard([(scan[s] - who[s]["born"]).days / 365.25 for s in six])
male = [who[s]["male"] for s in six]
nodes = [[float(who[s]["e4"]) for s in six], *(ranks([f[s] for s in six]) for f in found)]
base = [age, [x * x for x in age], male, [x * y for x, y in zip(age, male)]]
at = {s: i for i, s in enumerate(six)}

# --- cognition: the first component of ten scores over everyone who has them ---
V = ("VISDATE", "USERDATE")
tests = visits(T / "neurobat.csv", *V)
mm = lambda r: (lambda v: v if v is not None and v <= 30 else None)(num(r["MMSCORE"]))  # noqa: E731
words5 = lambda r: (lambda p: sum(p) if None not in p else None)([num(r[f"AVTOT{i}"]) for i in range(1, 6)])  # noqa: E731
ten = [near(t, v, SCORES_NEAR) for t, v in (
    (visits(A / "stage115/mmse.csv", *V), mm), (visits(T / "adas.csv", *V), lambda r: num(r["TOTAL13"])), (visits(T / "cdr.csv", *V), lambda r: num(r["CDRSB"])), (visits(T / "faq.csv", *V), lambda r: num(r["FAQTOTAL"])),
    (visits(T / "moca.csv", *V), lambda r: num(r["MOCA"])), (tests, words5), (tests, lambda r: num(r["AVDEL30MIN"])), (tests, lambda r: num(r["LDELTOTAL"])), (tests, lambda r: num(r["CATANIMSC"])), (tests, lambda r: ln(r["TRABSCOR"])))]
scored = [s for s in people if all(s in t for t in ten)]
z = [standard([t[s] for s in scored]) for t in ten]
c = [[math.fsum(map(float.__mul__, a, b)) for b in z] for a in z]
w = [1.0] * 10
for _ in range(500):
    w = [math.fsum(map(float.__mul__, row, w)) for row in c]
    size = math.sqrt(math.fsum(x * x for x in w))
    w = [x / size for x in w]
w = [x if w[1] > 0 else -x for x in w]  # more is worse, as in ADAS13
poor = {s: math.fsum(w[k] * z[k][i] for k in range(10)) for i, s in enumerate(scored)}
both = [s for s in six if s in poor]

# --- FreeSurfer's volumes from the tau PET table ---
COLUMN = {"HIPPOCAMPUS": "HIPPOCAMPUS", "AMYGDALA": "AMYGDALA", "CAUDATE": "CAUDATE", "PUTAMEN": "PUTAMEN", "PALLIDUM": "PALLIDUM", "THALAMUS": "THALAMUS_PROPER", "ACCUMBENSAREA": "ACCUMBENS_AREA", "VENTRALDC": "VENTRALDC",
          "LATERALVENTRICLE": "LATERAL_VENTRICLE", "INFERIORLATERALVENTRICLE": "INF_LAT_VENT", "CEREBELLUMCORTEX": "CEREBELLUM_CORTEX", "CEREBELLUMWM": "CEREBELLUM_WHITE_MATTER"}
wanted = []
for name in json.loads((A.parent / "stage320/homes.json").read_text())["structures"]:
    for side, short in (("Left", "LH"), ("Right", "RH")):
        if name.startswith(side):
            part = name[len(side) :].upper()
            wanted.append(f"{side.upper()}_{COLUMN[part]}_VOLUME" if part in COLUMN else f"CTX_{short}_{part}_VOLUME")
volumes = near(tau, lambda r: [ln(r[c]) for c in wanted] if tau_ok(r) and all(ln(r[c]) is not None for c in wanted) else None, WINDOW)
sized = [s for s in six if s in volumes]
pick = lambda use: [[c[at[s]] for s in use] for c in nodes + base]  # noqa: E731
if sys.argv[2:] == ["codes"]:
    import ast
    import zipfile
    from array import array

    REGIONS, UNITS, K = 16, 32, 10
    dot = lambda a, b: math.fsum(map(float.__mul__, a, b))  # noqa: E731

    def stored(z, name):
        raw = z.read(f"{name}.npy")
        end = 10 + int.from_bytes(raw[8:10], "little")
        return ast.literal_eval(raw[10:end].decode()), raw[end:]

    def eigen(a):
        """Eigenvalues and eigenvectors of a symmetric matrix, largest first (Jacobi's rotations)."""
        n, a = len(a), [list(r) for r in a]
        v = [[float(i == j) for j in range(n)] for i in range(n)]
        turn = lambda c, s, x, y: ([c * i - s * j for i, j in zip(x, y)], [s * i + c * j for i, j in zip(x, y)])  # noqa: E731
        while math.fsum(a[i][j] ** 2 for i in range(n) for j in range(i)) > 1e-28 * math.fsum(a[i][i] ** 2 for i in range(n)):
            for p in range(n - 1):
                for q in range(p + 1, n):
                    if a[p][q] == 0:
                        continue
                    t = (a[q][q] - a[p][p]) / (2 * a[p][q])
                    t = math.copysign(1 / (abs(t) + math.sqrt(t * t + 1)), t)
                    c = 1 / math.sqrt(t * t + 1)
                    a[p], a[q] = turn(c, t * c, a[p], a[q])
                    for r in a:
                        r[p], r[q] = c * r[p] - t * c * r[q], t * c * r[p] + c * r[q]
                    v[p], v[q] = turn(c, t * c, v[p], v[q])
        return sorted(((a[i][i], v[i]) for i in range(n)), reverse=True)

    soon = [i for i, s in enumerate(six) if all(s in f for f in year)]
    out = {"counts": {"all": len(six), "tested": len(both), "year": len(soon)}, "columns": "the 7 nodes, age, age^2, male, age x male, 16 x 10 components, then cognition (tested)", "T1": [], "FLAIR": []}
    for network in (42, 1, 2):
        place, columns = {}, {"T1": [[] for _ in range(REGIONS * UNITS)], "FLAIR": [[] for _ in range(REGIONS * UNITS)]}
        with zipfile.ZipFile(A / f"stage305/joined/R512_s{network}.npz") as z:
            for part in ("train", "val", "test"):
                head, raw = stored(z, f"ids_{part}")
                size = 4 * int(head["descr"][2:])
                ids = [raw[i : i + size].decode("utf-32-le").rstrip("\0") for i in range(0, len(raw), size)]
                place.update({s: len(place) + i for i, s in enumerate(ids)})
                head, raw = stored(z, f"code_{part}")
                assert head["descr"] == "<f4" and not head["fortran_order"] and head["shape"] == (2, len(ids), REGIONS * UNITS) and sys.byteorder == "little"
                numbers = array("f")
                numbers.frombytes(raw)
                for v, view in enumerate(("T1", "FLAIR")):
                    block = numbers[v * len(ids) * REGIONS * UNITS : (v + 1) * len(ids) * REGIONS * UNITS]
                    for u, column in enumerate(columns[view]):
                        column.extend(block[u :: REGIONS * UNITS])
                learned = len(ids) if part == "train" else learned  # noqa: F821  the components are fitted on the training people
        assert len(place) == len(columns["T1"][0]) == 1552
        for view, units in columns.items():
            parts, held, gap = [], [], []
            for g in range(REGIONS):
                mine = []
                for c in units[g * UNITS : (g + 1) * UNITS]:
                    mean = math.fsum(c[:learned]) / learned
                    mine.append([x - mean for x in c])
                fit = [c[:learned] for c in mine]
                half = [[dot(fit[i], fit[j]) for j in range(i + 1)] for i in range(UNITS)]
                found = eigen([[half[max(i, j)][min(i, j)] for j in range(UNITS)] for i in range(UNITS)])
                held.append(round(math.fsum(e for e, _ in found[:K]) / math.fsum(e for e, _ in found), 4))
                gap.append(round(found[K][0] / found[K - 1][0], 3))
                people_rows = [[c[place[s]] for c in mine] for s in six]
                parts += [[dot(way, row) for row in people_rows] for _, way in found[:K]]
            some = [at[s] for s in both]
            out[view].append({"network": network, "held": held, "11th / 10th": gap, "all": table(nodes + base + parts),
                              "tested": table([[c[i] for i in some] for c in nodes + base + parts] + [ranks([poor[s] for s in both])]),
                              **({"year": table([[c[i] for i in soon] for c in nodes + base + parts])} if view == "T1" else {})})
    print(json.dumps(out))
    sys.exit()
if sys.argv[2:] != ["late"]:
    print(json.dumps({"counts": {"both scans, age, sex and APOE4": len(people), "all six biomarkers": len(six), "and cognition": len(both), "all six within one year": sum(all(s in f for f in year) for s in six), "with volumes": len(sized),
                                 "ten scores": len(scored)}, "columns": "APOE4, amyloid PET, AB42/40, p-tau217, tau PET, NfL, GFAP, age, age^2, male, age x male, then cognition or the volumes",
                      "all": table(nodes + base), "tested": table(pick(both) + [ranks([poor[s] for s in both])]), "volumes": table(pick(sized) + [[volumes[s][k] for s in sized] for k in range(len(wanted))])}))
    sys.exit()


# --- the people with a biomarker one to two years from the scan ---
def left(y, columns):
    """What is left of y after a fit on the columns and an intercept."""
    done = []
    for v in ([1.0] * len(y), *columns, y):
        for _ in range(2):
            for u in done:
                d = math.fsum(map(float.__mul__, u, v))
                v = [a - d * b for a, b in zip(v, u)]
        size = math.sqrt(math.fsum(a * a for a in v))
        done.append([a / size for a in v])
    return done[-1]


NAMES = ("APOE4", "amyloid PET", "AB42/40", "p-tau217", "tau PET", "NfL", "GFAP")
take = lambda column, use: [column[i] for i in use]  # noqa: E731
whole = lambda ok: [math.log(math.fsum(math.exp(volumes[s][k]) for k, name in enumerate(wanted) if ok(name))) for s in six]  # noqa: E731
sizes = {"ventricles": whole(lambda c: "LATERAL_VENTRICLE" in c), "hippocampus": whole(lambda c: "HIPPOCAMPUS" in c and "PARA" not in c), "cortex": whole(lambda c: c.startswith("CTX_")),
         "temporal cortex": whole(lambda c: any(x in c for x in ("TEMPORAL", "ENTORHINAL", "FUSIFORM", "PARAHIPP")))}
link = lambda m, size, use: math.fsum(map(float.__mul__, *(left(take(v, use), [take(b, use) for b in base]) for v in (nodes[m], sizes[size]))))  # noqa: E731
close = [i for i, s in enumerate(six) if all(s in f for f in year)]
late = sorted(set(range(len(six))) - set(close))
group = {m["subject"]: (m.get("group") or "").strip() for m in rows(A / "bank_n4_96/manifest.csv")}
print("late:", {n: sum(six[i] not in f for i in late) for n, f in zip(NAMES[1:], year)})
for name, use in (("one to two years", late), ("within one year", close)):
    kind = Counter(group[six[i]] for i in use)
    print(f"{name}: {len(use)} people, {dict(kind)}, MCI or AD {(kind['MCI'] + kind['AD']) / len(use):.0%}; mean normal score", {n: round(math.fsum(take(v, use)) / len(use), 2) for n, v in zip(NAMES[1:], nodes[1:])})
    for m in (5, 3, 6, 4):
        print(f"   {NAMES[m]} with volumes, given age and sex:", {k: round(link(m, k, use), 2) for k in sizes})
draw, mine = random.Random(325), {k: abs(link(5, k, close)) for k in sizes}
others = [sorted(draw.sample(range(len(six)), len(close))) for _ in range(200)]
print("NfL: share of 200 random groups of the same size with a weaker link than the people within one year:", {k: sum(abs(link(5, k, use)) <= mine[k] for use in others) / 200 for k in sizes})
