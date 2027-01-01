"""Stage 449: builds the people, measures and tests for late_scan.py (rules: RULES.md, RULES_ADD.md).  python load449.py check | seal
check: counts and the check of the measures only. seal: writes the result to closed/ and prints nothing of it. No row, value or ID of a person is printed or saved."""
import contextlib, csv, json, sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

import late_scan as LS

H = Path(__file__).resolve().parent
T = Path.home() / "projects/siemens/data_adni"
WMH = H.parents[3] / "new_data/UCD_WMH_07Dec2026.csv"
PAPER = Path("/data/natalia/stage439/local")
NAMES = [m["name"] for m in json.load(open(H.parent / "stage371/measures371.json"))["measures"]]
THICK = np.array([n.endswith("TA") for n in NAMES])
QC = ("OVERALLQC", "TEMPQC", "FRONTQC", "PARQC", "INSULAQC", "OCCQC", "HIPPOQC", "VENTQC", "BGQC", "CWMQC")
TWO, FOUR, NEAR = 730, 1461, 183


def rows(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def day(t):
    t = t.strip()
    if "/" in t:
        m, d, y = map(int, t.split("/"))
        return date(y, m, d).toordinal()
    return date.fromisoformat(t[:10]).toordinal()


def num(t):
    try:
        v = float(t)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) and v >= 0 else np.nan


def scans():
    """image -> (person, day, version, field, log head size, 253 transformed measures), only scans that pass quality."""
    last = {}
    for r in rows(T / "freesurfer.csv"):
        if r["FSVER"].startswith("7"):
            i = int(float(r["IMAGEUID"]))
            if i not in last or r["RUNDATE"] > last[i]["RUNDATE"]:
                last[i] = r
    out = {}
    for i, r in last.items():
        x = np.array([num(r[n]) for n in ["ST10CV", *NAMES]])
        if any(r[q].strip().lower() == "fail" for q in QC) or not (x > 0).all():
            continue
        out[i] = (r["PTID"], day(r["EXAMDATE"]), r["FSVER"], r["FIELD_STRENGTH"], np.log(x[0]), np.where(THICK, x[1:], np.log1p(x[1:])))
    return out


def tests():
    """person -> five lists of (day, value), higher is worse."""
    got = defaultdict(lambda: [[] for _ in range(5)])
    def mm(r): v = num(r["MMSCORE"]); return -v if v <= 30 else np.nan
    for k, (f, v) in enumerate([("adas.csv", lambda r: num(r["TOTAL13"])), ("mmse.csv", mm), ("ARC Builder Jan 16 2026 (3).csv", lambda r: num(r["CDRSB"])),
                                ("ARC Builder FAQ Jan 16 2026.csv", lambda r: num(r["FAQTOTAL"])), ("neurobat.csv", lambda r: -sum(num(r[f"AVTOT{i}"]) for i in range(1, 6)))]):
        for r in rows(T / f):
            d, x = (r["VISDATE"].strip() or r["USERDATE"].strip()), v(r)
            if d and np.isfinite(x):
                got[r["PTID"]][k].append((day(d), x))
    return got


def nearest(seq, d, most):
    c = [(abs(a - d), a, j) for j, (a, _) in enumerate(seq) if abs(a - d) <= most]
    return seq[min(c)[2]][1] if c else None


def build():
    S, C = scans(), tests()
    use = defaultdict(list)
    for i, (p, d, ver, fs, icv, x) in S.items():
        t = np.array([np.nan if (v := nearest(q, d, NEAR)) is None else v for q in C[p]]) if p in C else np.full(5, np.nan)
        if np.isfinite(t).sum() >= 3:
            use[p].append((d, i, ver, fs, icv, x, t))
    who, first, second, later, moved = [], [], [], [], 0
    for p in sorted(use):
        v = sorted(use[p], key=lambda s: s[:2])
        for k, a in enumerate(v):
            q = [b for b in v if b[0] - a[0] >= TWO and b[2:4] == a[2:4] and (np.isfinite(a[6]) & np.isfinite(b[6])).sum() >= 3]
            if q:
                who.append(p), first.append(a), second.append(q[0])
                z = [b for b in q if b[0] == q[-1][0]][0]
                later.append(z if z[0] - a[0] >= FOUR else None)
                moved += k > 0
                break
    col = lambda L, k: np.array([s[k] for s in L])
    icv, X1 = col(first, 4), col(first, 5)
    line = lambda c: np.column_stack([np.ones(len(c)), c])
    coef = np.linalg.lstsq(line(icv), X1, rcond=None)[0]
    out = lambda X, c: X - line(c) @ coef
    has = np.array([s is not None for s in later])
    dx, mk = defaultdict(list), defaultdict(list)
    for r in rows(T / "diagnosis.csv"):
        d = r["EXAMDATE"].strip() or r["USERDATE"].strip()
        if d and r["DIAGNOSIS"].strip() and num(r["DIAGNOSIS"]) in (1, 2, 3):
            dx[r["PTID"]].append((day(d), num(r["DIAGNOSIS"])))
    for r in rows(WMH):
        if r["EXAMDATE"].strip() and r["MANUFACTURER"].strip() and r["MANUFACTURERSMODELNAME"].strip():
            mk[r["PTID"]].append((day(r["EXAMDATE"]), (r["MANUFACTURER"].strip().lower(), r["MANUFACTURERSMODELNAME"].strip().lower())))
    state = np.array([nearest(dx[p], a[0], NEAR) or 0 for p, a in zip(who, first)])
    m1, m2 = ([nearest(mk[p], s[0], 30) for p, s in zip(who, L)] for L in (first, second))
    same = np.array([a is not None and a == b for a, b in zip(m1, m2)])
    known = sum(a is not None and b is not None for a, b in zip(m1, m2))
    L4 = [s for s in later if s is not None]
    return dict(scans=S, who=who, image=col(first, 1), F1=out(X1, icv), F2=out(col(second, 5), icv), Y1=col(first, 6), Y2=col(second, 6), gap=col(second, 0) - col(first, 0), has=has,
                F4=out(col(L4, 5), icv[has]), Y4=col(L4, 6), gap4=col(L4, 0) - col(first, 0)[has], moved=moved, known=known, usable=len(use), field=col(first, 3), version=col(first, 2),
                extra={"without memory problems at the first visit": state == 1, "mild memory problems at the first visit": state == 2, "clear memory problems at the first visit": state == 3, "same scanner at both visits": same, "3T at both visits": col(first, 3) == "3T"})


def paper_line(train, image):
    """Slope and level of every measure on log head size, as stage187/shared_measures.targets fits them: per family, the training people with both scans within 30 days, that family's quality and all its measures."""
    near = {r["subject"] for r in rows(PAPER / "anchors.csv") if r["pair_gap_days"] != "" and float(r["pair_gap_days"]) <= 30}
    fs, coef, count = {}, np.empty((2, len(NAMES))), {}
    for r in rows(T / "freesurfer.csv"):
        if r["FSVER"].startswith("7"):
            i = int(float(r["IMAGEUID"]))
            if i not in fs or r["RUNDATE"] > fs[i]["RUNDATE"]:
                fs[i] = r
    for fam in ("SV", "CV", "TA", "SA"):
        J, X, c = [j for j, n in enumerate(NAMES) if n.endswith(fam)], [], []
        for s in train:
            r = fs.get(image.get(s))
            if s not in near or r is None or r["PTID"] != s or any(r[q].strip().lower() == "fail" for q in ("OVERALLQC", *(QC[6:] if fam == "SV" else QC[1:6]))):
                continue
            x, i = np.array([num(r[NAMES[j]]) for j in J]), num(r["ST10CV"])
            if (x > 0).all() and i > 0:
                X.append(x if fam == "TA" else np.log1p(x)), c.append(np.log(i))
        coef[:, J] = np.linalg.lstsq(np.column_stack([np.ones(len(c)), c]), np.array(X), rcond=None)[0]; count[fam] = len(c)
    return coef, count


def check(d):
    n, ok = len(d["who"]), True
    print(f"people with a usable scan {d['usable']}; with a pair {n}; each once: {len(set(d['who'])) == n}; first visit not the earliest usable scan for {d['moved']}")
    print(f"gap: smallest {d['gap'].min() / 365.25:.2f}, median {np.median(d['gap']) / 365.25:.2f} years; all at least 730 days: {(d['gap'] >= TWO).all()}; field strength {dict(zip(*map(np.ndarray.tolist, np.unique(d['field'], return_counts=True))))}, version {dict(zip(*map(np.ndarray.tolist, np.unique(d['version'], return_counts=True))))}")
    print("tests at both visits (ADAS13, MMSE, CDR-SB, FAQ, RAVLT):", (np.isfinite(d["Y1"]) & np.isfinite(d["Y2"])).sum(0).tolist(), "| with a last visit after four years or more:", int(d["has"].sum()), f"(median gap {np.median(d['gap4']) / 365.25:.2f})")
    print({k: int(v.sum()) for k, v in d["extra"].items()}, "| scanner known at both visits:", d["known"])
    ok &= len(set(d["who"])) == n and (d["gap"] >= TWO).all() and all(np.isfinite(d[k]).all() for k in ("F1", "F2", "F4"))
    m = [r for r in rows(PAPER / "manifest.csv") if r["excluded"] == "0"]
    ids = np.concatenate([[r["subject"] for r in m if r["split"] == s] for s in ("train", "val", "test")])
    z = np.load(PAPER / "people.npz")
    assert list(z["names"]) == NAMES
    image = {r["subject"]: int(float(r["fs_imageuid"])) for r in rows(PAPER / "anchors.csv") if r["fs_imageuid"]}
    p = [image[s] for s in ids[z["rows"]]]
    there = np.array([i in d["scans"] for i in p])
    X = np.array([d["scans"][i][5] for i in p if i in d["scans"]]); c = np.array([d["scans"][i][4] for i in p if i in d["scans"]]); fit = ~z["held"][there]
    G = np.column_stack([np.ones(len(c)), c]); coef, count = paper_line([r["subject"] for r in m if r["split"] == "train"], image); print("people the paper's head-size line is fitted on:", count); R = X - G @ coef; R = (R - R[fit].mean(0)) / R[fit].std(0)
    far = np.abs(R - z["y"][there]).max(1)
    both = np.isin(np.array(p)[there], d["image"])
    mine = set(d["who"])
    print(f"the paper's people: {len(p)}, their scan found here {int(there.sum())}; largest difference over 253 measures {far.max():.1e} standard deviations")
    print(f"in both: {sum(s in mine for s in ids[z['rows']])} people, {int(both.sum())} of them with the same scan as first visit; largest difference there {far[both].max():.1e}")
    ok &= bool(there.all() and far.max() < 1e-6)
    print("CHECKS PASS" if ok else "CHECKS FAIL")
    return ok


def seal(d):
    (H / "closed").mkdir(exist_ok=True)
    with open(H / "closed/result.txt", "w") as f, contextlib.redirect_stdout(f):
        LS.run(d["F1"], d["F2"], d["Y1"], d["Y2"], d["extra"])
        h = d["has"]
        keep, y1, y2 = LS.composite(d["Y1"][h], d["Y4"])
        LS.table(d["F1"][h][keep], d["F4"][keep], y1[keep], y2[keep], "last visit, at least four years later (described)")
        keep, y1, y2 = LS.composite(d["Y1"][:, 2:4], d["Y2"][:, 2:4], need=2)
        LS.table(d["F1"][keep], d["F2"][keep], y1[keep], y2[keep], "only CDR-SB and FAQ (described)")
    keep, y1, y2 = LS.composite(d["Y1"], d["Y2"])
    R = LS.readings(d["F1"][keep], d["F2"][keep], y1[keep])
    e = LS.chance(R["as it is"][0])
    json.dump({k: [float(v) for v in LS.study(e, y1[keep], y2[keep], *R[k])] for k in ("as it is", "4 out")}, open(H / "closed/points.json", "w"))
    print("closed file written, not shown")


if __name__ == "__main__":
    d = build()
    if check(d) and sys.argv[1] == "seal":
        seal(d)
