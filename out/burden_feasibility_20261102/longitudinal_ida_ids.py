"""Longitudinal step 1's download list (LONGITUDINAL_PROPOSAL.md section 0): image IDs of another ADNI3/4 session for
the bank's subjects whose T1 and FLAIR are from one visit.

Up to two picks per subject:
- close: the nearest session within 18 months;
- progression: the nearest session two or more years away whose diagnosis is worse than at the earlier scan;
- stable (subjects with no progression): the same-diagnosis session two or more years away closest to the progression
  picks' median interval.

The group is decided from every session in MRI3META. The session must have a T1 and a FLAIR in IDA: the tables' image
IDs (UCSFFSX7 for the T1, UCD_WMH for the FLAIR), else the user's IDA search export. Where the first choice has not, the
pick moves to the next session that meets the same rule; where none has, it is dropped.

Prints counts only. --write writes the full list and the IDs added to the 10 Dec list to /data/natalia/longitudinal.
"""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adni_anchors  # noqa: E402

TABLES = Path("/home/ng24/projects/multiview-crl/new_data_2")
OLD_TABLES = Path("/home/ng24/projects/siemens/data_adni")
REGISTERED = "/data/natalia/ADNI_registered"
RAW = ["/data/natalia/ADNI", "/data/natalia/ADNI_FLAIR/ADNI"]
LISTS = Path("/data/natalia/longitudinal")
PHASES = ("ADNI3", "ADNI4")
OTHER = 60  # days; a session this far or further from the bank scan is another visit
CLOSE = 548  # 18 months
FAR = 730  # 2 years
NEAR = 30  # a table or export row this close to a session belongs to it
DX_NEAR = 180
PER_LINE = 200
T1 = re.compile(r"MPRAGE|MP-RAGE|SPGR", re.I)
FLAIR = re.compile(r"FLAIR", re.I)
SECONDARY = re.compile(r"_ND\b|^ORIG|_MPR_|VWIP", re.I)  # uncorrected originals and reformats
FAST = re.compile(r"^(?:CS|HS) ", re.I)  # compressed-sensing / HyperSense T1s, used only when no other T1 exists


def dated(df, col="EXAMDATE"):
    df = df[df[col].notna()].copy()
    df["date"] = pd.to_datetime(df[col].astype(str).str[:10], errors="coerce")
    return df[df["date"].notna()]


def nearest(rows, when, window):
    if rows is None or len(rows) == 0:
        return None
    gap = (rows["date"] - when).abs().dt.days
    i = gap.idxmin()
    return rows.loc[i] if gap[i] <= window else None


def uid(row):
    return None if row is None or pd.isna(row["IMAGEUID"]) else str(int(float(row["IMAGEUID"])))


def load_tables():
    meta = dated(pd.read_csv(TABLES / "MRI3META_10Dec2026.csv", low_memory=False))
    meta = meta[meta["MMCONDCT"] == 1].drop_duplicates(["PTID", "date"])
    wmh = dated(pd.read_csv(TABLES / "UCD_WMH_07Dec2026.csv", low_memory=False))
    wmh = wmh[wmh["STATUS"].fillna("") != "BAD FLAIR"]
    fs = dated(pd.read_csv(OLD_TABLES / "freesurfer.csv", low_memory=False))
    dx = dated(pd.read_csv(OLD_TABLES / "diagnosis.csv", low_memory=False))
    dx = dx[dx["DIAGNOSIS"].isin([1, 2, 3])]
    return {name: dict(tuple(t.groupby("PTID"))) for name, t in (("meta", meta), ("wmh", wmh), ("fs", fs), ("dx", dx))}


def load_export(path):
    e = pd.read_csv(path, low_memory=False, dtype={"Image ID": str})
    e["date"] = pd.to_datetime(e["Study Date"], format="%m/%d/%Y")
    e["id"] = e["Image ID"].str.lstrip("I")
    e["view"] = ["flair" if FLAIR.search(d) else "t1" if T1.search(d) else None for d in e["Description"]]
    e = e[e["view"].notna() & ~e["Description"].str.contains(SECONDARY)]
    return dict(tuple(e.groupby("Subject ID")))


def export_ids(export, s, when):
    out = {"t1": [], "flair": []}
    rows = export.get(s)
    if rows is None:
        return out
    gap = (rows["date"] - when).abs().dt.days
    if gap.min() > NEAR:
        return out
    session = rows[rows["date"] == rows.loc[gap.idxmin(), "date"]]
    for view in out:
        cand = session[session["view"] == view]
        if view == "t1" and (~cand["Description"].str.contains(FAST)).any():
            cand = cand[~cand["Description"].str.contains(FAST)]
        out[view] = sorted(cand["id"], key=int)
    return out


def images(by, export, s, when):
    """Per view, the table's image ID, else every candidate in the export (several where a scan was repeated)."""
    t = uid(nearest(by["fs"].get(s), when, NEAR))
    f = uid(nearest(by["wmh"].get(s), when, NEAR))
    ex = export_ids(export, s, when)
    return {"t1": [t] if t else ex["t1"], "flair": [f] if f else ex["flair"]}


def groups(by):
    """(subject, rule, sessions in the rule's order of preference), from every MRI3META session."""
    out, prog_gaps, stable_pool = [], [], []
    subjects = sorted(p.name for p in Path(REGISTERED).iterdir() if p.is_dir() and re.match(r"^\d{3}_S_\d+$", p.name))
    for s in subjects:
        ids = adni_anchors.scan_identity(s, REGISTERED, RAW)
        t1, fl = ids["t1"], ids["flair"]
        if not t1 or not fl or abs(adni_anchors.days(t1["date"], fl["date"])) > 30:
            continue
        v1 = pd.Timestamp(t1["date"])
        sessions = by["meta"].get(s)
        if sessions is None:
            continue
        d1 = nearest(by["dx"].get(s), v1, DX_NEAR)
        dx1 = None if d1 is None else int(d1["DIAGNOSIS"])
        others = []
        for _, r in sessions[sessions["PHASE"].isin(PHASES)].iterrows():
            gap = (r["date"] - v1).days
            if abs(gap) < OTHER:
                continue
            d = nearest(by["dx"].get(s), r["date"], DX_NEAR)
            others.append(dict(gap=gap, date=r["date"], phase=r["PHASE"], dx=None if d is None else int(d["DIAGNOSIS"])))
        close = sorted((o for o in others if abs(o["gap"]) <= CLOSE), key=lambda o: abs(o["gap"]))
        if close:
            out.append((s, "close", close))
        far = [o for o in others if abs(o["gap"]) >= FAR and o["dx"] is not None and dx1 is not None]
        far = sorted(far, key=lambda o: abs(o["gap"]))
        prog = [o for o in far if (o["dx"] > dx1 if o["gap"] > 0 else dx1 > o["dx"])]
        if prog:
            out.append((s, "progression", prog))
            prog_gaps.append(abs(prog[0]["gap"]))
        else:
            same = [o for o in far if o["dx"] == dx1]
            if same:
                stable_pool.append((s, same))
    target = np.median(prog_gaps)
    for s, same in stable_pool:
        out.append((s, "stable", sorted(same, key=lambda o: abs(abs(o["gap"]) - target))))
    return out, target


def write(path, ids):
    path.write_text("\n".join(",".join(ids[i : i + PER_LINE]) for i in range(0, len(ids), PER_LINE)) + "\n")


def final_picks(by, export, picks, c=None):
    """(subject, rule, session, {view: image IDs}) for every pick that has both views in IDA."""
    c = Counter() if c is None else c
    final = []
    for s, rule, sessions in picks:
        first = sessions[0]
        c[f"{rule}: picks"] += 1
        ok = [o for o in sessions if all(images(by, export, s, o["date"]).values())]
        if not ok:
            im = images(by, export, s, first["date"])
            lacks = " and ".join(v.replace("t1", "T1").replace("flair", "FLAIR") for v in im if not im[v])
            c[f"{rule}: dropped, no session has both in IDA (first choice lacks {lacks}, {first['phase']})"] += 1
            continue
        o = ok[0]
        c[f"{rule}: {'first choice' if o is first else 'moved to the next session that meets the rule'}"] += 1
        final.append((s, rule, o, images(by, export, s, o["date"])))
    return final


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("export", help="IDA search export (CSV with Subject ID, Study Date, Description, Image ID)")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    by, export = load_tables(), load_export(args.export)
    c = Counter()
    picks, target = groups(by)
    final = final_picks(by, export, picks, c)
    need = sorted({i for *_, im in final for v in im.values() for i in v}, key=int)
    old = set((LISTS / "ida_image_ids.txt").read_text().replace("\n", ",").strip(",").split(","))
    added = [i for i in need if i not in old]
    print(f"stable target interval {target / 365.25:.2f} years")
    print("\n".join(f"{k}: {v}" for k, v in sorted(c.items())))
    print("sessions with both views:", dict(Counter(r for _, r, *_ in final)), "total", len(final))
    print("  by phase:", dict(Counter(o["phase"] for _, _, o, _ in final)))
    print("  with 2+ T1 candidates (pick after download):", sum(len(im["t1"]) > 1 for *_, im in final))
    print("  with 2+ FLAIR candidates (pick after download):", sum(len(im["flair"]) > 1 for *_, im in final))
    print(f"image IDs: {len(need)}; in the 10 Dec list {len(old & set(need))}; added {len(added)}")
    print(f"10 Dec list IDs no longer needed: {len(old - set(need))}")
    if args.write:
        write(LISTS / "ida_image_ids_all.txt", need)
        write(LISTS / "ida_image_ids_added.txt", added)
        print(f"wrote {LISTS / 'ida_image_ids_all.txt'} and {LISTS / 'ida_image_ids_added.txt'}")


if __name__ == "__main__":
    main()
