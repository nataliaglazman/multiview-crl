"""Writes test 1's input files for the real ADNI people. Runs on the cluster only; what it writes stays there.

    python load_real.py paths                         every file the test needs, under ADNI
    python load_real.py people DATA --adni ADNI       the people, the known measures and the codes, for the checks. It notes who
                                                      has a cognition score, but writes no score
    python load_real.py scores DATA --adni ADNI       the scores of the same people. Only for the step that has its own go-ahead

People, cognition and the six markers come from stage 322's own code, which stops if age, sex, APOE4 or cognition differ from
stage 320's. The tables are read with the functions of stages 105 to 187, and stage 330's code places the regions on the 1 mm
scans. All of it is used unchanged: job.sh checks that and sets PYTHONPATH. People are counted at each step, and a count that
differs from the one an earlier stage reported stops the job.

codes.json names each saved code file with its checksum. A code file holds ids_train, ids_val, ids_test, and code_train,
code_val and code_test, each (2, people, units) with T1 first.
"""

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import region_adds as T

HERE = Path(__file__).resolve().parent
SEEDS = ("42", "1", "2")
SPLITS = ("train", "val", "test")
UNITS = {"regions": 32, "contrastive": 512, "autoencoder": 512}
MASKS = ("mask_ml_t1", "mask_ml_flair", "cut_ml_t1", "cut_ml_flair", "mask_dice")
FILES = {  # under ADNI, as the jobs of stages 281, 322 and 339 read them
    "anchors": "stage105/anchors.csv", "freesurfer": "stage138/freesurfer.csv", "manifest": "bank_n4_96/manifest.csv",
    "masks": "bank_n4_64/manifest.csv", "bank": "bank_n4_96", "tables173": "stage173/tables",
    "amyloid": "stage173/tables/UCBERKELEY_AMY_6MM_10Dec2026.csv",
}
STAGE_322 = ["stage112b/demographics.csv", "stage112b/apoe.csv", "stage115/mmse.csv", "stage115/upenn_plasma.csv"] + [
    f"stage146/tables/{t}.csv" for t in ("adas", "cdr", "faq", "moca", "neurobat", "tau_pet")] + [
    "stage156/work/inputs.npz", "stage225/score.json"]  # what stage 322's code opens besides
COUNTED = {  # what earlier stages counted
    "people with a code": 1552,
    "age, sex, APOE4 and both scans on one visit": 1129, "of these, all ten scores": 1000,  # stage 322
    "people of stage 320": 701,
    "amyloid": 914, "ab42_40": 831, "ptau217": 831, "tau": 607, "nfl": 607, "gfap": 607,  # stage 322
    "FreeSurfer measures": 253,  # stages 187 and 320
}
NOTED = {"the whole FreeSurfer table": ("stage 187", 982), "of these, age, sex and APOE4": ("stage 159", 792)}  # these two stages
# picked their people by a slightly different route, so a difference is shown but does not stop the job


# ------------------------------------------------------------------------------------------------------- the saved codes


def read_export(path, sha):
    """(ids of the training people, ids of the others, the code (2, people, units))."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()[:12] != sha:
        raise SystemExit(f"{path} is not the file named in codes.json ({sha})")
    with np.load(io.BytesIO(raw)) as d:
        ids = (d["ids_train"].astype(str), np.concatenate([d["ids_val"], d["ids_test"]]).astype(str))
        code = np.concatenate([d["code_train"], d["code_val"], d["code_test"]], axis=1).astype(np.float32)
    if code.ndim != 3 or code.shape[:2] != (2, len(ids[0]) + len(ids[1])) or not np.isfinite(code).all():
        raise SystemExit(f"{path}: expected finite codes for two scans of {len(ids[0]) + len(ids[1])} people, got {code.shape}")
    return ids[0], ids[1], code


def load_codes(spec, adni):
    """Every trained code as (2, runs, regions, people, units), after checking that all files hold the same people in
    the same order."""
    out, ids = {}, None
    for name, units in UNITS.items():
        parts, runs = T.REGIONS if name == "regions" else 1, []
        for seed in SEEDS:
            path, sha = spec[name]["files"][seed]
            tr, he, code = read_export(Path(adni) / path, sha)
            ids = ids or (tr, he)
            if not (np.array_equal(ids[0], tr) and np.array_equal(ids[1], he)):
                raise SystemExit(f"{path}: its people, or their order, differ from the first file's")
            if code.shape[2] != parts * units:
                raise SystemExit(f"{path}: {code.shape[2]} units, not {parts} x {units}")
            runs.append(np.stack(np.split(code, parts, 2), 1))
        out[name] = np.stack(runs, 1)
    return out, ids


def region_map():
    """The 16 regions on the 1 mm scans' grid, numbered 1 to 16 for g00 to g15 (0 is outside). Placed by the code that cut the
    regions for training: the map itself is on the 2 mm grid, which starts one voxel off."""
    import window330 as W

    labels = None
    for g in range(T.REGIONS):
        _, inside = W.region_mask(T.REGIONS, f"g{g:02d}")
        labels = np.zeros(inside.shape, np.int16) if labels is None else labels
        if not inside.any() or labels[inside].any():
            raise SystemExit(f"region g{g:02d} is empty or overlaps another")
        labels[inside] = g + 1
    return labels


def main_patterns(bank, labels, ids, units=32, memory_gb=24):
    """The main patterns of each region's voxels (T1 and FLAIR apart), found on the training people: no training needed.
    bank holds {train,val,test}_{t1,flair}.npy and their ids; labels numbers the voxels 1 to 16 (0 is outside). Each scan
    is read once per group of regions, and a group is as large as memory_gb allows."""
    where = {}
    for split in SPLITS:
        for i, s in enumerate(np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)):
            where[s] = (split, i)
    everyone = np.concatenate(ids)
    lost = [s for s in everyone if s not in where]
    if lost:
        raise SystemExit(f"{len(lost)} people with a code are not in the image bank")
    if sorted(set(np.unique(labels)) - {0}) != list(range(1, T.REGIONS + 1)):
        raise SystemExit("the region map must number its voxels 1 to 16, with 0 outside")
    n, k = len(everyone), len(ids[0])
    voxels = [np.flatnonzero(labels.ravel() == g + 1) for g in range(T.REGIONS)]
    groups, room = [[]], memory_gb * 1e9
    for g, at in enumerate(voxels):
        if groups[-1] and sum(len(voxels[h]) for h in groups[-1] + [g]) * n * 4 > room:
            groups.append([])
        groups[-1].append(g)
    out = np.empty((2, 1, T.REGIONS, n, units), np.float32)
    for v, view in enumerate(("t1", "flair")):
        volumes = {s: np.load(Path(bank) / f"{s}_{view}.npy", mmap_mode="r") for s in SPLITS}
        if volumes["train"].shape[1:] != labels.shape:
            raise SystemExit(f"the region map is {labels.shape}, the {view} scans are {volumes['train'].shape[1:]}")
        for group in groups:
            x = {g: np.empty((n, len(voxels[g])), np.float32) for g in group}
            for i, s in enumerate(everyone):
                split, j = where[s]
                scan = np.asarray(volumes[split][j]).ravel()
                for g in group:
                    x[g][i] = scan[voxels[g]]
            for g in group:
                y = x.pop(g)
                y -= y[:k].mean(0)
                gram = np.zeros((k, k))
                for c in range(0, y.shape[1], 50000):
                    part = y[:k, c:c + 50000].astype(np.float64)
                    gram += part @ part.T
                w, u = np.linalg.eigh(gram)
                w, u = np.maximum(w[::-1][:units], 1e-9), u[:, ::-1][:, :units]
                out[v, 0, g] = y @ (y[:k].T @ (u / np.sqrt(w)).astype(np.float32))
        print(f"  main patterns of 16 regions in {view} ({len(groups)} pass(es) over the scans)", flush=True)
    return out


# ---------------------------------------------------------------------------------------- the people and the known measures


def stage_322(adni, f):
    """Stage 322's people, with cognition (stage 320's score, for its 701 people) and the six markers. Everything in the order of
    the 2 mm scans, which is the order of the codes too."""
    import graph322 as S

    p = S.cohort(SimpleNamespace(adni=str(adni), anchors=str(f["anchors"]), manifest=str(f["manifest"]),
                                 freesurfer=str(f["freesurfer"])))
    everyone = np.concatenate([np.load(f["bank"] / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS])
    cognition, markers = np.full(len(everyone), np.nan), np.full((len(everyone), len(S.MARKERS)), np.nan)
    cognition[p.old.rows], markers[p.rows] = p.old.cognition, p.markers
    return SimpleNamespace(rows=np.asarray(p.rows), ten=int(np.sum(p.tested)), old=np.asarray(p.old.rows), z=np.asarray(p.z, float),
                           everyone=everyone, cognition=cognition, markers=markers, names=list(S.MARKERS))


def tracers(f, everyone, rows, centiloids):
    """The tracer of the amyloid scan that stage 322 took each number from: a column for FBB and one for NAV."""
    import biomarker_graph as BG
    import graph322 as S
    import more_labels as ML
    import new_labels as NL

    main, scans = BG.main_subjects(f["anchors"], f["manifest"]), ML.rows_by_subject(f["amyloid"], ("SCANDATE",))

    def value(row):
        try:
            return (float(row["CENTILOIDS"]), (row.get("TRACER") or "").strip()) if row["qc_flag"].strip() == "2" else None
        except ValueError:
            return None

    out = np.zeros((len(rows), 2))
    for i, r in enumerate(rows):
        got = S.nearest(scans.get(everyone[r], []), main[everyone[r]][0], -S.NEAR, S.NEAR, value)[0]
        number, tracer = got if isinstance(got, tuple) else (np.nan, "")
        if not (number == centiloids[i] or (np.isnan(number) and np.isnan(centiloids[i]))):
            raise SystemExit("an amyloid number differs from stage 322's")
        out[i] = NL.tracer_onehot({0: tracer}, 0)
    return out


def scan_quality(bank, people, manifest):
    """Stage 164's 17 numbers: noise, spread and skewness of each scan, the centre of each brain mask, and the manifest's
    five mask numbers. A missing one takes the median. Returns the numbers and how many were missing."""
    import name_content as N
    import nuisance as NU

    with open(manifest, newline="") as f:
        listed = {m["subject"]: m for m in csv.DictReader(f)}
    want, rows = {s: i for i, s in enumerate(people)}, np.full((len(people), 17), np.nan)
    for split in SPLITS:
        ids = np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        scans = [np.load(Path(bank) / f"{split}_{v}.npy", mmap_mode="r") for v in NU.BANK_VIEWS]
        for i, s in enumerate(ids):
            if s in want:
                rows[want[s], :6] = np.concatenate([NU.scan_stats(v[i]) for v in scans])
                rows[want[s], 6:12] = sum((N.geometry_of(v[i])[1:] for v in scans), [])
    for s, i in want.items():
        for j, c in enumerate(MASKS):
            try:
                rows[i, 12 + j] = float(listed[s][c])
            except (KeyError, TypeError, ValueError):
                pass
    missing = ~np.isfinite(rows)
    rows[missing] = np.nan
    rows = np.where(missing, np.nanmedian(rows, 0), rows)
    return rows, int(missing.sum())


def order_of(subjects):
    return hashlib.sha256("\n".join(subjects).encode()).hexdigest()


def people(data, adni, spec, expect=True):
    """people.npz and the four codes. Who has a cognition score is noted. No score and no marker is written."""
    import adni_anchors as A
    import adni_audit as AU
    import adni_confounding as C
    import name_content as N
    import new_labels as NL
    import own_parts as O
    import shared_measures as SM

    adni, data = Path(adni), Path(data)
    f = {k: adni / v for k, v in FILES.items()}
    codes, ids = load_codes(spec, adni)
    p = stage_322(adni, f)
    everyone = p.everyone
    if not np.array_equal(everyone, np.concatenate(ids)):
        raise SystemExit("the codes hold other people than the 2 mm scans, or another order")
    counts = {"people with a code": len(everyone), "age, sex, APOE4 and both scans on one visit": len(p.rows),
              "of these, all ten scores": p.ten, "people of stage 320": len(p.old),
              **{m: int(np.isfinite(p.markers[:, j]).sum()) for j, m in enumerate(p.names)}}
    # the whole FreeSurfer table, as stages 187 and 320 read it (adjusted for head size)
    values, near, _ = A.load_anchors(f["anchors"], manifest=f["manifest"])
    raw, cols, _ = SM.raw_measures(f["anchors"], f["freesurfer"])
    names, tr, he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], {s for s in values if s in near})
    table = dict(zip(np.concatenate([tr, len(ids[0]) + he]).tolist(), np.vstack([x_tr, x_he])))
    counts["FreeSurfer measures"], counts["the whole FreeSurfer table"] = len(names), len(table)
    if not set(p.old.tolist()) <= set(table):  # stage 320 asked for every measure
        raise SystemExit("some of stage 320's people do not have the whole FreeSurfer table here")
    rows = [r for r in p.rows.tolist() if r in table]
    counts["of these, age, sex and APOE4"] = len(rows)
    # education (always there with age, sex and APOE4), lesion volume, site and scanner, scan quality
    cov = C.covariates_tables(adni / "stage112b" / "demographics.csv", adni / "stage112b" / "apoe.csv", f["anchors"])
    newer, _, _ = NL.labels(f["tables173"], f["anchors"], list(everyone), set(ids[0]))
    rows = np.array([r for r in rows if "wmh_ucd" in newer.get(everyone[r], {})])
    counts["of these, lesion volume: everyone in the test"] = len(rows)
    who = everyone[rows]
    cov = np.array([cov[s][[0, 1, 3, 2]] for s in who])  # age, male, APOE4, education
    z = dict(zip(p.rows.tolist(), p.z))
    if not np.allclose(cov[:, :3], [z[r] for r in rows.tolist()], atol=1e-9):
        raise SystemExit("age, sex or APOE4 differ from stage 322's")
    lab = AU.label_codes(AU.subjects(f["manifest"], f["anchors"])[0], who)
    quality, filled = scan_quality(f["bank"], who, f["masks"])
    scored = np.isfinite(p.cognition[rows])
    counts["scan-quality numbers filled with the median"] = filled
    counts["question 1: cognition"] = int(scored.sum())
    counts["of these, no network was trained on them"] = int((scored & (rows >= len(ids[0]))).sum())
    counts.update({f"question 4: {m}": int(np.isfinite(p.markers[rows, j]).sum()) for j, m in enumerate(p.names)})
    short = [c for part in T.SHORT.values() for c in part]
    counts["short-list measures missing from the table"] = [c for c in short if c not in names]
    wrong = {k: v for k, v in COUNTED.items() if counts[k] != v} if expect else {}
    T.save(data / "counts.json", {"counts": counts, "differs from an earlier stage, which counted": wrong})
    for k, v in counts.items():
        print(f"  {k}: {v}" + (f"   DIFFERS, an earlier stage counted {wrong[k]}" if k in wrong else "")
              + (f"   ({NOTED[k][0]} had {NOTED[k][1]})" if k in NOTED and expect else ""), flush=True)
    if wrong:
        raise SystemExit("stopped: a count differs from an earlier stage, so nothing else was written")
    codes["patterns"] = main_patterns(adni / spec["patterns"]["bank"], region_map(), ids)
    order = np.array(order_of(who))
    np.savez(data / "people.npz", order=order, rows=rows, cov=cov,
             table=np.column_stack([np.array([table[r] for r in rows.tolist()]), np.log([raw[s][0] for s in who])]),
             table_names=np.array(list(names) + [SM.ICV]), lesion=np.array([newer[s]["wmh_ucd"] for s in who]),
             acq=np.concatenate([AU.one_hot(*lab[k]) for k in N.ACQUISITION], 1), quality=quality,
             trained=rows < len(ids[0]), scored=scored)
    for name, c in codes.items():
        np.savez(data / f"code_{name}.npz", t1=c[0][:, :, rows], flair=c[1][:, :, rows], order=order)
    print(f"PEOPLE {len(rows)} written, {int(scored.sum())} of them with a cognition score. No score was written")
    return counts


def scores(data, adni):
    """scores.npz: cognition and the six markers of the people in people.npz."""
    adni, data = Path(adni), Path(data)
    f = {k: adni / v for k, v in FILES.items()}
    with np.load(data / "people.npz") as d:
        order, rows, scored = str(d["order"]), d["rows"], d["scored"]
    p = stage_322(adni, f)
    if order_of(p.everyone[rows]) != order or not np.array_equal(np.isfinite(p.cognition[rows]), scored):
        raise SystemExit("the tables no longer hold the people that the checks used")
    amyloid = p.markers[rows, p.names.index("amyloid")]
    np.savez(data / "scores.npz", order=np.array(order), cognition=p.cognition[rows], markers=p.markers[rows],
             marker_names=np.array(p.names), extra_amyloid=tracers(f, p.everyone, rows, amyloid))
    print(f"SCORES of {len(rows)} people written")


def paths(spec):
    """Every file the test needs, under ADNI."""
    banks = [f"{b}/{s}_{v}.npy" for b in (FILES["bank"], spec["patterns"]["bank"]) for s in SPLITS for v in ("t1", "flair", "ids")]
    return [*FILES.values(), *STAGE_322, *banks, *(x[0] for name in UNITS for x in spec[name]["files"].values())]


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="command", required=True)
    sub.add_parser("paths")
    for name in ("people", "scores"):
        s = sub.add_parser(name)
        s.add_argument("data"), s.add_argument("--adni", required=True)
    o = a.parse_args(argv)
    spec = json.loads((HERE / "codes.json").read_text())
    if o.command == "paths":
        print("\n".join(paths(spec)))
    elif o.command == "people":
        people(o.data, o.adni, spec)
    else:
        scores(o.data, o.adni)
    return 0


if __name__ == "__main__":
    sys.exit(main())
