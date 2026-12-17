"""Stage 230's scoring (rules in causal/stage230/NOTES.md, written 16 Dec before any code or result): is FLAIR's
deep-grey shortfall the reader's or the scan's?

On stage 227's aligned bank and its matched subjects, T1 and FLAIR are read by stage 227's reader (B: GEO256, one box,
64 components) and four label-free arms: M (in each fold, the 4 boxes with the best training-fold score, components
side by side), G (512 grid boxes), C (128 components) and A (components residualized on the acquisition one-hots,
cross-fitted). R230a: FLAIR(arm) - FLAIR(B); R230b: [T1(arm) - FLAIR(arm)] - [T1(B) - FLAIR(B)]; margin MARGIN from
noise230.py. Described: every read; per measure, B's own-part reads for T1, aligned FLAIR and stored FLAIR (old bank,
same training subjects); per box, the stored-to-aligned change.

Reused unchanged: stage 223's score223 (masked_voxels, load_set), stage 227's checks of the two banks, and through them
stages 156 (region_adni, crop_gate), 179 (subjects_156) and 212 (fast_reads, chosen, read_of, folds_of, parcel_names).

    python score230.py OUT.json --old-bank OLD --new-bank NEW --cached227 SCORE227.json --work WORK
        --parcels PARCELS212.NPZ [--exports156 ... --ae96 ... --ae96-untrained ... --floors ... --stage150 ...
        --manifest ... --anchors ... --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score230.py rules OUT.json [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import score213 as S3
import score223 as SC

STAGE = 230
SEED = 230
RESAMPLES = 1000
MARGIN = None  # set from noise230.py's result before any result (NOTES.md); the job refuses to run without it
B_TOL = 0.002  # B against stage 227's family reads
ARMS = ("M", "G", "C", "A")
TOP_BOXES = 4
FINE = 512
WIDE = 128
COMPONENTS = 64
SOURCES = ("T1", "FLAIR", "FLAIR_stored")


def pcs(train, rows, k):
    """region_adni.pcs with k components (its own math: Gram eigendecomposition of the centred training rows)."""
    xt = np.asarray(train, np.float32)
    mean = xt.mean(0)
    xt = xt - mean
    vals, vecs = np.linalg.eigh((xt @ xt.T).astype(np.float64))
    order = np.argsort(vals)[::-1][:k]
    basis = (xt.T @ vecs[:, order]) / np.sqrt(np.maximum(vals[order], 1e-12))
    return ((np.asarray(rows, np.float32) - mean) @ basis).astype(np.float64)


def read_box(name, train, rows, targets, acq, full):
    """One box: B (64 components), and with `full` also C (128) and A (64, residualized on acq). Returns preds,
    inners and B's features (for M)."""
    import region_adni as R
    import score212 as SC2

    f = pcs(train, rows, WIDE if full else COMPONENTS)
    out = {"name": name, "finite": bool(np.isfinite(f).all())}
    if not out["finite"]:
        return out
    b = f[:, :COMPONENTS]
    out["feat"] = b.astype(np.float32)
    _, out["B"], out["B_inner"] = SC2.fast_reads(b, targets)
    if full:
        _, out["C"], out["C_inner"] = SC2.fast_reads(f, targets)
        _, out["A"], out["A_inner"] = SC2.fast_reads(R.residualized(b, acq), targets)
    return out


def read_many(feats, targets, te):
    """M's read for one fold: the chosen boxes' components side by side; predictions for the fold's held-out rows (the
    same KFold as fast_reads, so they come from a model that never saw them)."""
    import score212 as SC2

    _, p, _ = SC2.fast_reads(np.concatenate(feats, 1), targets)
    return p[te]


def call_up(d, m):
    lo, hi = d["interval"]
    return "raises" if d["gain"] >= m and lo > 0 else "lowers" if d["gain"] <= -m and hi < 0 else "no different"


def call_gap(d, m):
    lo, hi = d["interval"]
    return "closes" if d["gain"] <= -m and hi < 0 else "widens" if d["gain"] >= m and lo > 0 else "no different"


def verdicts(comparisons, m):
    out = {}
    for g in S3.RULE_GROUPS:
        per = {}
        for arm in ARMS:
            a, b = comparisons["R230a"][arm][g], comparisons["R230b"][arm][g]
            per[arm] = {"R230a": call_up(a, m), "R230b": call_gap(b, m), "flair_gain_hi": a["interval"][1]}
        if any(v["R230a"] == "raises" and v["R230b"] == "closes" for v in per.values()):
            verdict = "reader-limited"
        elif any(v["R230a"] == "raises" for v in per.values()):
            verdict = "reader helps both scans"
        elif all(v["flair_gain_hi"] < m for v in per.values()):
            verdict = "scan-limited"
        else:
            verdict = "unresolved"
        out[g] = {"arms": per, "verdict": verdict}
    return {"rules": out, "margin": m, "verdict": "; ".join(f"{g}: {v['verdict']}" for g, v in out.items())}


def score(out, a):
    from joblib import Parallel, delayed

    import crop_gate as G
    import region_adni as R
    import score179 as S
    import score212 as SC2

    report = {"stage": STAGE, "part": "adni", "margin": MARGIN}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    if MARGIN is None:
        stop("the margin has not been set from noise230.py")

    def ids_of(bank):
        return {sp: np.load(Path(bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SC.SPLITS}

    old_ids, new_ids = ids_of(a.old_bank), ids_of(a.new_bank)
    dropped = set(np.concatenate(list(old_ids.values()))) - set(np.concatenate(list(new_ids.values())))
    for sp in SC.SPLITS:
        if list(new_ids[sp]) != [s for s in old_ids[sp] if s not in dropped]:
            stop(f"the new bank's {sp} ids are not the old bank's minus the dropped, in order")

    a.bank = a.old_bank
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only; stand-in acquisition one-hots
        subjects = np.array(list(R.bank_index(a.old_bank)))
        z_re = z
        acq = np.eye(3)[np.random.default_rng(SEED).integers(0, 3, len(subjects))]
    else:
        subjects, z_re, acq = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    unique = R.unique_parts(z, groups, a.jobs)
    targets, cols, names_of = [], {}, {}
    for kind, src in (("raw", z), ("unique", unique)):
        for g in S3.READ_GROUPS:
            ms = list(range(len(targets), len(targets) + len(groups[g])))
            targets += [src[:, j] for j in groups[g]]
            cols[(kind, g)] = (ms, src[:, groups[g]].var(0))
            names_of[(kind, g)] = [f"{x[0]}:{x[1]}" if isinstance(x[1], str) else f"{x[0]}:{'/'.join(x[1])}"
                                   for x in R.GROUPS[g]]
    targets = np.column_stack(targets)
    keep = np.array([s not in dropped for s in subjects])
    subj, tgt, acq = subjects[keep], targets[keep], np.asarray(acq)[keep]
    n = len(subj)
    t = np.column_stack([G.standardized(tgt[:, j].reshape(-1, 1))[:, 0] for j in range(tgt.shape[1])])
    folds = SC2.folds_of(n)
    report["subjects"] = int(n)
    train_old = np.flatnonzero([s not in dropped for s in old_ids["train"]])
    if not np.array_equal(old_ids["train"][train_old], new_ids["train"]):
        stop("the old bank's training rows do not select the new bank's training subjects")

    parcels = np.load(a.parcels)
    domain = parcels["domain"].astype(bool)
    grids = {"GEO256": parcels[S3.SET]}
    grids["GEO512"] = R.geometric(domain, FINE)
    if not np.array_equal(R.geometric(domain, 256), parcels[S3.SET]):
        stop("geometric(domain, 256) does not reproduce stage 212's GEO256 boxes")
    named = {k: SC2.parcel_names(k, v) for k, v in grids.items()}
    flat = {k: v[domain] for k, v in grids.items()}
    report["boxes"] = {k: len(v) for k, v in named.items()}
    where = {"new": R.bank_index(a.new_bank), "old": R.bank_index(a.old_bank)}

    reads = {}  # (source, arm) -> (preds, inners) per box name
    feats = {}

    def read_source(source, bank, key, where_, train_rows=None):
        dom = SC.masked_voxels(bank, domain, key)
        rows = np.stack([dom[where_[s][0]][where_[s][1]] for s in subj])
        train = dom["train"] if train_rows is None else dom["train"][train_rows]
        del dom
        full = source != "FLAIR_stored"
        for grid in (["GEO256", "GEO512"] if full else ["GEO256"]):
            res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
                delayed(read_box)(c, train[:, np.flatnonzero(flat[grid] == v)], rows[:, np.flatnonzero(flat[grid] == v)],
                                  tgt, acq, full and grid == "GEO256") for c, v in named[grid].items())
            if not all(r["finite"] for r in res):
                stop(f"a {grid} box's {source} components are not finite")
            arms = ("B", "C", "A") if full and grid == "GEO256" else ("B",)
            for arm in arms:
                tag = arm if grid == "GEO256" else "G"
                reads[(source, tag)] = ({r["name"]: r[arm] for r in res}, {r["name"]: r[f"{arm}_inner"] for r in res})
            if grid == "GEO256":
                feats[source] = {r["name"]: r["feat"] for r in res}
            del res
        print(f"{source}: every box read", flush=True)

    read_source("T1", a.new_bank, "t1", where["new"])
    read_source("FLAIR", a.new_bank, "flair", where["new"])
    read_source("FLAIR_stored", a.old_bank, "flair", where["old"], train_old)

    fam, fam_preds = {}, {}

    def family(source, tag):
        preds, inners = reads[(source, tag)]
        names = list(preds)
        fam.setdefault(source, {})[tag] = {}
        for k in S3.KINDS:
            fam[source][tag][k] = {}
            for g in S3.READ_GROUPS:
                ms, w = cols[(k, g)]
                p, picks = SC2.chosen(names, preds, inners, folds, ms, w)
                fam_preds[(source, tag, k, g)] = p
                fam[source][tag][k][g] = {"read": SC2.read_of(t, p, ms, w), "picks": picks}

    for source in SOURCES:
        for tag in (("B", "C", "A", "G") if source != "FLAIR_stored" else ("B",)):
            family(source, tag)

    # gate: B reproduces stage 227's reads on the same subjects
    cached = json.loads(Path(a.cached227).read_text())
    if "families" not in cached or cached.get("subjects") != n:
        stop("stage 227's score.json holds no family reads for these subjects")
    pairs = (("T1", "T1"), ("FLAIR", "FLAIR"), ("FLAIR_stored", "FLAIR_stored"))
    worst = max(((s, k, g, abs(fam[s]["B"][k][g]["read"] - cached["families"][c][k][g]["read"]))
                 for s, c in pairs for k in S3.KINDS for g in S3.READ_GROUPS), key=lambda x: x[3])
    report["B_check"] = {"max_diff": worst[3], "worst": f"{worst[0]} {worst[1]} {worst[2]}"}
    if worst[3] > B_TOL:
        stop(f"B does not reproduce stage 227's reads (largest difference {worst[3]:.4f}, {report['B_check']['worst']})")
    print(f"B reproduces stage 227 within {worst[3]:.1e}", flush=True)
    save()

    # M: in each fold, the TOP_BOXES boxes with the best training-fold score (B's inner scores) side by side
    for source in ("T1", "FLAIR"):
        preds, inners = reads[(source, "B")]
        names = list(preds)
        jobs, slots = [], []
        for k in S3.KINDS:
            for g in S3.READ_GROUPS:
                ms, w = cols[(k, g)]
                for f, te in enumerate(folds):
                    sc = [R.weighted(inners[c][f, ms], w) if len(ms) > 1 else inners[c][f, ms[0]] for c in names]
                    top = [names[i] for i in np.argsort(sc)[::-1][:TOP_BOXES]]
                    jobs.append(delayed(read_many)([feats[source][c] for c in top], tgt, te))
                    slots.append((k, g, f, top))
        res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(jobs)
        fam[source]["M"] = {k: {} for k in S3.KINDS}
        acc = {}
        for (k, g, f, top), p in zip(slots, res):
            ms, w = cols[(k, g)]
            acc.setdefault((k, g), [np.zeros_like(t), []])
            acc[(k, g)][0][np.ix_(folds[f], ms)] = p[:, ms]
            acc[(k, g)][1].append(top)
        for (k, g), (p, tops) in acc.items():
            ms, w = cols[(k, g)]
            fam_preds[(source, "M", k, g)] = p
            fam[source]["M"][k][g] = {"read": SC2.read_of(t, p, ms, w), "picks": tops}
    report["families"] = fam
    save()
    print("every arm read", flush=True)

    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, n, n) for _ in range(RESAMPLES)]

    def summary(fn):
        draws = [fn(i) for i in idx]
        return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]

    def rd(source, tag, g, i=None, kind="unique"):
        ms, w = cols[(kind, g)]
        return SC2.read_of(t, fam_preds[(source, tag, kind, g)], ms, w, i)

    comparisons = {"R230a": {}, "R230b": {}}
    for arm in ARMS:
        comparisons["R230a"][arm], comparisons["R230b"][arm] = {}, {}
        for g in S3.READ_GROUPS:
            comparisons["R230a"][arm][g] = {
                "gain": rd("FLAIR", arm, g) - rd("FLAIR", "B", g),
                "interval": summary(lambda i: rd("FLAIR", arm, g, i) - rd("FLAIR", "B", g, i))}

            def gap(i, arm=arm, g=g):
                return (rd("T1", arm, g, i) - rd("FLAIR", arm, g, i)) - (rd("T1", "B", g, i) - rd("FLAIR", "B", g, i))

            comparisons["R230b"][arm][g] = {"gain": gap(None), "interval": summary(gap),
                                            "gap_arm": rd("T1", arm, g) - rd("FLAIR", arm, g),
                                            "gap_B": rd("T1", "B", g) - rd("FLAIR", "B", g)}
            comparisons.setdefault("T1 gain (described)", {}).setdefault(arm, {})[g] = {
                "gain": rd("T1", arm, g) - rd("T1", "B", g),
                "interval": summary(lambda i: rd("T1", arm, g, i) - rd("T1", "B", g, i))}
    report["comparisons"] = comparisons

    # described: per measure under B, and per box the stored-to-aligned change
    per_measure = {}
    for g in S3.READ_GROUPS:
        ms, _ = cols[("unique", g)]
        for j, name in zip(ms, names_of[("unique", g)]):
            def r(source, i=None, j=j):
                return SC2.r2(t[:, j], fam_preds[(source, "B", "unique", g)][:, j], i)
            per_measure[f"{g} {name}"] = {
                "T1": r("T1"), "FLAIR": r("FLAIR"), "FLAIR_stored": r("FLAIR_stored"),
                "aligned_minus_stored": r("FLAIR") - r("FLAIR_stored"),
                "interval": summary(lambda i: r("FLAIR", i) - r("FLAIR_stored", i))}
    report["per_measure"] = per_measure
    per_box = {}
    for g in S3.READ_GROUPS:
        ms, w = cols[("unique", g)]
        d = np.array([SC2.read_of(t, reads[("FLAIR", "B")][0][c], ms, w)
                      - SC2.read_of(t, reads[("FLAIR_stored", "B")][0][c], ms, w) for c in named["GEO256"]])
        per_box[g] = {"median": float(np.median(d)), "q25": float(np.percentile(d, 25)),
                      "q75": float(np.percentile(d, 75)), "max": float(d.max()), "min": float(d.min()),
                      "boxes_gaining_0.02": int((d >= 0.02).sum()), "boxes_losing_0.02": int((d <= -0.02).sum()),
                      "boxes": len(d)}
    report["per_box_alignment_change"] = per_box
    report["rules"] = verdicts(comparisons, MARGIN)
    if "_S_" in json.dumps(report):
        stop("an ID-like string in the report")
    save()
    print(f"stage {STAGE}: {report['rules']['verdict']}", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage {STAGE}: stopped: {rep['stopped']}\n"
    else:
        fam, comp = rep["families"], rep["comparisons"]
        fmt = lambda d: f"{d['gain']:+.3f} [{d['interval'][0]:+.3f}, {d['interval'][1]:+.3f}]"  # noqa: E731
        lines = [f"== Stage {STAGE}, ADNI: readers of the aligned bank's boxes; {rep['subjects']} subjects; margin "
                 f"{rep['margin']:.3f}; B reproduces stage 227 within {rep['B_check']['max_diff']:.1e}",
                 "-- own-part reads by arm (T1 / FLAIR): " + "; ".join(
                     f"{arm} " + " ".join(f"{g} {fam['T1'][arm]['unique'][g]['read']:.3f}/"
                                          f"{fam['FLAIR'][arm]['unique'][g]['read']:.3f}" for g in S3.READ_GROUPS)
                     for arm in ("B",) + ARMS)]
        for r, label in (("R230a", "FLAIR(arm) - FLAIR(B)"), ("R230b", "gap change"),
                         ("T1 gain (described)", "T1(arm) - T1(B)")):
            lines.append(f"-- {r} ({label}): " + "; ".join(
                f"{arm} " + ", ".join(f"{g} {fmt(comp[r][arm][g])}" for g in S3.READ_GROUPS) for arm in ARMS))
        lines.append("-- per measure, aligned minus stored FLAIR under B: " + "; ".join(
            f"{k} {v['aligned_minus_stored']:+.3f} [{v['interval'][0]:+.3f}, {v['interval'][1]:+.3f}]"
            for k, v in rep["per_measure"].items()))
        lines.append("-- per box, aligned minus stored FLAIR (median [q25, q75]; boxes >= +.02 / <= -.02 of 256): " +
                     "; ".join(f"{g} {v['median']:+.3f} [{v['q25']:+.3f}, {v['q75']:+.3f}]; "
                               f"{v['boxes_gaining_0.02']}/{v['boxes_losing_0.02']}"
                               for g, v in rep["per_box_alignment_change"].items()))
        for g, v in rep["rules"]["rules"].items():
            lines.append(f"-- {g}: " + ", ".join(f"{arm} {x['R230a']} / {x['R230b']}" for arm, x in v["arms"].items()))
        lines.append("rules: " + rep["rules"]["verdict"])
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("path")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        return rules(a.path, a.summary)
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--old-bank", required=True)
    p.add_argument("--new-bank", required=True)
    p.add_argument("--cached227", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--parcels", required=True)
    for opt in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{opt}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
