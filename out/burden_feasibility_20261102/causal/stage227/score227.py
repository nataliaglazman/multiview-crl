"""Stage 227's re-read (rules in causal/stage227/NOTES.md, written 16 Dec before any code or result): stage 223's FLAIR
read redone on the bank whose FLAIR half was rebuilt from stage 224's aligned FLAIRs.

Pass 1 (parity, old bank, all of stage 156's subjects): the anatomical masks' T1 and FLAIR voxels recompute stage 156's
reads, and the 256 boxes' T1 and FLAIR components recompute stage 223's family reads. Pass 2 (matched subjects: stage
156's minus those the new bank dropped): each box's 64 components fitted on the same training subjects (the new bank's)
for T1 (new bank), FLAIR as stored (old bank) and FLAIR aligned (new bank), read as stage 223 reads them; the per-box
codes (stage 218's 160,000-step exports, which follow the old bank's rows) read the same way.
R227a: aligned FLAIR against stored FLAIR; R227b: T1 against aligned FLAIR (stage 223's R223a); R227c: each seed's
T1-view code against aligned FLAIR (R223b), 2 of 3 seeds.

Reused unchanged: stage 223's score223 (masked_voxels, load_set, interval, call, constants), and through it stages
156, 179, 212, 213 and 218.

    python score227.py OUT.json --old-bank OLD --new-bank NEW --set s{seed}[_flair|_mean]=EXPORT[:VIEW] ...
        --cached223 SCORE223.json --cached156 SCORE156.json --work WORK --parcels PARCELS212.NPZ --crops CROPS.npz
        [--exports156 ... --ae96 ... --ae96-untrained ... --floors ... --stage150 ... --manifest ... --anchors ...
        --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score227.py rules OUT.json [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import score213 as S3
import score223 as SC

STAGE = 227
GAIN = SC.GAIN
FAMILY_TOL = 0.002  # pass 1: the boxes' reads against stage 223's score.json
SOURCES = ("T1", "FLAIR_stored", "FLAIR")  # pass 2; FLAIR = aligned
CODE_SUFFIX = {"t1": "", "flair": "_flair", "mean": "_mean"}
WORDS = {
    "R227a": {"above": "alignment raises the FLAIR read", "below": "alignment lowers the FLAIR read",
              "level": "no different"},
    "R227b": {"above": "the T1 bar overstates the content bar", "below": "FLAIR reads more", "level": "no different"},
}


def verdicts(comparisons):
    out = {}
    for g in S3.RULE_GROUPS:
        for r in ("R227a", "R227b"):
            c = SC.call(comparisons[r][g])
            out[f"{r} {g}"] = {"call": c, "verdict": WORDS[r][c]}
        calls = {s: SC.call(d) for s, d in comparisons["R227c"][g].items()}
        top = [k for k in ("above", "level", "below") if sum(v == k for v in calls.values()) >= 2]
        out[f"R227c {g}"] = {"calls": calls, "verdict": top[0] if top else "mixed"}
    return {"rules": out, "verdict": "; ".join(f"{k}: {v['verdict']}" for k, v in out.items())}


def ids_of(bank):
    return {sp: np.load(Path(bank) / f"{sp}_ids.npy", allow_pickle=True).astype(str) for sp in SC.SPLITS}


def score(out, a):
    from joblib import Parallel, delayed

    import crop_gate as G
    import region_adni as R
    import score179 as S
    import score212 as SC2

    report = {"stage": STAGE, "part": "adni"}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    sets_in = {}
    for item in a.set:
        name, spec = item.split("=", 1)
        path, _, view = spec.partition(":")
        sets_in[name] = (path, view or "t1")
    needed = [f"s{s}{suffix}" for s in S3.SEEDS for suffix in CODE_SUFFIX.values()]
    for nm in needed:
        if nm not in sets_in:
            stop(f"no code set named {nm}")
        if CODE_SUFFIX[sets_in[nm][1]] != nm[len(nm.split("_")[0]):]:
            stop(f"{nm}: view {sets_in[nm][1]} does not match its name")

    old_ids, new_ids = ids_of(a.old_bank), ids_of(a.new_bank)
    old_all = set(np.concatenate(list(old_ids.values())))
    dropped = old_all - set(np.concatenate(list(new_ids.values())))
    for sp in SC.SPLITS:
        if list(new_ids[sp]) != [s for s in old_ids[sp] if s not in dropped]:
            stop(f"the new bank's {sp} ids are not the old bank's minus the dropped, in order")
    report["dropped_in_bank"] = len(dropped)

    # the subjects and targets, as stage 223
    a.bank = a.old_bank
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only
        subjects = np.array(list(R.bank_index(a.old_bank)))
        z_re = z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    unique = R.unique_parts(z, groups, a.jobs)
    targets, cols = [], {}
    for kind, src in (("raw", z), ("unique", unique)):
        for g in S3.READ_GROUPS:
            ms = list(range(len(targets), len(targets) + len(groups[g])))
            targets += [src[:, j] for j in groups[g]]
            cols[(kind, g)] = (ms, src[:, groups[g]].var(0))
    targets = np.column_stack(targets)

    def standardized(x):
        return np.column_stack([G.standardized(x[:, j].reshape(-1, 1))[:, 0] for j in range(x.shape[1])])

    parcels = np.load(a.parcels)
    labels, domain = parcels[S3.SET], parcels["domain"].astype(bool)
    named = SC2.parcel_names(S3.SET, labels)
    names = list(named)
    flat = labels[domain]
    where_old, where_new = R.bank_index(a.old_bank), R.bank_index(a.new_bank)

    def box_reads(bank, key, where, subj, tgt, train_rows=None):
        dom = SC.masked_voxels(bank, domain, key)
        rows = np.stack([dom[where[s][0]][where[s][1]] for s in subj])
        train = dom["train"] if train_rows is None else dom["train"][train_rows]
        del dom
        res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
            delayed(SC2.read_parcel)(c, train[:, np.flatnonzero(flat == v)], rows[:, np.flatnonzero(flat == v)],
                                     tgt) for c, v in named.items())
        if not all(r["finite"] for r in res):
            stop(f"a box's {key} components are not finite ({bank})")
        return {r["name"]: r["pred"] for r in res}, {r["name"]: r["inner"] for r in res}

    def families(sets, t, folds, tags):
        fam, preds_out = {}, {}
        for tag in tags:
            preds, inners = sets[tag]
            fam[tag] = {}
            for k in S3.KINDS:
                fam[tag][k] = {}
                for g in S3.READ_GROUPS:
                    ms, w = cols[(k, g)]
                    p, picks = SC2.chosen(names, preds, inners, folds, ms, w)
                    preds_out[(tag, k, g)] = p
                    fam[tag][k][g] = {"read": SC2.read_of(t, p, ms, w), "picks": picks}
        return fam, preds_out

    # pass 1: parity on the old bank with every subject
    n1 = len(subjects)
    t1_ = standardized(targets)
    crops = {c: m.astype(bool) for c, m in np.load(a.crops).items() if c in S3.CROPS}
    cached156 = json.loads(Path(a.cached156).read_text())["sets"]["ANAT"]["step_a"]["regions"]
    report["pass1"] = {"subjects": int(n1), "masks": {}}
    for c, g in SC.MASKS:
        for view, key in R.BANK_KEYS.items():
            vox = SC.masked_voxels(a.old_bank, crops[c], key)
            rows = np.stack([vox[where_old[s][0]][where_old[s][1]] for s in subjects])
            r = SC2.read_parcel(c, vox["train"], rows, targets)
            now = SC2.read_of(t1_, r["pred"], *cols[("unique", g)])
            then = cached156[c][view]["unique"][g]
            report["pass1"]["masks"][f"{c}-{g} {view}"] = {"read": now, "stage156": then}
            if abs(now - then) > SC.PARITY_TOL:
                stop(f"pass 1: the {c} mask's {view} voxels do not recompute stage 156's {c}-{g} read: {now:.4f} "
                     f"against {then:.4f}")
    cached223 = json.loads(Path(a.cached223).read_text())
    if "families" not in cached223:
        stop("stage 223's score.json holds no family reads")
    folds1 = SC2.folds_of(n1)
    sets1 = {tag: box_reads(a.old_bank, key, where_old, subjects, targets) for tag, key in R.BANK_KEYS.items()}
    fam1, _ = families(sets1, t1_, folds1, list(R.BANK_KEYS))
    worst = max(((tag, k, g, abs(fam1[tag][k][g]["read"] - cached223["families"][tag][k][g]["read"]))
                 for tag in fam1 for k in S3.KINDS for g in S3.READ_GROUPS), key=lambda x: x[3])
    report["pass1"]["family_check"] = {"max_diff": worst[3], "worst": f"{worst[0]} {worst[1]} {worst[2]}"}
    if worst[3] > FAMILY_TOL:
        stop(f"pass 1: the boxes do not recompute stage 223's reads (largest difference {worst[3]:.4f}, "
             f"{report['pass1']['family_check']['worst']})")
    del sets1
    save()
    print(f"pass 1: the masks recompute stage 156 and the boxes stage 223 (within {worst[3]:.1e})", flush=True)

    # pass 2: matched subjects, the same training subjects for every source
    keep = np.array([s not in dropped for s in subjects])
    subj = subjects[keep]
    n = len(subj)
    report["subjects"] = int(n)
    report["dropped_among_subjects"] = int((~keep).sum())
    tgt = targets[keep]
    t = standardized(tgt)
    folds = SC2.folds_of(n)
    train_old = np.flatnonzero([s not in dropped for s in old_ids["train"]])
    if not np.array_equal(old_ids["train"][train_old], new_ids["train"]):
        stop("the old bank's training rows do not select the new bank's training subjects")
    sets = {"T1": box_reads(a.new_bank, "t1", where_new, subj, tgt),
            "FLAIR_stored": box_reads(a.old_bank, "flair", where_old, subj, tgt, train_old),
            "FLAIR": box_reads(a.new_bank, "flair", where_new, subj, tgt)}
    print(f"pass 2: {n} subjects ({report['dropped_among_subjects']} dropped); every box read from three sources",
          flush=True)
    codes = {}
    for name in needed:
        path, view = sets_in[name]
        try:
            codes[name] = SC.load_set(path, view, a.old_bank, subj, where_old)
        except (ValueError, OSError, KeyError) as e:
            stop(str(e))
        if codes[name].shape[1] != len(names):
            stop(f"{name} holds {codes[name].shape[1]} boxes, not {len(names)}")
    res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
        delayed(S3.read_code)(f"{tag}|{c}", codes[tag][:, b], tgt) for tag in codes for b, c in enumerate(names))
    del codes
    for r in res:
        tag, c = r["name"].split("|")
        if not r["finite"]:
            stop(f"{tag}: box {c}'s code is not finite")
        sets.setdefault(tag, ({}, {}))
        sets[tag][0][c], sets[tag][1][c] = r["pred"], r["inner"]
    del res
    fam, fam_preds = families(sets, t, folds, list(SOURCES) + needed)
    report["families"] = fam
    save()

    def compare(x, y, g):
        ms, w = cols[("unique", g)]
        px, py = fam_preds[(x, "unique", g)], fam_preds[(y, "unique", g)]
        rx, ry = fam[x]["unique"][g]["read"], fam[y]["unique"][g]["read"]
        return {"x": x, "y": y, "read": rx, "against_read": ry, "gain": rx - ry,
                "interval": SC.interval(lambda idx: SC2.read_of(t, px, ms, w, idx) - SC2.read_of(t, py, ms, w, idx),
                                        n)}

    comparisons = {"R227a": {g: compare("FLAIR", "FLAIR_stored", g) for g in S3.READ_GROUPS},
                   "R227b": {g: compare("T1", "FLAIR", g) for g in S3.READ_GROUPS},
                   "R227c": {g: {str(s): compare(f"s{s}", "FLAIR", g) for s in S3.SEEDS} for g in S3.READ_GROUPS}}
    described = {
        "FLAIR-view code against the aligned FLAIR read": (f"s{{s}}_flair", "FLAIR"),
        "mean of the two views against the aligned FLAIR read": (f"s{{s}}_mean", "FLAIR"),
        "T1-view code against the stored FLAIR read (R223b on matched subjects)": (f"s{{s}}", "FLAIR_stored"),
        "T1-view code against the T1 read": (f"s{{s}}", "T1"),
    }
    for label, (x, y) in described.items():
        comparisons[label] = {g: {str(s): compare(x.format(s=s), y, g) for s in S3.SEEDS} for g in S3.READ_GROUPS}
    comparisons["T1 against the stored FLAIR read (R223a on matched subjects)"] = {
        g: compare("T1", "FLAIR_stored", g) for g in S3.READ_GROUPS}
    report["comparisons"] = comparisons
    report["picks_described"] = {tag: {g: fam[tag]["unique"][g]["picks"] for g in S3.READ_GROUPS} for tag in SOURCES}
    report["rules"] = verdicts(comparisons)
    text = json.dumps(report)
    if "_S_" in text:
        stop("an ID-like string in the report")
    save()
    print(f"stage {STAGE}: {report['rules']['verdict']}", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage {STAGE}: stopped: {rep['stopped']}\n"
    else:
        fam, comp = rep["families"], rep["comparisons"]
        p1 = rep["pass1"]
        lines = [f"== Stage {STAGE}, ADNI: the boxes' FLAIR read on the aligned bank; {rep['subjects']} matched subjects "
                 f"({rep['dropped_among_subjects']} dropped of {p1['subjects']}; {rep['dropped_in_bank']} dropped from "
                 f"the bank)",
                 f"-- pass 1: masks recompute stage 156; boxes recompute stage 223 within "
                 f"{p1['family_check']['max_diff']:.1e}",
                 "-- own-part reads (unique): " + "; ".join(
                     f"{tag} " + " ".join(f"{g} {fam[tag]['unique'][g]['read']:.3f}" for g in S3.READ_GROUPS)
                     for tag in SOURCES)]

        def fmt(d):
            return f"{d['gain']:+.3f} [{d['interval'][0]:+.3f}, {d['interval'][1]:+.3f}]"

        for r in ("R227a", "R227b"):
            lines.append(f"-- {r} ({comp[r]['MTL']['x']} minus {comp[r]['MTL']['y']}): " +
                         "; ".join(f"{g} {fmt(comp[r][g])}" for g in S3.READ_GROUPS))
        lines.append("-- R227c (T1-view code minus aligned FLAIR): " + "; ".join(
            f"{g} " + ", ".join(f"s{s} {fmt(comp['R227c'][g][str(s)])}" for s in S3.SEEDS) for g in S3.READ_GROUPS))
        for label in [k for k in comp if not k.startswith("R227")]:
            per = comp[label]
            if "gain" in per["MTL"]:
                lines.append(f"-- {label}: " + "; ".join(f"{g} {fmt(per[g])}" for g in S3.READ_GROUPS))
            else:
                lines.append(f"-- {label}: " + "; ".join(
                    f"{g} " + ", ".join(f"{per[g][str(s)]['gain']:+.3f}" for s in S3.SEEDS) for g in S3.READ_GROUPS))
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
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--cached223", required=True)
    p.add_argument("--cached156", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--parcels", required=True)
    p.add_argument("--crops", required=True)
    for opt in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{opt}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
