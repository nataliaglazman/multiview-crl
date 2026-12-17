"""Stage 223's scoring (rules in causal/stage223/NOTES.md, written 15 Dec 18:00 before any code or result): on ADNI,
how much of the MTL and DGM own parts can a T1-FLAIR content code hold? FreeSurfer measures on T1. A code that is the
same function of the shared content from either scan is a function of the FLAIR scan too, so it reads a T1-measured
target no better than the FLAIR scan does. Stage 212's 256 boxes are read from their FLAIR components against their T1
components (R223a: is the T1 bar the content bar?), and the per-box T1-FLAIR codes against the FLAIR read (R223b).

Reused unchanged: stage 156's region_adni (load_work, column_groups, unique_parts, pcs, bank_index, weighted,
BANK_KEYS) and crop_gate (standardized), stage 179's score179 (subjects_156), stage 212's score212 (read_parcel,
chosen, read_of, reads_of, folds_of, parcel_names, overlap), stage 213's score213 (read_code and its constants) and
stage 218's score218 (load_view).

    python score223.py OUT.json --set NAME=EXPORT[:VIEW] ... --cached218 SCORE218.json --cached216 SCORE216.json
        --work WORK --bank BANK --parcels PARCELS212.NPZ --cached212 SCORE212.json --cached156 SCORE156.json
        --crops CROPS_ANAT.npz [--exports156 ... --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score223.py rules OUT.json [--summary TXT]

Set names: s{seed}_{length} (the T1 view), s{seed}_{length}_flair and s{seed}_{length}_mean, for lengths 160k and 80k.
VIEW is t1 (the default), flair, or mean (the two views' codes averaged, as stage 213).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import score213 as S3

STAGE = 223
SEED = 223  # the resamples
GAIN = 0.02  # both rules: at least this much, with the paired interval clear of zero
PARITY_TOL = 0.005  # the masks' reads against stage 156's score.json
CODE_TOL = 0.002  # the codes' chosen reads against stages 218 and 216's score.json
FLAIR_VENT_RAW_CHECK = 0.30
LENGTHS = ("160k", "80k")
VIEW_SUFFIX = {"t1": "", "flair": "_flair", "mean": "_mean"}
MASKS = (("MT", "MTL"), ("DG", "DGM"))
ANCHORS = ("GEO256_214", "GEO256_121", "GEO256_028")
LOWERS = "longer training lowers it"
BARS = ("T1", "FLAIR")  # the boxes' components, by scan
SPLITS = ("train", "val", "test")


def interval(fn, n):
    rng = np.random.default_rng(SEED)
    draws = [fn(rng.integers(0, n, n)) for _ in range(S3.RESAMPLES)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def masked_voxels(bank, mask, key, chunk=64):
    """Per split, every subject's `key` scan (t1 or flair) inside `mask` (float32, voxels in C order), as stage 212's
    domain_voxels reads T1."""
    out = {}
    for split in SPLITS:
        arr = np.load(Path(bank) / f"{split}_{key}.npy", mmap_mode="r")
        out[split] = np.concatenate([np.asarray(arr[s:s + chunk], np.float32)[:, mask]
                                     for s in range(0, len(arr), chunk)])
    return out


def load_set(path, view, bank, subjects, where):
    """A code set: one view of an export, or the mean of its two views (stage 213's "mean")."""
    import score218 as S8

    if view == "mean":
        return (S8.load_view(path, "t1", bank, subjects, where) + S8.load_view(path, "flair", bank, subjects, where)) / 2
    return S8.load_view(path, view, bank, subjects, where)


def primary_length(rep218):
    """The codes R223b reads, by stage 221's choice: the 160,000-step codes, unless either of stage 218's verdicts
    reads "longer training lowers it". ValueError if stage 218's report has no verdicts."""
    if "stopped" in rep218 or "rules" not in rep218:
        raise ValueError("stage 218's score.json holds no verdicts, so the codes cannot be chosen")
    lowered = [k for k, v in rep218["rules"]["rules"].items() if v["verdict"] == LOWERS]
    if lowered:
        return "80k", f"stage 218: {', '.join(lowered)} reads \"{LOWERS}\""
    return "160k", "stage 218: " + rep218["rules"]["verdict"]


def call(d, gain=GAIN):
    """"above" (at least `gain` more, interval above zero), "below" (at least `gain` less, interval below zero) or
    "level"."""
    lo, hi = d["interval"]
    return "above" if d["gain"] >= gain and lo > 0 else "below" if d["gain"] <= -gain and hi < 0 else "level"


def verdicts(comparisons):
    """R223a and R223b from {"R223a": {g: comparison}, "R223b": {g: {seed: comparison}}}."""
    out = {}
    words = {"above": "the T1 bar overstates the content bar", "below": "FLAIR reads more", "level": "no different"}
    for g in S3.RULE_GROUPS:
        c = call(comparisons["R223a"][g])
        out[f"R223a {g}"] = {"call": c, "verdict": words[c]}
        calls = {s: call(d) for s, d in comparisons["R223b"][g].items()}
        top = [k for k in ("above", "level", "below") if sum(v == k for v in calls.values()) >= 2]
        out[f"R223b {g}"] = {"calls": calls, "verdict": top[0] if top else "mixed"}
    return {"rules": out, "verdict": "; ".join(f"{k}: {v['verdict']}" for k, v in out.items())}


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
        if sets_in[name][1] not in VIEW_SUFFIX:
            stop(f"{name}: unknown view {sets_in[name][1]}")
    needed = [f"s{s}_{L}{suffix}" for s in S3.SEEDS for L in LENGTHS for suffix in VIEW_SUFFIX.values()]
    for nm in needed:
        if nm not in sets_in:
            stop(f"no code set named {nm}")
    rep218 = json.loads(Path(a.cached218).read_text())
    try:
        length, why = primary_length(rep218)
    except ValueError as e:
        stop(str(e))
    other = [L for L in LENGTHS if L != length][0]
    report["codes_used"] = {"length": length, "why": why}
    print(f"codes: {length} ({why})", flush=True)

    work = Path(a.work)
    z, _, _, _ = R.load_work(work)
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only: every bank subject, in split order
        subjects = np.array(list(R.bank_index(a.bank)))
        z_re = z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    n = len(subjects)
    report["subjects"] = int(n)
    print(f"subjects: {n}, stage 156's targets rebuilt exactly", flush=True)
    unique = R.unique_parts(z, groups, a.jobs)
    targets, cols = [], {}
    for kind, src in (("raw", z), ("unique", unique)):
        for g in S3.READ_GROUPS:
            ms = list(range(len(targets), len(targets) + len(groups[g])))
            targets += [src[:, j] for j in groups[g]]
            cols[(kind, g)] = (ms, src[:, groups[g]].var(0))
    targets = np.column_stack(targets)
    t = np.column_stack([G.standardized(targets[:, j].reshape(-1, 1))[:, 0] for j in range(targets.shape[1])])
    folds = SC2.folds_of(n)
    where = R.bank_index(a.bank)

    # check: the anatomical masks' T1 and FLAIR voxels, through 64 components and the readout, give stage 156's reads
    crops = {c: m.astype(bool) for c, m in np.load(a.crops).items() if c in S3.CROPS}
    cached156 = json.loads(Path(a.cached156).read_text())["sets"]["ANAT"]["step_a"]["regions"]
    report["masks"] = {}
    for c, g in MASKS:
        for view, key in R.BANK_KEYS.items():
            vox = masked_voxels(a.bank, crops[c], key)
            rows = np.stack([vox[where[s][0]][where[s][1]] for s in subjects])
            r = SC2.read_parcel(c, vox["train"], rows, targets)
            now = SC2.read_of(t, r["pred"], *cols[("unique", g)])
            then = cached156[c][view]["unique"][g]
            report["masks"][f"{c}-{g} {view}"] = {"read": now, "stage156": then}
            if abs(now - then) > PARITY_TOL:
                stop(f"the {c} mask's {view} voxels do not recompute stage 156's {c}-{g} read: {now:.4f} against "
                     f"{then:.4f}")
    save()
    print("the masks recompute stage 156's reads: " + ", ".join(f"{k} {v['read']:.4f}" for k, v in
                                                                 report["masks"].items()), flush=True)

    # the bars: each box's T1 and FLAIR voxels, 64 components each, every target read
    parcels = np.load(a.parcels)
    labels, domain = parcels[S3.SET], parcels["domain"].astype(bool)
    named = SC2.parcel_names(S3.SET, labels)
    names = list(named)
    flat = labels[domain]
    sets = {}
    cached212 = json.loads(Path(a.cached212).read_text())["sets"][S3.SET]["reads"]
    for view, key in R.BANK_KEYS.items():
        dom = masked_voxels(a.bank, domain, key)
        rows = np.stack([dom[where[s][0]][where[s][1]] for s in subjects])
        train = dom["train"]
        del dom
        res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
            delayed(SC2.read_parcel)(c, train[:, np.flatnonzero(flat == v)], rows[:, np.flatnonzero(flat == v)],
                                     targets) for c, v in named.items())
        del train, rows
        if not all(r["finite"] for r in res):
            stop(f"a box's {view} components are not finite")
        sets[view] = ({r["name"]: r["pred"] for r in res}, {r["name"]: r["inner"] for r in res})
        del res
        if view == "T1":
            now = {c: SC2.reads_of(t, sets["T1"][0][c], cols) for c in names}
            worst = max(((c, k, g, abs(now[c][k][g] - cached212[c][k][g])) for c in names for k in S3.KINDS
                         for g in S3.READ_GROUPS), key=lambda x: x[3])
            report["bar_check"] = {"boxes": len(names), "max_diff": worst[3], "worst": f"{worst[0]} {worst[1]} {worst[2]}"}
            if set(names) != set(cached212) or worst[3] > S3.BAR_TOL:
                stop(f"the boxes' T1 components do not reproduce stage 212's reads (largest difference {worst[3]:.4f}, "
                     f"{report['bar_check']['worst']})")
            print(f"the T1 bar recomputes: stage 212's {S3.SET} reads within {worst[3]:.1e}", flush=True)
        save()

    fam, fam_preds, per_box = {}, {}, {}

    def families(tag):
        preds, inners = sets[tag]
        per_box[tag] = {c: SC2.reads_of(t, preds[c], cols) for c in names}
        fam[tag] = {}
        for k in S3.KINDS:
            fam[tag][k] = {}
            for g in S3.READ_GROUPS:
                ms, w = cols[(k, g)]
                p, picks = SC2.chosen(names, preds, inners, folds, ms, w)
                fam_preds[(tag, k, g)] = p
                fam[tag][k][g] = {"read": SC2.read_of(t, p, ms, w), "picks": picks}

    for tag in BARS:
        families(tag)
    report["flair_vent_check"] = {"read": fam["FLAIR"]["raw"]["VENT"]["read"], "need": FLAIR_VENT_RAW_CHECK}
    if fam["FLAIR"]["raw"]["VENT"]["read"] < FLAIR_VENT_RAW_CHECK:
        stop(f"the boxes' FLAIR components read VENT's raw measures at {fam['FLAIR']['raw']['VENT']['read']:.3f}, "
             f"under {FLAIR_VENT_RAW_CHECK}")
    save()

    # the codes
    codes = {}
    for name in needed:
        path, view = sets_in[name]
        try:
            codes[name] = load_set(path, view, a.bank, subjects, where)
        except (ValueError, OSError, KeyError) as e:
            stop(str(e))
        if codes[name].shape[1] != len(names):
            stop(f"{name} holds {codes[name].shape[1]} boxes, not {len(names)}")
    print(f"code sets: {len(codes)}, every bank subject, finite", flush=True)
    res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
        delayed(S3.read_code)(f"{tag}|{c}", codes[tag][:, b], targets) for tag in codes for b, c in enumerate(names))
    del codes
    for r in res:
        tag, c = r["name"].split("|")
        if not r["finite"]:
            stop(f"{tag}: box {c}'s code is not finite")
        sets.setdefault(tag, ({}, {}))
        sets[tag][0][c], sets[tag][1][c] = r["pred"], r["inner"]
    del res
    for tag in needed:
        families(tag)
    print(f"every box read in {len(needed)} code sets", flush=True)

    cached = {218: rep218.get("families", {}),
              216: json.loads(Path(a.cached216).read_text()).get("families", {})}
    rows_checked = []
    for s in S3.SEEDS:
        for tag, src in ((f"s{s}_160k", 218), (f"s{s}_80k", 218), (f"s{s}_160k_flair", 218), (f"s{s}_80k_flair", 216)):
            if tag not in cached[src]:
                stop(f"stage {src}'s score.json has no read of {tag}")
            for k in S3.KINDS:
                for g in S3.READ_GROUPS:
                    rows_checked.append((tag, src, k, g, abs(fam[tag][k][g]["read"] - cached[src][tag][k][g]["read"])))
    worst = max(rows_checked, key=lambda x: x[4])
    report["code_check"] = {"reads": len(rows_checked), "max_diff": worst[4],
                            "worst": f"{worst[0]} (stage {worst[1]}) {worst[2]} {worst[3]}"}
    if worst[4] > CODE_TOL:
        stop(f"the codes' reads do not reproduce stages 218 and 216's (largest difference {worst[4]:.4f}, "
             f"{report['code_check']['worst']})")
    print(f"the codes' reads recompute stages 218 and 216's within {worst[4]:.1e}", flush=True)
    report["families"] = fam
    save()

    def compare(x, y, g):
        ms, w = cols[("unique", g)]
        px, py = fam_preds[(x, "unique", g)], fam_preds[(y, "unique", g)]
        rx, ry = fam[x]["unique"][g]["read"], fam[y]["unique"][g]["read"]
        return {"x": x, "y": y, "read": rx, "against_read": ry, "gain": rx - ry,
                "interval": interval(lambda idx: SC2.read_of(t, px, ms, w, idx) - SC2.read_of(t, py, ms, w, idx), n)}

    comparisons = {"R223a": {g: compare("T1", "FLAIR", g) for g in S3.READ_GROUPS},
                   "R223b": {g: {str(s): compare(f"s{s}_{length}", "FLAIR", g) for s in S3.SEEDS}
                             for g in S3.READ_GROUPS}}
    described = {
        "FLAIR-view code against the FLAIR read": (f"s{{s}}_{length}_flair", "FLAIR"),
        "mean of the two views against the FLAIR read": (f"s{{s}}_{length}_mean", "FLAIR"),
        "T1-view code minus FLAIR-view code": (f"s{{s}}_{length}", f"s{{s}}_{length}_flair"),
        "T1-view code against the T1 read (stages 213-218's comparison)": (f"s{{s}}_{length}", "T1"),
        f"{other} T1-view code against the FLAIR read": (f"s{{s}}_{other}", "FLAIR"),
        f"{other} FLAIR-view code against the FLAIR read": (f"s{{s}}_{other}_flair", "FLAIR"),
    }
    for label, (x, y) in described.items():
        comparisons[label] = {g: {str(s): compare(x.format(s=s), y.format(s=s), g) for s in S3.SEEDS}
                              for g in S3.READ_GROUPS}
    report["comparisons"] = comparisons

    report["anchors"] = {c: {tag: per_box[tag][c] for tag in per_box} for c in ANCHORS if c in named}
    report["error_correlation"] = {}
    for g in S3.READ_GROUPS:
        ms, w = cols[("unique", g)]
        e1 = t[:, ms] - fam_preds[("T1", "unique", g)][:, ms]
        e2 = t[:, ms] - fam_preds[("FLAIR", "unique", g)][:, ms]
        vals = [float(np.corrcoef(e1[:, j], e2[:, j])[0, 1]) for j in range(len(ms))]
        report["error_correlation"][g] = R.weighted(vals, w) if len(ms) > 1 else vals[0]
    report["picks_described"] = {
        tag: {g: [{"box": c, "overlap": SC2.overlap(labels == named[c], crops)} for c in fam[tag]["unique"][g]["picks"]]
              for g in S3.READ_GROUPS} for tag in list(BARS) + [f"s{s}_{length}" for s in S3.SEEDS]}
    report["rules"] = verdicts({"R223a": comparisons["R223a"], "R223b": comparisons["R223b"]})
    save()
    print(f"stage {STAGE}: {report['rules']['verdict']}", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage {STAGE}: stopped: {rep['stopped']}\n"
    else:
        fam = rep["families"]
        lines = [f"== Stage {STAGE}, ADNI: the 256 boxes' FLAIR read against their T1 read, and the per-box codes "
                 f"against the FLAIR read; {rep['subjects']} subjects",
                 "-- checks: subjects rebuilt; the masks recompute stage 156 ("
                 + ", ".join(f"{k} {v['read']:.4f}/{v['stage156']:.4f}" for k, v in rep["masks"].items())
                 + f"); the T1 boxes recompute stage 212 (largest difference {rep['bar_check']['max_diff']:.1e}); the "
                 f"codes recompute stages 218 and 216 ({rep['code_check']['reads']} reads, largest difference "
                 f"{rep['code_check']['max_diff']:.1e}); FLAIR VENT raw {rep['flair_vent_check']['read']:.2f} (need "
                 f"{rep['flair_vent_check']['need']:.2f})",
                 f"-- codes used: {rep['codes_used']['length']} ({rep['codes_used']['why']})"]
        for kind in ("unique", "raw"):
            lines.append(f"-- {kind}, chosen on training folds (256 boxes): " + "  ".join(S3.READ_GROUPS))
            for tag in fam:
                lines.append(f"   {tag:16s}" + "".join(f"{fam[tag][kind][g]['read']:+9.3f}" for g in S3.READ_GROUPS))

        def line(label, d):
            lo, hi = d["interval"]
            return (f"   {label}: {d['x']} {d['read']:+.3f} - {d['y']} {d['against_read']:+.3f} = {d['gain']:+.3f} "
                    f"[{lo:+.3f}, {hi:+.3f}] ({call(d)})")

        for g, d in rep["comparisons"]["R223a"].items():
            lines.append(line(f"R223a {g}", d))
        for label, per in rep["comparisons"].items():
            if label == "R223a":
                continue
            lines.append(f"-- {label}" if label != "R223b" else "-- R223b: T1-view code against the FLAIR read")
            for g, seeds in per.items():
                for s, d in seeds.items():
                    lines.append(line(f"{g} s{s}", d))
        lines.append("-- error correlation, T1 and FLAIR reads (own parts): "
                     + ", ".join(f"{g} {v:.2f}" for g, v in rep["error_correlation"].items()))
        for c, per in rep["anchors"].items():
            lines.append(f"-- at {c} (own parts VENT MTL DGM): " + "; ".join(
                f"{tag} " + " ".join(f"{per[tag]['unique'][g]:+.3f}" for g in S3.READ_GROUPS) for tag in per))
        for tag, per in rep["picks_described"].items():
            lines.append(f"-- {tag} chose: " + "; ".join(f"{g} " + ", ".join(p["box"] for p in picks)
                                                        for g, picks in per.items()))
        for k, r in rep["rules"]["rules"].items():
            calls = r["calls"] if "calls" in r else {"": r["call"]}
            lines.append(f"rule {k}: " + ", ".join(f"s{s} {c}" if s else c for s, c in calls.items())
                         + f" -> {r['verdict']}")
        lines.append(f"rules: {rep['rules']['verdict']}")
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("out")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        rules(a.out, a.summary)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--set", action="append", required=True)
    for k in ("work", "bank", "parcels", "cached212", "cached156", "cached218", "cached216", "crops"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
