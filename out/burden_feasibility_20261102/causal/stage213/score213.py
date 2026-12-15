"""Stage 213 (rules in causal/stage213/NOTES.md, written 14 Dec 23:11, amended 23:14, before any code or result): does
a two-view InfoNCE code learned for each of stage 212's 256 boxes (box_infonce.py) read the medial temporal and deep
grey own parts better than the box's own T1 components (R213)?

Each box's code is read exactly as stage 212 reads a parcel: score212's fast readout (equal to crop_gate's kernel_r2),
stage 156's subjects and own parts, five folds, and the box chosen on training folds among the 256. The bar is the
same boxes' T1 components, recomputed here and checked against stage 212's score.json.

Reused unchanged: stage 212's score212 (fast_reads, read_parcel, read_of, reads_of, chosen, folds_of, domain_voxels,
parcel_names, overlap), stage 156's region_adni (load_work, column_groups, unique_parts, bank_index, weighted, pcs) and
crop_gate (standardized), stage 179's score179 (subjects_156).

    python score213.py OUT.json --work WORK --bank BANK --parcels PARCELS212.NPZ --cached212 SCORE212.json
        --exports DIR --runs DIR --crops CROPS_ANAT.npz [--exports156 ... --freesurfer ...] [--jobs 16]
        [--subjects-from-bank]
    python score213.py rules OUT.json [--summary TXT]

DIR (exports) holds s{seed}_trained.npz and s{seed}_untrained.npz for seeds 42, 1 and 2 (box_infonce.py export);
DIR (runs) holds each seed's run folder s{seed}/ with log.jsonl. Everything written to OUT.json is an aggregate.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
VIEWS = ("t1", "flair", "mean")
RULE_GROUPS = ("MTL", "DGM")
READ_GROUPS = ("VENT", "MTL", "DGM")
KINDS = ("raw", "unique")
SET = "GEO256"
CROPS = ("MT", "DG", "V")
GAIN = 0.02
BAR_TOL = 0.002
VENT_RAW_CHECK = 0.30
SEED = 213  # the resamples
RESAMPLES = 1000
SPLITS = ("train", "val", "test")


def interval(fn, n):
    rng = np.random.default_rng(SEED)
    draws = [fn(rng.integers(0, n, n)) for _ in range(RESAMPLES)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def read_code(name, x, targets):
    """One box's code (subjects, units): every target read with stage 212's fast readout."""
    import score212 as SC2

    out = {"name": name, "finite": bool(np.isfinite(x).all())}
    if out["finite"]:
        _, out["pred"], out["inner"] = SC2.fast_reads(x, targets)
    return out


def load_export(path, bank, subjects, where):
    """An export's codes for `subjects`, per view: {view: (subjects, boxes, units)}; stops (ValueError) unless it holds
    every bank subject in the bank's order, both views, finite."""
    e = np.load(path)
    for split in SPLITS:
        ids = np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        if f"{split}_ids" not in e.files or not np.array_equal(e[f"{split}_ids"].astype(str), ids):
            raise ValueError(f"{Path(path).name} does not hold the bank's {split} subjects in the bank's order")
        for v in ("t1", "flair"):
            if e[f"{split}_{v}"].shape[0] != len(ids) or not np.isfinite(e[f"{split}_{v}"]).all():
                raise ValueError(f"{Path(path).name}: {split} {v} codes are missing subjects or not finite")
    out = {}
    for v in ("t1", "flair"):
        per = {split: e[f"{split}_{v}"] for split in SPLITS}
        out[v] = np.stack([per[where[s][0]][where[s][1]] for s in subjects]).astype(np.float64)
    out["mean"] = (out["t1"] + out["flair"]) / 2
    return out, json.loads(str(e["meta"]))


def verdicts(seeds):
    """R213 per group: {g: {seed: {"gain", "interval"}}} -> each seed beats / worse / neither; the verdict."""
    out = {}
    for g in RULE_GROUPS:
        calls = {}
        for s, d in seeds[g].items():
            lo, hi = d["interval"]
            calls[s] = "beats" if d["gain"] >= GAIN and lo > 0 else "worse" if d["gain"] <= -GAIN and hi < 0 else "no"
        beat = sum(c == "beats" for c in calls.values())
        worse = sum(c == "worse" for c in calls.values())
        v = ("the learned box codes read more than the box's T1 components" if beat >= 2 else
             "less" if worse >= 2 else "no different")
        out[g] = {"calls": calls, "beats": beat, "worse": worse, "verdict": v}
    return {"groups": out, "verdict": "; ".join(f"{g}: {out[g]['verdict']}" for g in RULE_GROUPS)}


def score(out, a):
    from joblib import Parallel, delayed

    import crop_gate as G
    import region_adni as R
    import score179 as S
    import score212 as SC2

    report = {"stage": 213, "part": "adni"}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage 213 stops: {reason}")

    work = Path(a.work)
    z, _, _, inputs = R.load_work(work)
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
        for g in READ_GROUPS:
            ms = list(range(len(targets), len(targets) + len(groups[g])))
            targets += [src[:, j] for j in groups[g]]
            cols[(kind, g)] = (ms, src[:, groups[g]].var(0))
    targets = np.column_stack(targets)
    t = np.column_stack([G.standardized(targets[:, j].reshape(-1, 1))[:, 0] for j in range(targets.shape[1])])
    folds = SC2.folds_of(n)
    where = R.bank_index(a.bank)

    parcels = np.load(a.parcels)
    labels, domain = parcels[SET], parcels["domain"].astype(bool)
    named = SC2.parcel_names(SET, labels)
    names = list(named)
    flat = labels[domain]
    dom = SC2.domain_voxels(a.bank, domain)
    rows = np.stack([dom[where[s][0]][where[s][1]] for s in subjects])
    train = dom["train"]
    del dom
    res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
        delayed(SC2.read_parcel)(c, train[:, np.flatnonzero(flat == v)], rows[:, np.flatnonzero(flat == v)], targets)
        for c, v in named.items())
    if not all(r["finite"] for r in res):
        stop("a box's T1 components are not finite")
    sets = {"PCA": ({r["name"]: r["pred"] for r in res}, {r["name"]: r["inner"] for r in res})}
    cached = json.loads(Path(a.cached212).read_text())
    then = cached["sets"][SET]["reads"]
    now = {c: SC2.reads_of(t, sets["PCA"][0][c], cols) for c in names}
    worst = max(((c, k, g, abs(now[c][k][g] - then[c][k][g])) for c in names for k in KINDS for g in READ_GROUPS),
                key=lambda x: x[3])
    report["bar_check"] = {"boxes": len(names), "max_diff": worst[3], "worst": f"{worst[0]} {worst[1]} {worst[2]}"}
    if set(names) != set(then) or worst[3] > BAR_TOL:
        stop(f"the boxes' T1 components do not reproduce stage 212's reads (largest difference {worst[3]:.4f}, "
             f"{report['bar_check']['worst']})")
    print(f"the bar recomputes: stage 212's {SET} reads within {worst[3]:.1e}", flush=True)
    masks = {g: cached["mask"][g]["stage156"] for g in RULE_GROUPS}
    report["masks"] = masks
    save()

    exports = Path(a.exports)
    codes, metas = {}, {}
    for s in SEEDS:
        for kind in ("trained", "untrained"):
            try:
                c, metas[(s, kind)] = load_export(exports / f"s{s}_{kind}.npz", a.bank, subjects, where)
            except (ValueError, OSError, KeyError) as e:
                stop(str(e))
            if metas[(s, kind)]["untrained"] != (kind == "untrained") or c["t1"].shape[1] != len(names):
                stop(f"s{s}_{kind}.npz is not the expected export: {metas[(s, kind)]}")
            for v in (VIEWS if kind == "trained" else ("t1",)):
                codes[f"s{s}_{kind}_{v}"] = c[v]
    print(f"exports: {len(SEEDS)} seeds, trained and untrained, every bank subject, finite", flush=True)
    tags = list(codes)
    res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
        delayed(read_code)(f"{tag}|{c}", codes[tag][:, b], targets) for tag in tags for b, c in enumerate(names))
    for r in res:
        tag, c = r["name"].split("|")
        if not r["finite"]:
            stop(f"{tag}: box {c}'s code is not finite")
        sets.setdefault(tag, ({}, {}))
        sets[tag][0][c], sets[tag][1][c] = r["pred"], r["inner"]
    del res
    print(f"every box read in {len(tags)} code sets", flush=True)

    crops = {c: m.astype(bool) for c, m in np.load(a.crops).items() if c in CROPS}
    reads, fam, fam_preds = {}, {}, {}
    for tag, (preds, inners) in sets.items():
        per_box = {c: SC2.reads_of(t, preds[c], cols) for c in names}
        reads[tag] = {"best": {k: {g: max(([c, per_box[c][k][g]] for c in names), key=lambda x: x[1])
                                   for g in READ_GROUPS} for k in KINDS}}
        fam[tag] = {}
        for k in KINDS:
            fam[tag][k] = {}
            for g in READ_GROUPS:
                ms, w = cols[(k, g)]
                p, picks = SC2.chosen(names, preds, inners, folds, ms, w)
                fam_preds[(tag, k, g)] = p
                fam[tag][k][g] = {"read": SC2.read_of(t, p, ms, w), "picks": picks}
        if tag == "PCA" or tag.endswith("trained_t1"):
            reads[tag]["boxes"] = {c: per_box[c] for c in names}
    report["reads"] = reads
    report["families"] = fam
    report["picks_described"] = {
        tag: {g: [{"box": c, "overlap": SC2.overlap(labels == named[c], crops)} for c in fam[tag]["unique"][g]["picks"]]
              for g in RULE_GROUPS} for tag in sets if tag == "PCA" or tag.endswith("_trained_t1")}

    vent = {s: fam[f"s{s}_trained_t1"]["raw"]["VENT"]["read"] for s in SEEDS}
    report["vent_check"] = {"reads": {str(s): v for s, v in vent.items()}, "need": VENT_RAW_CHECK}
    if min(vent.values()) < VENT_RAW_CHECK:
        stop(f"a trained T1 code reads VENT's raw measures under {VENT_RAW_CHECK}: {vent}")

    gains = {g: {} for g in RULE_GROUPS}
    for g in RULE_GROUPS:
        ms, w = cols[("unique", g)]
        pb = fam_preds[("PCA", "unique", g)]
        for s in SEEDS:
            pc = fam_preds[(f"s{s}_trained_t1", "unique", g)]
            gains[g][str(s)] = {
                "code": fam[f"s{s}_trained_t1"]["unique"][g]["read"], "pca": fam["PCA"]["unique"][g]["read"],
                "gain": fam[f"s{s}_trained_t1"]["unique"][g]["read"] - fam["PCA"]["unique"][g]["read"],
                "interval": interval(lambda idx: SC2.read_of(t, pc, ms, w, idx) - SC2.read_of(t, pb, ms, w, idx), n)}
    report["gains"] = gains

    report["acquisition"] = {}
    acq = np.asarray(inputs["acq"], np.float64) if "acq" in inputs.files else np.zeros((n, 0))
    acq = acq[:, acq.std(0) > 0]
    awt = acq.var(0)
    for g in (RULE_GROUPS if acq.shape[1] else ()):
        for s in SEEDS:
            picks = fam[f"s{s}_trained_t1"]["unique"][g]["picks"]
            c = max(set(picks), key=picks.count)
            v = named[c]
            idx = np.flatnonzero(flat == v)
            feats = {"code": codes[f"s{s}_trained_t1"][:, names.index(c)], "pca": R.pcs(train[:, idx], rows[:, idx])}
            row = {"box": c}
            for kind, x in feats.items():
                ta, pa, _ = SC2.fast_reads(x, acq)
                row[kind] = R.weighted([SC2.r2(ta[:, j], pa[:, j]) for j in range(acq.shape[1])], awt)
            report["acquisition"][f"{g} s{s}"] = row

    report["curves"] = {}
    for s in SEEDS:
        log = Path(a.runs) / f"s{s}" / "log.jsonl"
        if log.exists():
            recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
            report["curves"][str(s)] = {"first": recs[0], "last": recs[-1], "records": len(recs)}
    report["r213"] = verdicts({g: {s: gains[g][s] for s in gains[g]} for g in RULE_GROUPS})
    save()
    print(f"R213: {report['r213']['verdict']}", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 213: stopped: {rep['stopped']}\n"
    else:
        fam = rep["families"]
        lines = [f"== Stage 213, ADNI: a two-view InfoNCE code per box (stage 212's 256 boxes, 32 units, seeds "
                 f"{', '.join(map(str, SEEDS))}) against the boxes' T1 components; {rep['subjects']} subjects",
                 f"-- checks: subjects rebuilt; the bar recomputes stage 212's reads (largest difference "
                 f"{rep['bar_check']['max_diff']:.1e}); exports complete and finite; VENT raw from the trained T1 codes "
                 + ", ".join(f"s{s} {v:.2f}" for s, v in rep["vent_check"]["reads"].items())
                 + f" (need {rep['vent_check']['need']:.2f})"]
        for kind in ("unique", "raw"):
            lines.append(f"-- {kind}, chosen on training folds (256 boxes): " + "  ".join(READ_GROUPS))
            for tag in fam:
                lines.append(f"   {tag:22s}" + "".join(f"{fam[tag][kind][g]['read']:+9.3f}" for g in READ_GROUPS))
        lines.append("-- masks: " + ", ".join(f"{g} {v:.3f}" for g, v in rep["masks"].items()))
        for g in RULE_GROUPS:
            for s, d in rep["gains"][g].items():
                lo, hi = d["interval"]
                pick = rep["picks_described"][f"s{s}_trained_t1"][g]
                lines.append(f"   {g} s{s}: code {d['code']:+.3f}, components {d['pca']:+.3f}, gain {d['gain']:+.3f} "
                             f"[{lo:+.3f}, {hi:+.3f}]; boxes chosen " + ", ".join(p["box"] for p in pick))
        for k, row in rep["acquisition"].items():
            lines.append(f"-- acquisition read at {k}'s box ({row['box']}): code {row['code']:+.3f}, components "
                         f"{row['pca']:+.3f}")
        for s, c in rep["curves"].items():
            lines.append(f"-- s{s} curve: step {c['last']['step']}, train loss {c['last']['train_loss']:.2f}; top-1 "
                         f"training subjects {c['last']['fit_top1']:.2f}, val {c['last']['val_top1']:.2f} (chance "
                         f"{1 / 64:.3f})")
        for g, r in rep["r213"]["groups"].items():
            lines.append(f"rule R213 {g}: " + ", ".join(f"s{s} {c}" for s, c in r["calls"].items())
                         + f" -> {r['verdict']}")
        lines.append(f"rule R213: {rep['r213']['verdict']}")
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
    for k in ("work", "bank", "parcels", "cached212", "exports", "runs", "crops"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
