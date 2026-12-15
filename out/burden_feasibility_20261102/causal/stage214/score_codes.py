"""Stages 214 and 215's scoring (rules in causal/stage214/NOTES.md, written 15 Dec 06:57, and causal/stage215/NOTES.md,
written 15 Dec 07:10, before any code or result): per-box codes read exactly as stages 212 and 213 read a box, against
the boxes' T1 components and against each other.

  - stage 214 (R214a, R214b): the T1-T1 codes against the boxes' T1 components, and against stage 213's T1-FLAIR codes
    of the same seed number (DGM);
  - stage 215 (R215): each seed's 40,000-step T1-FLAIR code against its own 20,000-step code (stage 213's).

Reused unchanged: stage 213's score213 (read_code, SEEDS, KINDS, READ_GROUPS, RULE_GROUPS, GAIN, BAR_TOL, VENT_RAW_CHECK),
stage 212's score212 (fast_reads, read_parcel, read_of, reads_of, chosen, folds_of, domain_voxels, parcel_names, overlap,
r2), stage 156's region_adni and crop_gate, stage 179's score179 (subjects_156).

    python score_codes.py OUT.json --stage 214|215 --set NAME=EXPORT[:VIEW] ... [--runs NAME=RUN_DIR ...]
        --work WORK --bank BANK --parcels PARCELS212.NPZ --cached212 SCORE212.json --crops CROPS_ANAT.npz
        [--exports156 ... --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score_codes.py rules OUT.json [--summary TXT]

Set names: stage 214 t1t1_s{seed}, t1t1_untrained_s{seed}, t1flair_s{seed}; stage 215 s{seed}_40k, s{seed}_20k (and
s{seed}_40k_flair, described). VIEW is t1 (the default) or flair.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import score213 as S3

SEED = {214: 214, 215: 215}  # the resamples
SPLITS = ("train", "val", "test")


def interval(fn, n, seed):
    rng = np.random.default_rng(seed)
    draws = [fn(rng.integers(0, n, n)) for _ in range(S3.RESAMPLES)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def load_view(path, view, bank, subjects, where):
    """An export's `view` codes for `subjects`: (subjects, boxes, units); ValueError unless it holds every bank subject
    in the bank's order, finite."""
    e = np.load(path)
    per = {}
    for split in SPLITS:
        ids = np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        if f"{split}_ids" not in e.files or not np.array_equal(e[f"{split}_ids"].astype(str), ids):
            raise ValueError(f"{Path(path).name} does not hold the bank's {split} subjects in the bank's order")
        key = f"{split}_{view}"
        if key not in e.files or e[key].shape[0] != len(ids) or not np.isfinite(e[key]).all():
            raise ValueError(f"{Path(path).name}: {split} {view} codes are missing, short or not finite")
        per[split] = e[key]
    return np.stack([per[where[s][0]][where[s][1]] for s in subjects]).astype(np.float64)


def calls(pairs, gain=S3.GAIN):
    """Per seed: "up" (at least `gain` more, interval above zero), "down" (at least `gain` less, interval below
    zero) or "no"."""
    out = {}
    for s, d in pairs.items():
        lo, hi = d["interval"]
        out[s] = "up" if d["gain"] >= gain and lo > 0 else "down" if d["gain"] <= -gain and hi < 0 else "no"
    return out


def verdicts(stage, comparisons):
    """R214a and R214b, or R215, from {rule: {g: {seed: {"gain", "interval"}}}}."""
    out = {}
    if stage == 214:
        for g in S3.RULE_GROUPS:
            c = calls(comparisons["R214a"][g])
            up, down = sum(v == "up" for v in c.values()), sum(v == "down" for v in c.values())
            out[f"R214a {g}"] = {"calls": c, "verdict": "more" if up >= 2 else "less" if down >= 2 else "no different"}
        c = calls(comparisons["R214b"]["DGM"])
        up = sum(v == "up" for v in c.values())
        out["R214b DGM"] = {"calls": c, "verdict": "the FLAIR pairing explains the deep-grey loss" if up >= 2
                            else "it does not"}
    else:
        for g in S3.RULE_GROUPS:
            c = calls(comparisons["R215"][g])
            up, down = sum(v == "up" for v in c.values()), sum(v == "down" for v in c.values())
            out[f"R215 {g}"] = {"calls": c, "verdict": "longer training improves" if up >= 2 else
                                "longer training lowers it" if down >= 2 else "no different"}
    return {"rules": out, "verdict": "; ".join(f"{k}: {v['verdict']}" for k, v in out.items())}


def plan(stage):
    """The stage's comparisons: {rule: (code set pattern, against pattern, groups)}; and its primary sets' pattern."""
    if stage == 214:
        return {"R214a": ("t1t1_s{s}", "PCA", S3.READ_GROUPS), "R214b": ("t1t1_s{s}", "t1flair_s{s}", S3.READ_GROUPS),
                "twin": ("t1t1_s{s}", "t1t1_untrained_s{s}", S3.READ_GROUPS)}, "t1t1_s{s}"
    return {"R215": ("s{s}_40k", "s{s}_20k", S3.READ_GROUPS), "against PCA": ("s{s}_40k", "PCA", S3.READ_GROUPS)}, \
        "s{s}_40k"


def score(out, a):
    from joblib import Parallel, delayed

    import crop_gate as G
    import region_adni as R
    import score179 as S
    import score212 as SC2

    stage = a.stage
    report = {"stage": stage, "part": "adni"}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {stage} stops: {reason}")

    comparisons_plan, primary = plan(stage)
    sets_in = {}
    for item in a.set:
        name, spec = item.split("=", 1)
        path, _, view = spec.partition(":")
        sets_in[name] = (path, view or "t1")
    for s in S3.SEEDS:
        for pattern, against, _ in comparisons_plan.values():
            for nm in (pattern.format(s=s), against.format(s=s)):
                if nm != "PCA" and nm not in sets_in:
                    stop(f"no code set named {nm}")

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
        for g in S3.READ_GROUPS:
            ms = list(range(len(targets), len(targets) + len(groups[g])))
            targets += [src[:, j] for j in groups[g]]
            cols[(kind, g)] = (ms, src[:, groups[g]].var(0))
    targets = np.column_stack(targets)
    t = np.column_stack([G.standardized(targets[:, j].reshape(-1, 1))[:, 0] for j in range(targets.shape[1])])
    folds = SC2.folds_of(n)
    where = R.bank_index(a.bank)

    parcels = np.load(a.parcels)
    labels, domain = parcels[S3.SET], parcels["domain"].astype(bool)
    named = SC2.parcel_names(S3.SET, labels)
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
    then = cached["sets"][S3.SET]["reads"]
    now = {c: SC2.reads_of(t, sets["PCA"][0][c], cols) for c in names}
    worst = max(((c, k, g, abs(now[c][k][g] - then[c][k][g])) for c in names for k in S3.KINDS for g in S3.READ_GROUPS),
                key=lambda x: x[3])
    report["bar_check"] = {"boxes": len(names), "max_diff": worst[3], "worst": f"{worst[0]} {worst[1]} {worst[2]}"}
    if set(names) != set(then) or worst[3] > S3.BAR_TOL:
        stop(f"the boxes' T1 components do not reproduce stage 212's reads (largest difference {worst[3]:.4f}, "
             f"{report['bar_check']['worst']})")
    print(f"the bar recomputes: stage 212's {S3.SET} reads within {worst[3]:.1e}", flush=True)
    report["masks"] = {g: cached["mask"][g]["stage156"] for g in S3.RULE_GROUPS}
    save()

    codes = {}
    for name, (path, view) in sets_in.items():
        try:
            codes[name] = load_view(path, view, a.bank, subjects, where)
        except (ValueError, OSError, KeyError) as e:
            stop(str(e))
        if codes[name].shape[1] != len(names):
            stop(f"{name} holds {codes[name].shape[1]} boxes, not {len(names)}")
    print(f"code sets: {len(codes)}, every bank subject, finite", flush=True)
    res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
        delayed(S3.read_code)(f"{tag}|{c}", codes[tag][:, b], targets) for tag in codes for b, c in enumerate(names))
    for r in res:
        tag, c = r["name"].split("|")
        if not r["finite"]:
            stop(f"{tag}: box {c}'s code is not finite")
        sets.setdefault(tag, ({}, {}))
        sets[tag][0][c], sets[tag][1][c] = r["pred"], r["inner"]
    del res
    print(f"every box read in {len(codes)} code sets", flush=True)

    crops = {c: m.astype(bool) for c, m in np.load(a.crops).items() if c in S3.CROPS}
    fam, fam_preds, best = {}, {}, {}
    for tag, (preds, inners) in sets.items():
        per_box = {c: SC2.reads_of(t, preds[c], cols) for c in names}
        best[tag] = {k: {g: max(([c, per_box[c][k][g]] for c in names), key=lambda x: x[1]) for g in S3.READ_GROUPS}
                     for k in S3.KINDS}
        fam[tag] = {}
        for k in S3.KINDS:
            fam[tag][k] = {}
            for g in S3.READ_GROUPS:
                ms, w = cols[(k, g)]
                p, picks = SC2.chosen(names, preds, inners, folds, ms, w)
                fam_preds[(tag, k, g)] = p
                fam[tag][k][g] = {"read": SC2.read_of(t, p, ms, w), "picks": picks}
    report["families"] = fam
    report["best"] = best
    prim = [primary.format(s=s) for s in S3.SEEDS]
    report["picks_described"] = {
        tag: {g: [{"box": c, "overlap": SC2.overlap(labels == named[c], crops)} for c in fam[tag]["unique"][g]["picks"]]
              for g in S3.RULE_GROUPS} for tag in ["PCA"] + prim}

    vent = {tag: fam[tag]["raw"]["VENT"]["read"] for tag in prim}
    report["vent_check"] = {"reads": vent, "need": S3.VENT_RAW_CHECK}
    if min(vent.values()) < S3.VENT_RAW_CHECK:
        stop(f"a code reads VENT's raw measures under {S3.VENT_RAW_CHECK}: {vent}")

    comparisons = {}
    for rule, (pattern, against, gs) in comparisons_plan.items():
        comparisons[rule] = {}
        for g in gs:
            ms, w = cols[("unique", g)]
            comparisons[rule][g] = {}
            for s in S3.SEEDS:
                x, y = pattern.format(s=s), against.format(s=s)
                px, py = fam_preds[(x, "unique", g)], fam_preds[(y, "unique", g)]
                comparisons[rule][g][str(s)] = {
                    "code": x, "against": y, "read": fam[x]["unique"][g]["read"],
                    "against_read": fam[y]["unique"][g]["read"],
                    "gain": fam[x]["unique"][g]["read"] - fam[y]["unique"][g]["read"],
                    "interval": interval(lambda idx: SC2.read_of(t, px, ms, w, idx) - SC2.read_of(t, py, ms, w, idx), n,
                                         SEED[stage])}
    report["comparisons"] = comparisons

    report["acquisition"] = {}
    acq = np.asarray(inputs["acq"], np.float64) if "acq" in inputs.files else np.zeros((n, 0))
    acq = acq[:, acq.std(0) > 0]
    awt = acq.var(0)
    for g in (S3.RULE_GROUPS if acq.shape[1] else ()):
        for tag in prim:
            picks = fam[tag]["unique"][g]["picks"]
            c = max(set(picks), key=picks.count)
            idx = np.flatnonzero(flat == named[c])
            row = {"box": c}
            for kind, x in (("code", codes[tag][:, names.index(c)]), ("pca", R.pcs(train[:, idx], rows[:, idx]))):
                ta, pa, _ = SC2.fast_reads(x, acq)
                row[kind] = R.weighted([SC2.r2(ta[:, j], pa[:, j]) for j in range(acq.shape[1])], awt)
            report["acquisition"][f"{g} {tag}"] = row

    report["curves"] = {}
    for item in a.runs or []:
        name, d = item.split("=", 1)
        log = Path(d) / "log.jsonl"
        if log.exists():
            recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
            report["curves"][name] = {"first": recs[0], "last": recs[-1], "records": len(recs)}
    report["rules"] = verdicts(stage, {rule: {g: comparisons[rule][g] for g in comparisons[rule]}
                                       for rule in comparisons})
    save()
    print(f"stage {stage}: {report['rules']['verdict']}", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    stage = rep["stage"]
    if "stopped" in rep:
        text = f"== Stage {stage}: stopped: {rep['stopped']}\n"
    else:
        fam = rep["families"]
        title = {214: "per-box InfoNCE codes with each box's T1 paired with a second augmented copy of the same T1",
                 215: "stage 213's per-box T1-FLAIR codes continued from 20,000 to 40,000 steps"}[stage]
        lines = [f"== Stage {stage}, ADNI: {title}; {rep['subjects']} subjects",
                 f"-- checks: subjects rebuilt; the bar recomputes stage 212's reads (largest difference "
                 f"{rep['bar_check']['max_diff']:.1e}); code sets complete and finite; VENT raw "
                 + ", ".join(f"{k} {v:.2f}" for k, v in rep["vent_check"]["reads"].items())
                 + f" (need {rep['vent_check']['need']:.2f})"]
        for kind in ("unique", "raw"):
            lines.append(f"-- {kind}, chosen on training folds (256 boxes): " + "  ".join(S3.READ_GROUPS))
            for tag in fam:
                lines.append(f"   {tag:22s}" + "".join(f"{fam[tag][kind][g]['read']:+9.3f}" for g in S3.READ_GROUPS))
        lines.append("-- masks: " + ", ".join(f"{g} {v:.3f}" for g, v in rep["masks"].items()))
        for rule, per in rep["comparisons"].items():
            for g, seeds in per.items():
                for s, d in seeds.items():
                    lo, hi = d["interval"]
                    lines.append(f"   {rule} {g} s{s}: {d['code']} {d['read']:+.3f} - {d['against']} "
                                 f"{d['against_read']:+.3f} = {d['gain']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        for tag, per in rep["picks_described"].items():
            lines.append(f"-- {tag} chose: " + "; ".join(f"{g} " + ", ".join(p["box"] for p in picks)
                                                        for g, picks in per.items()))
        for k, row in rep["acquisition"].items():
            lines.append(f"-- acquisition at {k}'s box ({row['box']}): code {row['code']:+.3f}, components "
                         f"{row['pca']:+.3f}")
        for name, c in rep["curves"].items():
            lines.append(f"-- {name} curve: step {c['last']['step']}, train loss {c['last']['train_loss']:.2f}, val "
                         f"loss {c['last']['val_loss']:.2f}; top-1 training subjects {c['last']['fit_top1']:.2f}, val "
                         f"{c['last']['val_top1']:.2f} (first record: step {c['first']['step']}, val loss "
                         f"{c['first']['val_loss']:.2f})")
        for k, r in rep["rules"]["rules"].items():
            lines.append(f"rule {k}: " + ", ".join(f"s{s} {c}" for s, c in r["calls"].items()) + f" -> {r['verdict']}")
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
    p.add_argument("--stage", type=int, choices=(214, 215), required=True)
    p.add_argument("--set", action="append", required=True)
    p.add_argument("--runs", action="append")
    for k in ("work", "bank", "parcels", "cached212", "crops"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
