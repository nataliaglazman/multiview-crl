"""Stage 217 (rules in causal/stage217/NOTES.md, written 15 Dec 12:45 before any code or result): do stage 212's 256
boxes read the medial temporal and deep grey own parts better from their 1 mm T1 voxels than from their 2 mm voxels
(R217)?

Each 2 mm box is split into its eight-voxel 1 mm blocks on the 1 mm bank's grid (stage 190's offsets and alignment
check); each box's 1 mm T1 voxels give 64 components (stage 156's pcs) read with stage 212's fast readout, the box chosen
on training folds among the 256. The 2 mm side is stage 212's GEO256, recomputed and checked.

Reused unchanged: stage 190's score190 (grid_offsets, upsample, alignment, aligned, same_subjects, ALIGN_R), stage 212's
score212 (read_parcel, reads_of, read_of, chosen, folds_of, domain_voxels, parcel_names), stage 213's score213
(READ_GROUPS, RULE_GROUPS, KINDS, BAR_TOL, GAIN), stage 156's region_adni and crop_gate, stage 179's score179.

    python score217.py OUT.json --work WORK --bank BANK_2MM --bank1 BANK_1MM --parcels PARCELS212.NPZ
        --cached212 SCORE212.json [--exports156 ... --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score217.py rules OUT.json [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import score213 as S3

SEED = 217  # the resamples
SET = "GEO256"


def to_1mm(labels, offsets):
    """score190.to_1mm for any number of boxes: each 2 mm voxel split into its eight 1 mm voxels on the 1 mm bank's
    grid; stops if a box would wrap around the 1 mm box."""
    import score190 as S9

    up = S9.upsample(labels)
    for ax, o in enumerate(offsets):
        if o:
            n = up.shape[ax]
            edge = up.take(range(0, -o) if o < 0 else range(n - o, n), axis=ax)
            if (edge >= 0).any():
                raise SystemExit("a box would wrap around the 1 mm box")
            up = np.roll(up, o, axis=ax)
    return up


def interval(fn, n):
    rng = np.random.default_rng(SEED)
    draws = [fn(rng.integers(0, n, n)) for _ in range(S3.RESAMPLES)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def verdict(gain, lo, hi):
    if gain >= S3.GAIN and lo > 0:
        return "1 mm reads more"
    if gain <= -S3.GAIN and hi < 0:
        return "1 mm reads less"
    return "no different"


def score(out, a):
    from joblib import Parallel, delayed

    import crop_gate as G
    import region_adni as R
    import score179 as S
    import score190 as S9
    import score212 as SC2

    report = {"stage": 217, "part": "adni"}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage 217 stops: {reason}")

    z, _, _, _ = R.load_work(Path(a.work))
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
    if not S9.same_subjects(a.bank1, a.bank):
        stop("the 1 mm and 2 mm banks do not hold the same subjects in the same order")
    offsets = S9.grid_offsets(a.bank1, a.bank)
    al = S9.alignment(a.bank1, a.bank, offsets)
    report["offsets"] = list(offsets)
    report["alignment"] = {v: {k: [round(x, 4) for x in xs] for k, xs in d.items()} for v, d in al.items()}
    if not S9.aligned(al):
        stop(f"the 1 mm and 2 mm scans are not aligned (r at least {S9.ALIGN_R} and above every one-voxel shift)")
    print(f"grid offsets {offsets}; alignment holds (T1 r {min(al['T1']['r']):.4f} and above)", flush=True)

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
    labels2, domain2 = parcels[SET].astype(np.int64), parcels["domain"].astype(bool)
    named = SC2.parcel_names(SET, labels2)
    names = list(named)
    labels1 = to_1mm(labels2, offsets)
    domain1 = labels1 >= 0
    counts2 = np.bincount(labels2[domain2], minlength=len(names))
    counts1 = np.bincount(labels1[domain1], minlength=len(names))
    if not np.array_equal(counts1, 8 * counts2):
        stop("a 1 mm box does not hold exactly 8 times its 2 mm voxels")
    report["voxels"] = {"2mm": int(domain2.sum()), "1mm": int(domain1.sum())}

    sets = {}
    for res, bank, labels, domain in (("2mm", a.bank, labels2, domain2), ("1mm", a.bank1, labels1, domain1)):
        dom = SC2.domain_voxels(bank, domain)
        rows = np.stack([dom[where[s][0]][where[s][1]] for s in subjects])
        train = dom["train"]
        del dom
        flat = labels[domain]
        print(f"{res}: {domain.sum()} voxels, {len(train)} training subjects; reading {len(names)} boxes", flush=True)
        res_reads = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
            delayed(SC2.read_parcel)(c, train[:, np.flatnonzero(flat == v)], rows[:, np.flatnonzero(flat == v)],
                                     targets) for c, v in named.items())
        del rows, train
        if not all(r["finite"] for r in res_reads):
            stop(f"a box's {res} components are not finite")
        sets[res] = ({r["name"]: r["pred"] for r in res_reads}, {r["name"]: r["inner"] for r in res_reads})
        del res_reads

    cached = json.loads(Path(a.cached212).read_text())
    then = cached["sets"][SET]["reads"]
    now = {c: SC2.reads_of(t, sets["2mm"][0][c], cols) for c in names}
    worst = max(((c, k, g, abs(now[c][k][g] - then[c][k][g])) for c in names for k in S3.KINDS for g in S3.READ_GROUPS),
                key=lambda x: x[3])
    report["bar_check"] = {"boxes": len(names), "max_diff": worst[3], "worst": f"{worst[0]} {worst[1]} {worst[2]}"}
    if set(names) != set(then) or worst[3] > S3.BAR_TOL:
        stop(f"the 2 mm components do not reproduce stage 212's reads (largest difference {worst[3]:.4f}, "
             f"{report['bar_check']['worst']})")
    print(f"the 2 mm side recomputes stage 212's reads within {worst[3]:.1e}", flush=True)

    fam, fam_preds, boxes = {}, {}, {}
    for res, (preds, inners) in sets.items():
        boxes[res] = {c: SC2.reads_of(t, preds[c], cols) for c in names}
        fam[res] = {}
        for k in S3.KINDS:
            fam[res][k] = {}
            for g in S3.READ_GROUPS:
                ms, w = cols[(k, g)]
                p, picks = SC2.chosen(names, preds, inners, folds, ms, w)
                fam_preds[(res, k, g)] = p
                fam[res][k][g] = {"read": SC2.read_of(t, p, ms, w), "picks": picks}
    report["families"] = fam
    report["boxes"] = boxes
    diffs = {}
    for g in S3.READ_GROUPS:
        ms, w = cols[("unique", g)]
        p1, p2 = fam_preds[("1mm", "unique", g)], fam_preds[("2mm", "unique", g)]
        gain = fam["1mm"]["unique"][g]["read"] - fam["2mm"]["unique"][g]["read"]
        lo, hi = interval(lambda idx: SC2.read_of(t, p1, ms, w, idx) - SC2.read_of(t, p2, ms, w, idx), n)
        diffs[g] = {"1mm": fam["1mm"]["unique"][g]["read"], "2mm": fam["2mm"]["unique"][g]["read"], "gain": gain,
                    "interval": [lo, hi], "verdict": verdict(gain, lo, hi)}
    report["differences"] = diffs
    report["r217"] = {g: diffs[g]["verdict"] for g in S3.RULE_GROUPS}
    report["verdict"] = "; ".join(f"{g}: {v}" for g, v in report["r217"].items())
    save()
    print(f"R217: {report['verdict']}", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 217: stopped: {rep['stopped']}\n"
    else:
        fam = rep["families"]
        al = rep["alignment"]["T1"]
        lines = [f"== Stage 217, ADNI: stage 212's 256 boxes read from 1 mm against 2 mm T1 voxels; {rep['subjects']} "
                 "subjects",
                 f"-- checks: subjects rebuilt; same subjects in both banks; grid offsets {tuple(rep['offsets'])}; "
                 f"alignment T1 r {min(al['r']):.4f}-{max(al['r']):.4f} (best one-voxel shift "
                 f"{max(al['best_shifted']):.4f}); 1 mm boxes 8 times the 2 mm ({rep['voxels']['1mm']} against "
                 f"{rep['voxels']['2mm']} voxels); the 2 mm side recomputes stage 212 (largest difference "
                 f"{rep['bar_check']['max_diff']:.1e})"]
        for kind in ("unique", "raw"):
            lines.append(f"-- {kind}, chosen on training folds (256 boxes): " + "  ".join(S3.READ_GROUPS))
            for res in ("2mm", "1mm"):
                lines.append(f"   {res:6s}" + "".join(f"{fam[res][kind][g]['read']:+9.3f}" for g in S3.READ_GROUPS))
        for res in ("2mm", "1mm"):
            lines.append(f"-- {res} chose: " + "; ".join(f"{g} " + ", ".join(fam[res]["unique"][g]["picks"])
                                                        for g in S3.RULE_GROUPS))
        for g, d in rep["differences"].items():
            tag = "rule R217" if g in S3.RULE_GROUPS else "described"
            lines.append(f"{tag} {g}: 1 mm {d['1mm']:+.3f}, 2 mm {d['2mm']:+.3f}, gain {d['gain']:+.3f} "
                         f"[{d['interval'][0]:+.3f}, {d['interval'][1]:+.3f}] -> {d['verdict']}")
        lines.append(f"rule R217: {rep['verdict']}")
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
    for k in ("work", "bank", "bank1", "parcels", "cached212"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
