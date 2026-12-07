"""Stage 140 (rules in HANDOFF section 6, written 7 Dec about 08:30, before this code ran and before any result): stage
139's own parts, read from stage 131's 2 mm codes against the same seeds at 3 mm, with both banks' images.

    python resolution_own.py score OUT.json --anchors CSV --freesurfer CSV --manifest CSV --tables DEMOGRAPHICS APOE
        --exports DIR --bank3 DIR --bank2 DIR --stage131 JSON --stage122 JSON          # cluster, CPU: aggregates only
    python resolution_own.py rules SCORE.json --stage139 JSON [--summary TXT]          # PC

score loads stage 131's six exports (2 mm and 3 mm, seeds 42, 1 and 2) and each bank's image (64 PCA scores per view),
then builds stage 139's targets with stage 139's own_parts.py (the pinned copy beside this file): the table's own
parts at every k and stage 112's own parts of the five anchors. Each is read with stage 105's readout and stage 139's
bootstrap resamples. It writes R2 per own part, representation, view and readout, rules W and R's statistics and the
replicas of stage 131's seven anchors and stage 112b's own shares: nothing per subject. rules adds the replica of
stage 139 and reads the rules. Run from the repo root with
PYTHONPATH=<stage140>:<stage90>:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import adni_confounding as C
import own_parts as O
import shared_measures as SM

SEEDS = (42, 1, 2)
P2 = "adni_n4_96_codebatch_predict1_c20_20k_j3"  # stage 131's 2 mm runs
P3 = "adni_codebatch_predict1_c20_20k"  # stage 90 C's 3 mm runs, the same recipe and seeds
TWO = tuple(f"2mm_s{s}" for s in SEEDS)  # stage 131's labels
THREE = tuple(f"{P3}_s{s}" for s in SEEDS)
CODES = TWO + THREE
IMAGE3, IMAGE2 = "image", "image_2mm"
PICK = f"{P3}_s42"  # the same run as stage 139's 20-unit pick
KS = O.KS
RULE_K = O.RULE_K
READABLE = O.READABLE  # readable if either image reads it at least this well in one view
MIN_READABLE = O.MIN_READABLE
REPLICA = O.REPLICA
VIEWS = O.VIEWS
SHARED_T2, SHARED_DELTA = 0.10, 0.05  # W: shared at 2 mm
NOT_T2, NOT_DELTA = 0.05, 0.03  # W: not shared at 2 mm
STEP = 0.03  # R: gain or loss
LEVEL, LEVEL_INTERVAL = 0.01, 0.03  # R: level
TOP = 8


def representations(exports, bank3, bank2):
    """The six codes and the 3 mm image (adni_anchors.representations), and the 2 mm image, which must hold the same
    subjects in the same order."""
    codes = {}
    for s in SEEDS:
        codes[f"2mm_s{s}"] = f"{exports}/{P2}_s{s}.npz"
        codes[f"{P3}_s{s}"] = f"{exports}/{P3}_s{s}.npz"
    reps, ids = A.representations(codes, {}, [], bank3)
    s = A.image_scores(bank2)
    held = np.concatenate([s["ids_val"], s["ids_test"]])
    if not (np.array_equal(s["ids_train"], ids[0]) and np.array_equal(held, ids[1])):
        raise SystemExit("the 2 mm bank's subjects differ from the codes'")
    reps[IMAGE2] = ("image", s["train"].shape[2], None, s["train"], np.concatenate([s["val"], s["test"]], axis=1))
    return reps, ids


# --- statistics --------------------------------------------------------------------------------------------------


def means(r2, boot, labels, mask, readout="kernel"):
    """Each representation's mean over the masked targets of its R2 averaged over the views; with the kernel's
    bootstrap samples."""
    point = {lab: float(np.mean([r2[lab][v][readout][mask] for v in VIEWS])) for lab in labels}
    if readout != "kernel":
        return point, None
    return point, {lab: np.mean([boot[(lab, v)][:, mask] for v in VIEWS], axis=0).mean(1) for lab in labels}


def difference(point, samples, two=TWO, three=THREE):
    """The median over the 2 mm codes minus the median over the 3 mm codes, whether the seeds are apart and, with
    samples, the interval of the difference of the medians."""
    p2, p3 = [point[lab] for lab in two], [point[lab] for lab in three]
    d = float(np.median(p2) - np.median(p3))
    apart = "above" if min(p2) > max(p3) else "below" if max(p2) < min(p3) else "no"
    out = {"point": d, "two": p2, "three": p3, "apart": apart}
    if samples is not None:
        s = np.median([samples[lab] for lab in two], axis=0) - np.median([samples[lab] for lab in three], axis=0)
        out.update({k: v for k, v in SM.summary(d, s).items() if k != "point"})
    return out


def statistics(r2, boot, names, meta, top=TOP):
    """Readable own parts (by either image); D2 with its interval (kernel) and as a point (ridge); per family; the
    images' difference; each resolution's codes as a share of its image; the largest gains and losses."""
    by = {key: np.maximum(r2[img]["T1"]["kernel"], r2[img]["FLAIR"]["kernel"]) >= READABLE
          for key, img in (("3mm", IMAGE3), ("2mm", IMAGE2))}
    readable = by["3mm"] | by["2mm"]
    out = {"readable": [n for n, k in zip(names, readable) if k],
           "readable_by": {"3mm": int(by["3mm"].sum()), "2mm": int(by["2mm"].sum()),
                           "3mm only": int((by["3mm"] & ~by["2mm"]).sum()),
                           "2mm only": int((by["2mm"] & ~by["3mm"]).sum())}}
    if not readable.any():
        return out
    point, samples = means(r2, boot, CODES + (IMAGE3, IMAGE2), readable)
    out["m"] = point
    out["D2"] = difference(point, samples)
    out["D2_linear"] = difference(means(r2, boot, CODES, readable, "linear")[0], None)
    out["images"] = SM.summary(point[IMAGE2] - point[IMAGE3], samples[IMAGE2] - samples[IMAGE3])
    out["share"] = {"2mm": float(np.median([point[lab] for lab in TWO]) / point[IMAGE2]),
                    "3mm": float(np.median([point[lab] for lab in THREE]) / point[IMAGE3])}
    families = np.array([meta[n]["family"] for n in names])
    out["family"] = {}
    for f in SM.FAMILIES:
        mask = readable & (families == f)
        if mask.any():
            out["family"][f] = {**difference(*means(r2, boot, CODES, mask)), "n": int(mask.sum())}
    per = {lab: np.mean([r2[lab][v]["kernel"] for v in VIEWS], axis=0) for lab in CODES}
    d = np.median([per[lab] for lab in TWO], axis=0) - np.median([per[lab] for lab in THREE], axis=0)
    order = [j for j in np.argsort(d) if readable[j]]
    out["extremes"] = {"losses": [[names[j], float(d[j])] for j in order[:top]],
                       "gains": [[names[j], float(d[j])] for j in order[::-1][:top]]}
    return out


def run(reps, ids_train, ids_held, raw, cols, main, ks=KS, boot_n=None):
    """The table's own parts at every k (stage 139's targets, readout and resamples)."""
    names, rows_tr, rows_he, x_tr, x_he, meta, dropped = O.table(raw, cols, ids_train, ids_held, main)
    report = {
        "settings": {"ks": list(ks), "rule_k": RULE_K, "readable": READABLE, "min_readable": MIN_READABLE,
                     "shared": [SHARED_T2, SHARED_DELTA], "not_shared": [NOT_T2, NOT_DELTA], "step": STEP,
                     "level": LEVEL, "level_interval": LEVEL_INTERVAL,
                     "boot": int(A.BOOT if boot_n is None else min(boot_n, A.BOOT)), "same_visit_days": A.SAME_VISIT},
        "representations": {k: {"kind": v[0], "units": int(v[1]), "parent": v[2]} for k, v in reps.items()},
        "subjects": {"train": len(rows_tr), "heldout": len(rows_he), "measures": len(names)},
        "measures": {n: meta[n] for n in names},
        "dropped": dropped,
        "k": {},
    }
    print(f"table: {len(names)} measures, {len(rows_tr)} training and {len(rows_he)} held-out subjects", flush=True)
    for k in ks:
        y_tr, y_he, share, own_share = O.own(x_tr, x_he, k)
        r2, boot = O.read(reps, rows_tr, rows_he, y_tr, y_he, seed=100 + k, boot_n=boot_n)  # stage 139's resamples
        stats = statistics(r2, boot, names, meta)
        report["k"][str(k)] = {
            "share": share,
            "own_share_median": float(np.median(own_share)),
            "r2": {lab: {v: {ro: dict(zip(names, r2[lab][v][ro].tolist())) for ro in A.READOUTS} for v in VIEWS}
                   for lab in r2},
            "statistics": stats,
        }
        print(f"k {k}: components take {share:.3f}; {len(stats['readable'])} readable", flush=True)
    return report


def anchors(reps, ids_train, ids_held, values, near, cov, stage122=None, boot_n=None):
    """Stage 112's own parts of the five anchors: R2 per representation and view, each anchor's 2 mm - 3 mm
    difference per view, rule W's statistics and the replica of stage 112b's own shares."""
    rows_tr, rows_he, u_tr, u_he, share = O.anchor_targets(values, near, cov, ids_train, ids_held)
    r2, boot = O.read(reps, rows_tr, rows_he, u_tr, u_he, seed=7, boot_n=boot_n)  # stage 139's resamples
    out = {"subjects": {"train": len(rows_tr), "heldout": len(rows_he)}, "own_share": share,
           "r2": {lab: {v: {ro: dict(zip(C.STRUCTURES, r2[lab][v][ro].tolist())) for ro in A.READOUTS}
                        for v in VIEWS} for lab in r2},
           "delta": {v: {s: difference({lab: float(r2[lab][v]["kernel"][j]) for lab in CODES},
                                       {lab: boot[(lab, v)][:, j] for lab in CODES})
                         for j, s in enumerate(C.STRUCTURES)} for v in VIEWS}}
    j = C.STRUCTURES.index("wmh")
    out["W"] = {"t2": float(np.median([r2[lab]["T1"]["kernel"][j] for lab in TWO])),
                "t3": float(np.median([r2[lab]["T1"]["kernel"][j] for lab in THREE])),
                "delta": out["delta"]["T1"]["wmh"]}
    if stage122:
        old = json.loads(Path(stage122).read_text())["describe"]["all"]["own share of each structure"]
        gaps = {s: abs(share[s] - old[s]) for s in C.STRUCTURES}
        out["replica"] = {"within": sum(g <= REPLICA for g in gaps.values()), "of": len(gaps),
                          "largest": max(gaps.values())}
    print(f"anchors: {len(rows_tr)} training and {len(rows_he)} held-out subjects; wmh from T1: t2 "
          f"{out['W']['t2']:+.3f}, t3 {out['W']['t3']:+.3f}", flush=True)
    return out


def score(out, anchor_csv, freesurfer, manifest, tables, exports, bank3, bank2, stage131=None, stage122=None):
    values, near, identity = A.load_anchors(anchor_csv, manifest=manifest)
    main = {s for s in values if s in near}
    raw, cols, counts = SM.raw_measures(anchor_csv, freesurfer)
    reps, (ids_train, ids_held) = representations(exports, bank3, bank2)
    print(f"{len(reps)} representations; {len(main)} main subjects; FreeSurfer rows: {counts}", flush=True)
    report = run(reps, ids_train, ids_held, raw, cols, main)
    cov = C.covariates_tables(*tables, anchor_csv)
    report["anchors"] = anchors(reps, ids_train, ids_held, values, near, cov, stage122)
    report["identity"], report["freesurfer"] = identity, counts
    if stage131:  # stage 131's seven anchors, from the same six codes
        report["replica"] = SM.replica(reps, ids_train, ids_held, values, near, stage131)
        print(f"replica of stage 131: {report['replica']['within']} within {REPLICA}, {report['replica']['differ']} "
              f"differ (largest {report['replica']['largest']:.4f})", flush=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def replica_139(report, stage139):
    """Stage 139's R2 for the 3 mm image and its 20-unit pick (the same run as this stage's 3 mm seed 42), at every
    k, measure, view and readout, and on the anchors' own parts."""
    old = json.loads(Path(stage139).read_text())
    within, differ, largest = 0, [], 0.0

    def compare(a, b, where):
        nonlocal within, largest
        gap = abs(a - b)
        largest = max(largest, gap)
        if gap <= REPLICA:
            within += 1
        else:
            differ.append(f"{where} {gap:.4f}")

    for k, block in report["k"].items():
        for lab in (IMAGE3, PICK):
            for v in VIEWS:
                for ro in A.READOUTS:
                    for n, x in block["r2"][lab][v][ro].items():
                        compare(x, old["k"][k]["r2"][lab][v][ro][n], f"k{k}/{lab}/{v}/{ro}/{n}")
    for lab in (IMAGE3, PICK):
        for v in VIEWS:
            for ro in A.READOUTS:
                for s, x in report["anchors"]["r2"][lab][v][ro].items():
                    compare(x, old["anchors"]["r2"][lab][v][ro][s], f"anchors/{lab}/{v}/{ro}/{s}")
    return {"within": within, "differ": len(differ), "examples": differ[:10], "largest": largest}


def verdict_w(w):
    t2, d = w["t2"], w["delta"]
    if t2 >= SHARED_T2 and d["point"] >= SHARED_DELTA and d["lo"] > 0 and d["apart"] == "above":
        return "shared"
    if t2 < NOT_T2 and d["point"] < NOT_DELTA:
        return "not shared"
    return "unresolved"


def verdict_r(stats):
    if len(stats["readable"]) < MIN_READABLE:
        return "unreadable"
    d = stats["D2"]
    if d["point"] >= STEP and d["lo"] > 0 and d["apart"] == "above":
        return "gain"
    if d["point"] <= -STEP and d["hi"] < 0 and d["apart"] == "below":
        return "loss"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "level"
    return "unresolved"


WORDS_W = {"shared": "shared at 2 mm (T1 reads wmh's own part)", "not shared": "not shared at 2 mm",
           "unresolved": "unresolved"}
WORDS_R = {"gain": "the 2 mm codes read the own parts better", "loss": "the 2 mm codes read the own parts worse",
           "level": "level", "unresolved": "unresolved",
           "unreadable": f"unreadable (fewer than {MIN_READABLE} readable own parts)"}


def fmt(s):
    return f"{s['point']:+.3f}" + (f" [{s['lo']:+.3f}, {s['hi']:+.3f}]" if "lo" in s else "")


def seeds(d):
    return f"2 mm {', '.join(f'{x:+.3f}' for x in d['two'])}; 3 mm {', '.join(f'{x:+.3f}' for x in d['three'])}"


def rules(path, stage139, summary_path=None):
    report = json.loads(Path(path).read_text())
    names = SM.names_of()
    lines = ["== Stage 140: stage 139's own parts from stage 131's 2 mm codes against the same seeds at 3 mm "
             "(kernel readout, held-out subjects)"]
    rep = report.get("replica")
    ok131 = bool(rep) and rep["differ"] == 0 and rep["within"] > 0
    lines.append(f"   replica of stage 131's seven anchors: {rep['within']} within {REPLICA}, {rep['differ']} differ "
                 f"(largest {rep['largest']:.4f})" if rep else "   replica of stage 131's seven anchors: not run")
    r139 = replica_139(report, stage139)
    ok139 = r139["differ"] == 0 and r139["within"] > 0
    lines.append(f"   replica of stage 139 (3 mm image and {SM.short(PICK)}): {r139['within']} within {REPLICA}, "
                 f"{r139['differ']} differ (largest {r139['largest']:.4f})" + (
                     "; e.g. " + ", ".join(r139["examples"][:3]) if r139["differ"] else ""))
    arep = report["anchors"].get("replica")
    ok112 = bool(arep) and arep["within"] == arep["of"]
    lines.append(f"   replica of stage 112b's own shares: {arep['within']} of {arep['of']} within {REPLICA} "
                 f"(largest {arep['largest']:.4f})" if arep else "   replica of stage 112b's own shares: not run")
    sub = report["subjects"]
    lines.append(f"   table: {sub['measures']} measures on {sub['train']} training and {sub['heldout']} held-out "
                 f"subjects; anchors' own parts on {report['anchors']['subjects']['train']} and "
                 f"{report['anchors']['subjects']['heldout']}")
    lines.append("   by k: share of variance the components take; median own share; readable own parts by the 3 mm "
                 "image, the 2 mm image, either")
    for k, block in report["k"].items():
        rb = block["statistics"]["readable_by"]
        lines.append(f"     k {k:>2}: {block['share']:.3f}; {block['own_share_median']:.3f}; {rb['3mm']}, {rb['2mm']}, "
                     f"{len(block['statistics']['readable'])}")
    replicas = ok131 and ok139 and ok112
    w = report["anchors"]["W"]
    stats = report["k"][str(RULE_K)]["statistics"]
    if not replicas:
        vw = vr = "not read"
        lines.append("   a replica fails: nothing is read")
    else:
        vw, vr = verdict_w(w), verdict_r(stats)
    lines.append(f"   W, wmh's own part from the T1 code: t2 {w['t2']:+.3f}, t3 {w['t3']:+.3f}; delta "
                 f"{fmt(w['delta'])}; seeds {seeds(w['delta'])}; apart: {w['delta']['apart']}")
    lines.append(f"   W: {WORDS_W.get(vw, vw)}")
    if "D2" in stats:
        lines.append(f"   R (k = {RULE_K}), over {len(stats['readable'])} readable own parts: D2 {fmt(stats['D2'])}; "
                     f"seeds {seeds(stats['D2'])}; apart: {stats['D2']['apart']}")
    lines.append(f"   R: {WORDS_R.get(vr, vr)}")
    gate = "propose step 2 (a 2 mm autoencoder)" if vw == "shared" or vr == "gain" else "propose neither step 2 nor 1 mm"
    lines.append(f"   gate: {gate}" if replicas else "   gate: not read")
    lines.append("   described, wmh's own part from the FLAIR code: " + fmt(report["anchors"]["delta"]["FLAIR"]["wmh"])
                 + f"; seeds {seeds(report['anchors']['delta']['FLAIR']['wmh'])}")
    anc = report["anchors"]
    lines.append("   described, the anchors' own parts, kernel R2 (T1 / FLAIR): images 3 mm, 2 mm; codes' medians "
                 "3 mm, 2 mm; delta [interval] T1 | FLAIR")
    for s in C.STRUCTURES:
        img = " ".join(f"{anc['r2'][lab]['T1']['kernel'][s]:+.2f}/{anc['r2'][lab]['FLAIR']['kernel'][s]:+.2f}"
                       for lab in (IMAGE3, IMAGE2))
        med = " ".join(f"{np.median([anc['r2'][lab]['T1']['kernel'][s] for lab in group]):+.2f}/"
                       f"{np.median([anc['r2'][lab]['FLAIR']['kernel'][s] for lab in group]):+.2f}"
                       for group in (THREE, TWO))
        lines.append(f"     {s:<12} images {img}; codes {med}; delta {fmt(anc['delta']['T1'][s])} | "
                     f"{fmt(anc['delta']['FLAIR'][s])}")
    lines.append("   described, D2 at every k (kernel [interval]; ridge), apart; the images' difference (2 mm - 3 mm)")
    for k, block in report["k"].items():
        st = block["statistics"]
        if "D2" not in st:
            continue
        lines.append(f"     k {k:>2}: {fmt(st['D2'])}; {st['D2_linear']['point']:+.3f}; {st['D2']['apart']}; "
                     f"images {fmt(st['images'])}")
    if "family" in stats:
        lines.append(f"   described, D2 per family at k = {RULE_K}: " + "; ".join(
            f"{f} ({s['n']}) {fmt(s)}" for f, s in stats["family"].items()))
    if "share" in stats:
        lines.append(f"   described, the codes' median as a share of their own image at k = {RULE_K}: 2 mm "
                     f"{stats['share']['2mm']:.2f}, 3 mm {stats['share']['3mm']:.2f} (images {stats['m'][IMAGE2]:.3f} "
                     f"and {stats['m'][IMAGE3]:.3f})")
    if "extremes" in stats:
        lines.append(f"   described, 2 mm - 3 mm at k = {RULE_K} (medians over seeds, mean of views), largest losses: "
                     + "; ".join(f"{names.get(n, n)} {d:+.2f}" for n, d in stats["extremes"]["losses"]))
        lines.append("     largest gains: " + "; ".join(f"{names.get(n, n)} {d:+.2f}"
                                                         for n, d in stats["extremes"]["gains"]))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    v = {"replica 131": ok131, "replica 139": ok139, "replica 112b": ok112, "W": vw, "R": vr,
         "gate": gate if replicas else "not read"}
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--anchors", required=True)
    s.add_argument("--freesurfer", required=True)
    s.add_argument("--manifest", required=True)
    s.add_argument("--tables", nargs=2, required=True, metavar=("DEMOGRAPHICS", "APOE"))
    s.add_argument("--exports", required=True)
    s.add_argument("--bank3", required=True)
    s.add_argument("--bank2", required=True)
    s.add_argument("--stage131", default=None)
    s.add_argument("--stage122", default=None)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--stage139", required=True)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a.anchors, a.freesurfer, a.manifest, a.tables, a.exports, a.bank3, a.bank2, a.stage131,
              a.stage122)
    else:
        rules(a.score, a.stage139, a.summary)


if __name__ == "__main__":
    main()
