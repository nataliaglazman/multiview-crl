"""Stage 139 (rules in HANDOFF section 6, written 7 Dec about 00:52, before this code ran and before any result): the own
parts of FreeSurfer's measures, read from stage 138's representations on ADNI.

    python own_parts.py score OUT.json --anchors CSV --freesurfer CSV --manifest CSV --tables DEMOGRAPHICS APOE
        --codes LABEL=EXPORT... --floors LABEL=EXPORT... --charts DIR --bank DIR [--stage134 JSON] [--stage122 JSON]
                                                                         # cluster, CPU: aggregates only
    python own_parts.py rules SCORE.json [--summary TXT]                # PC

score builds stage 138's measures (shared_measures.targets, the pinned copy beside this file) on the subjects every
family shares, standardizes them on the training subjects, and removes the table's top k principal components
(fitted on the training subjects): each measure's own part. It also builds stage 112's own parts of the five anchors
(adni_confounding.own_parts, pinned). Each is read from every representation's T1 and FLAIR code with stage 105's
readout (adni_anchors.predict, pinned). It writes R2 per own part, representation, view and readout, the rule's
statistics with paired-bootstrap intervals and the replicas: nothing per subject. Run from the repo root with
PYTHONPATH=<stage139>:<stage90>:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import adni_confounding as C
import shared_measures as SM

KS = (0, 1, 3, 5, 10, 20)  # top principal components removed; k = 0 is the whole measure
RULE_K = 5
READABLE = 0.10  # an own part is readable if the image reads it at least this well in one view
MIN_READABLE = 20  # O is read only with at least this many readable own parts
BEHIND = 0.03  # O: both autoencoders' D at least this far from 0, interval excluding 0
LEVEL = 0.01  # O: no difference if both |D| are at most this
LEVEL_INTERVAL = 0.03  # ... and both intervals lie within this
REPLICA = 0.005
VIEWS = SM.VIEWS
AES = SM.AES
CHART14 = SM.CHART14
REFERENCES = SM.PICKS + SM.CHARTS
TOP = 8  # largest deficits and gains listed


# --- targets -----------------------------------------------------------------------------------------------------


def table(raw, cols, ids_train, ids_held, main):
    """Stage 138's measures other than ICV (shared_measures.targets: transformed and residualized on log ICV) on the
    subjects every group with such measures shares: (names, rows_train, rows_held, x_train, x_held, meta, dropped)."""
    groups, meta, dropped = SM.targets(raw, cols, ids_train, ids_held, main)
    kept = []
    for names, tr, he, y_tr, y_he in groups:
        cols_kept = [j for j, n in enumerate(names) if n != SM.ICV]
        if cols_kept:
            kept.append(([names[j] for j in cols_kept], tr, he, y_tr[:, cols_kept], y_he[:, cols_kept]))
    rows_tr = np.array(sorted(set.intersection(*(set(g[1].tolist()) for g in kept))), dtype=int)
    rows_he = np.array(sorted(set.intersection(*(set(g[2].tolist()) for g in kept))), dtype=int)
    names, x_tr, x_he = [], [], []
    for g_names, tr, he, y_tr, y_he in kept:
        at_tr = {r: i for i, r in enumerate(tr.tolist())}
        at_he = {r: i for i, r in enumerate(he.tolist())}
        names += g_names
        x_tr.append(y_tr[[at_tr[r] for r in rows_tr.tolist()]])
        x_he.append(y_he[[at_he[r] for r in rows_he.tolist()]])
    return names, rows_tr, rows_he, np.hstack(x_tr), np.hstack(x_he), meta, dropped


def own(x_train, x_held, k):
    """Each measure standardized on the training subjects, minus its projection on the table's top k principal
    components (training): Z(I - V_k V_k^T), held-out subjects projected with the training loadings. Also the share of
    the training table's variance the k components take and each measure's own share of its variance."""
    mean, sd = x_train.mean(0), x_train.std(0) + 1e-12
    z_tr, z_he = (x_train - mean) / sd, (x_held - mean) / sd
    if k == 0:
        return z_tr, z_he, 0.0, np.ones(z_tr.shape[1])
    _, s, vt = np.linalg.svd(z_tr, full_matrices=False)
    v = vt[:k].T
    r_tr, r_he = z_tr - z_tr @ v @ v.T, z_he - z_he @ v @ v.T
    return r_tr, r_he, float((s[:k] ** 2).sum() / (s**2).sum()), r_tr.var(0) / z_tr.var(0)


def anchor_targets(values, near, cov, ids_train, ids_held):
    """Stage 112's own parts of the five adjusted anchors on stage 112b's subjects, computed over all of them (train
    then held-out, as stage 112b's "all" subset): (rows_train, rows_held, u_train, u_held, own share of each)."""
    cols = [A.ANCHORS.index(c) for c in C.COLUMNS]

    def keep(s):
        return s in near and s in values and s in cov and np.isfinite(values[s][cols]).all()

    rows_tr = np.array([i for i, s in enumerate(ids_train) if keep(s)], dtype=int)
    rows_he = np.array([i for i, s in enumerate(ids_held) if keep(s)], dtype=int)
    z_tr, z_he = C.anatomy(values, ids_train, ids_held, rows_tr, rows_he)
    w_tr = np.stack([cov[ids_train[i]] for i in rows_tr])
    w_he = np.stack([cov[ids_held[i]] for i in rows_he])
    u, share = C.own_parts(np.concatenate([z_tr, z_he]), np.concatenate([w_tr, w_he]))
    return rows_tr, rows_he, u[: len(rows_tr)], u[len(rows_tr) :], dict(zip(C.STRUCTURES, share))


# --- readout and statistics ----------------------------------------------------------------------------------------


def read(reps, rows_tr, rows_he, y_tr, y_he, seed, boot_n=None):
    """Kernel and ridge R2 of every target, per representation and view, and the kernel's bootstrap samples (the same
    resamples of held-out subjects for every representation)."""
    idx = A.boot_indices(len(rows_he), seed=seed)
    if boot_n is not None:
        idx = idx[:boot_n]
    r2, boot = {}, {}
    for label, (kind, units, parent, train, held) in reps.items():
        for v, view in enumerate(VIEWS):
            pred = A.predict(train[v][rows_tr].astype(np.float64), held[v][rows_he].astype(np.float64), y_tr)
            for readout in A.READOUTS:
                r2.setdefault(label, {}).setdefault(view, {})[readout] = A.r2(y_he, pred[readout])
            boot[(label, view)] = A.boot_r2(y_he, pred["kernel"], idx)
    return r2, boot


def mean_d(r2, boot, a, b, mask, readout="kernel"):
    """The mean over masked targets of R2(a) - R2(b), averaged over the views; with its bootstrap interval when the
    readout is the kernel's."""
    d = np.mean([r2[a][v][readout] - r2[b][v][readout] for v in VIEWS], axis=0)[mask]
    if readout != "kernel":
        return {"point": float(d.mean())}
    d_boot = np.mean([boot[(a, v)] - boot[(b, v)] for v in VIEWS], axis=0)[:, mask]
    return SM.summary(d.mean(), d_boot.mean(1))


def statistics(r2, boot, names, meta, labels, top=TOP):
    """Readable own parts; D for each autoencoder against every contrastive reference (kernel with intervals, ridge
    as points); per family; training's gain over the untrained networks; the share of the image's R2; the largest
    deficits and gains against the 14-unit chart."""
    img = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"])
    readable = img >= READABLE
    out = {"readable": [n for n, k in zip(names, readable) if k], "D": {}, "D_linear": {}, "family": {}}
    if not readable.any():
        return out
    refs = [r for r in REFERENCES if r in labels]
    families = np.array([meta[n]["family"] for n in names])
    for ae in (a for a in AES if a in labels):
        out["D"][ae] = {ref: mean_d(r2, boot, ae, ref, readable) for ref in refs}
        out["D_linear"][ae] = {ref: mean_d(r2, boot, ae, ref, readable, "linear") for ref in refs}
        if CHART14 in labels:
            out["family"][ae] = {
                f: mean_d(r2, boot, ae, CHART14, readable & (families == f))
                for f in SM.FAMILIES
                if (readable & (families == f)).any()
            }
    out["gain"] = {}
    for label in labels:
        floor = label + A.UNTRAINED
        if floor in r2:
            out["gain"][label] = mean_d(r2, boot, label, floor, readable)
    image_mean = float(np.mean([r2["image"][v]["kernel"][readable] for v in VIEWS]))
    out["image_share"] = {
        label: float(np.mean([r2[label][v]["kernel"][readable] for v in VIEWS])) / image_mean for label in labels
    }
    out["image_mean"] = image_mean
    out["extremes"] = {}
    for ae in (a for a in AES if a in labels and CHART14 in labels):
        d = np.mean([r2[ae][v]["kernel"] - r2[CHART14][v]["kernel"] for v in VIEWS], axis=0)
        order = [j for j in np.argsort(d) if readable[j]]
        out["extremes"][ae] = {
            "deficits": [[names[j], float(d[j])] for j in order[:top]],
            "gains": [[names[j], float(d[j])] for j in order[::-1][:top]],
        }
    return out


def anchor_statistics(r2, boot, labels):
    """Per anchor and view: every representation's kernel and ridge R2, and each autoencoder's difference from the
    14-unit chart with its interval."""
    out = {"r2": {lab: {v: {ro: dict(zip(C.STRUCTURES, r2[lab][v][ro].tolist())) for ro in A.READOUTS}
                        for v in VIEWS} for lab in r2}, "d": {}}
    if CHART14 not in labels:
        return out
    for ae in (a for a in AES if a in labels):
        out["d"][ae] = {
            v: {s: SM.summary(r2[ae][v]["kernel"][j] - r2[CHART14][v]["kernel"][j],
                              boot[(ae, v)][:, j] - boot[(CHART14, v)][:, j]) for j, s in enumerate(C.STRUCTURES)}
            for v in VIEWS
        }
    return out


def run(reps, ids_train, ids_held, raw, cols, main, ks=KS, boot_n=None):
    """The table's own parts at every k, from representations already loaded."""
    names, rows_tr, rows_he, x_tr, x_he, meta, dropped = table(raw, cols, ids_train, ids_held, main)
    labels = [k for k in reps if k != "image"]
    report = {
        "settings": {"ks": list(ks), "rule_k": RULE_K, "readable": READABLE, "min_readable": MIN_READABLE,
                     "behind": BEHIND, "level": LEVEL, "level_interval": LEVEL_INTERVAL,
                     "boot": int(A.BOOT if boot_n is None else min(boot_n, A.BOOT)), "same_visit_days": A.SAME_VISIT},
        "representations": {k: {"kind": v[0], "units": int(v[1]), "parent": v[2]} for k, v in reps.items()},
        "subjects": {"train": len(rows_tr), "heldout": len(rows_he), "measures": len(names)},
        "measures": {n: meta[n] for n in names},
        "dropped": dropped,
        "k": {},
    }
    print(f"table: {len(names)} measures, {len(rows_tr)} training and {len(rows_he)} held-out subjects", flush=True)
    for k in ks:
        y_tr, y_he, share, own_share = own(x_tr, x_he, k)
        r2, boot = read(reps, rows_tr, rows_he, y_tr, y_he, seed=100 + k, boot_n=boot_n)
        stats = statistics(r2, boot, names, meta, labels)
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
    """Stage 112's own parts of the five anchors, read like the table's; with the replica of stage 112b's own
    shares."""
    rows_tr, rows_he, u_tr, u_he, share = anchor_targets(values, near, cov, ids_train, ids_held)
    labels = [k for k in reps if k != "image"]
    r2, boot = read(reps, rows_tr, rows_he, u_tr, u_he, seed=7, boot_n=boot_n)
    out = {"subjects": {"train": len(rows_tr), "heldout": len(rows_he)}, "own_share": share,
           **anchor_statistics(r2, boot, labels)}
    if stage122:
        old = json.loads(Path(stage122).read_text())["describe"]["all"]["own share of each structure"]
        gaps = {s: abs(share[s] - old[s]) for s in C.STRUCTURES}
        out["replica"] = {"within": sum(g <= REPLICA for g in gaps.values()), "of": len(gaps),
                          "largest": max(gaps.values()), "old": old}
    print(f"anchors: {len(rows_tr)} training and {len(rows_he)} held-out subjects; own shares "
          + " ".join(f"{s} {x:.3f}" for s, x in share.items()), flush=True)
    return out


def score(out, anchor_csv, freesurfer, manifest, tables, codes, floors, chart_dirs, bank, stage134=None,
          stage122=None):
    values, near, identity = A.load_anchors(anchor_csv, manifest=manifest)
    main = {s for s in values if s in near}
    raw, cols, counts = SM.raw_measures(anchor_csv, freesurfer)
    reps, (ids_train, ids_held) = A.representations(codes, floors, chart_dirs, bank)
    print(f"{len(reps)} representations; {len(main)} main subjects; FreeSurfer rows: {counts}", flush=True)
    report = run(reps, ids_train, ids_held, raw, cols, main)
    cov = C.covariates_tables(*tables, anchor_csv)
    report["anchors"] = anchors(reps, ids_train, ids_held, values, near, cov, stage122)
    report["identity"], report["freesurfer"] = identity, counts
    if stage134:
        report["replica"] = SM.replica(reps, ids_train, ids_held, values, near, stage134)
        print(f"replica: {report['replica']['within']} within {REPLICA}, {report['replica']['differ']} differ "
              f"(largest {report['replica']['largest']:.4f})", flush=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdict_o(stats):
    """Rule O from the statistics at k = 5."""
    if len(stats["readable"]) < MIN_READABLE:
        return "unreadable"
    ds = [stats["D"][ae][CHART14] for ae in AES]
    if all(d["point"] <= -BEHIND and d["hi"] < 0 for d in ds):
        return "falls behind"
    if all(d["point"] >= BEHIND and d["lo"] > 0 for d in ds):
        return "better"
    if all(abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL for d in ds):
        return "no difference"
    return "partly"


WORDS = {
    "unreadable": f"unreadable (fewer than {MIN_READABLE} own parts the image reads)",
    "falls behind": "reconstruction falls behind on own parts (the synthetic finding on real anatomy)",
    "better": "reconstruction reads own parts better",
    "no difference": "no difference, even on own parts",
    "partly": "partly",
}


def fmt(s):
    return f"{s['point']:+.3f}" + (f" [{s['lo']:+.3f}, {s['hi']:+.3f}]" if "lo" in s else "")


def rules(path, summary_path=None):
    report = json.loads(Path(path).read_text())
    names = SM.names_of()
    lines = ["== Stage 139: own parts of FreeSurfer's measures from ADNI's codes (kernel readout, held-out subjects)"]
    rep = report.get("replica")
    if rep:
        lines.append(f"   replica of stage 134's seven anchors: {rep['within']} within {REPLICA}, {rep['differ']} differ "
                     f"(largest {rep['largest']:.4f})")
    arep = report["anchors"].get("replica")
    if arep:
        lines.append(f"   replica of stage 112b's own shares: {arep['within']} of {arep['of']} within {REPLICA} "
                     f"(largest {arep['largest']:.4f})")
    sub = report["subjects"]
    lines.append(f"   table: {sub['measures']} measures on {sub['train']} training and {sub['heldout']} held-out "
                 f"subjects (every family passing QC)")
    lines.append("   by k (top components removed): share of variance they take; median own share; readable own parts")
    for k, block in report["k"].items():
        lines.append(f"     k {k:>2}: {block['share']:.3f}; {block['own_share_median']:.3f}; "
                     f"{len(block['statistics']['readable'])}")
    stats = report["k"][str(RULE_K)]["statistics"]
    o = verdict_o(stats)
    lines.append(f"   O (k = {RULE_K}), over {len(stats['readable'])} readable own parts: D = R2(autoencoder) - R2(chart "
                 f"u14), mean of views")
    for ae in AES:
        if ae in stats["D"]:
            lines.append(f"     {ae}: {fmt(stats['D'][ae][CHART14])}")
    lines.append(f"   O: {WORDS[o]}")
    lines.append("   described, D at every k against every contrastive reference (kernel; ridge in brackets):")
    for k, block in report["k"].items():
        st = block["statistics"]
        for ae in AES:
            if ae not in st.get("D", {}):
                continue
            cells = "; ".join(f"{SM.short(ref)} {st['D'][ae][ref]['point']:+.3f} ({st['D_linear'][ae][ref]['point']:+.3f})"
                              for ref in st["D"][ae])
            lines.append(f"     k {k:>2} {ae}: {cells}")
    lines.append(f"   described, D per family at k = {RULE_K} (against chart u14):")
    for ae, fams in stats.get("family", {}).items():
        lines.append(f"     {ae}: " + "; ".join(f"{f} {fmt(s)}" for f, s in fams.items()))
    lines.append(f"   described, training's gain over the untrained network on readable own parts (k = {RULE_K}):")
    lines.append("     " + "; ".join(f"{SM.short(k)} {fmt(s)}" for k, s in stats.get("gain", {}).items()))
    lines.append(f"   described, mean own-part R2 as a share of the image's ({stats.get('image_mean', float('nan')):.3f}):")
    lines.append("     " + "; ".join(f"{SM.short(k)} {v:.2f}" for k, v in stats.get("image_share", {}).items()))
    for ae, ex in stats.get("extremes", {}).items():
        lines.append(f"   described, {ae} - chart u14 at k = {RULE_K}, largest deficits: "
                     + "; ".join(f"{names.get(n, n)} {d:+.2f}" for n, d in ex["deficits"]))
        lines.append("     largest gains: " + "; ".join(f"{names.get(n, n)} {d:+.2f}" for n, d in ex["gains"]))
    anc = report["anchors"]
    lines.append(f"   described, the anchors' own parts (stage 112's; {anc['subjects']['train']} training and "
                 f"{anc['subjects']['heldout']} held-out subjects); own shares "
                 + " ".join(f"{s} {x:.2f}" for s, x in anc["own_share"].items()))
    for view in VIEWS:
        row = []
        for s in C.STRUCTURES:
            cells = [f"{SM.short(lab)} {anc['r2'][lab][view]['kernel'][s]:+.2f}"
                     for lab in ("image", CHART14) + tuple(AES) if lab in anc["r2"]]
            row.append(f"{s}: " + ", ".join(cells))
        lines.append(f"     {view}: " + " | ".join(row))
    for ae, by_view in anc.get("d", {}).items():
        for view, cells in by_view.items():
            lines.append(f"     {ae} - chart u14, {view}: " + "; ".join(f"{s} {fmt(d)}" for s, d in cells.items()))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    v = {"replica": rep and rep["differ"] == 0, "anchor replica": arep and arep["within"] == arep["of"], "O": o}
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
    s.add_argument("--codes", nargs="+", required=True, metavar="LABEL=EXPORT")
    s.add_argument("--floors", nargs="*", default=[], metavar="LABEL=EXPORT")
    s.add_argument("--charts", nargs="*", default=[])
    s.add_argument("--bank", required=True)
    s.add_argument("--stage134", default=None)
    s.add_argument("--stage122", default=None)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a.anchors, a.freesurfer, a.manifest, a.tables, SM.pairs(a.codes), SM.pairs(a.floors), a.charts,
              a.bank, a.stage134, a.stage122)
    else:
        rules(a.score, a.summary)


if __name__ == "__main__":
    main()
