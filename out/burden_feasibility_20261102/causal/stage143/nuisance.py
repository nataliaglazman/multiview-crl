"""Stage 125 (rules in HANDOFF section 6, written 4 Dec about 15:05, before any result): acquisition nuisance in ADNI's
codes, contrastive and reconstruction.

Part N is stage 106's audit, unchanged: adni_audit.py as committed in 0965ed0 (pinned beside this file) runs its own
audit_code on each representation, so the contrastive codes it audited before replicate its numbers (the summary
checks). Its part B is the scanner: the balanced accuracy of 5-fold logistic regression for site, the protocol
families, the ADNI4 protocol, phase, field strength and diagnosis, against 100 label shuffles. Charts carry no subject
IDs (their rows are their parents': training, then validation and test), so each is first written as an export with
its parent's IDs, in OUT's folder, which stays on the cluster.

Part S is new: per scan, three statistics over its brain voxels (noise: the SD of the scan minus its 3x3x3 local mean
inside the brain eroded by one voxel; spread: the 95th minus the 5th percentile; skewness), read from each code and
view by 5-fold ridge (adni_audit.shares) for its own view's scan and for the other view's.

    python nuisance.py audit OUT.json --manifest CSV --anchors CSV --bank DIR --codes LABEL=EXPORT... \\
        [--charts LABEL=CHART,PARENT_EXPORT...] [--jobs N]

Nothing per subject is written to OUT or printed: no IDs, codes or labels; only accuracies, R2 and counts.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

import adni_audit as AU

STATS = ("noise", "spread", "skewness")
BANK_VIEWS = ("t1", "flair")  # the bank's file names, in adni_audit.VIEWS' order (T1, FLAIR)


def scan_stats(volume):
    """(noise, spread, skewness) over a z-scored scan's brain voxels (non-zero)."""
    x = np.asarray(volume, dtype=np.float32)
    brain = x != 0
    values = x[brain]
    if len(values) < 100:
        return (np.nan, np.nan, np.nan)
    inner = ndimage.binary_erosion(brain)
    residual = x - ndimage.uniform_filter(x, 3)
    noise = float(residual[inner].std()) if inner.sum() >= 100 else np.nan
    spread = float(np.percentile(values, 95) - np.percentile(values, 5))
    sd = values.std()
    skewness = float(((values - values.mean()) ** 3).mean() / sd**3) if sd > 0 else np.nan
    return (noise, spread, skewness)


def bank_stats(bank, wanted):
    """subject -> (2 views, 3 statistics), for the wanted subjects, from the bank's arrays."""
    wanted, out = set(wanted), {}
    for split in ("train", "val", "test"):
        ids = np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        volumes = [np.load(Path(bank) / f"{split}_{v}.npy", mmap_mode="r") for v in BANK_VIEWS]
        for i, s in enumerate(ids):
            if s in wanted:
                out[s] = np.array([scan_stats(vol[i]) for vol in volumes])
    return out


def chart_export(chart, parent, out):
    """Write a chart (no IDs) as an export with its parent's IDs; its rows are the parent's, held out = val + test."""
    p = np.load(parent, allow_pickle=True)
    c = np.load(chart, allow_pickle=True)
    n_train, n_val, n_test = (len(p[f"ids_{s}"]) for s in ("train", "val", "test"))
    train, held = c["code_train"], c["code_heldout"]
    if train.shape[1] != n_train or held.shape[1] != n_val + n_test:
        raise SystemExit(f"{Path(chart).name}: its rows differ from its parent's subjects")
    np.savez(out, ids_train=p["ids_train"], ids_val=p["ids_val"], ids_test=p["ids_test"], code_train=train,
             code_val=held[:, :n_val], code_test=held[:, n_val:])
    return out


def style(path, info, stats):
    """Per view, the 5-fold ridge R2 of the own view's and the other view's scan statistics, on the same-visit subjects
    with all statistics finite (the subjects adni_audit's part B reads)."""
    d = np.load(path, allow_pickle=True)
    splits = [s for s in ("train", "val", "test") if f"code_{s}" in d.files]
    ids = [str(v) for s in splits for v in d[f"ids_{s}"]]
    codes = np.concatenate([d[f"code_{s}"] for s in splits], axis=1).astype(np.float64)
    rows = [i for i, s in enumerate(ids) if info.get(s, {}).get("visit") == "same" and s in stats
            and np.isfinite(stats[s]).all()]
    z = codes[:, rows]
    z = (z - z.mean(1, keepdims=True)) / np.where(z.std(1, keepdims=True) > 0, z.std(1, keepdims=True), 1.0)
    values = np.stack([stats[ids[i]] for i in rows])  # (n, 2 views, 3)
    out = {"subjects": len(rows)}
    for v, view in enumerate(AU.VIEWS):
        own = AU.shares(values[:, v, :], z[v])
        other = AU.shares(values[:, 1 - v, :], z[v])
        out[view] = {"own": dict(zip(STATS, own)), "other": dict(zip(STATS, other)),
                     "excess": dict(zip(STATS, (o - n for o, n in zip(own, other))))}
    return out


def audit(out, manifest, anchors, bank, codes, charts, jobs):
    info, counts = AU.subjects(manifest, anchors)
    same = [s for s, row in info.items() if row["visit"] == "same"]
    stats = bank_stats(bank, same)
    report = {"selection": dict(sorted(counts.items())), "statistics": list(STATS), "codes": {}}
    print(f"selection: {sum(r['visit'] == 'same' for r in info.values())} same-visit subjects; statistics for "
          f"{len(stats)}", flush=True)
    folder = Path(out).parent / "chart_exports"
    folder.mkdir(parents=True, exist_ok=True)
    todo = dict(codes)
    for label, (chart, parent) in charts.items():
        todo[label] = chart_export(chart, parent, folder / f"{label}.npz")
    for label, path in todo.items():
        row = AU.audit_code(Path(path), info, jobs)
        row = {"units": row["units"], "counts": row["counts"], "B": row["B"], "labels": row["labels"]}
        row["S"] = style(path, info, stats)
        report["codes"][label] = row
        b, s = row["B"], row["S"]
        print(f"{label}: site {AU.accuracy(b, 'T1', 'site')} / {AU.accuracy(b, 'FLAIR', 'site')}; own-style excess "
              + " / ".join(f"{max(s[v]['excess'].values()):.2f}" for v in AU.VIEWS), flush=True)
        Path(out).write_text(json.dumps(report, indent=1) + "\n")


def named(items):
    return {label: Path(path) for label, path in (item.split("=", 1) for item in items)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit")
    a.add_argument("out", type=Path)
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--anchors", type=Path, required=True)
    a.add_argument("--bank", type=Path, required=True)
    a.add_argument("--codes", nargs="+", required=True)
    a.add_argument("--charts", nargs="*", default=[], metavar="LABEL=CHART,PARENT")
    a.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    charts = {}
    for item in args.charts:
        label, paths = item.split("=", 1)
        chart, parent = paths.split(",")
        charts[label] = (Path(chart), Path(parent))
    audit(args.out, args.manifest, args.anchors, args.bank, named(args.codes), charts, args.jobs)


if __name__ == "__main__":
    main()
