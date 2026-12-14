"""Stage 175 part B (rules in causal/stage175/NOTES.md, written 10 Dec about 17:05, before this code ran and before any
result): at 2 mm, FreeSurfer's whole table and its own parts read from the contrastive codes and the autoencoders at
20, 64 and 512 units.

    python width.py score OUT.json --exports20 DIR --exports150 DIR --ae20 DIR --ae-wide DIR --bank2 DIR --anchors CSV
        --freesurfer CSV --manifest CSV                                                          # cluster, CPU
    python width.py rules SCORE.json --training DIR [--summary TXT]                              # PC

Stage 157 step 4's C3 readout (own_parts.read: kernel R2, training against held-out subjects, stage 139's resamples),
with each model's widths in place of the resolutions. Everything written is an aggregate over subjects. Run from the
repo root with PYTHONPATH=<stage175>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import code_to_code as T

VIEWS = ("T1", "FLAIR")
SEEDS = (42, 1, 2)
WIDTHS = (20, 64, 512)
WIDE = WIDTHS[1:]
RULE_K = 5
READABLE = 0.10
HELPS, LEVEL, LEVEL_INTERVAL = 0.03, 0.01, 0.03  # rules W and M (stage 144's O2 thresholds)
LESION = "ST128SV"  # FreeSurfer's T1 white-matter hypointensity


def label(model, w, s):
    return f"{model}{w}_s{s}"


def labels(model, w, reduced=False):
    return [label(model, w, s) + ("@pc20" if reduced else "") for s in SEEDS]


def code_paths(a):
    out = {}
    for s in SEEDS:
        out[label("c", 20, s)] = f"{a.exports20}/adni_n4_96_codebatch_predict1_c20_20k_j3_s{s}.npz"
        out[label("ae", 20, s)] = f"{a.ae20}/ae96_u20_s{s}/trained.npz"
        for w in WIDE:
            out[label("c", w, s)] = f"{a.exports150}/c{w}/exports/adni_n4_96_codebatch_predict1_c{w}_20k_j3_s{s}.npz"
            out[label("ae", w, s)] = f"{a.ae_wide}/ae96_u{w}_s{s}/trained.npz"
    return out


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def per_measure(r2, boot, labs):
    """Per measure: the seeds' median of the view-averaged R2, and its resamples."""
    point = np.median([np.mean([r2[x][v]["kernel"] for v in VIEWS], axis=0) for x in labs], axis=0)
    samples = np.median([np.mean([boot[(x, v)] for v in VIEWS], axis=0) for x in labs], axis=0)
    return point, samples


def statistics(r2, boot, names, reduced=False):
    """M per model and width, ΔW against width 20, and D per width, over the measures the image reads."""
    readable = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"]) >= READABLE
    pm = {(m, w): per_measure(r2, boot, labels(m, w, reduced and w in WIDE)) for m in ("c", "ae") for w in WIDTHS}
    out = {"readable": int(readable.sum()), "M": {}, "dW": {}, "D": {}}
    for m in ("c", "ae"):
        for w in WIDTHS:
            p, s = pm[(m, w)]
            out["M"][f"{m}{w}"] = summary(p[readable].mean(), s[:, readable].mean(1))
        for w in WIDE:
            p, s = pm[(m, w)]
            p0, s0 = pm[(m, 20)]
            out["dW"][f"{m}{w}"] = summary((p - p0)[readable].mean(), (s - s0)[:, readable].mean(1))
    for w in WIDTHS:
        (pa, sa), (pc, sc) = pm[("ae", w)], pm[("c", w)]
        out["D"][str(w)] = summary((pa - pc)[readable].mean(), (sa - sc)[:, readable].mean(1))
    if LESION in names:
        j = names.index(LESION)
        out["lesion"] = {f"{m}{w}": {v: [float(r2[x][v]["kernel"][j]) for x in labels(m, w, reduced and w in WIDE)]
                                     for v in VIEWS} for m in ("c", "ae") for w in WIDTHS}
        out["lesion"]["image"] = {v: float(r2["image"][v]["kernel"][j]) for v in VIEWS}
    return out


def score(out, a):
    import own_parts as O
    import shared_measures as SM

    reps, ids = A.representations(code_paths(a), {}, [], a.bank2)
    wide = [x for m in ("c", "ae") for w in WIDE for x in labels(m, w)]
    reps = T.with_reduced(dict(reps), wide, k=20)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    report = {"subjects": {"train": len(rows_tr), "heldout": len(rows_he)}, "measures": len(names),
              "units": {k: int(v[1]) for k, v in reps.items()}}
    for k, seed in ((0, 100), (RULE_K, 100 + RULE_K)):
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        r2, boot = O.read(reps, rows_tr, rows_he, y_tr, y_he, seed=seed)
        key = "whole" if k == 0 else "own"
        report[key] = statistics(r2, boot, names)
        report[key + "_top20"] = statistics(r2, boot, names, reduced=True)
        print(f"{key}: dW {report[key]['dW']}; D {report[key]['D']}", flush=True)
        Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdict_w(d):
    if d["point"] >= HELPS and d["lo"] > 0:
        return "helps"
    if d["point"] <= -HELPS and d["hi"] < 0:
        return "hurts"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "no gain"
    return "unresolved"


def verdict_m(d):
    if d["point"] <= -HELPS and d["hi"] < 0:
        return "reconstruction falls behind"
    if d["point"] >= HELPS and d["lo"] > 0:
        return "better"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "no difference"
    return "partly"


def precondition_c(training_dir):
    """Per wide width: every seed's two views stopped on patience."""
    out = {}
    for w in WIDE:
        ok = True
        for s in SEEDS:
            p = Path(training_dir) / f"training_ae96_u{w}_s{s}.json"
            if not p.exists():
                ok = False
                continue
            t = json.loads(p.read_text())
            ok &= all(t["views"][v]["stopped"] == "patience" for v in ("t1", "flair"))
        out[w] = ok
    return out


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def rules(path, training_dir, summary_path=None):
    rep = json.loads(Path(path).read_text())
    c = precondition_c(training_dir)
    v = {"C": {str(k): x for k, x in c.items()}}
    lines = ["== Stage 175: width at 2 mm (contrastive: stage 131 and stage 150; autoencoders: stage 157 and part A)",
             "   precondition C (every wide autoencoder seed stops on patience): "
             + ", ".join(f"{w} units {'holds' if ok else 'FAILS'}" for w, ok in c.items())]
    for key in ("whole", "own"):
        st = rep[key]
        lines.append(f"   {key} ({st['readable']} readable measures):")
        for m, name in (("c", "contrastive"), ("ae", "autoencoder")):
            ms = "; ".join(f"{w} units {st['M'][f'{m}{w}']['point']:.3f}" for w in WIDTHS)
            ws = []
            for w in WIDE:
                verdict = verdict_w(st["dW"][f"{m}{w}"]) if (m == "c" or c[w]) else "not read"
                v[f"W_{key}_{m}{w}"] = verdict
                ws.append(f"{w} − 20 {fmt(st['dW'][f'{m}{w}'])} -> {verdict}")
            lines.append(f"     {name}: mean R² {ms}; " + "; ".join(ws))
        for w in WIDTHS:
            verdict = verdict_m(st["D"][str(w)]) if (w == 20 or c[w]) else "not read"
            v[f"M_{key}_{w}"] = verdict
            lines.append(f"     M at {w} units: D (autoencoder − contrastive) {fmt(st['D'][str(w)])} -> {verdict}")
        t20 = rep[key + "_top20"]
        lines.append("     described, wide codes through their top 20 components: " + "; ".join(
            f"{name} {w} − 20 {fmt(t20['dW'][f'{m}{w}'])}" for m, name in (("c", "contrastive"), ("ae", "autoencoder"))
            for w in WIDE))
        if "lesion" in st:
            le = st["lesion"]
            lines.append("     described, T1 hypointensity (ST128SV), T1 | FLAIR, seeds 42/1/2: " + "; ".join(
                f"{k} " + " | ".join("/".join(f"{x:.2f}" for x in le[k][view]) for view in VIEWS)
                for k in le if k != "image") + f"; image {le['image']['T1']:.2f} | {le['image']['FLAIR']:.2f}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    for name in ("exports20", "exports150", "ae20", "ae_wide", "bank2", "anchors", "freesurfer", "manifest"):
        s.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--training", required=True)
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.training, a.summary)


if __name__ == "__main__":
    main()
