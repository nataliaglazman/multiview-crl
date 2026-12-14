"""Stage 185 (rules in causal/stage185/NOTES.md, written 11 Dec about 12:50, before this code ran and before any of its
results): feature suppression or invariance by design at 2 mm. Where the wide autoencoder's lead over the contrastive
code lies (measures both scans show against those one scan shows more; rule U), and whether the contrastive code's
spectrum saturates with width (rule Q). Stage 181 part B's codes and readout.

    python suppression.py score OUT.json --exports20 DIR --exports150 DIR --ae-dir157 DIR --ae-wide DIR --bank2 DIR
        --anchors CSV --freesurfer CSV --manifest CSV                                           # cluster, CPU
    python suppression.py rules SCORE.json --s181 JSON [--summary TXT]                          # PC

Pinned beside this file: stage 181's recross.py and its modules. Everything written is an aggregate over subjects
(per-measure R2, spectra). Run from the repo root with
PYTHONPATH=<stage185>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import code_to_code as T
import recross as RC
import width as W

VIEWS = ("T1", "FLAIR")
SEED = 181  # stage 181's resamples (the replica)
HALF = 0.5  # shared: the weaker view at least this share of the stronger
MIN_GROUP = 15
REPLICA = 0.002
SUPPRESS, LEVEL, LEVEL_INTERVAL = 0.03, 0.01, 0.03
SATURATES, GROWS = 1.2, 1.5
TOP = 10


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def share_groups(img_t1, img_flair, readable=W.READABLE, half=HALF):
    """Readable, shared and one-sided masks over measures, and each measure's weaker-to-stronger view ratio."""
    hi, lo = np.maximum(img_t1, img_flair), np.minimum(img_t1, img_flair)
    ok = hi >= readable
    ratio = np.where(hi > 0, np.clip(lo, 0, None) / np.where(hi > 0, hi, 1), 0.0)
    shared = ok & (lo >= readable) & (ratio >= half)
    one_sided = ok & (ratio < half)
    return ok, shared, one_sided, ratio


def participation(x):
    """Participation ratio and the components for 90% of the variance of the centred code; the PR of the
    standardized code."""
    xc = x - x.mean(0)
    lam = np.linalg.svd(xc, compute_uv=False) ** 2
    pr = float(lam.sum() ** 2 / (lam**2).sum())
    n90 = int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.9) + 1)
    xs = xc / (xc.std(0) + 1e-12)
    lam_s = np.linalg.svd(xs, compute_uv=False) ** 2
    return {"pr": pr, "n90": n90, "pr_standardized": float(lam_s.sum() ** 2 / (lam_s**2).sum())}


def spectra(reps):
    """Per model and width: the seeds' median of the view-averaged statistics, on the training subjects."""
    out = {}
    for m in ("c", "ae"):
        for w in W.WIDTHS:
            per = [{k: np.mean([participation(np.asarray(reps[lab][3][v], dtype=np.float64))[k] for v in range(2)])
                    for k in ("pr", "n90", "pr_standardized")} for lab in W.labels(m, w)]
            out[f"{m}{w}"] = {k: float(np.median([p[k] for p in per])) for k in per[0]}
    return out


def where(r2, boot, names):
    """Rule U's statistics on one target set."""
    from scipy.stats import spearmanr

    ok, shared, one_sided, ratio = share_groups(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"])
    out = {"readable": int(ok.sum()), "shared": int(shared.sum()), "one_sided": int(one_sided.sum()), "D": {}}
    d_by_w = {}
    for w in W.WIDTHS:
        pa, sa = W.per_measure(r2, boot, W.labels("ae", w))
        pc, sc = W.per_measure(r2, boot, W.labels("c", w))
        d, ds = pa - pc, sa - sc
        d_by_w[w] = d
        out["D"][str(w)] = {g: (summary(d[mask].mean(), ds[:, mask].mean(1)) if mask.sum() else None)
                            for g, mask in (("readable", ok), ("shared", shared), ("one_sided", one_sided))}
    rho = spearmanr(d_by_w[512][ok], ratio[ok])
    out["spearman_d512_ratio"] = {"rho": float(rho.correlation), "p": float(rho.pvalue)}
    order = [j for j in np.argsort(-np.where(ok, d_by_w[512], -np.inf)) if ok[j]][:TOP]
    out["top"] = [{"measure": names[j], "d512": float(d_by_w[512][j]), "ratio": float(ratio[j]),
                   "image_t1": float(r2["image"]["T1"]["kernel"][j]), "image_flair": float(r2["image"]["FLAIR"]["kernel"][j])}
                  for j in order]
    return out


def score(path, a):
    import own_parts as O
    import shared_measures as SM

    reps, ids = A.representations(W.code_paths(a), {}, [], a.bank2)
    report = {"spectra": spectra(reps)}
    print(f"spectra {json.dumps({k: round(v['pr'], 2) for k, v in report['spectra'].items()})}", flush=True)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    n = len(rows_tr) + len(rows_he)
    folds, idx = T.fold_list(n), A.boot_indices(n, seed=SEED)
    report["subjects"] = {"train": len(rows_tr), "heldout": len(rows_he)}
    report["measures"] = len(names)
    for k in (0, W.RULE_K):
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        y = np.vstack([y_tr, y_he])
        r2, boot = {}, {}
        for label, rep in reps.items():
            for v, view in enumerate(VIEWS):
                x = np.concatenate([np.asarray(rep[3][v], dtype=np.float64)[rows_tr],
                                    np.asarray(rep[4][v], dtype=np.float64)[rows_he]])
                _, pred = RC.cross_predict(x, y, folds, standardize_y=False)
                r2.setdefault(label, {})[view] = {ro: A.r2(y, pred[ro]) for ro in T.READOUTS}
                boot[(label, view)] = A.boot_r2(y, pred["kernel"], idx)
        key = "whole" if k == 0 else "own"
        report[key] = {"M": W.statistics(r2, boot, names)["M"], **where(r2, boot, names)}
        print(f"{key}: groups {report[key]['readable']}/{report[key]['shared']}/{report[key]['one_sided']}; D512 "
              f"{json.dumps(report[key]['D']['512'])}", flush=True)
        Path(path).write_text(json.dumps(report, indent=1))
    print("SCORE", path, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdict_u(block):
    d = block["D"]["512"]
    if block["shared"] < MIN_GROUP:
        return "not read (fewer than 15 shared measures)"
    s = d["shared"]
    if s["point"] >= SUPPRESS and s["lo"] > 0:
        return "suppression"
    if block["one_sided"] < MIN_GROUP:
        return "mixed (one-sided group under 15: 'by design' cannot be read)"
    o = d["one_sided"]
    if abs(s["point"]) <= LEVEL and s["lo"] >= -LEVEL_INTERVAL and s["hi"] <= LEVEL_INTERVAL \
            and o["point"] >= SUPPRESS and o["lo"] > 0:
        return "by design"
    return "mixed"


def verdict_q(spec):
    rc, ra = spec["c512"]["pr"] / spec["c64"]["pr"], spec["ae512"]["pr"] / spec["ae64"]["pr"]
    if rc <= SATURATES and ra >= GROWS:
        return "saturates", rc, ra
    if rc >= GROWS and ra >= GROWS:
        return "both grow", rc, ra
    if rc <= SATURATES and ra <= SATURATES:
        return "neither", rc, ra
    return "mixed", rc, ra


def fmt(s):
    return "n/a" if s is None else f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def rules(path, s181, summary_path=None):
    rep = json.loads(Path(path).read_text())
    old = json.loads(Path(s181).read_text())["B"]
    gaps = {f"{key} {m}": abs(rep[key]["M"][m]["point"] - old[key]["M"][m]["point"])
            for key in ("whole", "own") for m in rep[key]["M"]}
    replica = max(gaps.values()) <= REPLICA
    v = {"replica": "holds" if replica else "fails"}
    lines = ["== Stage 185: feature suppression or invariance by design (2 mm; stage 181 part B's codes and readout)",
             f"   replica of stage 181's M: {v['replica']} (largest gap {max(gaps.values()):.4f}, limit {REPLICA})"]
    if replica:
        v["U"] = verdict_u(rep["whole"])
        q, rc, ra = verdict_q(rep["spectra"])
        v["Q"] = q
        lines.append(f"   U (where the 512-unit autoencoder's lead lies, whole measures): {v['U']}")
        lines.append(f"   Q (does the contrastive spectrum saturate): {q} (PR 512 / 64: contrastive {rc:.2f}, "
                     f"autoencoder {ra:.2f})")
    for key in ("whole", "own"):
        b = rep[key]
        lines.append(f"   {key}: {b['readable']} readable, {b['shared']} shared, {b['one_sided']} one-sided; "
                     f"Spearman(D512, view ratio) {b['spearman_d512_ratio']['rho']:+.2f} "
                     f"(p {b['spearman_d512_ratio']['p']:.3f})")
        for w in W.WIDTHS:
            lines.append(f"     D (autoencoder − contrastive) at {w:>3}: " + "; ".join(
                f"{g} {fmt(b['D'][str(w)][g])}" for g in ("readable", "shared", "one_sided")))
        lines.append("     largest D512: " + "; ".join(
            f"{t['measure']} {t['d512']:+.2f} (ratio {t['ratio']:.2f}, image {t['image_t1']:.2f}|{t['image_flair']:.2f})"
            for t in b["top"]))
    lines.append("   spectra (seeds' median, views averaged; training subjects): " + "; ".join(
        f"{k} PR {s['pr']:.1f} (standardized {s['pr_standardized']:.1f}), n90 {s['n90']:.0f}"
        for k, s in rep["spectra"].items()))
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
    for name in ("exports20", "exports150", "ae_dir157", "ae_wide", "bank2", "anchors", "freesurfer", "manifest"):
        s.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--s181", required=True)
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        a.ae20 = a.ae_dir157  # width.code_paths reads a.ae20
        score(a.out, a)
    else:
        rules(a.score, a.s181, a.summary)


if __name__ == "__main__":
    main()
