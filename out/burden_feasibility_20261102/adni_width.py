"""Stage 90 (rules in HANDOFF section 6, written 30 Nov before this code and any result): the label-free width on ADNI.

The chart's width (stage 84 B's rule: the smallest charted width whose worst-direction 95% rebuild bound is at most
.10) read from codes that have no latents, at ADNI's sample sizes. Charts (chart_check's steps 1-2, 5 restarts) and the
cross-seed score's kernel maps (panel_check's q) are fitted on training subjects, a fifth of them held out for early
stopping (chart_check holds out 400 of 2,000); certificates and scores are read on the held-out subjects (ADNI:
validation plus test, 431; nothing in training reads either).

    python adni_width.py export OUT_DIR RUN...          # GPU: each view's code for every split, the gauge recomputed
    python adni_width.py chart OUT.json EXPORT [--units U...] [--save-units U...]   # charts and their certificates
    python adni_width.py score OUT.json --codes LABEL=EXPORT... [--charts LABEL=CHART@PARENT...]
    python adni_width.py read --charts CHART.json... --scores SCORE.json [--previous K [--repeat]]
    python adni_width.py part-a OUT.json --draw SEED    # part A: one subsample draw of the fixed bank's 10-unit parents
    python adni_width.py report-a PART_A.json...        # rule A over the draws

export needs only warm.py and code_audit.py (it runs on the cluster, beside the runs); the other commands need
chart_check.py and panel_check.py. Run from the repo root with
PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BOUND = 0.10  # stage 84 B's rule
BAND = (0.05, 0.15)  # rule 2: the band at the reading must contain this
SPARE = 3  # B: a parent needs at least this many shared directions past its reading
HELD_SHARE = 5  # a fifth of the training subjects held out for early stopping
ADNI_SIZES = (1121, 431)  # stage 68's kept training subjects; validation plus test
A_UNITS = (5, 6, 7, 8)  # stage 84 B's widths for the 10-unit parents
A_SCORED = (7, 8)  # part A: the charts scored against the other parents
RULE3 = (0.05, 0.10)  # rule 3: works within the first below the parent's score, fails beyond the second
THREADS = int(os.environ.get("THREADS", 3))


# --- readings (no torch) -------------------------------------------------------------------------------------------


def rule_width(bounds, t=BOUND):
    """Stage 84 B's rule: the smallest charted width whose bound is at most t, else the widest."""
    ok = [u for u in sorted(bounds) if bounds[u] <= t]
    return min(ok) if ok else max(bounds)


def band(bounds, t=BOUND):
    """(width, [lo, hi)): the thresholds that give the same width as t, from the bound at that width up to the lowest
    bound at any narrower width (hi None: no narrower width was charted). The band is None when no width meets t."""
    w = rule_width(bounds, t)
    if bounds[w] > t:
        return w, None
    narrower = [bounds[u] for u in bounds if u < w]
    return w, (bounds[w], min(narrower) if narrower else None)


def band_contains(b, lo=BAND[0], hi=BAND[1]):
    """Every threshold from lo to hi gives the same width: the band is half-open, so hi itself must stay below its top."""
    return b is not None and b[0] <= lo and (b[1] is None or b[1] > hi)


def knee(bounds):
    """The width after the largest one-step drop in the bound, over consecutive charted widths (ties: the narrower)."""
    drops = [(bounds[u - 1] - bounds[u], -u) for u in sorted(bounds) if u - 1 in bounds]
    return -max(drops)[1] if drops else None


def reading(bounds, s):
    w, b = band(bounds)
    return {
        "s": s,
        "width": w,
        "met": bounds[w] <= BOUND,
        "band": b,
        "sharp": band_contains(b),
        "knee": knee(bounds),
        "too_narrow": w > s - SPARE,
    }


def rule1(k, previous, repeat):
    if abs(k - previous) <= 1:
        return "works" if not repeat else "works after the repeat"
    return "fails" if repeat else f"run C once more at {k + 3} units"


def rule3(score, parent_score):
    gap = score - parent_score
    return "works" if gap >= -RULE3[0] else "fails" if gap < -RULE3[1] else "unresolved"


def rule_a(widths_per_draw, target=7):
    """widths_per_draw: per draw, the rule's width of each holding parent."""
    right = [sum(w == target for w in widths) for widths in widths_per_draw]
    total = [len(widths) for widths in widths_per_draw]
    if all(r == t for r, t in zip(right, total)):
        return "works"
    return "fails" if any(r <= 2 for r in right) else "unresolved"


def subsample_rows(draw, n_train=2000, n_test=1000, sizes=ADNI_SIZES):
    rng = np.random.default_rng(draw)
    return np.sort(rng.choice(n_train, sizes[0], replace=False)), np.sort(rng.choice(n_test, sizes[1], replace=False))


def bounds_of(charts):
    return {int(u): row["certificate"]["worst_upper95"] for u, row in charts.items()}


# --- charts and scores ---------------------------------------------------------------------------------------------


def set_held(n_train):
    import chart_check

    chart_check.HELD = n_train // HELD_SHARE


def device_and_threads():
    import torch

    torch.set_num_threads(THREADS)
    return "cuda" if torch.cuda.is_available() else "cpu"


def unseen_variates(train, heldout, rng):
    """chart_check.shared_variates with its keep test moved to subjects the encoder never saw (stage 90 B'): the same
    split, standardization and CCA on the fitting rows, but a direction is kept when its correlation on the held-out
    subjects (ADNI: validation plus test) beats both .5 and a shuffled-pairing null's 95th percentile there. Its
    agreement on the held-out training rows, chart_check's own test, is reported beside it."""
    import chart_check as C

    order = rng.permutation(train.shape[1])
    fit, held = order[: -C.HELD], order[-C.HELD :]
    mean, sd = train[:, fit].mean(1, keepdims=True), train[:, fit].std(1, keepdims=True)
    z_train, z_test = (train - mean) / sd, (heldout - mean) / sd
    wa, wb, rho = C.cca(z_train[0, fit], z_train[1, fit])
    w = [wa, wb]
    unseen = [z_test[v] @ w[v] for v in range(2)]
    seen = [z_train[v, held] @ w[v] for v in range(2)]
    agree, null, training_agree = [], [], []
    for j in range(wa.shape[1]):
        x, y = unseen[0][:, j], unseen[1][:, j]
        agree.append(float(np.corrcoef(x, y)[0, 1]))
        null.append(
            float(
                np.percentile([abs(np.corrcoef(x, y[rng.permutation(len(y))])[0, 1]) for _ in range(C.NULL_DRAWS)], 95)
            )
        )
        training_agree.append(float(np.corrcoef(seen[0][:, j], seen[1][:, j])[0, 1]))
    keep = [j for j in range(len(agree)) if agree[j] > max(C.AGREE, null[j])]
    u_train = np.stack([z_train[v] @ w[v][:, keep] for v in range(2)])
    u_test = np.stack([z_test[v] @ w[v][:, keep] for v in range(2)])
    m, s = u_train[:, fit].mean(1, keepdims=True), u_train[:, fit].std(1, keepdims=True)
    info = {
        "train_rho": rho.tolist(),
        "unseen_agreement": agree,
        "unseen_null95": null,
        "held_agreement": training_agree,
        "kept": len(keep),
        "agree_on": "unseen",
    }
    return (u_train - m) / s, (u_test - m) / s, fit, held, info


def variates(agree_on):
    import chart_check as C

    return {"training": C.shared_variates, "unseen": unseen_variates}[agree_on]


def chart_widths(
    code_train, code_heldout, units, restarts, device, cert_rows=None, label="", agree_on="training", **fit
):
    """chart_check's steps 1-2 at each width below s, with the certificate on the held-out rows cert_rows (all if None).
    Returns the shared part's summary, each width's row, and each width's chart codes (training, every held-out row).
    agree_on "unseen" keeps the directions that agree on the held-out subjects (unseen_variates)."""
    import chart_check as C

    set_held(code_train.shape[1])
    u_train, u_test, fitted, held, shared = variates(agree_on)(code_train, code_heldout, np.random.default_rng(0))
    s = shared["kept"]
    cert = u_test if cert_rows is None else u_test[:, cert_rows]
    rows, codes = {}, {}
    for u in range(2, s) if units is None else units:
        if u >= s:
            print(f"{label}: {u} units skipped, the shared part has {s} directions", flush=True)
            continue
        C.UNITS = u
        fits = [C.fit_chart(u_train, fitted, held, r, device, **fit) for r in range(restarts)]
        losses = [loss for _, _, loss in fits]
        enc, dec, _ = fits[int(np.argmin(losses))]
        rows[u] = {"restart_losses": losses, "certificate": C.rebuild_certificate(enc, dec, cert, device)}
        codes[u] = (C.encode(enc, u_train, device), C.encode(enc, u_test, device))
        c = rows[u]["certificate"]
        print(
            f"{label}: {u} units, worst direction {c['worst']:.4f} (<= {c['worst_upper95']:.4f}), mean "
            f"{c['mean']:.4f}; held-out losses " + " ".join(f"{x:.4f}" for x in losses),
            flush=True,
        )
    return shared, rows, codes


def cross_seed(codes, charts=None, agree_on="training"):
    """codes: label -> (code_train, code_heldout), each (2, n, d); charts: label -> (train, heldout, parent label).
    q (panel_check) over every ordered pair of codes, and of each chart against every code but its parent. A code's
    score is its smallest q over the other codes; a chart's is over the codes other than its parent, beside its
    parent's score over the same codes. agree_on "unseen" gives every code the directions unseen_variates keeps."""
    import panel_check as PC

    charts = charts or {}
    sizes = {c[0].shape[1] for c in codes.values()} | {c[0].shape[1] for c in charts.values()}
    if len(sizes) != 1:
        raise SystemExit(f"codes on different training subjects: {sorted(sizes)}")
    set_held(sizes.pop())
    pairs = [(a, b) for a in codes for b in codes if a != b]
    pairs += [(c, b) for c, (_, _, parent) in charts.items() for b in codes if b != parent]
    every = {**codes, **{c: (train, heldout) for c, (train, heldout, _) in charts.items()}}
    targets_of = PC.targets_of
    if agree_on == "unseen":

        def unseen_targets(code_train, code_test):  # panel_check.targets_of with B''s keep test
            u_train, u_test, _, _, info = unseen_variates(
                code_train.astype(np.float64), code_test.astype(np.float64), np.random.default_rng(0)
            )
            return u_train, u_test, info["kept"]

        PC.targets_of = unseen_targets
    try:
        q, by_view, ceiling, kept, _ = PC.pair_matrix(every, pairs)
    finally:
        PC.targets_of = targets_of
    scores = {a: min(q[(a, b)] for b in codes if b != a) for a in codes} if len(codes) > 1 else {}
    chart_scores = {}
    for c, (_, _, parent) in charts.items():
        refs = [b for b in codes if b != parent]
        chart_scores[c] = {
            "parent": parent,
            "score": min(q[(c, b)] for b in refs),
            "parent_score": min(q[(parent, b)] for b in refs),
        }
    return {
        "q": {f"{a}|{b}": v for (a, b), v in q.items()},
        "q_by_view": {f"{a}|{b}": v for (a, b), v in by_view.items()},
        "ceiling": ceiling,
        "kept": kept,
        "scores": scores,
        "charts": chart_scores,
    }


def twonn(code):
    """Described: each view's TwoNN (width_rules.twonn_row: standardized, decimated by 1, 2, 4 and 8), plain and on
    the sphere."""
    import width_rules

    return {
        sphere: [width_rules.twonn_row(code[v].astype(np.float64), sphere=sphere == "sphere") for v in range(2)]
        for sphere in ("plain", "sphere")
    }


def heldout_of(d):
    return np.concatenate([d["code_val"], d["code_test"]], axis=1) if "code_val" in d.files else d["code_test"]


def chart_provenance(d):
    """What a chart file records of its parent export (audit of 3 Dec): the subject IDs in the chart's row order
    (training; heldout_of's order) when the export has them, and the parent's training step when its meta has one."""
    meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
    ids = {}
    if "ids_train" in d.files:
        held = np.concatenate([d["ids_val"], d["ids_test"]]) if "code_val" in d.files else d["ids_test"]
        ids = {"ids_train": d["ids_train"].astype(str), "ids_heldout": held.astype(str)}
    return ids, meta.get("step")


# --- commands ------------------------------------------------------------------------------------------------------


def export(out_dir, runs):
    """Each --real run's code for its training, validation and test subjects, both views, the gauge recomputed over the
    bank's clean training images (stage 73; label-free), with the subjects' IDs and both gauges' statistics."""
    import code_audit
    import torch
    import warm
    from torch import nn

    def statistics(pool):
        kept = [
            (g.running_mean, g.running_var) if isinstance(g, nn.BatchNorm1d) else (g.mean, g.var) for g in pool.gauges
        ]
        return [np.stack([s[i].double().cpu().numpy() for s in kept]) for i in range(2)]

    out_dir.mkdir(parents=True, exist_ok=True)
    device = warm.pick_device()
    for run in map(Path, runs):
        out = out_dir / f"{run.name}.npz"
        if out.exists() and out.stat().st_mtime > (run / "model.pt").stat().st_mtime:
            print("reuse", out.name, flush=True)
            continue
        report, model, pool, residual, step = code_audit.load_run(run, device, trained=True)
        if pool is None:
            raise SystemExit(f"{run.name}: the code must come from TailCode's head")
        a = report["args"]
        if str(a.get("real")) != "True":
            raise SystemExit(f"{run.name}: not a --real run (pool_check.py export reads synthetic banks)")
        banks = {s: warm.Bank(a["bank"], s, a["t1key"], None, residual, real=True) for s in ("train", "val", "test")}
        arrays = {}
        arrays["gauge_stored_mean"], arrays["gauge_stored_var"] = statistics(pool)
        pool = warm.recalibrated_pool(model, pool, banks["train"], device)
        arrays["gauge_recomputed_mean"], arrays["gauge_recomputed_var"] = statistics(pool)
        for split, bank in banks.items():
            arrays[f"code_{split}"] = np.stack(warm.features(model, bank, device, pool=pool)["code"]).astype(np.float32)
            arrays[f"ids_{split}"] = np.asarray(np.load(f"{a['bank']}/{split}_ids.npy", allow_pickle=True)).astype(str)
            if len(arrays[f"ids_{split}"]) != arrays[f"code_{split}"].shape[1]:
                raise SystemExit(
                    f"{run.name}: {split} has {arrays[f'code_{split}'].shape[1]} codes for "
                    f"{len(arrays[f'ids_{split}'])} IDs"
                )
        meta = {
            "run": run.name,
            "step": step,
            "bank": a["bank"],
            "t1key": a["t1key"],
            "residual": residual,
            "units": int(a["content_units"]),
            "gauge": "recomputed",
        }
        np.savez_compressed(out, **arrays, meta=json.dumps(meta))
        print(
            "EXPORT",
            out.name,
            {k: v.shape for k, v in arrays.items() if k.startswith("code")},
            "step",
            step,
            flush=True,
        )
        del model, pool
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def chart(out, export_path, units, restarts, save_units, agree_on="training"):
    d = np.load(export_path)
    label = export_path.stem
    train, heldout = d["code_train"].astype(np.float64), heldout_of(d).astype(np.float64)
    shared, rows, codes = chart_widths(
        train, heldout, units, restarts, device_and_threads(), label=label, agree_on=agree_on
    )
    every = np.concatenate([d["code_train"], heldout_of(d)], axis=1)
    unavailable = [] if units is None else [u for u in units if u >= shared["kept"]]
    report = {
        label: {
            "export": str(export_path),
            "n_train": train.shape[1],
            "n_heldout": heldout.shape[1],
            "shared": shared,
            "charts": {str(u): r for u, r in rows.items()},
            "unavailable": unavailable,
            "twonn": twonn(every),
        }
    }
    ids, step = chart_provenance(d)
    for u in save_units:
        if u in codes:
            folder = out.parent / "charts"
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(
                folder / f"{label}_u{u}.npz",
                code_train=codes[u][0],
                code_heldout=codes[u][1],
                **ids,
                meta=json.dumps({"parent": label, "units": u, "parent_step": step}),
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    if not rows:
        print(f"{label}: s {shared['kept']}, nothing charted: widths {unavailable} need more shared directions")
        return
    r = reading(bounds_of(report[label]["charts"]), shared["kept"])
    print(f"{label}: s {shared['kept']}, the rule reads {r['width']} (band {fmt_band(r['band'])}, knee {r['knee']})")


def score(out, code_args, chart_args, agree_on="training"):
    codes = {}
    for arg in code_args:
        label, path = arg.split("=", 1)
        d = np.load(path)
        codes[label] = (d["code_train"].astype(np.float64), heldout_of(d).astype(np.float64))
    charts = {}
    for arg in chart_args:
        label, rest = arg.split("=", 1)
        path, parent = rest.rsplit("@", 1)
        d = np.load(path)
        charts[label] = (d["code_train"].astype(np.float64), d["code_heldout"].astype(np.float64), parent)
    report = cross_seed(codes, charts, agree_on)
    report["agree_on"] = agree_on
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    for label, s in sorted(report["scores"].items(), key=lambda x: -x[1]):
        print(f"  {label}: cross-seed score {s:.3f}")
    for label, c in report["charts"].items():
        print(
            f"  {label}: {c['score']:.3f} against its parent {c['parent']}'s {c['parent_score']:.3f}: rule 3 "
            f"{rule3(c['score'], c['parent_score'])}"
        )


def fmt_band(b):
    if b is None:
        return "none: no width meets .10"
    return f"[{b[0]:.3f}, {'open' if b[1] is None else f'{b[1]:.3f}'})"


def merged(chart_paths):
    """One report per code from chart files that may each hold some of its widths (the same shared part in each)."""
    reports = {}
    for path in chart_paths:
        for label, r in json.loads(Path(path).read_text()).items():
            if label not in reports:
                reports[label] = r
                continue
            if r["shared"]["kept"] != reports[label]["shared"]["kept"]:
                raise SystemExit(f"{label}: chart files disagree on the shared part ({path})")
            overlap = set(r["charts"]) & set(reports[label]["charts"])
            if overlap:
                raise SystemExit(f"{label}: widths {sorted(overlap, key=int)} charted twice ({path})")
            reports[label]["charts"].update(r["charts"])
            unavailable = set(reports[label].get("unavailable", [])) | set(r.get("unavailable", []))
            reports[label]["unavailable"] = sorted(unavailable)
    return reports


def read(chart_paths, score_path, previous, repeat):
    reports = merged(chart_paths)
    scores = json.loads(Path(score_path).read_text()) if score_path else {"scores": {}, "charts": {}}
    readings = {}
    for label, r in sorted(reports.items()):
        bounds = bounds_of(r["charts"])
        if not bounds:
            print(f"{label}: s {r['shared']['kept']}, nothing charted (widths {r.get('unavailable', [])} unavailable)")
            continue
        readings[label] = reading(bounds, r["shared"]["kept"])
        x = readings[label]
        tn = r.get("twonn", {})
        tn_txt = (
            (
                "  TwoNN "
                + " / ".join(f"{v[0]:.2f}" for v in tn["plain"])
                + " (sphere "
                + " / ".join(f"{v[0]:.2f}" for v in tn["sphere"])
                + ")"
            )
            if tn
            else ""
        )
        print(
            f"{label}: s {x['s']}, reads {x['width']}{'' if x['met'] else ' (no width meets .10)'}, band "
            f"{fmt_band(x['band'])}, knee {x['knee']}, score {scores['scores'].get(label, float('nan')):.3f}{tn_txt}"
        )
        print("  bounds " + " ".join(f"{u}:{b:.3f}" for u, b in sorted(bounds.items())))
        if "unseen_agreement" in r["shared"]:
            unseen, seen = r["shared"]["unseen_agreement"], r["shared"]["held_agreement"]
            print(
                "  directions on unseen subjects: "
                + ", ".join(f"{sum(a > t for a in unseen)} above {t}" for t in (0.5, 0.8, 0.9))
                + f" (on held-out training subjects: {sum(a > 0.9 for a in seen)} above .9)"
            )
            print("  unseen r " + " ".join(f"{a:.2f}" for a in unseen))
    ranked = [label for label in readings if label in scores["scores"]]
    if ranked:
        pick = max(ranked, key=lambda x: scores["scores"][x])
        x = readings[pick]
        print(f"\npick {pick} (cross-seed score {scores['scores'][pick]:.3f}): k = {x['width']}")
        if x["too_narrow"]:
            print(
                f"  too narrow to judge: k > s - {SPARE} ({x['width']} > {x['s']} - {SPARE}); train at 32 units first"
            )
        if previous is not None:
            print(f"  rule 1 (k {x['width']} against {previous}): {rule1(x['width'], previous, repeat)}")
        print(f"  rule 2 (band {fmt_band(x['band'])} contains .05-.15): {'works' if x['sharp'] else 'fails'}")
    for label, c in scores["charts"].items():
        print(
            f"{label}: chart score {c['score']:.3f}, parent {c['parent']} {c['parent_score']:.3f}: rule 3 "
            f"{rule3(c['score'], c['parent_score'])}"
        )
    return readings


def final(out, chart_paths, score_path):
    """D: the pick (the top cross-seed score) charted at its reading + 1, from the chart codes its chart run saved
    (--save-units, beside the chart files in charts/), scored against the other codes of its pass with the pass's own
    keep test. Rule 3 is described only (part A)."""
    reports = merged(chart_paths)
    scores = json.loads(Path(score_path).read_text())
    agree_on = scores.get("agree_on", "training")
    pick = max(scores["scores"], key=scores["scores"].get)
    if not reports[pick]["charts"]:
        raise SystemExit(f"{pick}: nothing charted to read (s {reports[pick]['shared']['kept']})")
    k = reading(bounds_of(reports[pick]["charts"]), reports[pick]["shared"]["kept"])["width"]
    units = k + 1
    if str(units) not in reports[pick]["charts"]:
        raise SystemExit(f"{pick}: no chart at {units} units (s {reports[pick]['shared']['kept']})")
    saved = Path(chart_paths[0]).parent / "charts" / f"{pick}_u{units}.npz"
    codes = {}
    for label in scores["scores"]:
        d = np.load(reports[label]["export"])
        codes[label] = (d["code_train"].astype(np.float64), heldout_of(d).astype(np.float64))
    d = np.load(saved)
    label = f"{pick}_u{units}"
    report = cross_seed(
        codes, {label: (d["code_train"].astype(np.float64), d["code_heldout"].astype(np.float64), pick)}, agree_on
    )
    c = report["charts"][label]
    report.update(
        pick=pick, k=k, units=units, agree_on=agree_on, certificate=reports[pick]["charts"][str(units)]["certificate"]
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    cert = report["certificate"]
    print(
        f"D: {pick} charted at k + 1 = {units} units: worst-direction bound {cert['worst_upper95']:.3f}; cross-seed "
        f"score {c['score']:.3f} against its parent's {c['parent_score']:.3f} ({c['score'] - c['parent_score']:+.3f}; "
        "rule 3 described only)"
    )


def part_a(out, draw, units, restarts):
    """One draw: stage 84's five 10-unit parents at ADNI's sizes. Charts fitted on 1,121 of the 2,000 training
    subjects; certificates and scores on 431 of the 1,000 test subjects; holds on all 1,000 (the rule as defined)."""
    import bank as B
    import chart_check as C
    import pool_check

    device = device_and_threads()
    train_rows, test_rows = subsample_rows(draw)
    report = {"draw": draw, "train_rows": train_rows.tolist(), "test_rows": test_rows.tolist(), "parents": {}}
    codes, charts = {}, {}
    for seed, held_as_written in C.PARENT_HOLDS.items():
        label, run = f"c10_s{seed}", C.run_name(seed)
        d = np.load(HERE / "causal" / "pool" / f"{run}.npz")
        bundle = np.load(HERE / "causal" / f"{run}.npz")
        own, raw = bundle["z_own"].astype(np.float64), bundle["z_content"].astype(np.float64)
        names = json.loads(str(bundle["meta"]))["content_factor_names"]
        if not np.allclose(d["zc_test"][:, list(B.CAUSAL_FACTORS)], raw, atol=1e-4):
            raise SystemExit(f"{label}: the export's test subjects are not the bundle's")
        code_train = d["code_train"].astype(np.float64)[:, train_rows]
        code_test = d["code_test"].astype(np.float64)
        parent = C.summarize(pool_check.score(code_test, own, names, raw))
        if parent["holds"] != held_as_written:
            raise SystemExit(f"{label}: holds {parent['holds']} here, {held_as_written} as written")
        shared, rows, chart_codes = chart_widths(
            code_train, code_test, units, restarts, device, test_rows, label=f"draw {draw} {label}"
        )
        for u, (_, test_codes) in chart_codes.items():
            s = C.summarize(pool_check.score(test_codes, own, names, raw))
            rows[u].update(holds=s["holds"], last=s["last"], worst=s["worst"])
        report["parents"][label] = {
            "run": run,
            "holds": parent["holds"],
            "shared": shared,
            "charts": {str(u): r for u, r in rows.items()},
        }
        codes[label] = (code_train, code_test[:, test_rows])
        for u in A_SCORED:
            if u in chart_codes:
                charts[f"{label}_u{u}"] = (chart_codes[u][0], chart_codes[u][1][:, test_rows], label)
    report["scores"] = cross_seed(codes, charts)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"draw {draw} written to {out}", flush=True)


def report_a(paths):
    import chart_check as C

    draws = [json.loads(Path(p).read_text()) for p in paths]
    widths_per_draw = []
    for r in sorted(draws, key=lambda r: r["draw"]):
        print(f"draw {r['draw']} (1,121 training subjects to fit, 431 test subjects for the bound and the scores)")
        widths = []
        for label, p in r["parents"].items():
            bounds = bounds_of(p["charts"])
            x = reading(bounds, p["shared"]["kept"])
            if p["holds"]:
                widths.append(x["width"])
            charts = "  ".join(
                f"{u}:{b:.3f}{'h' if p['charts'][str(u)]['holds'] else 'f'}" for u, b in sorted(bounds.items())
            )
            print(
                f"  {label} ({'holds' if p['holds'] else 'fails'}): reads {x['width']}, band {fmt_band(x['band'])}, "
                f"knee {x['knee']} | {charts}"
            )
        for c, s in r["scores"]["charts"].items():
            print(
                f"  {c}: score {s['score']:.3f}, parent {s['parent_score']:.3f} ({s['score'] - s['parent_score']:+.3f}),"
                f" chart {'holds' if r['parents'][s['parent']]['charts'][c.rsplit('_u', 1)[1]]['holds'] else 'fails'}"
            )
        widths_per_draw.append(widths)
    holders = sum(C.PARENT_HOLDS.values())
    right = [sum(w == 7 for w in widths) for widths in widths_per_draw]
    print(
        f"\nrule A: the rule reads 7 in {' / '.join(f'{x} of {holders}' for x in right)} holding parents per draw: "
        f"{rule_a(widths_per_draw)}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("out_dir", type=Path)
    e.add_argument("runs", nargs="+")
    c = sub.add_parser("chart")
    c.add_argument("out", type=Path)
    c.add_argument("export", type=Path)
    c.add_argument("--units", nargs="*", type=int, default=None, help="default: every width from 2 to s - 1")
    c.add_argument("--restarts", type=int, default=5)
    c.add_argument("--save-units", nargs="*", type=int, default=[])
    c.add_argument("--agree-on", choices=("training", "unseen"), default="training", help="step 1's keep test (B')")
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--codes", nargs="+", required=True, metavar="LABEL=EXPORT")
    s.add_argument("--charts", nargs="*", default=[], metavar="LABEL=CHART@PARENT")
    s.add_argument("--agree-on", choices=("training", "unseen"), default="training", help="step 1's keep test (B')")
    r = sub.add_parser("read")
    r.add_argument("--charts", nargs="+", required=True)
    r.add_argument("--scores", default=None)
    r.add_argument("--previous", type=int, default=None, help="the reading rule 1 compares with (k0, or k1)")
    r.add_argument("--repeat", action="store_true", help="this pass is C's one repeat")
    f = sub.add_parser("final")
    f.add_argument("out", type=Path)
    f.add_argument("--charts", nargs="+", required=True)
    f.add_argument("--scores", required=True)
    a = sub.add_parser("part-a")
    a.add_argument("out", type=Path)
    a.add_argument("--draw", type=int, required=True)
    a.add_argument("--units", nargs="*", type=int, default=list(A_UNITS))
    a.add_argument("--restarts", type=int, default=5)
    ra = sub.add_parser("report-a")
    ra.add_argument("paths", nargs="+")
    args = p.parse_args()
    if args.command == "export":
        export(args.out_dir, args.runs)
    elif args.command == "chart":
        chart(args.out, args.export, args.units, args.restarts, args.save_units, args.agree_on)
    elif args.command == "score":
        score(args.out, args.codes, args.charts, args.agree_on)
    elif args.command == "read":
        read(args.charts, args.scores, args.previous, args.repeat)
    elif args.command == "final":
        final(args.out, args.charts, args.scores)
    elif args.command == "part-a":
        part_a(args.out, args.draw, args.units, args.restarts)
    else:
        report_a(args.paths)


if __name__ == "__main__":
    sys.exit(main())
