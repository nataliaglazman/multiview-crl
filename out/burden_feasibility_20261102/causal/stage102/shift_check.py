"""Stage 102 (no training; rules in HANDOFF.md section 6, written 1 Dec before any result): do codes and charts fitted on
the main bank still hold the factors on the independent-factor bank, and do frozen readouts transfer?

Subjects: the independent bank's test subjects whose seven factors all lie inside the main bank's training range (606).
Holding there: the hold rule (5-fold ridge; own parts = the factors) and stage 96's kernel readout. Frozen readout: per
factor and view, ridge fitted on the main bank's 1,000 test codes and applied unchanged, against the refitted 5-fold
ridge on the same subjects; the drop is refitted minus frozen R2. Charts: each 10-unit parent's 7- and 8-unit charts
refitted with chart_check.py's own functions and seeds on its main-bank training codes, then applied to its codes from
both banks (the main-bank result is compared with the saved chart).

    python causal/stage102/shift_check.py OUT.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import cross_val_predict

S = Path(__file__).resolve().parent
D = S.parents[1]
sys.path.insert(0, str(D))
sys.path.insert(0, str(D / "causal" / "stage96"))
import nonlinear_complete as NC  # noqa: E402
import own_directions as O  # noqa: E402

P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_"
COLUMNS = [0, 1, 2, 5, 6, 7, 8]  # bank.CAUSAL_FACTORS
HOLDERS = (2, 3, 5, 6, 10, 11, 12, 13)  # stage 95's verdicts on the fifteen 8-unit codes
FAILURES = (42, 4, 7, 8, 9, 14, 15)
WIDE = tuple(range(66, 76))  # stage 97's 10-unit codes, all complete on the main bank
TOO_WIDE = {w: tuple(range(76, 81)) for w in (16, 24, 32)}  # stage 99's, described
ALPHAS = np.logspace(-3, 4, 15)
VIEWS = ("T1", "FLAIR")
HOLD = 0.40


def run_name(width, seed):
    if width == 8 and seed == 42:
        return f"{P}c8_20k"
    if width == 8 and seed <= 5:
        return f"{P}c8_20k_s{seed}"
    return f"{P}c{width}_20k_a100_s{seed}"


def codes():
    """label -> run name, for every code stage 102 reads (stage 99's only when their bundles exist)."""
    out = {f"m8_s{s}": run_name(8, s) for s in HOLDERS + FAILURES}
    out.update({f"w10_s{s}": run_name(10, s) for s in WIDE})
    for w, seeds in TOO_WIDE.items():
        for s in seeds:
            if (D / "causal" / f"{run_name(w, s)}.npz").exists():
                out[f"w{w}_s{s}"] = run_name(w, s)
    return out


def in_range(z_shift):
    train = np.load(D / "bank_causal_nofield_fixedpos" / "train_zc.npy")[:, COLUMNS]
    return ((z_shift >= train.min(0)) & (z_shift <= train.max(0))).all(1)


def holding(code, factors):
    """The hold rule's two measures by both readouts (stage 96), own parts = the factors."""
    r = NC.readouts(code, factors)
    return {"linear": r["linear"], "kernel": r["kernel"],
            "holds_linear": bool(min(r["linear"]) >= HOLD), "holds_kernel": bool(min(r["kernel"]) >= HOLD)}


def frozen(code_main, z_main, code_shift, z_shift):
    """Per factor: R2 of a ridge readout fitted on the main bank and applied unchanged, and of the refitted 5-fold one."""
    mean, sd = code_main.mean(0), code_main.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    xm, xs = (code_main - mean) / sd, (code_shift - mean) / sd
    alpha = RidgeCV(alphas=ALPHAS).fit(xm, z_main).alpha_
    pred = Ridge(alpha=alpha).fit(xm, z_main).predict(xs)
    refit = np.asarray(cross_val_predict(RidgeCV(alphas=ALPHAS), xs, z_shift, cv=O.FOLDS))
    var = z_shift.var(0)
    r_frozen = 1 - ((z_shift - pred) ** 2).mean(0) / var
    r_refit = 1 - ((z_shift - refit) ** 2).mean(0) / var
    return [float(v) for v in r_frozen], [float(v) for v in r_refit]


def read(code_main, z_main, code_shift, z_shift, mask, names):
    """One code's measures for both views: holding on the kept subjects and on all, and the frozen readouts."""
    row = {}
    for v in range(2):
        cm, cs = code_main[v].astype(np.float64), code_shift[v].astype(np.float64)
        f, r = frozen(cm, z_main, cs[mask], z_shift[mask])
        row[VIEWS[v]] = {
            "kept": holding(cs[mask], z_shift[mask]),
            "all": holding(cs, z_shift),
            "frozen_r2": dict(zip(names, f)),
            "refit_r2": dict(zip(names, r)),
            "drop": dict(zip(names, (b - a for a, b in zip(f, r)))),
        }
    row["holds_linear"] = all(row[v]["kept"]["holds_linear"] for v in VIEWS)
    row["holds_kernel"] = all(row[v]["kept"]["holds_kernel"] for v in VIEWS)
    row["holds_linear_all"] = all(row[v]["all"]["holds_linear"] for v in VIEWS)
    row["worst_drop"] = max(max(row[v]["drop"].values()) for v in VIEWS)
    return row


def charts(seed, shift, device, restarts=5):
    """The parent's 7- and 8-unit charts, refitted as chart_check.py fits them, applied to both banks' codes."""
    import chart_check as CC

    d = np.load(D / "causal" / "pool" / f"{run_name(10, seed)}.npz")
    train, test = d["code_train"].astype(np.float64), d["code_test"].astype(np.float64)
    out = {}
    for units in (7, 8):
        CC.UNITS = units
        both = np.concatenate([test, shift], axis=1)
        u_train, u_test, fit, held, _ = CC.shared_variates(train, both, np.random.default_rng(0))
        fits = [CC.fit_chart(u_train, fit, held, r, device) for r in range(restarts)]
        enc = fits[int(np.argmin([loss for _, _, loss in fits]))][0]
        coded = CC.encode(enc, u_test, device)
        main, shifted = coded[:, : test.shape[1]], coded[:, test.shape[1] :]
        saved = np.load(D / "causal" / "stage82" / "charts" / f"s97_c10_f97_s{seed}_u{units}.npz")["code_test"]
        out[units] = (main, shifted, float(np.abs(main - saved).max()))
        np.savez(S / "charts" / f"c{units}_s{seed}.npz", main=main, shift=shifted)
    return out


def verdict(count, works, fails):
    return "works" if count >= works else "fails" if count <= fails else "unresolved"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--no-charts", action="store_true", help="Skip the chart refits (a smoke test)")
    p.add_argument("--only", nargs="*", default=None, help="Labels to read (a smoke test)")
    a = p.parse_args()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    (S / "charts").mkdir(exist_ok=True)
    report = {"codes": {}, "charts": {}}
    names = None
    mask = None
    labels = codes()
    if a.only:
        labels = {k: v for k, v in labels.items() if k in a.only}
    for label, run in labels.items():
        main_b = np.load(D / "causal" / f"{run}.npz")
        shift_b = np.load(S / "codes" / f"{label}.npz")
        if names is None:
            names = json.loads(str(main_b["meta"]))["content_factor_names"]
            z_shift = shift_b["z_content"].astype(np.float64)
            mask = in_range(z_shift)
            report["kept"] = int(mask.sum())
        if not np.allclose(shift_b["z_content"], z_shift, atol=1e-6):
            raise SystemExit(f"{label}: other independent-bank subjects")
        z_main = main_b["z_content"].astype(np.float64)
        cm = np.stack([main_b["emb_view1"], main_b["emb_view2"]])
        cs = np.stack([shift_b["emb_view1"], shift_b["emb_view2"]])
        report["codes"][label] = read(cm, z_main, cs, z_shift, mask, names)
        r = report["codes"][label]
        print(f"{label}: holds {r['holds_linear']} (kernel {r['holds_kernel']}), worst drop {r['worst_drop']:.3f}",
              flush=True)
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
        if label.startswith("w10_") and not a.no_charts:
            seed = int(label.split("_s")[1])
            for units, (cmain, cshift, diff) in charts(seed, cs, device).items():
                row = read(cmain, z_main, cshift, z_shift, mask, names)
                row["main_bank"] = {VIEWS[v]: holding(cmain[v].astype(np.float64), main_b["z_own"].astype(np.float64))
                                    for v in range(2)}
                row["saved_chart_max_diff"] = diff
                report["charts"][f"c{units}_s{seed}"] = row
                print(f"  c{units}_s{seed}: holds {row['holds_linear']} (kernel {row['holds_kernel']}), refit vs "
                      f"saved {diff:.2e}", flush=True)
            Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    rules(report, names)
    Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    summary(report, names, Path(a.out).with_name("summary.txt"))


def rules(report, names):
    c, ch = report["codes"], report["charts"]
    holders = [f"m8_s{s}" for s in HOLDERS if f"m8_s{s}" in c]
    wide = [f"w10_s{s}" for s in WIDE if f"w10_s{s}" in c]
    k1 = sum(c[x]["holds_linear"] for x in holders)
    k2 = sum(c[x]["holds_linear"] for x in wide)
    sevens = [f"c7_s{s}" for s in WIDE if f"c7_s{s}" in ch]
    k3 = sum(ch[x]["holds_kernel"] for x in sevens)
    drops = [c[x]["worst_drop"] for x in holders + wide]
    k4 = float(np.median(drops)) if drops else float("nan")
    report["rules"] = {
        "K1": {"holds": int(k1), "of": len(holders), "verdict": verdict(k1, 7, 5) if len(holders) == 8 else "n/a"},
        "K2": {"holds": int(k2), "of": len(wide), "verdict": verdict(k2, 9, 7) if len(wide) == 10 else "n/a"},
        "K3": {"holds": int(k3), "of": len(sevens), "verdict": verdict(k3, 9, 7) if len(sevens) == 10 else "n/a"},
        "K4": {"median_worst_drop": k4,
               "verdict": ("works" if k4 <= 0.10 else "fails" if k4 > 0.20 else "unresolved") if drops else "n/a"},
    }


def summary(report, names, path):
    c, ch, r = report["codes"], report["charts"], report["rules"]
    lines = ["Stage 102: codes fitted on the main bank, read on independent factors "
             f"({report['kept']} of 1,000 test subjects inside the main bank's training range)", "",
             f"K1 8-unit holders keep holding (linear): {r['K1']['holds']} of {r['K1']['of']} -> {r['K1']['verdict']}",
             f"K2 10-unit codes keep holding (linear): {r['K2']['holds']} of {r['K2']['of']} -> {r['K2']['verdict']}",
             f"K3 7-unit charts hold read non-linearly: {r['K3']['holds']} of {r['K3']['of']} -> {r['K3']['verdict']}",
             f"K4 median worst frozen-readout drop, complete codes: {r['K4']['median_worst_drop']:.3f} -> "
             f"{r['K4']['verdict']}", "",
             "Per code (kept subjects): holds linear / kernel | last, ven-bur worst T1 ; FLAIR (linear) | worst drop "
             "(factor) | holds linear on all 1,000"]

    def line(label, row):
        cells = " ; ".join(f"{row[v]['kept']['linear'][0]:.2f}, {row[v]['kept']['linear'][1]:.2f}" for v in VIEWS)
        worst = max(((d, f) for v in VIEWS for f, d in row[v]["drop"].items()))
        return (f"  {label:9s} {'holds' if row['holds_linear'] else 'fails'} / "
                f"{'holds' if row['holds_kernel'] else 'fails'} | {cells} | {worst[0]:.3f} ({worst[1]}) | "
                f"{'holds' if row['holds_linear_all'] else 'fails'}")

    groups = [("8-unit holders", [f"m8_s{s}" for s in HOLDERS]), ("8-unit failures", [f"m8_s{s}" for s in FAILURES]),
              ("10-unit codes", [f"w10_s{s}" for s in WIDE])]
    groups += [(f"{w}-unit codes (stage 99)", [f"w{w}_s{s}" for s in seeds]) for w, seeds in TOO_WIDE.items()]
    for title, labels in groups:
        labels = [x for x in labels if x in c]
        if not labels:
            continue
        lines.append(f" {title}")
        lines += [line(x, c[x]) for x in labels]
    for units in (7, 8):
        labels = [f"c{units}_s{s}" for s in WIDE if f"c{units}_s{s}" in ch]
        if labels:
            lines.append(f" {units}-unit charts of the 10-unit codes (refit vs saved, largest difference "
                         f"{max(ch[x]['saved_chart_max_diff'] for x in labels):.1e})")
            lines += [line(x, ch[x]) for x in labels]
    complete = [x for x in [f"m8_s{s}" for s in HOLDERS] + [f"w10_s{s}" for s in WIDE] if x in c]
    if complete:
        lines += ["", "Median drop per factor over the complete codes (T1 / FLAIR):"]
        for f in names:
            lines.append(f"  {f:10s} " + " / ".join(f"{np.median([c[x][v]['drop'][f] for x in complete]):.3f}"
                                                    for v in VIEWS))
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
