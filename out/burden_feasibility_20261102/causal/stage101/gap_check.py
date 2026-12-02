"""Stage 101 (no training; rules in HANDOFF.md section 6, written 1 Dec before any result): does a worst-direction
prediction gap, the signal Codex's proposed term would push on, point at what a failing 8-unit code lost?

For each code and view the targets are the other scan's reference features (top principal components, whitened). The
ceiling predicts them from this scan's reference features, the code from its units (stage 96's kernel ridge; linear
ridge described). The worst gap is the top eigenvalue of the difference between the two residual covariances, in
whitened target coordinates, and u* its direction. G1: the reference alone holds the seven own parts (the hold rule).
G2: the AUC of each code's mean worst gap, failures above holders. G3: in each failure and view, the worst-gap
direction's own-part weights against the code's weakest own-part direction.

    python causal/stage101/gap_check.py images OUT.npz                  # R1's features from the main bank
    python causal/stage101/gap_check.py check OUT.json [--quick]        # the measure, the rules and summary.txt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, cross_val_predict

S = Path(__file__).resolve().parent
D = S.parents[1]
sys.path.insert(0, str(D))
import own_directions as O  # noqa: E402

BANK = D / "bank_causal_nofield_fixedpos"
P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_"
HOLDERS = (2, 3, 5, 6, 10, 11, 12, 13)  # stage 95's verdicts on the fifteen 8-unit codes
FAILURES = (42, 4, 7, 8, 9, 14, 15)
GRID = {"alpha": [1e-3, 1e-2, 1e-1, 1.0], "gamma": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}  # stage 96's
ALPHAS = np.logspace(-3, 4, 15)
K = 64
HOLD, AUC_WORKS, AUC_FAILS, POINT = 0.40, 0.80, 0.70, 0.70
PAIR = [1, 2]  # ventricle and burden in content_factor_names' order
VIEWS = ("T1", "FLAIR")
QUANTILES = (0.01, 0.1, 0.5, 0.9, 0.99)


def bundle_path(seed):
    if seed == 42:
        return D / "causal" / f"{P}c8_20k.npz"
    if seed <= 5:
        return D / "causal" / f"{P}c8_20k_s{seed}.npz"
    return D / "causal" / f"{P}c8_20k_a100_s{seed}.npz"


def population_mask():
    """residual_bank.py's mask: voxels inside the brain in at least half of the first 200 training FLAIR images."""
    sample = np.asarray(np.load(BANK / "train_flair.npy", mmap_mode="r")[:200], dtype=np.float32)
    return (sample != 0).mean(0) >= 0.5


def blocks(x, size=16):
    """(n, 64, 64, 64) -> (n, blocks, voxels per block) over a grid of size-voxel cubes."""
    n, g = len(x), x.shape[1] // size
    return x.reshape(n, g, size, g, size, g, size).transpose(0, 1, 3, 5, 2, 4, 6).reshape(n, g**3, size**3)


def image_features(scan, res, mask, chunk=100):
    """R1 for one view: block means of the scan and of its residual inside the mask, the residual's block SDs, and its
    quantiles over the mask."""
    m = blocks(mask[None].astype(np.float32))[0]
    count = m.sum(1)
    keep = count > 0
    rows = []
    for start in range(0, len(scan), chunk):
        s = np.asarray(scan[start : start + chunk], dtype=np.float32)
        r = np.asarray(res[start : start + chunk], dtype=np.float32)
        sb, rb = blocks(s)[:, keep], blocks(r)[:, keep]
        mk, ck = m[keep], count[keep]
        s_mean = (sb * mk).sum(2) / ck
        r_mean = (rb * mk).sum(2) / ck
        r_sd = np.sqrt((((rb - r_mean[..., None]) ** 2) * mk).sum(2) / ck)
        q = np.quantile(r.reshape(len(r), -1)[:, mask.ravel()], QUANTILES, axis=1).T
        rows.append(np.concatenate([s_mean, r_mean, r_sd, q], 1))
    return np.concatenate(rows).astype(np.float64)


def images(out):
    mask = population_mask()
    feats = {}
    for view, key in zip(VIEWS, ("t1_04", "flair")):
        scan = np.load(BANK / f"test_{key}.npy", mmap_mode="r")
        res = np.load(BANK / f"test_{key}_res.npy", mmap_mode="r")
        feats[view] = image_features(scan, res, mask)
        print(view, "R1 features", feats[view].shape, flush=True)
    zc = np.load(BANK / "test_zc.npy")
    np.savez(out, view1=feats["T1"], view2=feats["FLAIR"], zc_test=zc)


def components(x, k=K):
    """Standardized features -> scores on their top k principal components (unwhitened), and the same whitened."""
    z = O.standardized(x)
    u, s, _ = np.linalg.svd(z - z.mean(0), full_matrices=False)
    k = min(k, z.shape[1])
    scores = u[:, :k] * s[:k]
    inputs = scores / np.sqrt((scores**2).mean(0).sum() / k)  # unit variance per component on average, shape kept
    targets = O.standardized(scores)
    return inputs, targets


def kernel_predict(x, y):
    return np.asarray(cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3), x, y, cv=O.FOLDS))


def linear_predict(x, y):
    return np.asarray(cross_val_predict(RidgeCV(alphas=ALPHAS), x, y, cv=O.FOLDS))


def worst_gap(y, predicted_code, predicted_ref):
    """Largest ceiling-minus-code R2 over directions of the target space, and that direction's values per subject."""
    whiten = np.linalg.inv(np.linalg.cholesky(np.atleast_2d(np.cov(y.T))))
    diff = np.cov((y - predicted_code).T) - np.cov((y - predicted_ref).T)
    values, vectors = np.linalg.eigh(whiten @ diff @ whiten.T)
    direction = whiten.T @ vectors[:, -1]
    r2 = lambda p: 1 - np.linalg.eigvalsh(whiten @ np.cov((y - p).T) @ whiten.T)  # noqa: E731  best first
    return float(values[-1]), y @ direction, {"ceiling_spectrum_top5": [float(v) for v in r2(predicted_ref)[:5]],
                                               "code_spectrum_top5": [float(v) for v in r2(predicted_code)[:5]]}


def auc(failures, holders):
    pairs = [(f > h) + 0.5 * (f == h) for f in failures for h in holders]
    return float(np.mean(pairs))


def own_weights(values, own):
    """The worst-gap direction's weights on the seven standardized own parts (ridge), unit length."""
    model = RidgeCV(alphas=ALPHAS).fit(own, O.standardized(values[:, None])[:, 0])
    w = model.coef_
    return w / np.linalg.norm(w)


def reference_holds(x, own):
    """G1: the hold rule on a reference's components (5-fold ridge), per view."""
    x = O.standardized(x)
    return {"last": float(O.explained(x, own)[0][-1]), "worst": float(O.explained(x, own[:, PAIR])[0][-1])}


def check(out, quick=False):
    seeds = sorted(HOLDERS + FAILURES, key=lambda s: (s != 42, s))
    if quick:
        seeds = [2, 3, 42, 4]
    codes = {s: np.load(bundle_path(s)) for s in seeds}
    first = codes[seeds[0]]
    own, raw = O.standardized(first["z_own"]), O.standardized(first["z_content"])
    names = json.loads(str(first["meta"]))["content_factor_names"]
    for s, b in codes.items():
        if not np.allclose(b["z_content"], first["z_content"], atol=1e-6):
            raise SystemExit(f"s{s}'s bundle has other test subjects")
    r1 = np.load(S / "ref_images.npz")
    if not np.allclose(r1["zc_test"][:, [0, 1, 2, 5, 6, 7, 8]], first["z_content"], atol=1e-4):
        raise SystemExit("R1's subjects are not the bundles'")
    refs = {"R1": [r1["view1"], r1["view2"]]}
    for name, path in (("R2", S / "ref_random.npz"), ("R3", D / "causal" / f"{P}c10_20k_a100_s66.npz")):
        b = np.load(path)
        if not np.allclose(b["z_content"], first["z_content"], atol=1e-6):
            raise SystemExit(f"{name}'s subjects are not the bundles'")
        refs[name] = [b["emb_view1"].astype(np.float64), b["emb_view2"].astype(np.float64)]
    report = {"seeds": seeds, "holders": [s for s in seeds if s in HOLDERS], "failures": [s for s in seeds if s in FAILURES]}
    weakest = {}
    for s in seeds:
        for v in range(2):
            code = O.standardized(codes[s][f"emb_view{v + 1}"])
            weakest[(s, v)] = O.explained(code, own)[1][:, -1]
    for name, feats in refs.items():
        print(f"{name}: features {feats[0].shape[1]}", flush=True)
        comp = [components(f) for f in feats]
        row = {"features": int(feats[0].shape[1]), "components": int(comp[0][0].shape[1])}
        row["g1"] = {VIEWS[v]: reference_holds(comp[v][0], own) for v in range(2)}
        row["g1_passes"] = all(min(x["last"], x["worst"]) >= HOLD for x in row["g1"].values())
        ceilings = {}
        for v in range(2):  # code view v predicts the other view's targets
            x_ref, y = comp[v][0], comp[1 - v][1]
            ceilings[v] = {"kernel": kernel_predict(x_ref, y), "linear": linear_predict(x_ref, y)}
        row["codes"] = {}
        for s in seeds:
            cell = {}
            for v in range(2):
                y = comp[1 - v][1]
                code = O.standardized(codes[s][f"emb_view{v + 1}"])
                view = {}
                for kind, predict in (("kernel", kernel_predict), ("linear", linear_predict)):
                    gap, values, spectra = worst_gap(y, predict(code, y), ceilings[v][kind])
                    view[kind] = {"worst_gap": gap, **spectra}
                    if kind == "kernel":
                        w = own_weights(values, own)
                        view["cosine"] = float(abs(w @ weakest[(s, v)]) / np.linalg.norm(weakest[(s, v)]))
                        view["own_weights"] = dict(zip(names, (float(x) for x in w)))
                        view["weakest_weights"] = dict(zip(names, (float(x) for x in weakest[(s, v)])))
                        view["own_r2"] = float(1 - ((values - linear_predict(own, values).ravel()) ** 2).mean()
                                               / values.var())
                        view["raw_boosted_r2"] = O.boosted(raw, (values - values.mean()) / values.std())
                cell[VIEWS[v]] = view
            for kind in ("kernel", "linear"):
                cell[f"score_{kind}"] = float(np.mean([cell[x][kind]["worst_gap"] for x in VIEWS]))
            cell["points"] = all(cell[x]["cosine"] >= POINT for x in VIEWS)
            row["codes"][str(s)] = cell
            print(f"  s{s}: worst gap {cell['T1']['kernel']['worst_gap']:.3f} / "
                  f"{cell['FLAIR']['kernel']['worst_gap']:.3f}, cosine {cell['T1']['cosine']:.2f} / "
                  f"{cell['FLAIR']['cosine']:.2f}", flush=True)
        for kind in ("kernel", "linear"):
            row[f"auc_{kind}"] = auc([row["codes"][str(s)][f"score_{kind}"] for s in report["failures"]],
                                     [row["codes"][str(s)][f"score_{kind}"] for s in report["holders"]])
        a = row["auc_kernel"]
        row["g2"] = "works" if a >= AUC_WORKS else "fails" if a < AUC_FAILS else "unresolved"
        pointing = sum(row["codes"][str(s)]["points"] for s in report["failures"])
        row["g3_points"] = int(pointing)
        n_fail = len(report["failures"])
        row["g3"] = ("works" if pointing >= 5 else "fails" if pointing <= 2 else "unresolved") if n_fail == 7 else "n/a"
        row["qualifies"] = bool(row["g1_passes"] and row["g2"] == "works" and row["g3"] == "works")
        report[name] = row
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
    summary(report, Path(out).with_name("summary.txt"))


def summary(report, path):
    lines = ["Stage 101: does the worst-direction prediction gap point at what a failing 8-unit code lost?",
             f"Codes: {len(report['holders'])} holders, {len(report['failures'])} failures (stage 95's verdicts).", ""]
    for name, title in (("R1", "image summaries"), ("R2", "untrained network"), ("R3", "a complete 10-unit code, control")):
        row = report[name]
        g1 = " | ".join(f"{v} last {row['g1'][v]['last']:.2f} worst {row['g1'][v]['worst']:.2f}" for v in VIEWS)
        lines.append(f"{name}, {title} ({row['features']} features, {row['components']} components)")
        lines.append(f"  G1 the reference holds the own parts: {'passes' if row['g1_passes'] else 'fails'} ({g1})")
        lines.append(f"  G2 AUC of the worst gap, failures above holders: kernel {row['auc_kernel']:.3f} -> {row['g2']}; "
                     f"linear {row['auc_linear']:.3f} (described)")
        lines.append(f"  G3 failures whose worst-gap direction points at their lost direction: {row['g3_points']} of "
                     f"{len(report['failures'])} -> {row['g3']}")
        verdict = "has something to push on" if row["qualifies"] else "does not qualify"
        if name == "R3":
            verdict += " (control, described)"
        lines.append(f"  verdict: {verdict}")
        lines.append("  code  verdict  worst gap T1 / FLAIR (kernel)  (linear)        cosine T1 / FLAIR  own R2  boosted R2")
        for s in report["seeds"]:
            c = row["codes"][str(s)]
            lines.append(
                f"  s{s:<4d} {'holds' if s in report['holders'] else 'fails'}    "
                f"{c['T1']['kernel']['worst_gap']:.3f} / {c['FLAIR']['kernel']['worst_gap']:.3f}            "
                f"{c['T1']['linear']['worst_gap']:.3f} / {c['FLAIR']['linear']['worst_gap']:.3f}    "
                f"{c['T1']['cosine']:.2f} / {c['FLAIR']['cosine']:.2f}        "
                f"{c['T1']['own_r2']:.2f} / {c['FLAIR']['own_r2']:.2f}  "
                f"{c['T1']['raw_boosted_r2']:.2f} / {c['FLAIR']['raw_boosted_r2']:.2f}")
        lines.append("")
    qualified = [n for n in ("R1", "R2") if report[n]["qualifies"]]
    lines.append("Overall: " + (f"the term has something to push on with {', '.join(qualified)}" if qualified else
                                "neither R1 nor R2 qualifies; the term goes to section 9 unless the user decides otherwise"))
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("images")
    a.add_argument("out")
    b = sub.add_parser("check")
    b.add_argument("out")
    b.add_argument("--quick", action="store_true", help="Four codes only: a smoke test")
    args = p.parse_args()
    if args.cmd == "images":
        images(args.out)
    else:
        check(args.out, args.quick)


if __name__ == "__main__":
    main()
