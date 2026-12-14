"""Stage 162 (rules in HANDOFF section 6, written 8 Dec about 15:45, before this code and any result): longitudinal
step 0 on the synthetic main bank. Does a code that lost a factor's own part miss that factor's change between visits?

A second visit is rendered for the main bank's 1,000 test subjects in three arms, each a bank folder of test arrays:
  R  the same latents (a re-scan);
  I  each of the seven factors moved by its own delta, parents and children left as they were (an own-part change);
  P  the same deltas added to each factor's own term and passed down the SCM (described).
Every arm draws each view's style and the noise anew; arms share each subject's style, noise seed and delta.

    python causal/stage162/longitudinal.py render ARM [--workers 4] [--limit N] [--out DIR]
    python out/burden_feasibility_20261102/residual_bank.py causal/stage162/banks/ARM t1_04 flair --frozen-from MAIN
    python causal/stage162/longitudinal.py encode [--only LABEL...]   # GPU: visit 2 through every code
    python causal/stage162/longitudinal.py charts                     # GPU: stage 97's 7-unit charts, refitted
    python causal/stage162/longitudinal.py labels                     # visit-1 completeness, before any visit-2 read
    python causal/stage162/longitudinal.py readout                    # the change readouts
    python causal/stage162/longitudinal.py summary                    # rules L0-L3 -> summary.txt

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(D))
sys.path.insert(0, str(HERE.parent / "stage96"))

MAIN = "out/burden_feasibility_20261102/bank_causal_nofield_fixedpos"
T1KEY = "t1_04"
ARMS = ("R", "I", "P")
BANKS = HERE / "banks"
CODES = HERE / "codes"
CHARTS_SAVED = D / "causal" / "stage82" / "charts"
COLUMNS = [0, 1, 2, 5, 6, 7, 8]  # bank.CAUSAL_FACTORS' keys, in content_factor_names' order
NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
CHILDREN = [1, 2, 3, 4, 6]  # positions in COLUMNS of the factors with causes
DELTA_SD, TRUNCATE = 0.5, 2.0
NOISE_BASE = 2**40
SEED = 162
DROP_MAX = 0.03
F16_STEPS = 2

P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1"
AE = "ssl_ae_recon_restail_t104_causal_nofield_fixedpos"
RUNS = {
    **{f"c10_s{s}": f"{P}_c10_20k_a100_s{s}" for s in range(66, 76)},
    "m8_s42": f"{P}_c8_20k",
    **{f"m8_s{s}": f"{P}_c8_20k_s{s}" for s in range(2, 6)},
    **{f"m8_s{s}": f"{P}_c8_20k_a100_s{s}" for s in range(6, 16)},
    **{f"ae8_s{s}": f"{AE}_c8_20k_a100_s{s}" for s in range(6, 16)},
    **{f"ae10_s{s}": f"{AE}_c10_20k_a100_s{s}" for s in range(66, 76)},
}
TWINS = {"twin_c10_s66": RUNS["c10_s66"], "twin_m8_s6": RUNS["m8_s6"]}
CHART_UNITS = 7

# Rules (HANDOFF section 6, stage 162)
L0_MEDIAN, L0_FAR, L0_FAR_COUNT = 0.01, 0.05, 3
L1_LEVEL, L1_WORKS, L1_FAILS = 0.30, 0.80, 0.60
L2_SHARE, L2_WORKS, L2_FAILS, L2_MIN = 0.5, 0.80, 0.50, 5
L3_GAP, L3_DRAWS = 0.20, 2000
OWN_LOST, RAW_READ = 0.40, 0.60


def family(label):
    return label.split("_s")[0]


def trained(label):
    return not label.startswith("twin")


# --- the second visit ------------------------------------------------------------------------------------------------


def subject_draws(i, n_style, sd):
    """Subject i's style for both views, its noise seed and its seven deltas: the same in every arm. The deltas and
    the style come from separate streams, so the deltas do not depend on the style's length."""
    rng = np.random.default_rng([SEED, i, 0])
    eps = rng.standard_normal(len(COLUMNS))
    while np.any(np.abs(eps) > TRUNCATE):
        bad = np.abs(eps) > TRUNCATE
        eps[bad] = rng.standard_normal(int(bad.sum()))
    style = np.random.default_rng([SEED, i, 1]).standard_normal((2, n_style))
    delta = np.zeros(9)
    delta[COLUMNS] = DELTA_SD * np.asarray(sd) * eps
    return style, NOISE_BASE + i, eps, delta


def mechanism(signal, nonlinearity):
    if nonlinearity == "leaky_relu":
        return np.where(signal > 0, signal, 0.2 * signal)
    if nonlinearity == "tanh":
        return np.tanh(signal)
    return signal


def arm_latents(z, delta, arm, scm, nonlinearity):
    """Visit 2's content latents (9,). I moves each factor by its delta alone; P adds the delta to each factor's own
    term (z_k - f_k(parents)) and recomputes every factor from its parents in the SCM's order."""
    z = np.asarray(z, dtype=np.float64)
    if arm == "R":
        return z.copy()
    if arm == "I":
        return z + delta
    out = np.zeros_like(z)
    for d in range(len(z)):
        parents = scm["parents"][d]
        if not parents:
            out[d] = z[d] + delta[d]
            continue
        w = np.asarray(scm["weights"][d], dtype=np.float64)
        own = z[d] - mechanism(float(z[parents] @ w), nonlinearity)
        out[d] = mechanism(float(out[parents] @ w), nonlinearity) + own + delta[d]
    return out


def within_f16(new, stored, steps=F16_STEPS):
    """Every voxel of ``new`` within ``steps`` float16 spacings of the stored float16 array."""
    stored = np.asarray(stored, dtype=np.float16)
    gap = np.abs(np.asarray(new, dtype=np.float16).astype(np.float32) - stored.astype(np.float32))
    return bool(np.all(gap <= steps * np.spacing(np.abs(stored)).astype(np.float32)))


def seeds_collide(noise_seeds, subject_seeds):
    """Whether any visit-2 noise generator seed (noise_seed * 2 and * 2 + 1) repeats a visit-1 view seed."""
    used = {int(s) * 2 + j for s in subject_seeds for j in (0, 1)}
    return any(int(s) * 2 + j in used for s in noise_seeds for j in (0, 1))


def renderer():
    """The main bank's test split, patched as bank.py renders it, with the training split's fixed reference."""
    import bank as B
    import torch
    import training.main_conv_synthetic as T

    torch.set_num_threads(1)
    args = B.run_args(0.4, causal=True)
    sizes = {s: len(np.load(f"{MAIN}/{s}_zc.npy", mmap_mode="r")) for s in B.SPLITS}
    made = []
    for split in ("train", "test"):
        ds = T.make_dataset(args, split, sizes[split])
        ds._inner.scm = B.causal_scm(args.seed)
        B.set_field(ds._inner.renderer, "off")
        B.set_gain(ds._inner.renderer, "on")
        B.set_position(ds._inner.renderer, "fixed")
        ds[0]
        made.append(ds)
    train, test = made
    test._fixed_mean, test._fixed_scale = train._fixed_mean, train._fixed_scale
    if getattr(test._inner, "content_prior", "gaussian") == "uniform":
        raise SystemExit("the bank's content prior is uniform: the deltas would not be in the SCM's units")
    return test


def render_chunk(job):
    arm, out, start, stop, sd = job
    import torch
    import torch.nn.functional as F

    from eval.synthetic.synthetic_dataset import LesionPlacementError

    warnings.simplefilter("ignore")
    ds = renderer()
    inner = ds._inner
    import own_variation

    scm, _, nonlinearity = own_variation.scm_settings()
    arrays = {k: np.load(f"{out}/test_{k}.npy", mmap_mode="r+") for k in (T1KEY, "flair", "zc", "vox", "cells")}
    kept = np.load(f"{out}/kept.npy", mmap_mode="r+")
    stored = {T1KEY: np.load(f"{MAIN}/test_{T1KEY}.npy", mmap_mode="r"), "flair": np.load(f"{MAIN}/test_flair.npy", mmap_mode="r")}
    replay = np.load(f"{out}/replay.npy", mmap_mode="r+") if arm == "R" else None
    real = inner.renderer.render_structure
    load = {}

    def structure(*a, **k):
        tissue, lesion = real(*a, **k)
        load["load"] = lesion
        return tissue, lesion

    inner.renderer.render_structure = structure
    seeds = []
    for i in range(start, stop):
        seed = inner.sample_seed_for(i)
        seeds.append(seed)
        d = inner._draw_pseudo_mri(seed)
        style, noise_seed, _, delta = subject_draws(i, len(d["z_style_v1"]), sd)

        def draw(z, styles, noise):
            x1, x2, m = inner.render_pseudo_mri(
                torch.as_tensor(z, dtype=d["z_content"].dtype), d["z_deformation"], d["z_fissure"], styles[0],
                styles[1], seed, z_lesion=d["z_lesion"], noise_seed=noise)
            x1, x2 = ds.normalize_views(x1, x2, m, m.clone())
            return x1[0].numpy(), x2[0].numpy()

        if replay is not None:
            a1, a2 = draw(d["z_content"].numpy(), (d["z_style_v1"], d["z_style_v2"]), None)
            replay[i] = within_f16(a1, stored[T1KEY][i]) and within_f16(a2, stored["flair"][i])
        z2 = arm_latents(d["z_content"].numpy(), delta, arm, scm, nonlinearity)
        styles = tuple(torch.as_tensor(s, dtype=d["z_style_v1"].dtype) for s in style)
        try:
            b1, b2 = draw(z2, styles, noise_seed)
        except LesionPlacementError:
            kept[i] = False
            arrays["zc"][i] = z2[:9].astype(np.float32)
            continue
        kept[i] = True
        arrays[T1KEY][i] = b1.astype(np.float16)
        arrays["flair"][i] = b2.astype(np.float16)
        arrays["zc"][i] = z2[:9].astype(np.float32)
        lesion = load["load"].float()
        arrays["cells"][i] = F.avg_pool3d(lesion[None, None], 4)[0, 0].numpy()
        arrays["vox"][i] = float(lesion.sum())
    for a in (*arrays.values(), kept):
        a.flush()
    if replay is not None:
        replay.flush()
    return start, stop, seeds


def render(arm, workers, limit, out):
    """One arm's bank folder. Arm R also re-renders visit 1 from the stored latents (rule L0 a)."""
    out = Path(out or BANKS / arm)
    out.mkdir(parents=True, exist_ok=True)
    n = len(np.load(f"{MAIN}/test_zc.npy", mmap_mode="r"))
    n = n if limit is None else min(limit, n)
    res = np.load(f"{MAIN}/test_flair.npy", mmap_mode="r").shape[1]
    shapes = {T1KEY: ((n, res, res, res), np.float16), "flair": ((n, res, res, res), np.float16),
              "zc": ((n, 9), np.float32), "vox": ((n,), np.float32), "cells": ((n, 16, 16, 16), np.float32)}
    for key, (shape, dtype) in shapes.items():
        np.lib.format.open_memmap(f"{out}/test_{key}.npy", mode="w+", dtype=dtype, shape=shape).flush()
    np.lib.format.open_memmap(f"{out}/kept.npy", mode="w+", dtype=bool, shape=(n,)).flush()
    if arm == "R":
        np.lib.format.open_memmap(f"{out}/replay.npy", mode="w+", dtype=bool, shape=(n,)).flush()
    sd = np.load(f"{MAIN}/train_zc.npy")[:, COLUMNS].std(0)
    step = max(1, n // (workers * 4))
    jobs = [(arm, str(out), s, min(s + step, n), sd) for s in range(0, n, step)]
    seeds = []
    with ProcessPoolExecutor(workers) as pool:
        for start, stop, chunk_seeds in pool.map(render_chunk, jobs):
            seeds += chunk_seeds
            print("done", arm, start, stop, flush=True)
    kept = np.load(f"{out}/kept.npy")
    report = {"arm": arm, "subjects": n, "dropped": int((~kept).sum()), "dropped_share": float((~kept).mean()),
              "noise_seed_collision": seeds_collide([NOISE_BASE + i for i in range(n)], seeds),
              "delta_sd": DELTA_SD, "truncate": TRUNCATE, "factor_sd": sd.tolist()}
    if arm == "R":
        replay = np.load(f"{out}/replay.npy")
        report["replay_ok"] = int(replay.sum())
    draws = [subject_draws(i, 1, sd) for i in range(n)]
    np.savez(f"{out}/draws.npz", eps=np.stack([d[2] for d in draws]), delta=np.stack([d[3] for d in draws]))
    (out / "render.json").write_text(json.dumps(report, indent=1))
    print("RENDER", json.dumps(report), flush=True)
    if report["noise_seed_collision"]:
        raise SystemExit("a visit-2 noise seed repeats a visit-1 view seed")
    if arm == "R" and report["replay_ok"] != n:
        raise SystemExit(f"L0 (a) fails: {n - report['replay_ok']} subjects do not replay: stop")
    if report["dropped_share"] > DROP_MAX:
        raise SystemExit(f"L0 (b) fails: {report['dropped']} subjects dropped in arm {arm}: stop")


# --- codes -----------------------------------------------------------------------------------------------------------


def encode(only=None):
    """Every code's visit-1 training and test codes (its causal/pool export, stored gauge) and its codes for each
    arm, both views, as codes/LABEL.npz. Twins are the runs' own init, calibrated as causal_bundle.py --untrained."""
    import causal_bundle
    import code_audit
    import pool_check
    import torch
    import warm

    device = warm.pick_device()
    CODES.mkdir(parents=True, exist_ok=True)
    checked = {}
    for label, name in {**RUNS, **TWINS}.items():
        if only and label not in only:
            continue
        out = CODES / f"{label}.npz"
        run = D / "runs" / name
        if out.exists() and out.stat().st_mtime > (run / "model.pt").stat().st_mtime:
            print("reuse", label, flush=True)
            continue
        twin = label.startswith("twin")
        report, model, pool, residual, step = code_audit.load_run(run, device, trained=not twin)
        a = report["args"]
        if a["bank"] != MAIN or a["t1key"] != T1KEY or not residual or pool is None:
            raise SystemExit(f"{label}: not a TailCode run on the main bank with residuals ({a['bank']})")
        arrays = {}
        if twin:
            train_bank = warm.Bank(MAIN, "train", T1KEY, residual=residual)
            causal_bundle.calibrate(model, pool, train_bank, device)
            arrays["code_train"] = np.stack(warm.features(model, train_bank, device, pool=pool)["code"])
            test_bank = warm.Bank(MAIN, "test", T1KEY, 1000, residual)
            arrays["code_test"] = np.stack(warm.features(model, test_bank, device, pool=pool)["code"])
        else:
            export = D / "causal" / "pool" / f"{name}.npz"
            if not export.exists() or export.stat().st_mtime <= (run / "model.pt").stat().st_mtime:
                pool_check.export([run])
            e = np.load(export)
            arrays["code_train"], arrays["code_test"] = e["code_train"], e["code_test"]
            if not checked:  # once: this path's visit-1 codes are the export's
                test_bank = warm.Bank(MAIN, "test", T1KEY, 1000, residual)
                fresh = np.stack(warm.features(model, test_bank, device, pool=pool)["code"])
                checked[label] = float(np.abs(fresh - e["code_test"]).max())
                print("parity", label, "max |fresh - export|", checked[label], flush=True)
                if checked[label] > 1e-3:
                    raise SystemExit(f"{label}: visit-1 codes differ from the export by {checked[label]:.2e}")
        for arm in ARMS:
            bank = warm.Bank(str(BANKS / arm), "test", T1KEY, None, residual)
            arrays[f"code_{arm}"] = np.stack(warm.features(model, bank, device, pool=pool)["code"])
        meta = {"label": label, "run": name, "step": step, "twin": twin, "units": int(a["content_units"])}
        np.savez_compressed(out, **{k: v.astype(np.float32) for k, v in arrays.items()}, meta=json.dumps(meta))
        print("ENCODE", label, {k: v.shape for k, v in arrays.items()}, flush=True)
        del model, pool
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if checked:
        (HERE / "parity.json").write_text(json.dumps(checked, indent=1))


def charts():
    """Stage 97's 7-unit charts of C10, refitted by chart_check.py's own procedure on the parent's training codes and
    applied to visit 1 and every arm. Reproduction of the saved charts is reported, not ruled."""
    import chart_check
    import torch

    chart_check.UNITS = CHART_UNITS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    report = {}
    for label in [k for k in RUNS if family(k) == "c10"]:
        seed = label.split("_s")[1]
        out = CODES / f"k7_s{seed}.npz"
        parent = np.load(CODES / f"{label}.npz")
        parts = ["code_test", *[f"code_{arm}" for arm in ARMS]]
        sizes = [parent[k].shape[1] for k in parts]
        u_train, u_all, fit, held, shared = chart_check.shared_variates(
            parent["code_train"].astype(np.float64), np.concatenate([parent[k] for k in parts], 1).astype(np.float64),
            np.random.default_rng(0))
        fits = [chart_check.fit_chart(u_train, fit, held, r, device) for r in range(5)]
        losses = [loss for _, _, loss in fits]
        enc = fits[int(np.argmin(losses))][0]
        arrays = {"code_train": chart_check.encode(enc, u_train, device)}
        coded = chart_check.encode(enc, u_all, device)
        for key, piece in zip(parts, np.split(coded, np.cumsum(sizes)[:-1], axis=1)):
            arrays[key] = piece
        saved = np.load(CHARTS_SAVED / f"s97_c10_f97_s{seed}_u{CHART_UNITS}.npz")["code_test"]
        corr = [float(np.corrcoef(arrays["code_test"][v][:, j], saved[v][:, j])[0, 1])
                for v in range(2) for j in range(CHART_UNITS)]
        report[f"k7_s{seed}"] = {"parent": label, "kept": shared["kept"], "losses": losses, "min_corr_saved": min(corr),
                                 "reproduced": min(corr) >= 0.999}
        meta = {"label": f"k7_s{seed}", "parent": label, "units": CHART_UNITS, "twin": False,
                "reproduced": min(corr) >= 0.999}
        np.savez_compressed(out, **{k: v.astype(np.float32) for k, v in arrays.items()}, meta=json.dumps(meta))
        print("CHART", f"k7_s{seed}", "kept", shared["kept"], "min corr with saved", round(min(corr), 4), flush=True)
    (HERE / "charts.json").write_text(json.dumps(report, indent=1))


def code_files():
    return sorted(CODES.glob("*.npz"), key=lambda p: p.stem)


# --- readouts --------------------------------------------------------------------------------------------------------


def kernel_search():
    from nonlinear_complete import GRID
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV

    return GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3)


def r2_columns(target, predicted):
    """Per-column R2 = 1 - SSE / SST."""
    target, predicted = np.asarray(target, np.float64), np.asarray(predicted, np.float64)
    return 1 - ((target - predicted) ** 2).sum(0) / ((target - target.mean(0)) ** 2).sum(0)


def visit1_targets():
    """The test subjects' seven raw factors and their own parts (the SCM inverted, causal_bundle.own_noise)."""
    import causal_bundle

    zc = np.load(f"{MAIN}/test_zc.npy").astype(np.float64)
    return zc[:, COLUMNS], causal_bundle.own_noise(zc, MAIN, COLUMNS)


def labels():
    """Per code and view, stage 96's kernel readout of the own parts and of the raw values on visit-1 test codes:
    per-factor R2, stage 96's two measures, completeness and the silent losses. Written before any visit-2 read."""
    import own_directions as O
    from nonlinear_complete import HOLD, PAIR, spectrum
    from sklearn.model_selection import cross_val_predict

    raw, own = visit1_targets()
    report = {}
    for path in code_files():
        code = np.load(path)["code_test"].astype(np.float64)
        row = {}
        for v, view in enumerate(("T1", "FLAIR")):
            x = O.standardized(code[v])
            own_s, raw_s = O.standardized(own), O.standardized(raw)
            p_own = cross_val_predict(kernel_search(), x, own_s, cv=O.FOLDS)
            p_raw = cross_val_predict(kernel_search(), x, raw_s, cv=O.FOLDS)
            row[view] = {
                "own_r2": r2_columns(own_s, p_own).tolist(),
                "raw_r2": r2_columns(raw_s, p_raw).tolist(),
                "kernel": [float(spectrum(own_s, p_own)[-1]), float(spectrum(own_s[:, PAIR], p_own[:, PAIR])[-1])],
            }
        row["complete"] = all(min(row[v]["kernel"]) >= HOLD for v in ("T1", "FLAIR"))
        row["silent"] = [[view, NAMES[k]] for view in ("T1", "FLAIR") for k in CHILDREN
                         if row[view]["own_r2"][k] < OWN_LOST and row[view]["raw_r2"][k] >= RAW_READ]
        report[path.stem] = row
        print(f"{path.stem:14s} complete {row['complete']!s:5s} kernel T1 {row['T1']['kernel']} FLAIR "
              f"{row['FLAIR']['kernel']} silent {row['silent']}", flush=True)
    stage96 = stage96_check(report)
    out = {"codes": report, "stage96_check": stage96}
    (HERE / "labels.json").write_text(json.dumps(out, indent=1))
    flips = [k for k, v in stage96.items() if v["flip"]]
    if flips:
        raise SystemExit(f"stage 96's kernel verdict flips for {flips}: stop")


def stage96_check(report):
    """M8's two kernel measures against stage 96's record (causal/stage96/a.json, matched by run name)."""
    a = json.loads((D / "causal" / "stage96" / "a.json").read_text())
    by_run = {Path(row["path"]).stem: row for row in a.values()}
    out = {}
    for label, row in report.items():
        name = RUNS.get(label)
        if not trained(label) or name not in by_run:
            continue
        old = by_run[name]
        gap = max(abs(old[v]["kernel"][j] - row[v]["kernel"][j]) for v in ("T1", "FLAIR") for j in range(2))
        out[label] = {"max_gap": float(gap), "flip": bool(old["holds_kernel"]) != row["complete"]}
    return out


def change_r2(change, delta):
    """Squared Pearson correlation per column (subjects in rows)."""
    out = []
    for j in range(change.shape[1]):
        c = np.corrcoef(change[:, j], delta[:, j])[0, 1]
        out.append(float(c * c) if np.isfinite(c) else 0.0)
    return out


def ols_r2(y, x):
    x = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return float(1 - ((y - x @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def readout():
    """f_k fitted on training subjects, applied at both visits; every readout the rules and the description need."""
    import code_audit
    from sklearn.model_selection import cross_val_predict

    if not (HERE / "labels.json").exists():
        raise SystemExit("labels.json first: the labels are fixed before any visit-2 code is read")
    import own_directions as O

    train_raw = np.load(f"{MAIN}/train_zc.npy").astype(np.float64)[:, COLUMNS]
    mu, sd = train_raw.mean(0), train_raw.std(0)
    test_raw = np.load(f"{MAIN}/test_zc.npy").astype(np.float64)[:, COLUMNS]
    arm = {a: {"kept": np.load(BANKS / a / "kept.npy"), "zc": np.load(BANKS / a / "test_zc.npy")[:, COLUMNS],
               "delta": np.load(BANKS / a / "draws.npz")["delta"][:, COLUMNS],
               "eps": np.load(BANKS / a / "draws.npz")["eps"], "vox": np.load(BANKS / a / "test_vox.npy")}
           for a in ARMS}
    keep_all = arm["R"]["kept"] & arm["I"]["kept"] & arm["P"]["kept"]
    report = {}
    for path in code_files():
        d = {k: v for k, v in np.load(path).items() if k != "meta"}
        for a in ARMS:  # dropped subjects have empty images and NaN codes; they are excluded from every statistic
            dropped = ~arm[a]["kept"]
            d[f"code_{a}"] = d[f"code_{a}"].copy()
            d[f"code_{a}"][:, dropped] = d["code_test"][:, dropped]
        row = {"top1": {}, "views": {}}
        predictions = {}
        for v, view in enumerate(("T1", "FLAIR")):
            m, s = d["code_train"][v].mean(0), d["code_train"][v].std(0) + 1e-8
            search = kernel_search().fit((d["code_train"][v] - m) / s, (train_raw - mu) / sd)
            f = search.best_estimator_
            predictions[view] = {k: f.predict((d[k][v] - m) / s) for k in ("code_test", "code_R", "code_I", "code_P")}
            p = predictions[view]
            kI = arm["I"]["kept"]
            change_I = p["code_I"][kI] - p["code_test"][kI]
            delta_I = arm["I"]["delta"][kI] / sd
            kP = arm["P"]["kept"]
            change_P = p["code_P"][kP] - p["code_test"][kP]
            kR = arm["R"]["kept"]
            retest = (p["code_R"][kR] - p["code_test"][kR]).std(0) / p["code_test"].std(0)
            small = np.all(np.abs(arm["I"]["eps"][kI]) < 1, axis=1)
            direct = []
            both = np.concatenate([(d["code_test"][v] - m) / s, (d["code_I"][v] - m) / s], 1)[kI]
            pred_direct = cross_val_predict(kernel_search(), both, delta_I, cv=O.FOLDS)
            direct = r2_columns(delta_I, pred_direct).tolist()
            row["views"][view] = {
                "best_params": search.best_params_,
                "r2_change": change_r2(change_I, delta_I),
                "slope": [float(np.polyfit(delta_I[:, j], change_I[:, j], 1)[0]) for j in range(len(COLUMNS))],
                "false_change": [ols_r2(change_I[:, j], np.delete(delta_I, j, 1)) for j in range(len(COLUMNS))],
                "r2_change_small_eps": change_r2(change_I[small], delta_I[small]),
                "r2_change_large_eps": change_r2(change_I[~small], delta_I[~small]),
                "direct_kernel_r2": direct,
                "P_r2_own_delta": change_r2(change_P, arm["P"]["delta"][kP] / sd),
                "P_r2_total": change_r2(change_P, (arm["P"]["zc"][kP] - test_raw[kP]) / sd),
                "retest_sd_ratio": retest.tolist(),
                "visit1_r2_test": r2_columns((test_raw - mu) / sd, p["code_test"]).tolist(),
            }
        k = keep_all
        c = {key: d[key][:, k] for key in ("code_test", "code_R")}
        row["top1"] = {
            "same_visit": code_audit.set_top1(c["code_test"][0], c["code_test"][1]),
            "t1_rescan_vs_flair1": code_audit.set_top1(c["code_R"][0], c["code_test"][1]),
            "flair_rescan_vs_t11": code_audit.set_top1(c["code_R"][1], c["code_test"][0]),
            "t1_within_rescan": code_audit.set_top1(c["code_R"][0], c["code_test"][0]),
            "flair_within_rescan": code_audit.set_top1(c["code_R"][1], c["code_test"][1]),
        }
        kI = arm["I"]["kept"]
        cross = predictions["T1"]["code_I"][kI] - predictions["FLAIR"]["code_test"][kI]
        row["cross_view_r2_change"] = change_r2(cross, arm["I"]["delta"][kI] / sd)
        report[path.stem] = row
        print(f"{path.stem:14s} R2_change T1 " + " ".join(f"{x:.2f}" for x in row["views"]["T1"]["r2_change"])
              + " | FLAIR " + " ".join(f"{x:.2f}" for x in row["views"]["FLAIR"]["r2_change"]), flush=True)
    vox1 = np.load(f"{MAIN}/test_vox.npy").astype(np.float64)
    cap = float(np.load(f"{MAIN}/train_vox.npy").max())
    kI = arm["I"]["kept"]
    burden = COLUMNS.index(2)
    near = vox1 >= cap - 10
    image = {"cap": cap, "near_cap": int((near & kI).sum()),
             "burden_r2_vox_change": change_r2((arm["I"]["vox"][kI] - vox1[kI])[:, None],
                                               arm["I"]["delta"][kI][:, [burden]])[0],
             "burden_r2_vox_change_away_from_cap": change_r2((arm["I"]["vox"][kI & ~near] - vox1[kI & ~near])[:, None],
                                                             arm["I"]["delta"][kI & ~near][:, [burden]])[0]}
    (HERE / "readout.json").write_text(json.dumps({"codes": report, "image": image, "subjects": int(keep_all.sum())},
                                                  indent=1))


# --- rules -----------------------------------------------------------------------------------------------------------


def verdict(value, works, fails, higher=True):
    if higher:
        return "works" if value >= works else "fails" if value <= fails else "unresolved"
    return "works" if value <= works else "fails" if value >= fails else "unresolved"


def rule_l0(renders, top1):
    """(a) every replay matches, (b) at most 3% dropped per arm, (c) re-scan retrieval as at one visit."""
    a = all(r.get("replay_ok", r["subjects"]) == r["subjects"] for r in renders.values() if "replay_ok" in r)
    b = all(r["dropped_share"] <= DROP_MAX for r in renders.values())
    diffs = {"t1": [], "flair": []}
    for row in top1.values():
        diffs["t1"].append(row["t1_rescan_vs_flair1"] - row["same_visit"])
        diffs["flair"].append(row["flair_rescan_vs_t11"] - row["same_visit"])
    medians = {k: float(np.median(v)) for k, v in diffs.items()}
    far = sum(abs(x) > L0_FAR for v in diffs.values() for x in v)
    c = all(abs(m) <= L0_MEDIAN for m in medians.values()) and far <= L0_FAR_COUNT
    return {"a_replay": a, "b_dropped": b, "c_retrieval": c, "medians": medians, "far": far, "passes": a and b and c}


def rule_l1(labels_, changes):
    complete = [k for k, row in labels_.items() if row["complete"] and trained(k)]
    see = [k for k in complete if all(min(changes[k][v]) >= L1_LEVEL for v in ("T1", "FLAIR"))]
    share = len(see) / len(complete) if complete else float("nan")
    return {"complete": complete, "see_every_change": see, "share": share,
            "verdict": verdict(share, L1_WORKS, L1_FAILS) if complete else "unresolved (no complete code)"}


def rule_l2(labels_, changes):
    complete = [k for k, row in labels_.items() if row["complete"] and trained(k)]
    cases = []
    for label, row in labels_.items():
        if not trained(label):
            continue
        for view, name in row["silent"]:
            j = NAMES.index(name)
            reference = float(np.median([changes[k][view][j] for k in complete])) if complete else float("nan")
            value = changes[label][view][j]
            cases.append({"code": label, "view": view, "factor": name, "r2_change": value,
                          "complete_median": reference, "misses": bool(value <= L2_SHARE * reference)})
    share = float(np.mean([c["misses"] for c in cases])) if cases else float("nan")
    if len(cases) < L2_MIN or not complete:
        outcome = f"unresolved ({len(cases)} silent losses, {len(complete)} complete codes; described)"
    else:
        outcome = "works" if share >= L2_WORKS else "fails" if share < L2_FAILS else "unresolved"
    return {"cases": cases, "share_missing": share, "verdict": outcome}


def spearman(x, y):
    from scipy.stats import spearmanr

    return float(spearmanr(x, y).correlation)


def rule_l3(labels_, changes, draws=L3_DRAWS, seed=0):
    codes = sorted(k for k in labels_ if trained(k))

    def points(chosen):
        c, o, r = [], [], []
        for label in chosen:
            for view in ("T1", "FLAIR"):
                for j in CHILDREN:
                    c.append(changes[label][view][j])
                    o.append(labels_[label][view]["own_r2"][j])
                    r.append(labels_[label][view]["raw_r2"][j])
        return c, o, r

    c, o, r = points(codes)
    gap = spearman(c, o) - spearman(c, r)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        cb, ob, rb = points([codes[i] for i in rng.integers(0, len(codes), len(codes))])
        boot.append(spearman(cb, ob) - spearman(cb, rb))
    low, high = (float(x) for x in np.nanpercentile(boot, [2.5, 97.5]))
    outcome = "works" if gap >= L3_GAP and low > 0 else "fails" if gap <= 0 else "unresolved"
    return {"rho_own": spearman(c, o), "rho_raw": spearman(c, r), "gap": gap, "interval": [low, high],
            "verdict": outcome}


def summary():
    labels_ = json.loads((HERE / "labels.json").read_text())["codes"]
    read = json.loads((HERE / "readout.json").read_text())
    renders = {a: json.loads((BANKS / a / "render.json").read_text()) for a in ARMS}
    changes = {k: {v: row["views"][v]["r2_change"] for v in ("T1", "FLAIR")} for k, row in read["codes"].items()}
    top1 = {k: row["top1"] for k, row in read["codes"].items() if trained(k)}
    lines = ["Stage 162 summary (rules in HANDOFF section 6)", ""]
    l0 = rule_l0(renders, top1)
    dropped = ", ".join(f"{a} {renders[a]['dropped']}" for a in ARMS)
    lines.append(f"L0 gate: replay {l0['a_replay']}, dropped {l0['b_dropped']} ({dropped}), "
                 f"retrieval {l0['c_retrieval']} (median differences {l0['medians']}, beyond .05: {l0['far']})"
                 f" -> {'passes' if l0['passes'] else 'FAILS: stop'}")
    result = {"L0": l0}
    if l0["passes"]:
        result["L1"], result["L2"], result["L3"] = (rule_l1(labels_, changes), rule_l2(labels_, changes),
                                                    rule_l3(labels_, changes))
        l1, l2, l3 = result["L1"], result["L2"], result["L3"]
        lines.append(f"L1: {len(l1['see_every_change'])} of {len(l1['complete'])} complete codes see every change"
                     f" (>= {L1_LEVEL}) -> {l1['verdict']}")
        lines.append(f"L2: {sum(c['misses'] for c in l2['cases'])} of {len(l2['cases'])} silent losses miss the change"
                     f" -> {l2['verdict']}")
        for c in l2["cases"]:
            lines.append(f"    {c['code']:12s} {c['view']:5s} {c['factor']:9s} R2_change {c['r2_change']:.2f}"
                         f" (complete median {c['complete_median']:.2f}) {'misses' if c['misses'] else 'sees'}")
        lines.append(f"L3: rho_own {l3['rho_own']:.2f}, rho_raw {l3['rho_raw']:.2f}, gap {l3['gap']:.2f} "
                     f"[{l3['interval'][0]:.2f}, {l3['interval'][1]:.2f}] -> {l3['verdict']}")
        lines += ["", "Described: R2_change per code (T1 | FLAIR), factors " + " ".join(n[:4] for n in NAMES)]
        for label in sorted(changes):
            tag = "complete" if labels_[label]["complete"] else "-"
            lines.append(f"  {label:14s} {tag:8s} " + " ".join(f"{x:.2f}" for x in changes[label]["T1"]) + " | "
                         + " ".join(f"{x:.2f}" for x in changes[label]["FLAIR"]))
        lines.append(f"  image: {json.dumps(read['image'])}")
    (HERE / "summary.txt").write_text("\n".join(lines) + "\n")
    (HERE / "summary.json").write_text(json.dumps(result, indent=1))
    print("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("render")
    r.add_argument("arm", choices=ARMS)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--out", default=None)
    e = sub.add_parser("encode")
    e.add_argument("--only", nargs="*", default=None)
    for name in ("charts", "labels", "readout", "summary"):
        sub.add_parser(name)
    a = p.parse_args(argv)
    if a.command == "render":
        return render(a.arm, a.workers, a.limit, a.out)
    if a.command == "encode":
        return encode(a.only)
    return {"charts": charts, "labels": labels, "readout": readout, "summary": summary}[a.command]()


if __name__ == "__main__":
    main()
