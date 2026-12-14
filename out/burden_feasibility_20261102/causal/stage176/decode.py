"""Stage 176 (rules in causal/stage176/NOTES.md, written 10 Dec about 18:15, before this ran on ADNI): decoders from
frozen 2 mm codes, and decoded maps of a change in each causal-graph variable.

    python decode.py train BANK CODES OUT --seed S [--device cuda]
        One decoder per view from CODES' frozen codes (code_{split}: (2, n, units), ids_{split}) to the bank's scans:
        stage 157's decoder half and training. Writes OUT/decoder.pt and OUT/training.json.
    python decode.py maps SCORE_JSON MAPS_NPZ --bank BANK --rep LABEL CODES DECODER_DIR ... \
            [--own LABEL CODES MODELS_PT ...] --scans --manifest --demographics --apoe --plasma --mmse
        Labels are ARM_sSEED (arm C or A). --own decodes with an autoencoder's own decoder (described only).

Only aggregates are written: numbers, and maps averaged over at least --min-subjects subjects.
"""

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
VIEWS = ("t1", "flair")
UNITS = 20
STEP = 0.25  # central differences for the mean Jacobian, in SDs of each standardized unit
MASK_SHARE = 0.9  # brain voxels: non-zero in at least this share of the training scans
HALVINGS, PERMUTATIONS, FOLDS = 20, 200, 10
MIN_SUBJECTS = 400
SEED = 176
COVARIATES = ("age", "male", "education", "apoe4")
# name, column, adjustment set, change (a number, or "sd" for +1 SD of the variable over its subjects), role
VARIABLES = (
    ("age", "age", ("male", "apoe4"), 5.0, "parent"),
    ("sex", "male", ("age", "apoe4"), 1.0, "parent"),
    ("mmse", "mmse", COVARIATES, -3.0, "child"),
    ("nfl", "nfl", COVARIATES, "sd", "child"),
    ("ptau217", "ptau217", COVARIATES, "sd", "not adjacent"),
)
RULE_V = ("sex", "mmse", "nfl")
RULE_D = ("age", "sex", "mmse", "nfl")
GAP, LEVEL = 0.05, 0.03
ID_PATTERN = r"[0-9]{3}_S_[0-9]{3,5}"


# ---------------------------------------------------------------- the decoder (stage 157's decoder half)

def _ae_module():
    import train_ae
    return train_ae


def autoencoder(edge, units=UNITS):
    """Stage 157's Autoencoder at this edge and width (its module globals set first, as its main() does)."""
    T = _ae_module()
    T.UNITS, T.EDGE, T.CELLS = units, edge, edge // 16
    return T.Autoencoder()


def decoder(edge, units=UNITS):
    return autoencoder(edge, units).decoder


def weighted_error(pred, x):
    """Stage 157's loss on a prediction: foreground-weighted squared error averaged within each subject."""
    weight = (x != 0).to(x.dtype) + 0.1
    return (((pred - x).square() * weight).flatten(1).sum(1) / weight.flatten(1).sum(1)).mean()


def load_codes(path):
    c = np.load(path, allow_pickle=False)
    codes = {s: np.asarray(c[f"code_{s}"], dtype=np.float32) for s in SPLITS}
    ids = {s: np.asarray(c[f"ids_{s}"]).astype(str) for s in SPLITS}
    for s in SPLITS:
        if codes[s].ndim != 3 or codes[s].shape[0] != 2 or codes[s].shape[1] != len(ids[s]):
            raise SystemExit(f"{path}: code_{s} is {codes[s].shape} for {len(ids[s])} IDs")
    return codes, ids


def check_ids(bank, ids, path):
    for s in SPLITS:
        bank_ids = np.load(Path(bank) / f"{s}_ids.npy", allow_pickle=True).astype(str)
        if not np.array_equal(bank_ids, ids[s]):
            raise SystemExit(f"{path}: its {s} rows are not the bank's subjects in the bank's order")


def standardizer(train_codes):
    mean = train_codes.mean(0)
    sd = train_codes.std(0)
    return mean.astype(np.float32), np.where(sd > 1e-8, sd, 1.0).astype(np.float32)


def fit_decoder(codes, volumes, edge, seed, max_epochs, patience, device):
    """codes: split -> (n, units) standardized float32; volumes: split -> (n, 1, edge, edge, edge) float16 tensors.
    Stage 157's fit() with the code fixed: AdamW 1e-3, batch 32, the lowest validation loss kept, patience."""
    import torch

    torch.manual_seed(seed)
    net = decoder(edge, codes["train"].shape[1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
    z = {s: torch.tensor(codes[s]) for s in codes}
    train_x, train_z = volumes["train"].to(device), z["train"].to(device)
    order = torch.Generator().manual_seed(seed)

    def validation():
        net.eval()
        total = 0.0
        with torch.no_grad():
            for x, c in zip(volumes["val"].split(32), z["val"].split(32)):
                total += len(x) * weighted_error(net(c.to(device)), x.to(device).float()).item()
        return total / len(volumes["val"])

    best, best_epoch, weights, curve, stopped = float("inf"), 0, None, [], "cap"
    for epoch in range(1, max_epochs + 1):
        net.train()
        for index in torch.randperm(len(train_x), generator=order).split(32):
            index = index.to(train_x.device)
            optimizer.zero_grad(set_to_none=True)
            weighted_error(net(train_z[index]), train_x[index].float()).backward()
            optimizer.step()
        val = validation()
        curve.append(round(val, 6))
        if val < best:
            best, best_epoch, weights = val, epoch, copy.deepcopy(net.state_dict())
        elif epoch - best_epoch >= patience:
            stopped = "patience"
            break
    if weights is None or not math.isfinite(best):
        raise ValueError("no finite validation loss")
    metrics = {"epoch": best_epoch, "validation_loss": best, "epochs_run": len(curve), "stopped": stopped,
               "curve": curve}
    return weights, metrics


def train(bank, codes_path, out, seed, max_epochs, patience, device):
    import torch

    T = _ae_module()
    bank, out = Path(bank), Path(out)
    codes, ids = load_codes(codes_path)
    check_ids(bank, ids, codes_path)
    edge = int(np.load(bank / "train_t1.npy", mmap_mode="r").shape[1])
    T.EDGE = edge
    saved, metrics = {"edge": edge, "codes": str(codes_path), "views": {}}, {}
    for vi, view in enumerate(VIEWS):
        mean, sd = standardizer(codes["train"][vi])
        standardized = {s: (codes[s][vi] - mean) / sd for s in ("train", "val")}
        volumes = {s: T.images(bank / f"{s}_{view}.npy") for s in ("train", "val")}
        weights, metrics[view] = fit_decoder(standardized, volumes, edge, seed, max_epochs, patience, device)
        saved["views"][view] = {"state": weights, "mean": mean, "sd": sd}
        print(view, {k: v for k, v in metrics[view].items() if k != "curve"}, flush=True)
        del volumes
    out.mkdir(parents=True, exist_ok=True)
    torch.save(saved, out / "decoder.pt")
    gpu = torch.cuda.get_device_name(0) if str(device).startswith("cuda") else str(device)
    (out / "training.json").write_text(json.dumps(
        {"seed": seed, "edge": edge, "max_epochs": max_epochs, "patience": patience, "gpu": gpu, "views": metrics},
        indent=2) + "\n")


class Decode:
    """z (standardized, (n, units)) -> decoded scans, (n, edge^3) float32 on the device."""

    def __init__(self, net, mean, sd, device):
        import torch

        self.torch = torch
        self.net = net.to(device).eval()
        self.mean = torch.tensor(mean, device=device)
        self.sd = torch.tensor(sd, device=device)
        self.device = device

    def __call__(self, z):
        with self.torch.no_grad():
            z = self.torch.as_tensor(z, dtype=self.torch.float32, device=self.device)
            return self.net(z * self.sd + self.mean).flatten(1)


def refit_decoder(path, view, device):
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=False)
    v = saved["views"][view]
    net = decoder(saved["edge"], len(v["mean"]))
    net.load_state_dict(v["state"])
    # the refit decoder takes standardized codes: give it an identity standardizer
    return Decode(net, np.zeros_like(v["mean"]), np.ones_like(v["sd"]), device), v["mean"], v["sd"]


def own_decoder(models_pt, view, edge, train_codes, device):
    import torch

    weights = torch.load(models_pt, map_location="cpu", weights_only=False)[view]
    model = autoencoder(edge, train_codes.shape[1])
    model.load_state_dict(weights)
    mean, sd = standardizer(train_codes)
    return Decode(model.decoder, mean, sd, device), mean, sd


def mean_jacobian(dec, z, step=STEP, batch=32):
    """The decoder's Jacobian at each row of z, averaged over the rows, by central differences: (edge^3, units)."""
    units = z.shape[1]
    total = None
    for start in range(0, len(z), batch):
        rows = np.asarray(z[start:start + batch], dtype=np.float32)
        for k in range(units):
            shift = np.zeros(units, dtype=np.float32)
            shift[k] = step
            diff = (dec(rows + shift) - dec(rows - shift)).double().sum(0) / (2 * step)
            if total is None:
                total = dec.torch.zeros((diff.shape[0], units), dtype=dec.torch.float64, device=diff.device)
            total[:, k] += diff
    return (total / len(z)).cpu().numpy()


def mean_decoded(dec, z, shift=None, batch=32):
    """The mean over rows of D(z + shift) (shift None: D(z)), (edge^3,) float64."""
    total = None
    shift = np.zeros(z.shape[1], dtype=np.float32) if shift is None else np.asarray(shift, dtype=np.float32)
    for start in range(0, len(z), batch):
        out = dec(np.asarray(z[start:start + batch], dtype=np.float32) + shift).double().sum(0)
        total = out if total is None else total + out
    return (total / len(z)).cpu().numpy()


# ---------------------------------------------------------------- statistics (numpy only)

def design(w):
    return np.column_stack([np.ones(len(w)), w]) if w.size else np.ones((len(w), 1))


def residualize(y, w):
    """y minus its least-squares fit on [1, w], column by column."""
    d = design(w)
    beta, *_ = np.linalg.lstsq(d, y, rcond=None)
    return y - d @ beta


def slopes(y, w, v):
    """Each column of y regressed on each column of v (residuals of the variable on w, as given), y residualized on
    [1, w]: (y_res^T v) / (v_res^T v_res) with v_res the first column. Computed without forming y_res:
    y_res^T v = y^T v - B^T (D^T v), B the fit of y on D = [1, w]."""
    d = design(w)
    gram = d.T @ d
    b = np.linalg.solve(gram, d.T @ y)
    cross = y.T @ v - b.T @ (d.T @ v)
    return cross / float(v[:, 0] @ v[:, 0])


def centred(m):
    return m - m.mean(0, keepdims=True)


def column_corr(a, b):
    a, b = centred(a), centred(b)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def halvings(n, rng, count=HALVINGS, permutations=PERMUTATIONS):
    """count random halvings of n rows; for each half the identity and `permutations` random orders."""
    out = []
    for _ in range(count):
        order = rng.permutation(n)
        halves = (np.sort(order[: n // 2]), np.sort(order[n // 2:]))
        perms = [np.vstack([np.arange(len(h))] + [rng.permutation(len(h)) for _ in range(permutations)])
                 for h in halves]
        out.append((halves, perms))
    return out


def half_terms(x, w, rows, perm):
    """The variable's residual on [1, w] within these rows, as (rows, 1 + permutations) columns, permuted."""
    xr = residualize(x[rows], w[rows])
    return xr[perm].T  # (len(rows), 1 + permutations)


def cross_half(code_jac, images, x, w, delta, plan):
    """Cross-half agreement for one variable and view.

    code_jac: label -> (J (p, units) over brain voxels, z (n, units) standardized); images: (n, p) brain voxels.
    Returns per label the observed halving r's and the permutation medians, and the ceiling's."""
    r = {label: [] for label in code_jac}
    ceiling = []
    centred_jac = {label: centred(jac) for label, (jac, _) in code_jac.items()}
    grams = {label: jc.T @ jc for label, jc in centred_jac.items()}
    for (halves, perms) in plan:
        vox, dec_terms = [], []
        for rows, perm in zip(halves, perms):
            v = half_terms(x, w, rows, perm)
            vox.append(delta * slopes(images[rows], w[rows], v))  # (p, 1 + P)
            dec_terms.append({label: delta * slopes(z[rows], w[rows], v) for label, (_, z) in code_jac.items()})
        ceiling.append(column_corr(vox[0], vox[1]))
        vox = [centred(m) for m in vox]
        norms = [(m * m).sum(0) for m in vox]
        for label in code_jac:
            jc, gram = centred_jac[label], grams[label]
            both = []
            for a, b in ((0, 1), (1, 0)):
                d = dec_terms[a][label]  # (units, 1 + P)
                num = (d * (jc.T @ vox[b])).sum(0)
                den = np.sqrt(np.einsum("up,uv,vp->p", d, gram, d) * norms[b])
                both.append(num / den)
            r[label].append(0.5 * (both[0] + both[1]))
    summary = {}
    for label, rows in r.items():
        rows = np.array(rows)  # (halvings, 1 + P)
        medians = np.median(rows, axis=0)
        summary[label] = observed_vs_null(medians, rows[:, 0])
    c = np.median(np.array(ceiling), axis=0)
    return summary, observed_vs_null(c, np.array(ceiling)[:, 0])


def observed_vs_null(medians, observed_halvings):
    observed, null = float(medians[0]), medians[1:]
    q95 = float(np.quantile(null, 0.95))
    return {"r": observed, "null_median": float(np.median(null)), "null_q95": q95,
            "p": float((1 + (null >= observed).sum()) / (1 + len(null))), "above": bool(observed > q95),
            "halvings": [round(float(v), 4) for v in observed_halvings]}


def partial_r2(z, x, w, rng, folds=FOLDS, permutations=PERMUTATIONS):
    """x's residual on [1, w] predicted from z's residuals by least squares, out of fold; with a permutation null."""
    xr = residualize(x[:, None], w)[:, 0]
    zr = residualize(z, w)
    fold = rng.permutation(len(xr)) % folds

    def r2(target):
        pred = np.empty_like(target)
        for f in range(folds):
            test = fold == f
            beta, *_ = np.linalg.lstsq(design(zr[~test]), target[~test], rcond=None)
            pred[test] = design(zr[test]) @ beta
        return 1 - ((target - pred) ** 2).sum() / ((target - target.mean()) ** 2).sum()

    observed = r2(xr)
    null = np.array([r2(xr[rng.permutation(len(xr))]) for _ in range(permutations)])
    return {"r2": float(observed), "null_q95": float(np.quantile(null, 0.95)),
            "p": float((1 + (null >= observed).sum()) / (1 + permutations))}


def null_sd_map(jac, z, x, w, delta, rng, permutations=PERMUTATIONS):
    """Per-voxel SD of the linear decoded map over permutations of x's residual, and the full-sample delta."""
    xr = residualize(x[:, None], w)
    cols = np.hstack([xr] + [xr[rng.permutation(len(xr))] for _ in range(permutations)])
    d = delta * slopes(z, w, cols)  # (units, 1 + P)
    return d[:, 0], np.sqrt(((jac @ centred(d[:, 1:].T).T) ** 2).mean(1))


def voxel_maps(images, x, w, delta, rng, permutations=PERMUTATIONS):
    xr = residualize(x[:, None], w)
    cols = np.hstack([xr] + [xr[rng.permutation(len(xr))] for _ in range(permutations)])
    m = delta * slopes(images, w, cols)  # (p, 1 + P)
    return m[:, 0], m[:, 1:].std(1)


# ---------------------------------------------------------------- the rules

def arm_labels(labels, arm):
    """An arm's refit-decoder labels (the own decoders' labels end in _own and are described only)."""
    return sorted(label for label in labels if label.split("_s")[0] == arm and not label.endswith("_own"))


def rules(score):
    cells, out = score["cells"], {}
    labels = sorted({label for x in cells.values() for label in x})
    passed = {}
    for arm in ("C", "A"):
        mine = arm_labels(labels, arm)
        if len(mine) != 3:
            out[f"G_{arm}"] = f"not read ({len(mine)} of 3 seeds)"
            passed[arm] = False
            continue
        finite = all(math.isfinite(score["decoders"][label][view]["validation_loss"]) for label in mine for view in VIEWS)
        above = sum(cells["age"][label][view]["above"] for label in mine for view in VIEWS)
        passed[arm] = finite and above == 6
        out[f"G_{arm}"] = f"{'passes' if passed[arm] else 'fails'} (age above noise in {above} of 6; finite {finite})"
        for x in RULE_V:
            if not passed[arm] or x not in cells:
                continue
            k = sum(cells[x][label][view]["above"] for label in mine for view in VIEWS)
            verdict = "shown" if k >= 5 else "not shown" if k <= 1 else "unresolved"
            out[f"V_{arm}_{x}"] = f"{verdict} ({k} of 6 above noise)"
    if passed.get("C") and passed.get("A"):
        for x in RULE_D:
            if x not in cells:
                continue
            per_view = {}
            for view in VIEWS:
                c = [cells[x][label][view]["r"] for label in arm_labels(labels, "C")]
                a = [cells[x][label][view]["r"] for label in arm_labels(labels, "A")]
                per_view[view] = (float(np.median(c) - np.median(a)), min(c) > max(a), max(c) < min(a))
            diffs = [d for d, _, _ in per_view.values()]
            if all(d >= GAP and c_apart for d, c_apart, _ in per_view.values()):
                verdict = "C shows more"
            elif all(-d >= GAP and a_apart for d, _, a_apart in per_view.values()):
                verdict = "A shows more"
            elif all(abs(d) < LEVEL for d in diffs):
                verdict = "level"
            else:
                verdict = "unresolved"
            out[f"D_{x}"] = f"{verdict} (median C - A: {' / '.join(f'{d:+.3f}' for d in diffs)})"
    return out


# ---------------------------------------------------------------- the maps step

def label_table(scans, manifest, demographics, apoe, plasma, mmse):
    """subject -> {column: value} for stage 115's main subjects (NaN where missing), and subject -> split."""
    import adni_confounding as K
    import biomarker_graph as B

    main = B.main_subjects(scans, manifest)
    t1 = {s: d for s, (d, _) in main.items()}
    cov = K.covariates_tables(demographics, apoe, scans)
    pl = B.nearest(plasma, t1, B._date("EXAMDATE"), B._plasma_values)
    mm = B.nearest(mmse, t1, B._date("VISDATE", "USERDATE"), B._mmse_value)
    table = {}
    for s in main:
        row = dict.fromkeys(COVARIATES + ("mmse", "nfl", "ptau217"), float("nan"))
        if s in cov:
            row.update(zip(COVARIATES, map(float, cov[s])))
        if s in mm:
            row["mmse"] = float(mm[s][0])
        if s in pl:
            row["ptau217"], row["nfl"] = float(pl[s][0]), float(pl[s][2])
        table[s] = row
    counts = {"main": len(main), "with covariates": len(cov.keys() & main.keys()), "with mmse": len(mm),
              "with plasma": len(pl)}
    return table, {s: split for s, (_, split) in main.items()}, counts


def bank_rows(bank, splits_of):
    """(subject, split, row) for each main subject, in the bank's order."""
    rows = []
    for split in SPLITS:
        ids = np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        for i, s in enumerate(ids):
            if s in splits_of:
                if splits_of[s] != split:
                    raise SystemExit(f"a main subject sits in {split} in the bank and {splits_of[s]} in the manifest")
                rows.append((s, split, i))
    return rows


def brain_mask(bank, view):
    scans = np.load(Path(bank) / f"train_{view}.npy", mmap_mode="r")
    count = np.zeros(scans.shape[1:], dtype=np.int32)
    for start in range(0, len(scans), 32):
        count += (np.asarray(scans[start:start + 32]) != 0).sum(0)
    return count >= MASK_SHARE * len(scans)


def load_images(bank, view, rows, mask):
    arrays = {s: np.load(Path(bank) / f"{s}_{view}.npy", mmap_mode="r") for s in SPLITS}
    out = np.empty((len(rows), int(mask.sum())), dtype=np.float32)
    for i, (_, split, r) in enumerate(rows):
        out[i] = np.asarray(arrays[split][r], dtype=np.float32)[mask]
    return out


def codes_for_rows(codes, ids, rows, view_index):
    where = {s: {subject: i for i, subject in enumerate(ids[s])} for s in SPLITS}
    return np.stack([codes[split][view_index][where[split][subject]] for subject, split, _ in rows])


def variable_rows(table, rows, column, adjust):
    keep, x, w = [], [], []
    for i, (subject, _, _) in enumerate(rows):
        values = table[subject]
        if all(math.isfinite(values[c]) for c in (column,) + tuple(adjust)):
            keep.append(i)
            x.append(values[column])
            w.append([values[c] for c in adjust])
    return np.array(keep, dtype=int), np.array(x, dtype=np.float64), np.array(w, dtype=np.float64).reshape(len(x), -1)


def to_volume(values, mask):
    out = np.zeros(mask.shape, dtype=np.float32)
    out[mask] = values
    return out.astype(np.float16)


def maps(args):
    import torch

    device = args.device
    bank = Path(args.bank)
    edge = int(np.load(bank / "train_t1.npy", mmap_mode="r").shape[1])
    table, splits_of, counts = label_table(args.scans, args.manifest, args.demographics, args.apoe, args.plasma,
                                           args.mmse)
    rows = bank_rows(bank, splits_of)
    counts["main in the bank"] = len(rows)
    reps = {label: ("refit", codes, path) for label, codes, path in args.rep}
    reps.update({label + "_own": ("own", codes, path) for label, codes, path in args.own or []})
    loaded = {}
    for label, (_, codes_path, _) in reps.items():
        codes, ids = load_codes(codes_path)
        check_ids(bank, ids, codes_path)
        loaded[label] = (codes, ids)
    plans, variables = {}, {}
    for index, (name, column, adjust, change, role) in enumerate(VARIABLES):
        keep, x, w = variable_rows(table, rows, column, adjust)
        if len(keep) < args.min_subjects:
            print(f"{name}: {len(keep)} subjects, fewer than {args.min_subjects}: not read", flush=True)
            continue
        delta = float(x.std()) if change == "sd" else float(change)
        variables[name] = {"keep": keep, "x": x, "w": w, "delta": delta}
        plans[name] = halvings(len(keep), np.random.default_rng(SEED + index), args.halvings, args.permutations)
    score = {"counts": counts, "variables": {}, "decoders": {}, "cells": {n: {} for n in variables}, "ceiling": {},
             "seed_agreement": {}, "own_vs_refit": {}, "linearization": {}}
    for (name, column, adjust, change, role) in VARIABLES:
        if name in variables:
            v = variables[name]
            score["variables"][name] = {"n": len(v["keep"]), "column": column, "adjust": list(adjust),
                                        "change": v["delta"], "change_rule": change, "role": role}
    for label, (kind, _, path) in reps.items():
        if kind == "refit":
            training = json.loads((Path(path) / "training.json").read_text())
            score["decoders"][label] = {view: {k: m[k] for k in ("epoch", "validation_loss", "epochs_run", "stopped")}
                                        for view, m in training["views"].items()}
            score["decoders"][label]["gpu"] = training.get("gpu")
    out_maps = {}
    for vi, view in enumerate(VIEWS):
        mask = brain_mask(bank, view)
        out_maps[f"mask_{view}"] = mask.astype(np.float16)
        flat = mask.reshape(-1)
        images = load_images(bank, view, rows, mask)
        print(f"{view}: {len(rows)} subjects, {images.shape[1]} brain voxels", flush=True)
        code_jac, decoders, exact = {}, {}, {}
        for label, (kind, _, path) in reps.items():
            codes, ids = loaded[label]
            if kind == "refit":
                dec, mean, sd = refit_decoder(Path(path) / "decoder.pt", view, device)
            else:
                dec, mean, sd = own_decoder(path, view, edge, codes["train"][vi], device)
            z = (codes_for_rows(codes, ids, rows, vi) - mean) / sd
            jac = mean_jacobian(dec, z)
            code_jac[label] = (jac[flat], z)
            decoders[label] = dec
            if label.endswith("_s42") and kind == "refit":
                out_maps[f"ref_{label.split('_s')[0]}_{view}"] = mean_decoded(dec, z).reshape(mask.shape).astype(
                    np.float16)
            print(f"  {label}: mean Jacobian done", flush=True)
        for name, v in variables.items():
            keep, x, w, delta = v["keep"], v["x"], v["w"], v["delta"]
            refit = {label: cj for label, cj in code_jac.items() if reps[label][0] == "refit"}
            sub = {label: (jac, z[keep]) for label, (jac, z) in code_jac.items()}
            summary, ceiling = cross_half(sub, images[keep], x, w, delta, plans[name])
            score["ceiling"].setdefault(name, {})[view] = ceiling
            vox, vox_sd = voxel_maps(images[keep], x, w, delta, np.random.default_rng(SEED))
            out_maps[f"vox_{name}_{view}"] = to_volume(vox, mask)
            out_maps[f"voxsd_{name}_{view}"] = to_volume(vox_sd, mask)
            full = {}
            for label, (jac, z) in code_jac.items():
                cell = summary[label]
                cell["partial"] = partial_r2(z[keep], x, w, np.random.default_rng(SEED))
                d, sd_map = null_sd_map(jac, z[keep], x, w, delta, np.random.default_rng(SEED))
                lin = jac @ d
                ex = mean_decoded(decoders[label], z[keep], d) - mean_decoded(decoders[label], z[keep])
                cell["linearization"] = float(column_corr(lin[:, None], ex[flat][:, None])[0])
                cell["delta_norm"] = float(np.linalg.norm(d))
                cell["full_r"] = float(column_corr(lin[:, None], vox[:, None])[0])
                full[label] = lin
                score["cells"][name].setdefault(label, {})[view] = cell
                if label.endswith("_s42") and reps[label][0] == "refit":
                    arm = label.split("_s")[0]
                    out_maps[f"dec_{arm}_{name}_{view}"] = ex.reshape(mask.shape).astype(np.float16)
                    out_maps[f"decsd_{arm}_{name}_{view}"] = to_volume(sd_map, mask)
                print(f"  {name} {label}: r {cell['r']:+.3f} (null 95% {cell['null_q95']:+.3f}), partial R2 "
                      f"{cell['partial']['r2']:.3f}, linearization {cell['linearization']:.3f}", flush=True)
            for arm in ("C", "A"):
                mine = arm_labels(refit, arm)
                pairs = [float(column_corr(full[a][:, None], full[b][:, None])[0])
                         for i, a in enumerate(mine) for b in mine[i + 1:]]
                score["seed_agreement"].setdefault(name, {}).setdefault(arm, {})[view] = pairs
            for label in full:
                if label.endswith("_own"):
                    base = label[: -len("_own")]
                    if base in full:
                        score["own_vs_refit"].setdefault(name, {}).setdefault(base, {})[view] = float(
                            column_corr(full[label][:, None], full[base][:, None])[0])
        del images, code_jac, decoders
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    score["rules"] = rules(score)
    Path(args.score).write_text(json.dumps(score, indent=1) + "\n")
    np.savez_compressed(args.maps, **out_maps)
    for key, value in score["rules"].items():
        print(key, value, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("bank")
    t.add_argument("codes")
    t.add_argument("out")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--max-epochs", type=int, default=1000)
    t.add_argument("--patience", type=int, default=50)
    t.add_argument("--device", default=None)
    m = sub.add_parser("maps")
    m.add_argument("score")
    m.add_argument("maps")
    m.add_argument("--bank", required=True)
    m.add_argument("--rep", nargs=3, action="append", required=True, metavar=("LABEL", "CODES", "DECODER_DIR"))
    m.add_argument("--own", nargs=3, action="append", metavar=("LABEL", "CODES", "MODELS_PT"))
    for table in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        m.add_argument(f"--{table}", required=True)
    m.add_argument("--halvings", type=int, default=HALVINGS)
    m.add_argument("--permutations", type=int, default=PERMUTATIONS)
    m.add_argument("--min-subjects", type=int, default=MIN_SUBJECTS)
    m.add_argument("--device", default=None)
    args = p.parse_args(argv)
    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.command == "train":
        train(args.bank, args.codes, args.out, args.seed, args.max_epochs, args.patience, args.device)
    else:
        for label, *_ in args.rep + (args.own or []):
            if label.split("_s")[0] not in ("C", "A") or not label.split("_s")[-1].isdigit():
                p.error(f"labels are C_sSEED or A_sSEED: {label}")
        maps(args)


if __name__ == "__main__":
    sys.exit(main())
