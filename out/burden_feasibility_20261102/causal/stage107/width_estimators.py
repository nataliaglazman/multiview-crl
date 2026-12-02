"""Stage 107 (no training of encoders; rules in HANDOFF.md section 6, written 2 Dec 2026 about 09:15, before any of its
results): a width estimate that does not follow the code's width.

    python width_estimators.py bank OUT.json LABEL=POOL_EXPORT... [--device cuda] [--full]
    python width_estimators.py read OUT.json

A pool export (causal/pool/RUN.npz) holds code_train (2, 2000, d), code_test (2, 1000, d) and zc_test (1000, 9).
ADNI's sizes are matched: fitting uses 1,016 random training subjects and reading 396 random test subjects (seed 0);
an estimator that needs no fitting uses both sets together. --full adds the whole sets (2,000 / 1,000), described.
Each view's code is standardized on the fitting subjects; m is the two views' mean per subject, e half their difference.

E1, cross-view bottleneck: for k = 1 .. K (K = min(width, 24)) an MLP squeezes one view's code into k numbers and a
    second MLP predicts the other view's code from them (two hidden layers of 64, SiLU; full-batch Adam on the fitting
    subjects; both directions; two restarts, the lower training loss kept). Every k, direction and restart is one group
    of a single batched model whose bottleneck units beyond k are masked to zero. A reading subject's error is its
    squared error summed over units, averaged over the two directions. The reading is the smallest k whose mean error
    exceeds the best k's by no more than 1.96 paired-bootstrap standard errors (1,000 draws over reading subjects).
E2, local cross-view PCA: for each subject, its nearest 5% of subjects in m; D = local covariance of m minus local
    covariance of e. The local dimension counts D's eigenvalues larger than the size of its most negative one (noise can
    push D negative, shared variation cannot). The reading is the median local dimension; 2.5%, 10% and 20% described.
E3, intrinsic-dimension baselines on m: TwoNN (maximum likelihood) and Levina-Bickel (10-20 neighbours,
    MacKay-Ghahramani average).
P0, the premise check (main bank, 16-32 units, described): on the 1,000 test subjects, 5-fold kernel ridge (stage 96's
    grid) predicts each view's code from (a) the 7 true factors and (b) the other view's code; and the codes' reading
    of the two latents the renderer does not use (zc columns 3 and 4).
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

K_MAX, HIDDEN, STEPS, LR, RESTARTS = 24, 64, 6000, 3e-3, 2
VAL_FRACTION, EVAL_EVERY = 0.2, 100  # early stopping: each model is kept at its best step on held-back fitting rows
BOOT, Z_SE = 1000, 1.96
N_FIT, N_READ = 1016, 396  # ADNI's same-visit fitting and reading subjects (stage 106)
FRACTIONS = (0.025, 0.05, 0.10, 0.20)
MAIN_FRACTION = 0.05
LB_NEIGHBOURS = range(10, 21)
FACTORS, UNUSED = [0, 1, 2, 5, 6, 7, 8], [3, 4]  # bank.CAUSAL_FACTORS' columns; z_content[3:5] are not rendered
GRID = {"alpha": [1e-3, 1e-2, 1e-1, 1], "gamma": [0.003, 0.01, 0.03, 0.1, 0.3, 1]}


def standardize(fit, *others):
    """Per view: (2, n, d) arrays standardized by the fitting rows' mean and sd."""
    mean, sd = fit.mean(1, keepdims=True), fit.std(1, keepdims=True)
    sd = np.where(sd > 0, sd, 1.0)
    return [(x - mean) / sd for x in (fit, *others)]


# --- E1: cross-view bottleneck -------------------------------------------------------------------------------------


def bottleneck_errors(fit, read, k_max, device="cpu", steps=STEPS, restarts=RESTARTS, seed=0, threads=None):
    """Per-subject reading errors (k_max, n_read) for bottlenecks k = 1 .. k_max, averaged over the two directions,
    and the validation losses (k_max, 2, restarts). A fifth of the fitting rows (seed 0) is held back; every model is
    kept at the step where its loss on them was lowest, and of its restarts the one with the lower such loss is used."""
    import torch

    if threads:
        torch.set_num_threads(threads)
    gen = torch.Generator().manual_seed(seed)
    d = fit.shape[2]
    order = np.random.default_rng(seed).permutation(fit.shape[1])
    n_val = int(round(VAL_FRACTION * fit.shape[1]))
    val_rows, train_rows = np.sort(order[:n_val]), np.sort(order[n_val:])
    groups = [(k, a, r) for k in range(1, k_max + 1) for a in (0, 1) for r in range(restarts)]
    g = len(groups)

    def tensors(rows):
        x = torch.tensor(np.stack([fit[a][rows] for _, a, _ in groups]), dtype=torch.float32, device=device)
        y = torch.tensor(np.stack([fit[1 - a][rows] for _, a, _ in groups]), dtype=torch.float32, device=device)
        return x, y

    xs, ys = tensors(train_rows)
    xv, yv = tensors(val_rows)
    mask = torch.zeros(g, 1, k_max, device=device)
    for i, (k, _, _) in enumerate(groups):
        mask[i, :, :k] = 1

    def layer(n_in, n_out):
        w = torch.randn(g, n_in, n_out, generator=gen) * np.sqrt(1.0 / n_in)
        return [w.to(device).requires_grad_(), torch.zeros(g, 1, n_out, device=device, requires_grad=True)]

    sizes = [d, HIDDEN, HIDDEN, k_max, HIDDEN, HIDDEN, d]
    params = [layer(a, b) for a, b in zip(sizes[:-1], sizes[1:])]

    def forward(x):
        h = x
        for i, (w, b) in enumerate(params):
            h = torch.baddbmm(b, h, w)
            if i == 2:
                h = h * mask
            elif i < len(params) - 1:
                h = torch.nn.functional.silu(h)
        return h

    flat = [p for pair in params for p in pair]
    opt = torch.optim.Adam(flat, lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best_val = torch.full((g,), float("inf"), device=device)
    best = [p.detach().clone() for p in flat]
    for step in range(steps):
        opt.zero_grad()
        per_group = ((forward(xs) - ys) ** 2).mean((1, 2))
        per_group.sum().backward()
        opt.step()
        sched.step()
        if (step + 1) % EVAL_EVERY == 0 or step == steps - 1:
            with torch.no_grad():
                val = ((forward(xv) - yv) ** 2).mean((1, 2))
                better = val < best_val
                if bool(better.any()):
                    best_val = torch.where(better, val, best_val)
                    for kept, p in zip(best, flat):
                        kept[better] = p.detach()[better]
    with torch.no_grad():
        for p, kept in zip(flat, best):
            p.copy_(kept)
        xr = torch.tensor(np.stack([read[a] for _, a, _ in groups]), dtype=torch.float32, device=device)
        yr = torch.tensor(np.stack([read[1 - a] for _, a, _ in groups]), dtype=torch.float32, device=device)
        err = ((forward(xr) - yr) ** 2).sum(2).cpu().numpy()  # (groups, n_read)
    losses = best_val.cpu().numpy().reshape(k_max, 2, restarts)
    err = err.reshape(k_max, 2, restarts, -1)
    pick = losses.argmin(2)  # (k_max, 2): the restart with the lower validation loss
    chosen = np.take_along_axis(err, pick[:, :, None, None], 2)[:, :, 0]  # (k_max, 2, n_read)
    return chosen.mean(1), losses


def e1_reading(errors, totals, seed=0):
    """The smallest k whose mean error exceeds the best k's by at most Z_SE paired-bootstrap standard errors."""
    mean = errors.mean(1)
    best = int(mean.argmin())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, errors.shape[1], (BOOT, errors.shape[1]))
    diff = errors - errors[best]
    se = np.array([diff[k][idx].mean(1).std() for k in range(len(mean))])
    within = mean - mean[best] <= Z_SE * se
    reading = int(np.argmax(within)) + 1
    return {"reading": reading, "best_k": best + 1, "r2": (1 - mean / totals).tolist(),
            "excess": (mean - mean[best]).tolist(), "se": se.tolist(), "k_max": len(mean)}


def e1(fit, read, device="cpu", k_max=None, **kw):
    k_max = min(fit.shape[2], K_MAX) if k_max is None else k_max
    errors, losses = bottleneck_errors(fit, read, k_max, device=device, **kw)
    totals = np.mean([(read[1 - a] ** 2).sum(1).mean() for a in (0, 1)])
    out = e1_reading(errors, totals)
    out["val_loss"] = losses.min(2).mean(1).tolist()
    return out


# --- E2: local cross-view PCA --------------------------------------------------------------------------------------


def local_dimensions(m, e, fraction):
    from sklearn.neighbors import NearestNeighbors

    n, d = m.shape
    k = max(int(round(fraction * n)), 3)
    _, idx = NearestNeighbors(n_neighbors=k).fit(m).kneighbors(m)
    dims = np.empty(n, dtype=int)
    for i in range(n):
        a = m[idx[i]] - m[idx[i]].mean(0)
        b = e[idx[i]] - e[idx[i]].mean(0)
        w = np.linalg.eigvalsh((a.T @ a - b.T @ b) / (k - 1))
        dims[i] = int((w > max(0.0, -w.min())).sum())
    return dims


def e2(m, e):
    out = {}
    for f in FRACTIONS:
        dims = local_dimensions(m, e, f)
        out[f"{f}"] = {"median": float(np.median(dims)), "q25": float(np.percentile(dims, 25)),
                       "q75": float(np.percentile(dims, 75)), "neighbours": max(int(round(f * len(m))), 3)}
    out["reading"] = out[f"{MAIN_FRACTION}"]["median"]
    return out


# --- E3: intrinsic-dimension baselines -----------------------------------------------------------------------------


def neighbour_distances(x, k):
    from sklearn.neighbors import NearestNeighbors

    dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x)
    return np.maximum(dist[:, 1:], 1e-12)


def twonn(x):
    r = neighbour_distances(x, 2)
    mu = r[:, 1] / r[:, 0]
    return float((len(x) - 1) / np.log(mu).sum())


def levina_bickel(x, neighbours=LB_NEIGHBOURS):
    r = neighbour_distances(x, max(neighbours))
    estimates = []
    for k in neighbours:
        logs = np.log(r[:, k - 1 : k] / r[:, : k - 1])  # log(T_k / T_j), j < k
        estimates.append(1.0 / logs.mean())  # MacKay-Ghahramani: average the inverse over points, then invert
    return float(np.mean(estimates))


def e3(m):
    return {"twonn": twonn(m), "levina_bickel": levina_bickel(m)}


def noise_checks(m, e, fractions=(1.0, 0.5, 0.25, 0.125), repeats=8, seed=0):
    """Described after the bank results (not ruled): the views' disagreement against their shared variation
    (trace of e's covariance over m's), and TwoNN on random subsets. Noise inflates TwoNN most at the finest scale (all
    subjects), so a reading that falls as the subset shrinks is noise-inflated."""
    rng = np.random.default_rng(seed)
    n = len(m)
    out = {"noise_ratio": float(np.trace(np.cov(e.T)) / np.trace(np.cov(m.T)))}
    for f in fractions:
        size = int(round(f * n))
        draws = 1 if f == 1.0 else repeats
        out[f"twonn_{f}"] = float(np.mean([twonn(m[rng.choice(n, size, replace=False)]) for _ in range(draws)]))
    return out


def bank_noise(pairs):
    """noise_checks on each bank code at ADNI's sizes (the fitting and reading subsets together)."""
    out = {}
    for pair in pairs:
        label, path = pair.split("=", 1)
        d = np.load(path, allow_pickle=True)
        train, test = d["code_train"].astype(np.float64), d["code_test"].astype(np.float64)
        fit_i, read_i = subsets(train.shape[1], test.shape[1])
        fit, read = standardize(train[:, fit_i], test[:, read_i])
        both = np.concatenate([fit, read], axis=1)
        out[label] = noise_checks((both[0] + both[1]) / 2, (both[0] - both[1]) / 2)
    return out


# --- P0: is the main bank's shared content within the 7 factors? ---------------------------------------------------


def p0(code_test, zc_test, seed=0):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

    def predict(x, y):
        model = GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3)
        pred = np.asarray(cross_val_predict(model, x, y, cv=KFold(5, shuffle=True, random_state=seed)))
        if pred.shape != y.shape:  # a one-column target can come back flattened, and would then broadcast silently
            raise ValueError(f"prediction shape {pred.shape} for targets {y.shape}")
        return 1 - ((y - pred) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

    (z,) = standardize(code_test)
    factors = zc_test[:, FACTORS]
    factors = (factors - factors.mean(0)) / factors.std(0)
    unused = zc_test[:, UNUSED]
    unused = (unused - unused.mean(0)) / unused.std(0)
    out = {}
    for v, name in enumerate(("T1", "FLAIR")):
        out[name] = {"from_factors": float(predict(factors, z[v])), "from_other_view": float(predict(z[1 - v], z[v]))}
    m = (z[0] + z[1]) / 2
    out["unused_latents_r2"] = [float(predict(m, unused[:, [j]])) for j in range(len(UNUSED))]
    return out


# --- the bank ------------------------------------------------------------------------------------------------------


def subsets(n_train, n_test, seed=0):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_train, N_FIT, replace=False)), np.sort(rng.choice(n_test, N_READ, replace=False))


def estimate(fit, read, device):
    """E1 on fit -> read; E2 and E3 on fit and read together. Codes standardized on the fitting subjects."""
    fit, read = standardize(fit, read)
    both = np.concatenate([fit, read], axis=1)
    m, e = (both[0] + both[1]) / 2, (both[0] - both[1]) / 2
    return {"E1": e1(fit, read, device=device), "E2": e2(m, e), "E3": e3(m),
            "sizes": [int(fit.shape[1]), int(read.shape[1])]}


def bank(out, pairs, device="cpu", full=False):
    report = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    for pair in pairs:
        label, path = pair.split("=", 1)
        if label in report:
            continue
        d = np.load(path, allow_pickle=True)
        train, test = d["code_train"].astype(np.float64), d["code_test"].astype(np.float64)
        fit_i, read_i = subsets(train.shape[1], test.shape[1])
        row = {"units": int(train.shape[2]), "matched": estimate(train[:, fit_i], test[:, read_i], device)}
        if full:
            row["full"] = estimate(train, test, device)
        width = row["units"]
        if label.startswith("w") and width >= 16 and "zc_test" in d.files:
            row["P0"] = p0(test, d["zc_test"].astype(np.float64))
        report[label] = row
        x = row["matched"]
        print(f"{label}: E1 {x['E1']['reading']} (best {x['E1']['best_k']}), E2 {x['E2']['reading']:.0f}, TwoNN "
              f"{x['E3']['twonn']:.1f}, Levina-Bickel {x['E3']['levina_bickel']:.1f}"
              + (f"; P0 {json.dumps(row['P0'])}" if "P0" in row else ""), flush=True)
        Path(out).write_text(json.dumps(report, indent=1) + "\n")


# --- the rules -----------------------------------------------------------------------------------------------------

ESTIMATORS = {
    "E1": lambda x: x["E1"]["reading"],
    "E2": lambda x: x["E2"]["reading"],
    "E3 TwoNN": lambda x: x["E3"]["twonn"],
    "E3 Levina-Bickel": lambda x: x["E3"]["levina_bickel"],
}


def width_of(label):
    return int(re.match(r"^[a-z]+(\d+)_", label).group(1))


def medians(report, prefix, size="matched"):
    out = {}
    for name, get in ESTIMATORS.items():
        by = {}
        for label, row in report.items():
            if label[0] in prefix and size in row:
                by.setdefault(width_of(label), []).append(get(row[size]))
        out[name] = {w: float(np.median(v)) for w, v in sorted(by.items())}
    return out


def rule_r1(meds):
    out = {}
    for name, by in meds.items():
        if not all(w in by for w in (8, 10, 16, 24, 32)):
            out[name] = "incomplete"
            continue
        values = [by[w] for w in (8, 10, 16, 24, 32)]
        trusted = all(6 <= v <= 8 for v in values) and abs(by[32] - by[10]) <= 1
        fails = by[32] - by[10] >= 3 or any(v < 5 or v > 9 for v in values)
        out[name] = "trusted" if trusted else "fails" if fails else "unresolved"
    return out


def rule_r2(report, trusted):
    out = {}
    for name in trusted:
        values = [ESTIMATORS[name](row["matched"]) for label, row in report.items() if label.startswith("d")]
        if not values:
            out[name] = {"verdict": "no drawn-bank codes"}
            continue
        med = float(np.median(values))
        verdict = "tracks" if 9 <= med <= 11 else "stuck" if med <= 8 else "unresolved"
        out[name] = {"verdict": verdict, "median": med, "codes": len(values)}
    return out


def read(path):
    report = json.loads(Path(path).read_text())
    meds = medians(report, "mw")
    r1 = rule_r1(meds)
    r2 = rule_r2(report, [n for n, v in r1.items() if v == "trusted"])
    lines = ["Stage 107: a width estimate that does not follow the code's width", "",
             "R1, main bank (|C| = 7), median reading over seeds at 8 / 10 / 16 / 24 / 32 units (ADNI's sizes):"]
    for name, by in meds.items():
        lines.append(f"  {name:17s} " + " / ".join(f"{by.get(w, float('nan')):.1f}" for w in (8, 10, 16, 24, 32))
                     + f" -> {r1[name]}")
    lines.append("R2, drawn bank (|C| = 10), trusted estimators: "
                 + ("; ".join(f"{n} {v['verdict']} ({v.get('median', float('nan')):.1f} over {v.get('codes', 0)})"
                              for n, v in r2.items()) or "none trusted"))
    drawn = medians(report, "d")
    if any(drawn[n] for n in drawn):
        lines.append("  every estimator on the drawn bank, median at 12 / 13 / 14 / 16 units:")
        for name, by in drawn.items():
            lines.append(f"  {name:17s} " + " / ".join(f"{by.get(w, float('nan')):.1f}" for w in (12, 13, 14, 16)))
    if any("full" in row for row in report.values()):
        full = medians(report, "mw", "full")
        lines.append("Full sizes (2,000 / 1,000), main bank, 8 / 10 / 16 / 24 / 32 units (described):")
        for name, by in full.items():
            lines.append(f"  {name:17s} " + " / ".join(f"{by.get(w, float('nan')):.1f}" for w in (8, 10, 16, 24, 32)))
    p0_rows = {k: r["P0"] for k, r in report.items() if "P0" in r}
    if p0_rows:
        lines.append("P0, R2 of each view's code (T1 / FLAIR) from the 7 factors vs from the other view; unused latents:")
        for label, p in p0_rows.items():
            lines.append(f"  {label:8s} factors {p['T1']['from_factors']:.3f} / {p['FLAIR']['from_factors']:.3f}; "
                         f"other view {p['T1']['from_other_view']:.3f} / {p['FLAIR']['from_other_view']:.3f}; "
                         f"unused {' '.join(f'{v:.3f}' for v in p['unused_latents_r2'])}")
    lines.append("")
    lines.append("Per code (ADNI's sizes): E1 reading (best k) and R2 at k = 1..K; E2 at 2.5 / 5 / 10 / 20%; E3")
    for label, row in report.items():
        x = row["matched"]
        lines.append(f"  {label:8s} E1 {x['E1']['reading']:2d} ({x['E1']['best_k']:2d}) | E2 "
                     + " / ".join(f"{x['E2'][f'{f}']['median']:.0f}" for f in FRACTIONS)
                     + f" | TwoNN {x['E3']['twonn']:.1f} LB {x['E3']['levina_bickel']:.1f}")
        lines.append("           E1 R2 " + " ".join(f"{v:.3f}" for v in x["E1"]["r2"]))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    return text


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bank")
    b.add_argument("out", type=Path)
    b.add_argument("pairs", nargs="+")
    b.add_argument("--device", default="cpu")
    b.add_argument("--full", action="store_true")
    r = sub.add_parser("read")
    r.add_argument("report", type=Path)
    a = p.parse_args()
    if a.command == "bank":
        bank(a.out, a.pairs, a.device, a.full)
    else:
        read(a.report)


if __name__ == "__main__":
    main()
