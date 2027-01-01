"""Read every saved run with identical train/validation/test roles. See RULES.md."""

import argparse
import csv
from pathlib import Path

import numpy as np

from brains401 import CENTRES, SEEDS, SIZES, SPLITS, load_bank, planted_scans
from train401 import ARMS, HERE, STEPS, WIDTH

TRAIN = SPLITS["train"]
VAL = slice(TRAIN, TRAIN + SPLITS["val"])
TEST = slice(VAL.stop, None)
METHODS = ("start", *ARMS, "raw")
NAMES = ("2", "4", "6", "brain", "ventricle")


def scaled(x):
    ref = x[:TRAIN]
    return (x - ref.mean(0)) / ref.std(0).clip(1e-8)


def predict(x, y, linear=False):
    """Fit on training subjects. Only validation errors select degree and penalty."""
    x = scaled(x.astype(np.float64))
    mean = y[:TRAIN].mean(axis=0)
    models = [x]
    if not linear:
        i, j = np.triu_indices(x.shape[1])
        models.append(np.column_stack([x, scaled(x[:, i] * x[:, j])]))
    best = np.full(y.shape[1], np.inf)
    out = np.full_like(y[TEST], np.nan, dtype=np.float64)
    for features in models:
        a = features[:TRAIN]
        gram = a.T @ a / TRAIN
        rhs = a.T @ (y[:TRAIN] - mean) / TRAIN
        for penalty in (0.0001, 0.001, 0.01, 0.1, 1.0):
            weights = np.linalg.solve(gram + penalty * np.eye(len(gram)), rhs)
            mse = np.mean((features[VAL] @ weights + mean - y[VAL]) ** 2, axis=0)
            keep = mse < best
            best[keep] = mse[keep]
            out[:, keep] = features[TEST] @ weights[:, keep] + mean[keep]
    if not np.isfinite(out).all():
        raise ValueError("missing predictions")
    return out


def r2(y, pred):
    return 1 - ((y - pred) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def grouped(scores, sizes):
    return np.array([scores[:6][sizes == size].mean() for size in SIZES] + list(scores[6:]))


def raw_predictions(x, y):
    preds = []
    for j, centre in enumerate(CENTRES):
        box = tuple(slice(c - 3, c + 3) for c in centre)
        cropped = x[(slice(None), 0, *box)].flatten(1).numpy()
        preds.append(predict(cropped, y[:, j : j + 1], linear=True))
    return np.concatenate(preds, axis=1)


def check(data, seed, sizes, y):
    if int(data["seed"]) != seed or not np.array_equal(sizes, data["sizes"]) or not np.array_equal(y, data["y"]):
        raise ValueError("mismatched signals or people")
    if len({data["hash_" + arm].item() for arm in ARMS}) != 1:
        raise ValueError("mismatched starts or batches")
    for method in METHODS[:-1]:
        if data[method].shape != (2, len(y), WIDTH) or not np.isfinite(data[method]).all():
            raise ValueError("bad code array")
    for arm in ARMS:
        losses = data["loss_" + arm]
        if losses.shape != (STEPS, 3) or not np.isfinite(losses).all():
            raise ValueError("incomplete run")
        np.testing.assert_allclose(losses[:, 0], losses[:, 1] + 4 * losses[:, 2], rtol=1e-6)


def score(root, bank, anatomy):
    # Each array is run x scan x (3 sizes, 2 anatomy checks). Raw has just 3 sizes.
    values = {name: [] for name in METHODS}
    null = {name: [] for name in METHODS}
    training = []
    for seed in SEEDS:
        scans, labels, sizes = planted_scans(bank, seed)
        y = np.column_stack([labels, anatomy]).astype(np.float64)
        shuffled = np.random.default_rng(seed + 100).permutation(y[TEST])
        with np.load(root / "runs" / f"{seed}.npz") as data:
            check(data, seed, sizes, y)
            for arm in ARMS:
                losses = data["loss_" + arm]
                training.append((seed, arm, *losses[:100].mean(0), *losses[-100:].mean(0)))
            for name in METHODS:
                values[name].append([])
                null[name].append([])
                for v in range(2):
                    if name == "raw":
                        pred = raw_predictions(scans[v], y)
                    else:
                        pred = predict(data[name][v], y)
                    k = pred.shape[1]
                    values[name][-1].append(grouped(r2(y[TEST, :k], pred), sizes))
                    null[name][-1].append(grouped(r2(shuffled[:, :k], pred), sizes))
        print("scored", seed, flush=True)
    return {k: np.asarray(v) for k, v in values.items()}, {k: np.asarray(v) for k, v in null.items()}, training


def compare(new, other):
    gap = new.min(1) - other.min(1)
    view_gap = (new - other).mean(0)
    lead = gap[:, 0].mean() >= 0.05 and (gap[:, 0] > 0).sum() >= 5 and (view_gap[:, 0] > 0).all()
    return gap, bool(lead)


def report(values, null, training):
    decreases = sum(row[2] > row[5] for row in training)
    worst_null = max(x.mean(0)[:, :3].max() for x in null.values())
    visibility = values["raw"].mean(0).min()
    gates = decreases == 3 * len(SEEDS) and worst_null <= 0.02 and visibility >= 0.4
    lines = [
        f"Checks passed = {gates}. Loss fell in {decreases}/{len(training)}. Lowest raw {visibility:.4f}. Highest shuffled {worst_null:.4f}.",
        "R² means across six paired runs. Weaker = take minimum across scans within run before averaging.",
        "method   scan        2       4       6    brain   ventricle",
    ]
    for method, scores in values.items():
        for name, a in zip(("T1", "FLAIR", "weaker"), (scores[:, 0], scores[:, 1], scores.min(1))):
            lines.append(f"{method:8} {name:6} " + " ".join(f"{n:7.4f}" for n in a.mean(0)))
    boot = np.random.default_rng(401).integers(len(SEEDS), size=(10000, len(SEEDS)))
    lines.append("Differences in weaker-scan R² and descriptive 95% intervals resampling paired runs only.")
    for name, baseline in (("detail", "ae"), ("detail", "plain"), ("plain", "ae")):
        gap, win = compare(values[name], values[baseline])
        lines.append(f"{name} minus {baseline}, 2-voxel rule met = {win}")
        for j, diameter in enumerate(SIZES):
            d = gap[:, j]
            lo, hi = np.quantile(d[boot].mean(1), [0.025, 0.975])
            lines.append(
                f"{diameter}  {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]   {(d>0).sum()}/6   "
                + " ".join(f"{n:+.4f}" for n in d)
            )
    ae_gap, ae_win = compare(values["detail"], values["ae"])
    plain_gap, plain_win = compare(values["detail"], values["plain"])
    preserved = (plain_gap.mean(0)[1:3] >= -0.03).all()
    preference = (ae_gap[:, 0] - ae_gap[:, 2]).mean()
    if gates:
        lines.extend(
            [
                f"Advantage over autoencoder = {ae_win}. Larger sizes preserved vs plain = {preserved}.",
                f"Credit added task = {ae_win and plain_win and preserved}.",
                f"Small minus large advantage {preference:+.4f}. Preferential = {ae_win and preference >= .05}.",
            ]
        )
    else:
        lines.append("No verdict because at least one check failed.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    root = parser.parse_args().root
    values, null, training = score(root, *load_bank())
    with (root / "scores.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["seed", "method", "scan", "measure", "r2", "shuffled_r2"])
        for method in METHODS:
            for i, seed in enumerate(SEEDS):
                for v, name in enumerate(("T1", "FLAIR")):
                    for key, a, b in zip(NAMES, values[method][i, v], null[method][i, v]):
                        out.writerow([seed, method, name, key, a, b])
    with (root / "losses.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["seed", "method", "first", "first_global", "first_local", "last", "last_global", "last_local"])
        out.writerows(training)
    text = report(values, null, training)
    (root / "result.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
