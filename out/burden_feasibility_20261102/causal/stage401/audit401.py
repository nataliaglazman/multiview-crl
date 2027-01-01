"""Independent scikit-learn recount of learned-code R² and diagnostic of the sampled targets."""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from brains401 import SEEDS, SIZES, SPLITS, load_bank, planted_scans
from detail401 import training_targets
from train401 import ARMS, HERE

N = SPLITS["train"]


def recount(code, y):
    validation = slice(N, N + SPLITS["val"])
    test = slice(validation.stop, None)
    scaled = StandardScaler().fit(code[:N]).transform(code)
    candidates, errors = [], []
    for degree in (1, 2):
        matrix = PolynomialFeatures(degree, include_bias=False).fit_transform(scaled)
        matrix = StandardScaler().fit(matrix[:N]).transform(matrix)
        for penalty in np.logspace(-4, 0, 5):
            ridge = Ridge(alpha=penalty * N).fit(matrix[:N], y[:N])
            predictions = ridge.predict(matrix)
            errors.append(((predictions[validation] - y[validation]) ** 2).sum(0))
            candidates.append(predictions[test])
    which = np.argmin(errors, axis=0)
    chosen = np.stack([candidates[k][:, i] for i, k in enumerate(which)], axis=1)
    return r2_score(y[test], chosen, multioutput="raw_values")


def diagnostic(scans, labels, diameters):
    _, target, p = training_targets(scans[:, :N])
    # A separate diagnostic, never used to choose any training location.
    scaled = StandardScaler().fit_transform(labels[:N].astype(float))
    corr2 = np.square(np.einsum("vnsp,nj->vspj", target.numpy(), scaled) / np.sqrt(N * (N - 1)))
    stats = []
    for size in SIZES:
        pair = corr2[:, :, :, diameters == size]
        avg = (p.numpy() * pair.sum(-1)).sum(-1).mean()
        freq = (p.numpy() * (pair.max(-1) >= 0.25)).sum(-1).mean()
        stats.append([avg, freq])
    return np.array(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    root = parser.parse_args().root
    with (root / "scores.csv").open() as f:
        ref = {(int(r["seed"]), r["method"], r["scan"], r["measure"]): float(r["r2"]) for r in csv.DictReader(f)}
    bank, _ = load_bank()
    differences, diagnostics = [], []
    for seed in SEEDS:
        scans, labels, sizes = planted_scans(bank, seed)
        diagnostics.append(diagnostic(scans, labels, sizes))
        with np.load(root / "runs" / f"{seed}.npz") as data:
            for arm in ("start", *ARMS):
                for v, view in enumerate(("T1", "FLAIR")):
                    r = recount(data[arm][v].astype(float), data["y"].astype(float))
                    pairs = {str(d): np.mean(r[np.where(sizes == d)]) for d in SIZES}
                    pairs.update(brain=r[6], ventricle=r[7])
                    differences.extend(abs(value - ref[seed, arm, view, name]) for name, value in pairs.items())
    if not np.allclose(differences, 0, atol=1e-6):
        raise ValueError(f"recount differed by {max(differences)}")
    lines = [
        f"Recount: {len(differences)} R² values, max absolute gap {max(differences):.3g}.",
        "Diameter   Mean sum of squared correlations   P(either squared correlation >= .25)",
    ]
    for d, (r, p) in zip(SIZES, np.mean(diagnostics, axis=0)):
        lines.append(f"{d}          {r:.5f}                            {p:.5f}")
    text = "\n".join(lines) + "\n"
    print(text)
    (root / "audit.txt").write_text(text)


if __name__ == "__main__":
    main()
