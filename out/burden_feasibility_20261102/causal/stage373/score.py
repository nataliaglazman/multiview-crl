"""Freeze a per-model score table. No outcome, factor, or other model enters score_one."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

from roster import S, TEST, OLD, runs, sha


def log_volume(eigenvalues):
    """log2 product of singular values. A genuine zero means zero volume."""
    x = np.asarray(eigenvalues, dtype=float)
    if not np.isfinite(x).all() or (x.min(-1) < -1e-7 * x.max(-1)).any():
        raise ValueError("Invalid spectrum")
    with np.errstate(divide="ignore"):
        return .5 * np.log2(np.maximum(x, 0)).sum(axis=-1)


def relative_log(eigenvalues):
    """Divide by the largest volume attainable with the same sum of squared stretches."""
    x = np.maximum(eigenvalues, 0.)
    scale = x.mean(axis=-1, keepdims=True)
    return log_volume(x / np.where(scale > 0, scale, 1.))


def mean_fraction(log_values):
    return float(np.exp2(np.mean(log_values)))


def paired_directions(train, test):
    """Canonical directions fitted and ordered on train only. Count held-out correlations >= .5."""
    def whiten(x):
        e, v = np.linalg.eigh(x.T @ x / len(x))
        return (v / np.sqrt(np.maximum(e, 1e-8 * e.mean() + 1e-15))) @ v.T

    center = train.mean(1, keepdims=True)
    a, b = train - center
    wa, wb = whiten(a), whiten(b)
    u, _, vt = np.linalg.svd((a @ wa).T @ (b @ wb) / len(a))
    x, y = test - center
    x, y = x @ wa @ u, y @ wb @ vt.T
    x -= x.mean(0)
    y -= y.mean(0)
    den = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    corr = np.divide((x*y).sum(0), den, out=np.zeros_like(den), where=den > 0.)
    return int(np.count_nonzero(corr >= .5))


def score_one(eig, train, test):
    """Inputs from ONE checkpoint. View, scan, measurement, tangent eigenvalue."""
    d = train.shape[-1]-1
    assert eig.shape == (len(train), test.shape[1], 3, d)
    a, b, c = np.moveaxis(eig, 2, 0)
    relative = relative_log(a)
    fraction = mean_fraction(relative)
    shaped = mean_fraction(relative_log(b))
    matched = mean_fraction(log_volume(b)-log_volume(c))
    count = paired_directions(train, test)
    return dict(fraction=fraction, warning=int(fraction < .10),
                strict=int(fraction < .05), loose=int(fraction < .20),
                t1=mean_fraction(relative[0]), flair=mean_fraction(relative[1]),
                first=mean_fraction(relative[:, :len(relative[0])//2]),
                second=mean_fraction(relative[:, len(relative[0])//2:]),
                log_volume=float(log_volume(a).mean()),
                shaped=shaped, shaped_warning=int(shaped < .10),
                matched=matched, matched_warning=int(matched < .10),
                correlated_directions=count, correlation_warning=int(count < d))


def read_one(path):
    with np.load(path, allow_pickle=False) as d:
        assert np.array_equal(d["test"], TEST)
        return score_one(d["eig"], d["train"].astype(float), d["raw"][:, TEST].astype(float))


def freeze():
    inventory, rows = {}, []
    for _, _, name, folder in runs():
        path = S / "blind" / f"{name}.npz"
        with np.load(path) as d:
            assert d["program"] == sha(S/"measure.py") and d["source"] == sha(OLD/"volume.py")
            assert d["model"] == sha(folder/"model.pt")
            assert d["train"].shape == (2, 512, 8) and d["raw"].shape == (2, 1000, 8)
            assert d["error"].max() < .05 and d["gap"].max() < .0001
            inventory[name] = dict(model=str(d["model"]), scores=sha(path))
        rows.append(dict(name=name, **read_one(path)))
    assert len(set(v["model"] for v in inventory.values())) == len(rows) == 80
    f = S/"decisions.csv"
    with f.open("w", newline="") as stream:
        w = csv.DictWriter(stream, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    manifest = dict(decisions=sha(f), program=sha(S/"score.py"), rules=sha(S/"rules.md"), models=inventory)
    (S/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print("Frozen", len(rows), "single-model decisions", manifest["decisions"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(read_one(Path(sys.argv[1])))
    else:
        freeze()
