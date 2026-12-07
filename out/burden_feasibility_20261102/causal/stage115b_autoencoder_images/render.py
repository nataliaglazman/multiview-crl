"""Middle slices of three held-out ADNI subjects through a 14-unit autoencoder baseline: the stage 115b follow-up's
(16^3 input) or stage 120's (64^3 input).

Described only, no rule: the user asked to see the autoencoder's images (4 Dec) and allowed these per-subject slices
back to the PC. For each view (T1, FLAIR) the trained autoencoder (models.pt: the checkpoint with the lowest
validation loss) codes and rebuilds every test subject's scan on the grid it was trained on. It uses the baseline's own
train.py (its Autoencoder, its images() and its loss), so the input is exactly training's. The subjects at the 10th,
50th and 90th percentile of the reconstruction error, averaged over the two views, are kept. For each: the scan's
middle slice in three planes (64^2), the input's slice through the same place and the reconstruction's. R^2 inside the
brain is reported on the model's grid and with input and output averaged to 16^3, so the two baselines compare.

Writes images.npz and summary.json to OUT. It never reads the bank's subject IDs, and writes no row numbers.

    python render.py BANK AE_DIR OUT [--train-dir DIR]
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
VIEWS = ("t1", "flair")
# adni_bank.py stores RAS volumes: axis 0 runs left to right, axis 1 back to front, axis 2 down to up.
PLANES = ("axial", "coronal", "sagittal")
AXIS = {"axial": 2, "coronal": 1, "sagittal": 0}
ROWS = (("good fit", 10), ("typical", 50), ("poor fit", 90))
EDGE = 64  # the bank's scans
SLICE = EDGE // 2 + 1  # the scan's middle slice (33 of 0-63)
COARSE = 16  # the follow-up's grid, where both baselines' R^2 compare


def load_train(train_dir):
    """The baseline's own train.py, read-only, loaded from its file (not by module name, so two baselines can load in
    one process), so the architecture, input and loss are training's."""
    path = Path(train_dir).resolve() / "train.py"
    spec = importlib.util.spec_from_file_location(f"baseline_train_{abs(hash(str(path)))}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_weights(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch before 1.13 has no weights_only
        return torch.load(path, map_location="cpu")


def index(size):
    """The slice of a size^3 grid that holds the scan's middle slice: 33 at 64^3, 8 at 16^3 (scan slices 32-35)."""
    return SLICE * size // EDGE


def middle(volume, plane):
    return np.take(volume, index(volume.shape[0]), axis=AXIS[plane])


def pooled(x, size):
    return x if x.shape[-1] == size else F.adaptive_avg_pool3d(x, size)


def r2(rebuilt, x, brain):
    """R^2 of the reconstruction over the cells that hold any brain (each a (1, s, s, s) tensor)."""
    inside = brain > 0
    target = x[inside]
    residual = float(((rebuilt[inside] - target) ** 2).sum())
    return 1.0 - residual / max(float(((target - target.mean()) ** 2).sum()), 1e-12)


def render(bank, ae_dir, out, train_dir):
    train = load_train(train_dir)
    weights = load_weights(Path(ae_dir) / "models.pt")
    training = json.loads((Path(ae_dir) / "training.json").read_text())
    scans, grids, brains, rebuilt, errors, fits, coarse = {}, {}, {}, {}, {}, {}, {}
    for view in VIEWS:
        path = Path(bank) / f"test_{view}.npy"
        scans[view] = np.load(path, mmap_mode="r")
        grids[view] = train.images(path)  # (n, 1, g, g, g): the input exactly as in training
        size = grids[view].shape[-1]
        brains[view] = torch.cat([
            pooled(torch.tensor(np.asarray(scans[view][i:i + 32] != 0), dtype=torch.float32).unsqueeze(1), size)
            for i in range(0, len(scans[view]), 32)])
        model = train.Autoencoder()
        model.load_state_dict(weights[view])
        model.eval()
        with torch.no_grad():
            rebuilt[view] = torch.cat([model(x) for x in grids[view].split(32)])
            errors[view] = np.array([float(train.loss(model, grids[view][i:i + 1])) for i in range(len(grids[view]))])
            fits[view] = np.array([r2(rebuilt[view][i], grids[view][i], brains[view][i])
                                   for i in range(len(grids[view]))])
            small = [pooled(t[i:i + 1], COARSE)[0] for t in (rebuilt[view], grids[view], brains[view])
                     for i in range(len(grids[view]))]
            n = len(grids[view])
            coarse[view] = np.array([r2(small[i], small[n + i], small[2 * n + i]) for i in range(n)])
    n = len(errors["t1"])
    if n < len(ROWS) or len(errors["flair"]) != n:
        raise ValueError("the test split needs at least three subjects, the same in both views")
    mean = (errors["t1"] + errors["flair"]) / 2
    order = np.argsort(mean, kind="stable")
    picks = [int(order[int(round(q / 100 * (n - 1)))]) for _, q in ROWS]
    if len(set(picks)) != len(picks):
        raise ValueError("the three percentiles picked the same subject")

    arrays = {k: [] for k in ("scan", "input", "rebuilt", "brain")}
    ranges = np.zeros((len(ROWS), len(VIEWS), 2), dtype=np.float32)
    for r, i in enumerate(picks):
        rows = {k: [] for k in arrays}
        for v, view in enumerate(VIEWS):
            scan = np.asarray(scans[view][i], dtype=np.float32)
            ranges[r, v] = np.percentile(scan[scan != 0], [1, 99])
            parts = {"scan": scan, "input": grids[view][i, 0].numpy(), "rebuilt": rebuilt[view][i, 0].numpy(),
                     "brain": brains[view][i, 0].numpy()}
            for k, volume in parts.items():
                rows[k].append([middle(volume, plane) for plane in PLANES])
        for k in arrays:
            arrays[k].append(rows[k])
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "images.npz", **arrays, range=ranges,
                        error=np.array([[errors[v][i] for v in VIEWS] for i in picks], dtype=np.float32),
                        r2=np.array([[fits[v][i] for v in VIEWS] for i in picks], dtype=np.float32))

    def spread(values):
        return {f"p{q}": round(float(np.percentile(values, q)), 4) for q in (10, 50, 90)}

    size = grids["t1"].shape[-1]
    summary = {
        "what": f"a 14-unit autoencoder baseline ({size}^3 input) on held-out ADNI subjects (test split), middle slices",
        "grid": size,
        "subjects_in_test": n,
        "rows": [f"{name} ({q}th percentile of the error averaged over T1 and FLAIR)" for name, q in ROWS],
        "views": list(VIEWS),
        "planes": list(PLANES),
        "orientation": "RAS volumes; panels drawn with the subject's left on the left (axial, coronal), front to the "
                       "right (sagittal), up at the top",
        "slices": {"scan": f"{SLICE} of 0-{EDGE - 1}",
                   "grid": f"{index(size)} of 0-{size - 1}" + (
                       f" (averages scan slices {index(size) * EDGE // size}-{(index(size) + 1) * EDGE // size - 1})"
                       if size < EDGE else "")},
        "error": "training's own loss per subject: squared error weighted 1.1 inside the brain and .1 outside",
        "test_error": {v: spread(errors[v]) for v in VIEWS},
        "test_r2_inside_brain": {v: spread(fits[v]) for v in VIEWS},
        "test_r2_at_16": {v: spread(coarse[v]) for v in VIEWS},
        "picked_error": [[round(float(errors[v][i]), 4) for v in VIEWS] for i in picks],
        "picked_r2": [[round(float(fits[v][i]), 3) for v in VIEWS] for i in picks],
        "training": training,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bank", type=Path, help="the ADNI bank (test_t1.npy, test_flair.npy)")
    parser.add_argument("ae_dir", type=Path, help="the baseline's output folder (models.pt, training.json)")
    parser.add_argument("out", type=Path)
    parser.add_argument("--train-dir", type=Path, default=HERE.parent / "stage115b_autoencoder",
                        help="the folder holding the baseline's train.py")
    args = parser.parse_args()
    summary = render(args.bank, args.ae_dir, args.out, args.train_dir)
    print(json.dumps({k: summary[k] for k in ("grid", "subjects_in_test", "test_error", "test_r2_inside_brain",
                                              "test_r2_at_16", "picked_error", "picked_r2")}, indent=1))


if __name__ == "__main__":
    main()
