"""Stage 326, sizing only (before the rules): how much of a lost feature's own part does each of the 16 fixed regions show?

Stage 296's supervised reader (size296.py on stage 279's readable.py: ridge on raw voxels, 2,000 training subjects,
strength by 5-fold cross-validation there, R2 on the 1,000 test subjects) on each of stage 151's geometric parcels and on
the whole scan. The same folds, strengths and double precision, computed on the GPU; `--check` compares it with
readable.read itself. Labels are used, so this is a ceiling for what a region's scan holds linearly, never a method. No
code and no training run is read. For stage 302's bank and this stage's the spot is the eighth factor (own part: latent column 3).

    python size326.py OUT.json BANK [BANK ...]
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage302"), str(HERE.parent / "stage296")]
import size296 as Z  # noqa: E402
import spot302 as S2  # noqa: E402

REGIONS = [f"g{k:02d}" for k in range(16)] + ["whole"]
GPU = torch.device("cuda")


def kernels(train, test, inside, step=20000):
    """The training scans' inner products and the test scans' with them on the given voxels, training mean removed."""
    k_train = torch.zeros((len(train), len(train)), dtype=torch.float64, device=GPU)
    k_test = torch.zeros((len(test), len(train)), dtype=torch.float64, device=GPU)
    for start in range(0, len(inside), step):
        cut = inside[start : start + step]
        a, b = train[:, cut].double(), test[:, cut].double()
        mean = a.mean(0)
        a, b = a - mean, b - mean
        k_train += a @ a.T
        k_test += b @ a.T
    return k_train, k_test


def solve(kernel, targets, alpha):
    kernel = kernel.clone()
    kernel.diagonal().add_(alpha)
    return torch.cholesky_solve(targets, torch.linalg.cholesky(kernel))


def read(k_train, k_test, y_train, y_test, folds=5, seed=0):
    """readable.read, step by step, on the GPU."""
    n, alphas = len(k_train), Z.readable.ALPHAS
    scale = float(torch.trace(k_train)) / n
    yt = torch.as_tensor(y_train, dtype=torch.float64, device=GPU)
    order = np.random.default_rng(seed).permutation(n)
    errors = torch.zeros((len(alphas), yt.shape[1]), dtype=torch.float64, device=GPU)
    for held in np.array_split(order, folds):
        rest = torch.as_tensor(np.setdiff1d(order, held), device=GPU)
        held = torch.as_tensor(held, device=GPU)
        inner, cross, mean = k_train[rest][:, rest], k_train[held][:, rest], yt[rest].mean(0)
        for a, alpha in enumerate(alphas):
            predicted = cross @ solve(inner, yt[rest] - mean, alpha * scale) + mean
            errors[a] += ((yt[held] - predicted) ** 2).sum(0)
    best = errors.argmin(0).cpu().numpy()
    r2 = np.zeros(yt.shape[1])
    for j, b in enumerate(best):
        weights = solve(k_train, yt[:, [j]] - yt[:, j].mean(), alphas[b] * scale)
        predicted = (k_test @ weights)[:, 0].cpu().numpy() + float(yt[:, j].mean())
        r2[j] = 1 - ((y_test[:, j] - predicted) ** 2).sum() / ((y_test[:, j] - y_test[:, j].mean()) ** 2).sum()
    return r2, alphas[best]


def main():
    out, banks = Path(sys.argv[1]), [Path(b) for b in sys.argv[2:]]
    masks = {r: torch.as_tensor(np.flatnonzero(Z.region_mask(r).ravel()), device=GPU) for r in REGIONS}
    report = {}
    for bank in banks:
        S2.B.CAUSAL_FACTORS = {k: v for k, v in S2.FACTORS8.items() if v != "spot" or "_s302" in bank.name or "_s326" in bank.name}
        own_train, names = Z.readable.own_parts(bank, "train")
        own_test, _ = Z.readable.own_parts(bank, "test")
        cells = {r: {"voxels": len(masks[r])} for r in REGIONS}
        for view, key in (("T1", "t1_04"), ("FLAIR", "flair")):
            train, test = (torch.as_tensor(np.load(bank / f"{split}_{key}.npy"), device=GPU).flatten(1) for split in ("train", "test"))
            for region in REGIONS:
                r2, _ = read(*kernels(train, test, masks[region]), own_train, own_test)
                cells[region][view] = [float(v) for v in r2]
            del train, test
        for cell in cells.values():
            cell["lower_view"] = [min(a, b) for a, b in zip(cell["T1"], cell["FLAIR"])]
        report[bank.name] = {"names": names, "regions": cells}
        print(bank.name, flush=True)
        for region, cell in cells.items():
            print(f"{region:6s} {cell['voxels']:6d} voxels  lower view: "
                  + " ".join(f"{n} {v:+.2f}" for n, v in zip(names, cell["lower_view"])), flush=True)
    out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
