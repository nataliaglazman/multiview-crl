"""Stage 157, step 1 (rules in HANDOFF section 6, written 8 Dec about 09:35, before any result): does the 1 mm ADNI
image carry FreeSurfer anatomy that the 2 mm image does not? Stage 130's resolution_check.py (4 Dec), with one change:
the two banks' labels are the --banks labels (coarser first) instead of the fixed 3mm and 2mm.

Targets and subjects are stage 105's (adni_anchors.groups_of: icv and the six anchors adjusted for it, and the six as
measured, on the same-visit subjects), fitted on the training subjects and read on the held-out ones (validation and
test). Both banks must hold the same subjects in the same order.

  whole image, linear (rule R's readout): ridge on every voxel of the bank's population brain mask (voxels in the
      brain in at least half of 200 training subjects, as adni_anchors.image_scores), each scan standardized as
      residual.standard does. Solved in the dual (a linear kernel), with the penalty per target chosen by 5-fold
      cross-validation on the training subjects.
  64 PCA scores (described): adni_anchors.image_scores with adni_anchors.predict's ridge and kernel readouts.
  the paired difference, finer - coarser held-out R2, with a 95% interval from adni_anchors' 1,000 bootstrap draws of
      the held-out subjects.

    python resolution_check.py OUT.json --anchors CSV [--manifest CSV] --banks 2mm=DIR 1mm=DIR [--no-pca]

Nothing per subject is written or printed: only R2, intervals and counts.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import residual

SPLITS = ("train", "val", "test")
KEYS = ("t1", "flair")  # the bank's file keys, in adni_anchors.VIEWS' order (T1, FLAIR)
FOLDS = 5
SCALES = np.logspace(-2, 4, 13)  # penalties, as multiples of the mean diagonal of the training kernel. The top end
# shrinks a readout with no signal to the mean (R2 near 0); the bottom end keeps it out of the near-interpolating regime,
# where 5-fold CV looked good on a toy (R2 .31) and held-out subjects read -5.9. Either failure could fake a gain.


def bank_ids(bank):
    return {s: np.asarray(np.load(Path(bank) / f"{s}_ids.npy", allow_pickle=True)).astype(str) for s in SPLITS}


def population_mask(bank):
    sample = np.asarray(np.load(Path(bank) / "train_flair.npy", mmap_mode="r")[:200], dtype=np.float32)
    return (sample != 0).mean(0) >= 0.5


def voxels(bank, key, split, mask, chunk=64):
    images = np.load(Path(bank) / f"{split}_{key}.npy", mmap_mode="r")
    out = np.empty((len(images), int(mask.sum())), dtype=np.float32)
    for start in range(0, len(images), chunk):
        for i in range(start, min(start + chunk, len(images))):
            out[i] = residual.standard(np.asarray(images[i], dtype=np.float32), mask)
    return out


def kernels(x_train, x_held):
    """Linear kernels on features centred by the training mean."""
    mean = x_train.mean(0)
    a, b = x_train - mean, x_held - mean
    return a @ a.T, b @ a.T


def dual_ridge(k_train, k_held, y_train, seed=0):
    """Held-out predictions of each target column by ridge in the dual (linear kernel), the penalty per target chosen by
    5-fold cross-validation on the training rows."""
    n = len(k_train)
    alphas = SCALES * np.trace(k_train) / n
    folds = np.random.default_rng(seed).permutation(n) % FOLDS
    errors = np.zeros((len(alphas), y_train.shape[1]))
    for f in range(FOLDS):
        fit, val = folds != f, folds == f
        lam, q = np.linalg.eigh(k_train[np.ix_(fit, fit)])
        y_fit = y_train[fit]
        centre = y_fit.mean(0)
        projected = q.T @ (y_fit - centre)
        k_val = k_train[np.ix_(val, fit)] @ q
        for i, alpha in enumerate(alphas):
            pred = centre + k_val @ (projected / (lam[:, None] + alpha))
            errors[i] += ((y_train[val] - pred) ** 2).sum(0)
    best = alphas[errors.argmin(0)]
    lam, q = np.linalg.eigh(k_train)
    centre = y_train.mean(0)
    projected = q.T @ (y_train - centre)
    k_held = k_held @ q
    return np.column_stack([centre[j] + k_held @ (projected[:, j] / (lam + best[j])) for j in range(y_train.shape[1])]), best


def pca_predict(x_train, x_held, y_train):
    """adni_anchors.predict (ridge and panel_check's kernel readout). panel_check is not on the cluster (stage 105 ran
    on the PC), so without it this returns the ridge half alone, computed as adni_anchors.predict computes it."""
    try:
        return A.predict(x_train, x_held, y_train)
    except ImportError:
        from sklearn.linear_model import RidgeCV

        mean, sd = x_train.mean(0), x_train.std(0) + 1e-12
        ridge = RidgeCV(alphas=A.RIDGE_ALPHAS, alpha_per_target=True).fit((x_train - mean) / sd, y_train)
        return {"linear": np.asarray(ridge.predict((x_held - mean) / sd)).reshape(len(x_held), y_train.shape[1])}


def paired(y_held, low, high, idx, labels=("3mm", "2mm")):
    """The coarser and finer bank's held-out R2 and their difference with its bootstrap interval, per target column."""
    r_low, r_high = A.r2(y_held, low), A.r2(y_held, high)
    lo, hi = A.interval(A.boot_r2(y_held, high, idx) - A.boot_r2(y_held, low, idx))
    return {labels[0]: r_low, labels[1]: r_high, "diff": r_high - r_low, "lo": lo, "hi": hi}


def check(out, anchors, manifest, banks, pca=True):
    labels = list(banks)
    if len(labels) != 2 or labels[0] == labels[1]:
        raise SystemExit("--banks must be two banks, COARSER=DIR FINER=DIR, in that order")
    ids = [bank_ids(b) for b in banks.values()]
    for split in SPLITS:
        if not np.array_equal(ids[0][split], ids[1][split]):
            raise SystemExit(f"the banks' {split} subjects differ: the {labels[1]} bank is not the {labels[0]} bank's "
                             "resampling")
    ids_train = ids[0]["train"]
    ids_held = np.concatenate([ids[0]["val"], ids[0]["test"]])
    values, near, identity = A.load_anchors(anchors, manifest=manifest)
    groups = A.groups_of(values, ids_train, ids_held, lambda s: s in values and s in near)
    report = {"identity": identity, "banks": {}, "subjects": {}, "results": {}}
    for names, tr, he, _, _ in groups:
        for name in names:
            report["subjects"][name] = {"train": int(len(tr)), "heldout": int(len(he))}
    predictions = {}  # (readout, view, group) -> {bank label: predictions}

    def write():
        for (readout, view, g), by_bank in predictions.items():
            if len(by_bank) < 2:
                continue
            names, tr, he, y_tr, y_he = groups[g]
            cells = paired(y_he, by_bank[labels[0]], by_bank[labels[1]], A.boot_indices(len(he), seed=g), labels)
            for j, name in enumerate(names):
                report["results"].setdefault(readout, {}).setdefault(view, {})[name] = {
                    k: float(np.asarray(v)[j]) for k, v in cells.items()}
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    for label, bank in banks.items():  # the rule's readout first, written before anything described can fail
        mask = population_mask(bank)
        report["banks"][label] = {"shape": list(mask.shape), "mask_voxels": int(mask.sum())}
        for v, key in enumerate(KEYS):
            x_train = voxels(bank, key, "train", mask)
            x_held = np.concatenate([voxels(bank, key, "val", mask), voxels(bank, key, "test", mask)])
            k_train, k_held = kernels(x_train, x_held)
            del x_train, x_held
            for g, (names, tr, he, y_tr, y_he) in enumerate(groups):
                pred, _ = dual_ridge(k_train[np.ix_(tr, tr)], k_held[np.ix_(he, tr)], y_tr)
                predictions.setdefault(("voxels_linear", A.VIEWS[v], g), {})[label] = pred
            print(f"{label} {A.VIEWS[v]}: {int(mask.sum())} voxels, kernels on {len(ids_train)} + {len(ids_held)} "
                  "subjects", flush=True)
    write()
    if pca:
        try:
            for label, bank in banks.items():
                scores = A.image_scores(bank)
                train = scores["train"]
                held = np.concatenate([scores["val"], scores["test"]], axis=1)
                for v, view in enumerate(A.VIEWS):
                    for g, (names, tr, he, y_tr, y_he) in enumerate(groups):
                        pred = pca_predict(train[v][tr].astype(np.float64), held[v][he].astype(np.float64), y_tr)
                        for readout, values in pred.items():
                            predictions.setdefault((f"pca_{readout}", view, g), {})[label] = values
            write()
        except Exception as error:  # described only: the rule's readout is already written
            report["pca_error"] = f"{type(error).__name__}: {error}"
            write()
    print("CHECK", out, flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--anchors", required=True)
    p.add_argument("--manifest", default=None)
    p.add_argument("--banks", nargs=2, required=True, metavar="LABEL=DIR")
    p.add_argument("--no-pca", action="store_true", help="skip the 64 PCA scores' readouts (described only)")
    a = p.parse_args()
    banks = dict(item.split("=", 1) for item in a.banks)
    check(a.out, a.anchors, a.manifest, banks, pca=not a.no_pca)


if __name__ == "__main__":
    main()
