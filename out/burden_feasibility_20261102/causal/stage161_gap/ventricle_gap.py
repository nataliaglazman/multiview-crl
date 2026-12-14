"""Stage 161 ventricular gap check. Run on the cluster with the completed Stage 156 and 161 outputs."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from scipy.ndimage import binary_dilation

import pair_share as P

RA = P.RA
CONTROL_SEEDS = (161, 162, 163)
PAIR = ("V", "PV")


def masks_for(ventricle, pv):
    """Keep the part of PV outside one full voxel layer around the ventricles."""
    if ventricle.ndim != 3 or ventricle.shape != pv.shape or not ventricle.any() or (ventricle & pv).any():
        raise ValueError("Expected non-overlapping three-dimensional V and PV masks")
    rim = pv & binary_dilation(ventricle, structure=np.ones((3, 3, 3), dtype=bool))
    gap = pv & ~rim
    count = int(gap.sum())
    if not count or not rim.any():
        raise ValueError("The one-voxel gap must leave some PV voxels and remove the ventricular rim")

    # Draw from the original mask, with equal volume and the original rim still represented.
    indices = np.flatnonzero(pv)
    controls = {}
    for seed in CONTROL_SEEDS:
        chosen = np.random.default_rng(seed).choice(indices, size=count, replace=False)
        control = np.zeros_like(pv)
        control.flat[chosen] = True
        if not (control & rim).any():
            raise ValueError(f"Control {seed} does not contain ventricular rim voxels")
        controls[f"control_{seed}"] = control
    return {"original": pv, "gap": gap, **controls}, rim


def cohort(bank, manifest, anchors, freesurfer, cached_acquisition):
    """Reconstruct Stage 156's complete-case bank order without writing subject IDs."""
    import adni_anchors as A
    import adni_audit as AU
    import name_content as N
    import shared_measures as SM

    _, near, _ = A.load_anchors(anchors, manifest=manifest)
    raw, _, _ = SM.raw_measures(anchors, freesurfer)
    lobes = RA.lobe_codes(json.loads((RA.HERE / "measure_names.json").read_text()))
    info, _ = AU.subjects(manifest, anchors)
    where = RA.bank_index(bank)
    present = [subject for subject in where if subject in info]
    labels = AU.label_codes(info, present)
    acq = np.concatenate([AU.one_hot(*labels[key]) for key in N.ACQUISITION], axis=1)
    rows = [
        i for i, subject in enumerate(present)
        if subject in near and subject in raw and np.isfinite(RA.measure_row(raw[subject][0], raw[subject][1], lobes)).all()
    ]
    if not np.array_equal(acq[rows], cached_acquisition):
        raise ValueError("Reconstructed cohort acquisition rows differ from Stage 156")
    return [where[present[i]] for i in rows]


def features_for(bank, view, rows, masks):
    """Read the original PV voxels once per split and fit the same training-only crop PCA for each mask."""
    pv = masks["original"]
    voxels = {}
    for split in ("train", "val", "test"):
        volume = np.load(bank / f"{split}_{RA.BANK_KEYS[view]}.npy", mmap_mode="r")
        if volume.shape[1:] != pv.shape:
            raise ValueError(f"{split}/{view}: bank grid and crop grid differ")
        voxels[split] = np.concatenate(
            [np.asarray(volume[start:start + 32], dtype=np.float32)[:, pv] for start in range(0, len(volume), 32)]
        )
    selected = np.stack([voxels[split][i] for split, i in rows])
    return {arm: RA.pcs(voxels["train"][:, mask[pv]], selected[:, mask[pv]]) for arm, mask in masks.items()}


def verify_original(original, cached, view):
    """The cached original PV scores are a check on both subject order and voxel extraction."""
    if original.shape != cached.shape:
        raise ValueError(f"{view}: original PV and cached feature shapes differ")
    # Eigenvectors can differ by sign between otherwise equivalent eigensolver runs.
    sign = np.where(np.sum(original * cached, axis=0) < 0, -1, 1)
    relative = np.linalg.norm(original * sign - cached, axis=0) / np.maximum(np.linalg.norm(cached, axis=0), 1e-8)
    if not np.isfinite(relative).all() or relative.max() > 1e-3:
        raise ValueError(f"{view}: original PV features did not reproduce Stage 156")
    return float(relative.max())


def score_pair(features, crops, remove):
    v, pv = PAIR
    directional = P.pair_rows(features, crops, v, pv, remove)
    forward, reverse = (directional[key]["counts"] for key in ("V>PV", "PV>V"))
    return {
        "counts": [min(a, b) for a, b in zip(forward, reverse)],
        "null": max(directional[key]["counts"][0] for key in ("V>PV|null", "PV>V|null")),
        "directional": directional,
    }


def interpret(arms):
    original = arms["original"]["passes"]["global_removed"]["counts"][0]
    gap = arms["gap"]["passes"]["global_removed"]["counts"][0]
    controls = [arms[f"control_{seed}"]["passes"]["global_removed"]["counts"][0] for seed in CONTROL_SEEDS]
    if original == 0 or any(arm["passes"]["global_removed"]["null"] for arm in arms.values()):
        return "unresolved: original signal absent or shuffle check above zero"
    if min(controls) >= 2 and gap <= min(controls) - 2:
        return "less sharing with the gap than every size-matched control"
    if gap >= 1 and gap >= median(controls) - 1:
        return "sharing remains beyond the rim at roughly the size-matched level"
    return "unresolved"


def run(args):
    from joblib import Parallel, delayed

    reference = json.loads(args.reference.read_text())
    anat = reference["sets"]["ANAT"]
    crops = anat["crops"]
    with np.load(args.masks) as archive:
        masks, rim = masks_for(archive["V"].astype(bool), archive["PV"].astype(bool))
    with np.load(args.work / "inputs.npz") as cached:
        acquisition = cached["acq"]
        rows = cohort(args.bank, args.manifest, args.anchors, args.freesurfer, acquisition)
        if len(rows) != reference["subjects"]:
            raise ValueError("The reconstructed cohort size differs from Stage 161")
        base = {f"{c}_{v}": P.residualized(cached[f"feat__{c}_{v}"], acquisition)
                for c in crops if c != "PV" for v in P.VIEWS}
        by_arm = {arm: dict(base) for arm in masks}
        parity = {}
        for view in P.VIEWS:
            features = features_for(args.bank, view, rows, masks)
            parity[view] = verify_original(features["original"], cached[f"feat__PV_{view}"], view)
            for arm, matrix in features.items():
                # The verified cached matrix makes the reference comparison exact.
                use = cached[f"feat__PV_{view}"] if arm == "original" else matrix
                by_arm[arm][f"PV_{view}"] = P.residualized(use, acquisition)

    arms = {arm: {"voxels": int(mask.sum()), "rim_voxels": int((mask & rim).sum()), "passes": {}}
            for arm, mask in masks.items()}
    for name, remove in (("raw", False), ("global_removed", True)):
        results = Parallel(n_jobs=args.jobs)(
            delayed(score_pair)(features, crops, remove) for features in by_arm.values()
        )
        for arm, result in zip(arms, results):
            arms[arm]["passes"][name] = result
        expected = anat["passes"][name]["shared"]["V-PV"]
        found = arms["original"]["passes"][name]
        if any(found[key] != expected[key] for key in ("counts", "null")):
            raise ValueError(f"Original V–PV score did not reproduce Stage 161 in the {name} pass")
        print(f"{name}: " + ", ".join(f"{arm} {result['counts']}" for arm, result in zip(arms, results)), flush=True)

    report = {"subjects": len(rows), "gap_voxels": 1, "spacing_mm": 2, "r2_thresholds": P.LINES,
              "original_pca_relative_error": parity, "arms": arms, "interpretation": interpret(arms)}
    text = json.dumps(report, indent=2) + "\n"
    if RA.SUBJECT_ID.search(text):
        raise ValueError("Report contains text shaped like a subject ID")
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(args.out)
    print(report["interpretation"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "work", "bank", "masks", "reference"):
        parser.add_argument(name, type=Path)
    for name in ("manifest", "anchors", "freesurfer"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    run(args)


if __name__ == "__main__":
    main()
