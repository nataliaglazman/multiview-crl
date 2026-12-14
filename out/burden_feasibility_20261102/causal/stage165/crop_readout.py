"""Stage 165 (rules in HANDOFF section 6, written 8 Dec 18:40, amended 18:38 before any code ran): why ADNI's crops read
their own anatomy weakly. Each arm changes one thing from stage 156's crop features (A0: the population crop, 64
components): A1 256 components; A2 the crop's intensity quantiles, mean and sd (position-free); A3 the crop dilated by 2
voxels; A4 the person's own crop, summarised as A2. Synthetic control first (S165): every subject's scans moved by a
random whole-voxel shift, so misalignment is known to be there.

    python crop_readout.py synthetic OUT.json [--jobs 4]       PC: stage 145's crops on the 64^3 bank (rule S165)
    python crop_readout.py synthetic-r1 OUT.json [--jobs 4]    PC: revision 1's moved crops M1, M2 (rule S165r)
    python crop_readout.py adni OUT.json WORK156 SCORE156 BANK SEGS [--jobs 16]   cluster: rule R165 (revision 1)
    python crop_readout.py rules [--synthetic OUT.json] [--synthetic-r1 OUT.json] [--adni OUT.json] [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crop_gate as G  # noqa: E402

SEED = 165
MAX_SHIFT = 2
QUANTILES = np.arange(5, 100, 5)
DILATE = 2
COMPONENTS = {"A0": 64, "A1": 256, "A3": 64}
OWN_SYN = {"V": "ventricle", "L": "burden", "T": "temporal", "C": "thickness"}
DROP, HALF, A4_TOLERANCE = 0.10, 0.5, 0.02


def shifts(n, seed=SEED, tag=0):
    """One whole-voxel shift per subject, up to MAX_SHIFT on each axis (the same for both scans)."""
    return np.random.default_rng([seed, tag]).integers(-MAX_SHIFT, MAX_SHIFT + 1, size=(n, 3))


def moved(volume, shift):
    return np.roll(volume, tuple(int(x) for x in shift), axis=(0, 1, 2))


def components(train, rows, k):
    """Stage 137's crop features: the training rows' top k principal components (at most their rank), applied to rows."""
    xt = np.asarray(train, np.float32)
    mean = xt.mean(0)
    xt = xt - mean
    vals, vecs = np.linalg.eigh((xt @ xt.T).astype(np.float64))
    order = np.argsort(vals)[::-1]
    keep = order[vals[order] > 1e-6 * vals[order[0]]][:k]
    basis = (xt.T @ vecs[:, keep]) / np.sqrt(vals[keep])
    return ((np.asarray(rows, np.float32) - mean) @ basis).astype(np.float64)


def summary(values):
    """Position-free: each subject's crop intensities as quantiles (5th to 95th, steps of 5), mean and sd."""
    rows = []
    for v in values:
        v = np.asarray(v, np.float64)
        rows.append(np.concatenate([np.percentile(v, QUANTILES), [v.mean(), v.std()]]))
    return np.array(rows)


def gather(arr, shift, mask):
    """Each subject's voxels in mask after its shift: (n, voxels)."""
    return np.stack([moved(np.asarray(arr[i], np.float32), shift[i])[mask] for i in range(len(arr))])


def own_values(arr, shift, mask):
    """The person's own crop: the mask moved with the subject, read on the moved scan."""
    return [moved(np.asarray(arr[i], np.float32), shift[i])[moved(mask, shift[i])] for i in range(len(arr))]


def synthetic_arms(view, mask, brain, split="test"):
    """Every arm's features on the held-out split, shifted, plus A0 and A2 unshifted."""
    from scipy import ndimage

    key = G.VIEWS[view]
    train = np.load(G.BANK / f"train_{key}.npy", mmap_mode="r")
    held = np.load(G.BANK / f"{split}_{key}.npy", mmap_mode="r")
    s_tr, s_he = shifts(len(train), tag=1), shifts(len(held), tag=2)
    z_tr, z_he = np.zeros_like(s_tr), np.zeros_like(s_he)
    wide = ndimage.binary_dilation(mask, iterations=DILATE) & brain
    out = {}
    x_tr, x_he = gather(train, s_tr, mask), gather(held, s_he, mask)
    out["A0"] = components(x_tr, x_he, COMPONENTS["A0"])
    out["A1"] = components(x_tr, x_he, COMPONENTS["A1"])
    out["A2"] = summary(x_he)
    out["A3"] = components(gather(train, s_tr, wide), gather(held, s_he, wide), COMPONENTS["A3"])
    out["A4"] = summary(own_values(held, s_he, mask))
    u_tr, u_he = gather(train, z_tr, mask), gather(held, z_he, mask)
    out["A0_unshifted"] = components(u_tr, u_he, COMPONENTS["A0"])
    out["A2_unshifted"] = summary(u_he)
    return out, {"voxels": int(mask.sum()), "dilated_voxels": int(wide.sum())}


def synthetic_one(crop, view, split="test"):
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    mask = G.masks(revision=1)[crop]
    brain = (np.load(G.BANK / "train_t1_04.npy", mmap_mode="r")[:200] != 0).mean(0) >= 0.5
    arms, info = synthetic_arms(view, mask, brain, split)
    z = np.load(G.BANK / f"{split}_zc.npy")[:, G.COLUMNS].astype(np.float64)
    target = z[:, G.NAMES.index(OWN_SYN[crop])]
    return crop, view, dict(info, r2={arm: G.kernel_r2(x, target) for arm, x in arms.items()},
                            widths={arm: int(x.shape[1]) for arm, x in arms.items()})


def synthetic(out, jobs):
    from joblib import Parallel, delayed

    rows = Parallel(n_jobs=jobs, backend="loky")(delayed(synthetic_one)(c, v) for c in OWN_SYN for v in G.VIEWS)
    report = {"stage": 165, "part": "synthetic", "max_shift": MAX_SHIFT, "own": OWN_SYN, "crops": {}}
    for crop, view, row in rows:
        report["crops"].setdefault(crop, {})[view] = row
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


# --- revision 1 (HANDOFF, 8 Dec 18:46, after S165's result): moved crops -------------------------------------------

SEARCH = 3  # M2's search, voxels on each axis
MAX_OFFSET = 4  # M1's clip on ADNI, voxels on each axis
RECOVER_M1, RECOVER_M2 = 0.8, 0.5


def offsets_grid(radius):
    g = np.arange(-radius, radius + 1)
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)


def gather_at(volume, coords, offset, wrap):
    """volume's values at coords + offset (coords (m, 3) voxel indices). wrap: modular indexing (np.roll's frame);
    otherwise 0 outside the box."""
    shape = np.array(volume.shape)
    c = coords + np.asarray(offset, int)
    if wrap:
        c = np.mod(c, shape)
        return np.asarray(volume[c[:, 0], c[:, 1], c[:, 2]])
    inside = np.all((c >= 0) & (c < shape), axis=1)
    out = np.zeros(len(c), np.float32)
    cc = c[inside]
    out[inside] = volume[cc[:, 0], cc[:, 1], cc[:, 2]]
    return out


def best_offset(volume, coords, template_values, radius=SEARCH, wrap=False):
    """The offset (at most radius on each axis) at which the volume over coords + offset correlates best with the
    template's values over coords."""
    t = np.asarray(template_values, np.float64)
    t = t - t.mean()
    tn = np.linalg.norm(t)
    best, score = np.zeros(3, int), -np.inf
    for o in offsets_grid(radius):
        v = gather_at(volume, coords, o, wrap).astype(np.float64)
        v = v - v.mean()
        n = np.linalg.norm(v)
        if n == 0 or tn == 0:
            continue
        r = float(v @ t) / (n * tn)
        if r > score:
            score, best = r, o
    return best


def moved_rows(arr, shift, coords, offsets, wrap):
    """Each subject's crop voxels with the crop moved by its offset; the subject's scan first moved by its shift (the
    synthetic misalignment; zeros on ADNI)."""
    rows = []
    for i in range(len(arr)):
        vol = np.asarray(arr[i], np.float32)
        if shift is not None:
            vol = moved(vol, shift[i])
        rows.append(gather_at(vol, coords, offsets[i], wrap))
    return np.stack(rows)


def template_offsets(arr, shift, coords, template_values, wrap):
    out = []
    for i in range(len(arr)):
        vol = np.asarray(arr[i], np.float32)
        if shift is not None:
            vol = moved(vol, shift[i])
        out.append(best_offset(vol, coords, template_values, SEARCH, wrap))
    return np.array(out)


def synthetic_r1_one(crop, split="test"):
    """S165r for one crop: A0 and A0 unshifted, A1, M1 (the crop moved by the true shift) and M2 (moved by the T1
    template match), both scans; the offsets come from T1 and serve both scans."""
    import os

    from scipy import ndimage

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    mask = G.masks(revision=1)[crop]
    coords = np.argwhere(mask)
    wide = np.argwhere(ndimage.binary_dilation(mask, iterations=DILATE))
    t1_tr = np.load(G.BANK / "train_t1_04.npy", mmap_mode="r")
    t1_he = np.load(G.BANK / f"{split}_t1_04.npy", mmap_mode="r")
    s_tr, s_he = shifts(len(t1_tr), tag=1), shifts(len(t1_he), tag=2)
    total = np.zeros(mask.shape, np.float64)
    for i in range(len(t1_tr)):
        total += moved(np.asarray(t1_tr[i], np.float32), s_tr[i])
    template = (total / len(t1_tr))[wide[:, 0], wide[:, 1], wide[:, 2]]
    m2_tr = template_offsets(t1_tr, s_tr, wide, template, wrap=True)
    m2_he = template_offsets(t1_he, s_he, wide, template, wrap=True)
    zeros_tr, zeros_he = np.zeros_like(s_tr), np.zeros_like(s_he)
    z = np.load(G.BANK / f"{split}_zc.npy")[:, G.COLUMNS].astype(np.float64)
    target = z[:, G.NAMES.index(OWN_SYN[crop])]
    out = {"voxels": int(mask.sum()), "m2_exact": float(np.mean(np.all(m2_he == s_he, axis=1))),
           "m2_error_voxels": float(np.median(np.abs(m2_he - s_he).sum(1))), "views": {}}
    for view, key in G.VIEWS.items():
        tr = np.load(G.BANK / f"train_{key}.npy", mmap_mode="r")
        he = np.load(G.BANK / f"{split}_{key}.npy", mmap_mode="r")
        x_tr, x_he = moved_rows(tr, s_tr, coords, zeros_tr, True), moved_rows(he, s_he, coords, zeros_he, True)
        arms = {"A0": components(x_tr, x_he, 64), "A1": components(x_tr, x_he, 256)}
        arms["A0_unshifted"] = components(moved_rows(tr, None, coords, zeros_tr, True),
                                          moved_rows(he, None, coords, zeros_he, True), 64)
        arms["M1"] = components(moved_rows(tr, s_tr, coords, s_tr, True), moved_rows(he, s_he, coords, s_he, True), 64)
        arms["M2"] = components(moved_rows(tr, s_tr, coords, m2_tr, True), moved_rows(he, s_he, coords, m2_he, True),
                                64)
        out["views"][view] = {arm: G.kernel_r2(x, target) for arm, x in arms.items()}
    return crop, out


def synthetic_r1(out, jobs):
    from joblib import Parallel, delayed

    rows = Parallel(n_jobs=jobs, backend="loky")(delayed(synthetic_r1_one)(c) for c in OWN_SYN)
    report = {"stage": 165, "part": "synthetic, revision 1", "max_shift": MAX_SHIFT, "search": SEARCH, "own": OWN_SYN,
              "crops": {c: row for c, row in rows}}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def lower_r1(report, crop, arm):
    return min(v[arm] for v in report["crops"][crop]["views"].values())


def verdict_s165r(report):
    crops = list(report["own"])
    med = {arm: float(np.median([lower_r1(report, c, arm) for c in crops]))
           for arm in ("A0_unshifted", "A0", "A1", "M1", "M2")}
    drop = med["A0_unshifted"] - med["A0"]
    m1 = drop > 0 and med["M1"] - med["A0"] >= RECOVER_M1 * drop
    m2 = drop > 0 and med["M2"] - med["A0"] >= RECOVER_M2 * drop
    return ("passes" if m1 else "fails"), m2, drop, med


# --- ADNI (revision 1) -------------------------------------------------------------------------------------------------

OWN_ADNI = {"MT": "MTL", "V": "VENT", "PV": "WMH", "LT": "THICK", "CX": "THICK", "DG": "DGM"}
REFERENCE = {"MT": "MTL", "V": "VENT", "LT": "THICK", "CX": "THICK", "DG": "DGM"}  # WMH has no segmentation volume
SEG_GRID = (181, 217, 181)
SEG_AFFINE = np.array([[1.0, 0, 0, -90], [0, 1.0, 0, -126], [0, 0, 1.0, -72], [0, 0, 0, 1]])
SEG_DICE = 0.80
PARITY = 0.02
ARMS_ADNI = ("A0", "A1", "M1", "M2")
LIFT, LIFT_PAIR, LIFT_COUNT = 0.10, 0.05, 4
C_HIGH, C_LOW = 0.60, 0.40
REF_MIN = 15  # crash guard: fewer kept subjects with a usable segmentation and the reference C is not computed


def to_bank(binary):
    """A 1 mm map on the bank's 2 mm 96^3 grid, as stage 156's crops.to_bank: each 2^3 block's mean, the centre box."""
    import adni_bank as B

    mean, _ = B.block_mean(np.asarray(binary, np.float32), np.ones(binary.shape, bool), 2)
    return B.centre_box(mean, 96)


def seg_labels():
    crops = json.loads((HERE / "crops.json").read_text())["crops"]
    sets = {c: sorted(int(k) for k in (v["labels"] or {})) for c, v in crops.items() if v.get("labels")}
    extra = json.loads((HERE / "seg_labels.json").read_text())
    groups = {"VENT": extra["vent"], "MTL": sets["MT"], "DGM": sets["DG"], "THICK": extra["cortical"]}
    return sets, groups


def seg_summary(path, sets, bank, split, row):
    """From one subject's segmentation: each crop's own centroid on the 2 mm grid (labels' blocks at least half
    labelled), the labelled region's Dice with the T1's brain, and every label's 1 mm voxel count. None if unusable."""
    import nibabel as nib

    if not Path(path).exists():
        return None
    img = nib.load(str(path))
    if img.shape != SEG_GRID or not np.allclose(img.affine, SEG_AFFINE):
        return None
    lab = np.asarray(img.dataobj).astype(np.int32)
    counts = np.bincount(lab.ravel(), minlength=256)[:256]
    lut = np.zeros(max(256, lab.max() + 1), np.int16)
    order = list(sets)
    for j, c in enumerate(order):
        lut[sets[c]] = j + 1
    which = lut[lab]
    centroids = {}
    for j, c in enumerate(order):
        m = to_bank(which == j + 1) >= 0.5
        centroids[c] = np.argwhere(m).mean(0) if m.any() else np.full(3, np.nan)
    labelled = to_bank(lab != 0) >= 0.5
    brain = np.asarray(np.load(Path(bank) / f"{split}_t1.npy", mmap_mode="r")[row]) != 0
    dice = float(2 * (labelled & brain).sum() / max(labelled.sum() + brain.sum(), 1))
    return {"centroids": centroids, "dice": dice, "counts": counts}


def bank_order(bank, geometry):
    """Stage 156's cached rows as bank rows: every bank subject's brain-mask size and centroid in both scans
    (name_content.geometry_of, as stage 156 computed them), matched exactly to the cached geometry rows."""
    import name_content as N

    table = {}
    for split in ("train", "val", "test"):
        ids = np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        arrays = [np.load(Path(bank) / f"{split}_{k}.npy", mmap_mode="r") for k in N.BANK_VIEWS]
        for i, s in enumerate(ids):
            key = tuple(sum((N.geometry_of(a[i]) for a in arrays), []))
            table.setdefault(key, []).append((split, i, s))
    out = []
    for g in np.asarray(geometry, np.float64):
        hits = table.get(tuple(float(x) for x in g), [])
        if len(hits) != 1:
            raise SystemExit(f"a cached geometry row matches {len(hits)} bank subjects; the order cannot be rebuilt")
        out.append(hits[0])
    return out


def m1_offsets(summaries, subjects, train, crops):
    """Per crop: each subject's offset (rounded own centroid minus the training subjects' mean, clipped), 0 where the
    segmentation is missing, overlaps the scan poorly, or lacks the crop. PV moves with V."""
    def usable(s):
        r = summaries.get(s)
        return r is not None and r["dice"] >= SEG_DICE
    out = {}
    for c in crops:
        src = "V" if c == "PV" else c
        ref = np.array([summaries[s]["centroids"][src] for s in train if usable(s)], np.float64).reshape(-1, 3)
        ref = ref[np.isfinite(ref).all(1)]
        offs = np.zeros((len(subjects), 3), int)
        if len(ref):
            mean = ref.mean(0)
            for i, s in enumerate(subjects):
                if usable(s):
                    cen = summaries[s]["centroids"][src]
                    if np.isfinite(cen).all():
                        offs[i] = np.clip(np.round(cen - mean), -MAX_OFFSET, MAX_OFFSET).astype(int)
        out[c] = offs
    return out


def m2_chunk(bank, rows, wide, templates):
    out = []
    for split, i in rows:
        vol = np.asarray(np.load(Path(bank) / f"{split}_t1.npy", mmap_mode="r")[i], np.float32)
        out.append({c: best_offset(vol, wide[c], templates[c], SEARCH, wrap=False) for c in wide})
    return out


def moved_crop_rows(bank, view, rows, coords, offsets):
    """Each subject's crop voxels with the crop moved by its offset (0 outside the box)."""
    key = {"T1": "t1", "FLAIR": "flair"}[view]
    arrays = {sp: np.load(Path(bank) / f"{sp}_{key}.npy", mmap_mode="r") for sp in ("train", "val", "test")}
    out = {c: [] for c in coords}
    for n, (split, i) in enumerate(rows):
        vol = np.asarray(arrays[split][i], np.float32)
        for c in coords:
            out[c].append(gather_at(vol, coords[c], offsets[c][n], wrap=False))
    return {c: np.stack(v) for c, v in out.items()}


def read_groups(x, z, groups):
    import region_adni as RA

    out = {}
    for g, cols in groups.items():
        raw = [G.kernel_r2(x, z[:, j]) for j in cols]
        out[g] = RA.weighted(raw, z[:, cols].var(0)) if len(cols) > 1 else raw[0]
    return out


def oof_error(x, targets):
    """Each subject's mean absolute out-of-fold error over the target columns (the kernel readout's own folds)."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

    errs = []
    for j in range(targets.shape[1]):
        t = G.standardized(targets[:, j].reshape(-1, 1))[:, 0]
        pred = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), G.GRID, cv=3), G.standardized(x), t,
                                 cv=KFold(5, shuffle=True, random_state=0))
        errs.append(np.abs(t - pred))
    return np.mean(errs, 0)


def adni(out, work156, score156, bank, segs, jobs):
    from joblib import Parallel, delayed
    from scipy import ndimage
    from scipy.stats import spearmanr

    import region_adni as RA

    log = lambda m: print(m, flush=True)  # noqa: E731
    d = np.load(Path(work156) / "inputs.npz")
    z = np.asarray(d["z"], np.float64)
    groups = RA.column_groups()
    domain = np.load(Path(work156) / "parcels.npz")["domain"]
    anat = dict(np.load(HERE / "crops_anat.npz"))
    crops = [c for c in json.loads((HERE / "crops.json").read_text())["order"] if c in anat]
    order = bank_order(bank, d["geometry"])
    kept = [s for _, _, s in order]
    kept_rows = [(sp, i) for sp, i, _ in order]
    where = RA.bank_index(bank)
    train = [s for s, (sp, _) in where.items() if sp == "train"]
    log(f"order rebuilt: {len(kept)} rows matched")
    report = {"stage": 165, "part": "ADNI, revision 1", "subjects": len(kept), "crops": crops, "own": OWN_ADNI}

    # A0 (stage 156's features, recomputed) and its parity with stage 156's readouts
    vox, _ = RA.crop_voxels(bank, anat)
    feats = {"A0": {}, "A1": {}}
    for c in crops:
        for v in VIEWS:
            per = {sp: vox[(sp, v)][c] for sp in ("train", "val", "test")}
            rows_x = np.stack([per[sp][i] for sp, i in kept_rows])
            feats["A0"][(c, v)] = RA.pcs(per["train"], rows_x)
            feats["A1"][(c, v)] = components(per["train"], rows_x, COMPONENTS["A1"])
    del vox
    cached = json.loads(Path(score156).read_text())["sets"]["ANAT"]["step_a"]["regions"]
    res = Parallel(n_jobs=jobs, backend="loky")(
        delayed(read_groups)(feats["A0"][(c, v)], z, {OWN_ADNI[c]: groups[OWN_ADNI[c]]}) for c in OWN_ADNI for v in VIEWS)
    parity, k = {}, 0
    for c in OWN_ADNI:
        here = {}
        for v in VIEWS:
            here[v] = res[k][OWN_ADNI[c]]
            k += 1
        now, then = min(here.values()), min(cached[c][v]["raw"][OWN_ADNI[c]] for v in VIEWS)
        parity[c] = {"recomputed": now, "stage156": then, "ok": abs(now - then) <= PARITY}
    report["parity"] = parity
    report["features_match"] = {
        f"{c}_{v}": (float(np.max(np.abs(np.abs(feats["A0"][(c, v)]) - np.abs(d[f"feat__{c}_{v}"]))))
                     if feats["A0"][(c, v)].shape == d[f"feat__{c}_{v}"].shape else None)
        for c in crops for v in VIEWS}
    log(f"parity: {parity}")
    if not all(p["ok"] for p in parity.values()):
        report["stopped"] = "A0 does not reproduce stage 156's readouts within .02"
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
        raise SystemExit(report["stopped"])

    # the segmentations: own centroids, overlap with the scan, label counts
    sets, cgroups = seg_labels()
    centroid_sets = {c: sets[c] for c in crops if c in sets}
    needed = sorted(set(train) | set(kept))
    t1 = {sp: np.load(Path(bank) / f"{sp}_t1.npy", mmap_mode="r") for sp in ("train", "val", "test")}
    summ = Parallel(n_jobs=jobs, backend="loky", batch_size=8)(
        delayed(seg_summary)(Path(segs) / s / f"{s}_seg.nii.gz", centroid_sets, bank, *where[s]) for s in needed)
    summaries = dict(zip(needed, summ))
    found = [s for s in kept if summaries[s] is not None]
    dices = np.array([summaries[s]["dice"] for s in found])
    report["segmentations"] = {"kept_with_one": len(found), "kept": len(kept),
                               "train_with_one": int(sum(summaries[s] is not None for s in train)), "train": len(train),
                               "dice_median": float(np.median(dices)) if len(dices) else None,
                               "dice_below": int(np.sum(dices < SEG_DICE))}
    log(f"segmentations: {report['segmentations']}")

    # offsets: M1 from the segmentation, M2 from the T1 template match
    fit_rows = [where[s] for s in train]
    m1_fit, m1_kept = m1_offsets(summaries, train, train, crops), m1_offsets(summaries, kept, train, crops)
    template = np.zeros((96, 96, 96), np.float64)
    for sp, i in fit_rows:
        template += np.asarray(t1[sp][i], np.float32)
    template /= len(fit_rows)
    match = [c for c in crops if c != "PV"]
    wide = {c: np.argwhere(ndimage.binary_dilation(anat[c], iterations=DILATE)) for c in match}
    templates = {c: template[w[:, 0], w[:, 1], w[:, 2]] for c, w in wide.items()}
    everyone = fit_rows + kept_rows
    chunks = [everyone[i:i + 32] for i in range(0, len(everyone), 32)]
    found_m2 = [o for part in Parallel(n_jobs=jobs, backend="loky")(
        delayed(m2_chunk)(bank, ch, wide, templates) for ch in chunks) for o in part]

    def m2_of(lo, hi):
        return {c: np.array([found_m2[n]["V" if c == "PV" else c] for n in range(lo, hi)]) for c in crops}
    m2_fit, m2_kept = m2_of(0, len(fit_rows)), m2_of(len(fit_rows), len(everyone))
    report["offsets"] = {
        c: {"M1_median_size": float(np.median(np.linalg.norm(m1_kept[c], axis=1))),
            "M1_zero": float(np.mean(np.all(m1_kept[c] == 0, axis=1))),
            "M2_median_size": float(np.median(np.linalg.norm(m2_kept[c], axis=1))),
            "M2_at_the_edge": float(np.mean(np.any(np.abs(m2_kept[c]) == SEARCH, axis=1))),
            "same": float(np.mean(np.all(m1_kept[c] == m2_kept[c], axis=1))),
            "median_distance": float(np.median(np.linalg.norm(m1_kept[c] - m2_kept[c], axis=1)))} for c in crops}
    log(f"offsets: {report['offsets']}")

    # M1 and M2 features
    coords = {c: np.argwhere(anat[c]) for c in crops}
    for arm, (fit_off, kept_off) in (("M1", (m1_fit, m1_kept)), ("M2", (m2_fit, m2_kept))):
        feats[arm] = {}
        for v in VIEWS:
            fit_x = moved_crop_rows(bank, v, fit_rows, coords, fit_off)
            kept_x = moved_crop_rows(bank, v, kept_rows, coords, kept_off)
            for c in crops:
                feats[arm][(c, v)] = components(fit_x[c], kept_x[c], 64)
        log(f"{arm} features built")

    # readouts: every arm, crop, scan and group
    tasks = [(arm, c, v) for arm in ARMS_ADNI for c in crops for v in VIEWS]
    res = Parallel(n_jobs=jobs, backend="loky")(delayed(read_groups)(feats[a][(c, v)], z, groups) for a, c, v in tasks)
    report["readouts"] = {a: {c: {} for c in crops} for a in ARMS_ADNI}
    for (a, c, v), r in zip(tasks, res):
        report["readouts"][a][c][v] = r
    log("readouts done")

    # the reference C: the segmentation's own volumes against FreeSurfer's columns
    usable = [n for n, s in enumerate(kept) if summaries[s] is not None and summaries[s]["dice"] >= SEG_DICE]
    ref = {}
    for g, ids in cgroups.items():
        if len(usable) < REF_MIN:
            ref[g] = {"r2": None, "n": len(usable), "labels": len(ids)}
            continue
        x = np.log1p(np.array([summaries[kept[n]]["counts"][ids] for n in usable], np.float64))
        ref[g] = {"r2": read_groups(x, z[usable], {g: groups[g]})[g], "n": len(usable), "labels": len(ids)}
    report["reference"] = ref
    log(f"reference: {ref}")

    # described: A0's out-of-fold error against the size of the M1 offset, T1 view
    rho = {}
    for c, g in OWN_ADNI.items():
        err = oof_error(feats["A0"][(c, "T1")], z[:, groups[g]])
        size = np.linalg.norm(m1_kept[c], axis=1)
        rho[c] = float(spearmanr(err, size).correlation) if size.std() > 0 else None
    report["error_vs_offset"] = rho
    text = json.dumps(report, indent=1)
    if RA.SUBJECT_ID.search(text):
        raise SystemExit("the report holds something shaped like a subject ID")
    Path(out).write_text(text + "\n")
    print("READOUT", out, flush=True)


def verdict_r165(report, m2_in):
    lo = lambda a, c: min(report["readouts"][a][c][v][OWN_ADNI[c]] for v in VIEWS)  # noqa: E731
    base = {c: lo("A0", c) for c in OWN_ADNI}
    arms = ["A1", "M1"] + (["M2"] if m2_in else [])
    gains = {a: {c: lo(a, c) - base[c] for c in OWN_ADNI} for a in arms}
    lifting = {a: float(np.median(list(g.values()))) for a, g in gains.items()
               if np.median(list(g.values())) >= LIFT and sum(x >= LIFT_PAIR for x in g.values()) >= LIFT_COUNT}
    if lifting:
        best = max(lifting, key=lifting.get)
        cause = {"A1": "too few features",
                 "M1": "misalignment, fixed by moving the crop onto the person's anatomy",
                 "M2": "misalignment, fixed by moving the crop onto the person's anatomy (without labels)"}[best]
        return cause, gains, None
    refs = [report["reference"][g]["r2"] for g in REFERENCE.values()]
    if any(r is None for r in refs):
        return "unresolved (too few usable segmentations for the reference)", gains, None
    c_med = float(np.median(refs))
    if c_med >= C_HIGH:
        return "the image carries the anatomy but no crop reading here gets it (unresolved)", gains, c_med
    if c_med < C_LOW:
        return "the labels limit any image readout", gains, c_med
    return "unresolved", gains, c_med


VIEWS = ("T1", "FLAIR")


def lower(report, crop, arm):
    return min(row["r2"][arm] for row in report["crops"][crop].values())


def verdict_s165(report):
    crops = list(report["own"])
    med = {arm: float(np.median([lower(report, c, arm) for c in crops]))
           for arm in ("A0", "A1", "A2", "A3", "A4", "A0_unshifted", "A2_unshifted")}
    drop = med["A0_unshifted"] - med["A0"]
    best = max(med["A2"], med["A3"])
    checks = {"the shift lowers A0 by at least .10": drop >= DROP,
              "A2 or A3 wins back at least half the drop": drop > 0 and best - med["A0"] >= HALF * drop,
              "A4 reads within .02 of unshifted A2": med["A4"] >= med["A2_unshifted"] - A4_TOLERANCE}
    return ("passes" if all(checks.values()) else "fails"), checks, med


def rules(synthetic_path=None, summary_path=None, synthetic_r1_path=None, adni_path=None):
    lines = ["== Stage 165: why ADNI's crops read their own anatomy weakly; synthetic control first (rule S165)"]
    if synthetic_path and Path(synthetic_path).exists():
        rep = json.loads(Path(synthetic_path).read_text())
        arms = ("A0_unshifted", "A0", "A1", "A2_unshifted", "A2", "A3", "A4")
        lines.append(f"-- synthetic: every subject moved up to {rep['max_shift']} voxels per axis; own readout, kernel "
                     "R2, the lower scan")
        lines.append("   crop (own)          " + " ".join(f"{a:>12s}" for a in arms))
        for c, f in rep["own"].items():
            lines.append(f"   {c} ({f:12s})     " + " ".join(f"{lower(rep, c, a):+12.2f}" for a in arms))
        word, checks, med = verdict_s165(rep)
        lines.append("   median              " + " ".join(f"{med[a]:+12.2f}" for a in arms))
        for k, ok in checks.items():
            lines.append(f"   {'yes' if ok else 'NO '}  {k}")
        lines.append(f"rule S165: {word}")
    if synthetic_r1_path and Path(synthetic_r1_path).exists():
        rep = json.loads(Path(synthetic_r1_path).read_text())
        arms = ("A0_unshifted", "A0", "A1", "M1", "M2")
        lines.append(f"-- revision 1, synthetic: shifts up to {rep['max_shift']} voxels; M2 searches up to "
                     f"{rep['search']}; own readout, kernel R2, the lower scan")
        lines.append("   crop (own)          " + " ".join(f"{a:>12s}" for a in arms) + "   M2 exact  M2 error")
        for c, f in rep["own"].items():
            row = rep["crops"][c]
            lines.append(f"   {c} ({f:12s})     " + " ".join(f"{lower_r1(rep, c, a):+12.2f}" for a in arms)
                         + f"   {row['m2_exact']:8.2f}  {row['m2_error_voxels']:8.1f}")
        word, m2, drop, med = verdict_s165r(rep)
        lines.append("   median              " + " ".join(f"{med[a]:+12.2f}" for a in arms))
        lines.append(f"   A0's drop {drop:+.2f}; M1 wins back {med['M1'] - med['A0']:+.2f} (needs {RECOVER_M1 * drop:+.2f}); "
                     f"M2 wins back {med['M2'] - med['A0']:+.2f} (needs {RECOVER_M2 * drop:+.2f})")
        lines.append(f"rule S165r: {word}; M2 {'enters' if m2 else 'does not enter'} the ADNI rule")
    if adni_path and Path(adni_path).exists():
        rep = json.loads(Path(adni_path).read_text())
        m2_in = bool(synthetic_r1_path and Path(synthetic_r1_path).exists()
                     and verdict_s165r(json.loads(Path(synthetic_r1_path).read_text()))[1])
        lines.append(f"-- ADNI (revision 1): {rep['subjects']} subjects; own readout, kernel R2, the lower scan")
        if rep.get("stopped"):
            lines.append(f"   STOPPED: {rep['stopped']}")
        for c, p_ in rep["parity"].items():
            lines.append(f"   parity {c}: recomputed {p_['recomputed']:+.3f}, stage 156 {p_['stage156']:+.3f}"
                         f" ({'ok' if p_['ok'] else 'NO'})")
        if "readouts" in rep:
            sg = rep["segmentations"]
            dm = "-" if sg["dice_median"] is None else f"{sg['dice_median']:.3f}"
            n_ref = next(iter(rep["reference"].values()))["n"] if rep["reference"] else 0
            lines.append(f"   segmentations: {sg['kept_with_one']} of {sg['kept']} kept subjects, {sg['train_with_one']}"
                         f" of {sg['train']} training subjects; scan overlap median {dm}, "
                         f"{sg['dice_below']} below {SEG_DICE}; {n_ref} usable for the reference")
            lines.append("   crop (own)       " + " ".join(f"{a:>7s}" for a in ARMS_ADNI) + "   C (reference)")
            for c, g in OWN_ADNI.items():
                vals = [min(rep["readouts"][a][c][v][g] for v in VIEWS) for a in ARMS_ADNI]
                ref = rep["reference"].get(g, {}).get("r2") if c in REFERENCE else None
                lines.append(f"   {c:3s} ({g:6s})     " + " ".join(f"{x:+7.2f}" for x in vals)
                             + (f"   {ref:+.2f}" if ref is not None else "   -"))
            for c, o in rep["offsets"].items():
                lines.append(f"   offsets {c}: M1 median {o['M1_median_size']:.1f} voxels ({o['M1_zero']:.0%} zero); "
                             f"M2 median {o['M2_median_size']:.1f} ({o['M2_at_the_edge']:.0%} at the search edge); "
                             f"same {o['same']:.0%}, apart {o['median_distance']:.1f}")
            lines.append("   A0's error against the M1 offset size (Spearman, T1): "
                         + ", ".join(f"{c} {r:+.2f}" for c, r in rep["error_vs_offset"].items() if r is not None))
            cause, gains, c_med = verdict_r165(rep, m2_in)
            for a, g in gains.items():
                lines.append(f"   gain over A0, {a}: median {np.median(list(g.values())):+.3f}; "
                             + " ".join(f"{c} {x:+.2f}" for c, x in g.items()))
            if c_med is not None:
                lines.append(f"   reference C, median of the own pairs: {c_med:+.2f}")
            lines.append(f"rule R165 (revision 1; M2 {'in' if m2_in else 'described'}): {cause}")
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("out", type=Path)
    s.add_argument("--jobs", type=int, default=4)
    s1 = sub.add_parser("synthetic-r1")
    s1.add_argument("out", type=Path)
    s1.add_argument("--jobs", type=int, default=4)
    ad = sub.add_parser("adni")
    ad.add_argument("out", type=Path)
    ad.add_argument("work156", type=Path)
    ad.add_argument("score156", type=Path)
    ad.add_argument("bank", type=Path)
    ad.add_argument("segs", type=Path)
    ad.add_argument("--jobs", type=int, default=16)
    r = sub.add_parser("rules")
    r.add_argument("--synthetic", type=Path)
    r.add_argument("--synthetic-r1", type=Path)
    r.add_argument("--adni", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "synthetic":
        synthetic(a.out, a.jobs)
    elif a.cmd == "synthetic-r1":
        synthetic_r1(a.out, a.jobs)
    elif a.cmd == "adni":
        adni(a.out, a.work156, a.score156, a.bank, a.segs, a.jobs)
    else:
        rules(a.synthetic, a.summary, a.synthetic_r1, a.adni)


if __name__ == "__main__":
    main()
