"""Stage 137, step A (rules in HANDOFF section 6, written 5 Dec about 18:55, before this code ran): the geometry gate.
Does each region crop of the main bank's images show the factors S12 assumed, and nothing else? No training.

Per crop and view, the crop's raw voxels are reduced to 64 principal components fitted on the training subjects, then
read by kernel ridge (stage 96's grid, penalty and width by 3-fold CV inside each of 5 folds) on the evaluation
subjects:
  shows f   R2 of factor f (standardized)
  leaks f   for a factor outside the crop's set, R2 of f's part not explained by the crop's own true factors (kernel
            ridge on those factors, cross-fitted over the same folds)

    python crop_gate.py run OUT_JSON [--split test|val] [--jobs 8]
    python crop_gate.py rules OUT_JSON [--summary TXT]
"""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
BANK = D / "bank_causal_nofield_fixedpos"
NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
COLUMNS = [0, 1, 2, 5, 6, 7, 8]  # bank.CAUSAL_FACTORS' keys, in that order
GLOBAL = ["brain", "thickness", "sulcal", "lr"]
LESION_VOXEL = (27, 22, 37)  # bank.FIXED_CENTRE
TEMPORAL_CENTRES = ((-0.30, 0.05, -0.35), (0.30, 0.05, -0.35))
CROPS = {"V": ["ventricle"], "L": ["burden"], "T": ["temporal"] + GLOBAL, "C": GLOBAL}
VIEWS = {"T1": "t1_04", "FLAIR": "flair"}
GRID = {"alpha": [1e-3, 1e-2, 1e-1, 1.0], "gamma": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}
COMPONENTS = 64
SHOWS, LEAKS = 0.50, 0.10


def coords(res=64):
    g = np.linspace(-1, 1, res)
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)


def masks(res=64, revision=0):
    """The four crops as boolean 64^3 masks (HANDOFF stage 137). Revision 1 is the gate's one allowed revision, chosen
    on the validation subjects (5 Dec about 19:05) after the first gate failed: V keeps only the right ventricle, away
    from the lesion; L is the thinnest shell tried (its brain leak was lowest); T leaves out everything within .32 of
    the centre (the ventricles); C is unchanged."""
    xyz = coords(res)
    dist = np.linalg.norm(xyz, axis=-1)
    near = np.linalg.norm(xyz - xyz[LESION_VOXEL], axis=-1)
    temporal = np.zeros(dist.shape, bool)
    for centre in TEMPORAL_CENTRES:
        temporal |= np.linalg.norm(xyz - np.array(centre), axis=-1) < 0.25
    if revision == 1:
        return {
            "V": (dist < 0.30) & (xyz[..., 0] > 0.08),
            "L": (near < 0.17) & (dist > 0.29) & (dist < 0.34),
            "T": temporal & (dist > 0.32),
            "C": (xyz[..., 2] > 0.35) & (dist < 0.80),
        }
    return {
        "V": (dist < 0.30) & (near >= 0.17),
        "L": (near < 0.17) & (dist > 0.29) & (dist < 0.40),
        "T": temporal,
        "C": (xyz[..., 2] > 0.35) & (dist < 0.80),
    }


def crop_features(view, mask, split, components=COMPONENTS):
    """The crop's voxels, centred and projected on the training subjects' top principal components."""
    train = np.load(BANK / f"train_{view}.npy", mmap_mode="r")
    held = np.load(BANK / f"{split}_{view}.npy", mmap_mode="r")
    xt = np.asarray(train[:, mask], np.float32)
    xh = np.asarray(held[:, mask], np.float32)
    mean = xt.mean(0)
    xt -= mean
    xh -= mean
    gram = xt @ xt.T  # subjects x subjects, cheaper than the voxels' covariance
    vals, vecs = np.linalg.eigh(gram.astype(np.float64))
    order = np.argsort(vals)[::-1][:components]
    basis = (xt.T @ vecs[:, order]) / np.sqrt(np.maximum(vals[order], 1e-12))  # voxels x components, orthonormal
    return (xh @ basis).astype(np.float64)


def standardized(x):
    x = np.asarray(x, np.float64)
    sd = x.std(0)
    return (x - x.mean(0)) / np.where(sd > 0, sd, 1.0)


def kernel_r2(features, target, seed=0):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

    target = standardized(target.reshape(-1, 1))[:, 0]
    folds = KFold(5, shuffle=True, random_state=seed)
    pred = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3), standardized(features), target,
                             cv=folds)
    return float(1 - np.mean((target - pred) ** 2) / target.var())


def residual(target, given, seed=0):
    """target minus its cross-fitted kernel-ridge prediction from the true factors `given` (same folds)."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

    target = standardized(target.reshape(-1, 1))[:, 0]
    folds = KFold(5, shuffle=True, random_state=seed)
    pred = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3), standardized(given), target,
                             cv=folds)
    return target - pred


def one(crop, view, split, revision=0):
    mask = masks(revision=revision)[crop]
    z = np.load(BANK / f"{split}_zc.npy")[:, COLUMNS].astype(np.float64)
    feats = crop_features(VIEWS[view], mask, split)
    own = [NAMES.index(f) for f in CROPS[crop]]
    row = {"voxels": int(mask.sum()), "shows": {}, "leaks": {}}
    for j, name in enumerate(NAMES):
        row["shows"][name] = kernel_r2(feats, z[:, j])
        if j not in own:
            row["leaks"][name] = kernel_r2(feats, residual(z[:, j], z[:, own]))
    return crop, view, row


def run(out, split, jobs, revision=0):
    from joblib import Parallel, delayed

    rows = Parallel(n_jobs=jobs, backend="loky")(delayed(one)(c, v, split, revision) for c in CROPS for v in VIEWS)
    report = {"split": split, "revision": revision, "crops": {c: {} for c in CROPS}}
    for crop, view, row in rows:
        report["crops"][crop][view] = row
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def verdict(report):
    checks = {}
    for view in VIEWS:
        v, l, t, c = (report["crops"][k][view] for k in ("V", "L", "T", "C"))
        checks[f"V {view}"] = v["shows"]["ventricle"] >= SHOWS and all(x < LEAKS for x in v["leaks"].values())
        checks[f"L {view}"] = l["shows"]["burden"] >= SHOWS and all(
            x < LEAKS for k, x in l["leaks"].items() if k != "ventricle")
        checks[f"T {view}"] = t["shows"]["temporal"] >= SHOWS
        checks[f"C {view}"] = sum(c["shows"][g] >= SHOWS for g in GLOBAL) >= 3 and all(
            c["leaks"][k] < LEAKS for k in ("ventricle", "burden", "temporal"))
    return checks, all(checks.values())


def rules(path, summary=None):
    report = json.loads(Path(path).read_text())
    checks, passes = verdict(report)
    lines = [f"== Stage 137, step A: the geometry gate ({report['split']} subjects, crop revision {report.get('revision', 0)}; kernel R2 from 64 components of each "
             f"crop's voxels)",
             "   crop/view   voxels  " + " ".join(f"{n[:9]:>9s}" for n in NAMES)]
    for crop in CROPS:
        for view in VIEWS:
            row = report["crops"][crop][view]
            cells = []
            for n in NAMES:
                s = f"{row['shows'][n]:+.2f}"
                if n in row["leaks"]:
                    s += f"({row['leaks'][n]:+.2f})"
                cells.append(f"{s:>9s}" if n not in row["leaks"] else f"{s:>13s}")
            lines.append(f"   {crop} {view:6s} {row['voxels']:7d}  " + " ".join(cells))
    lines.append("   (each cell: R2 of the factor; in brackets, for factors outside the crop's set, R2 of its part not "
                 "explained by the crop's own factors: the leak)")
    lines.append("   checks: " + ", ".join(f"{k} {'ok' if v else 'FAILS'}" for k, v in checks.items()))
    lines.append(f"   gate: {'passes' if passes else 'fails'}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return checks, passes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--split", choices=("test", "val"), default="test")
    r.add_argument("--jobs", type=int, default=8)
    r.add_argument("--revision", type=int, choices=(0, 1), default=0)
    q = sub.add_parser("rules")
    q.add_argument("out", type=Path)
    q.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "run":
        run(a.out, a.split, a.jobs, a.revision)
    else:
        rules(a.out, a.summary)


if __name__ == "__main__":
    main()
