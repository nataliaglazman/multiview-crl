"""Stage 211 (rules in causal/stage211/NOTES.md, written 14 Dec 16:03 before any code or result): on ADNI, does
3DINO-ViT, pretrained without labels on about 100,000 3D scans, read the medial temporal and deep grey own parts better
than the same network with random weights and better than the T1 intensity components (R211)?

Each subject's 2 mm T1 (background set to its lowest brain value, cropped to one box for every subject, 3DINO's
percentile window, resized to 112^3) goes through 3DINO-ViT, pretrained and with random weights (model seeds 0, 1, 2).
Each of its 343 tokens goes to the GEO16 parcel (stage 156's) holding most of its voxels; each parcel's tokens, side by
side without averaging (amendment A1), are reduced to 64 components (stage 156's pcs) and read with stage 156's kernel
readout. R211 compares each group's best parcel with the twin's best parcel and with the anatomical T1 components
(stage 156: .083 MTL, .137 DGM). Described: the parcels' averaged tokens (AVG16), the whole map (ALL), the class and mean
tokens.

Reused unchanged: stage 156's region_adni (load_work, column_groups, unique_parts, read_crop, pcs, bank_index, weighted)
and crop_gate (GRID, standardized), stage 179's score179 (subjects_156), and the repository's 3DINO adapter
(models/three_dino.py; on the cluster its copy three_dino.py).

    python score211.py export --repo 3DINO --weights PTH --out DIR      (PC: the backbone, and its fingerprint)
    python score211.py OUT.json --work WORK --bank BANK --cached156 SCORE156.json --encoder DIR --repo 3DINO
        --parity DIR/parity211.json [--exports156 ... --freesurfer ...] [--jobs 16] [--device cuda]
        [--features-out NPZ] [--subjects-from-bank]
    python score211.py rules OUT.json [--summary TXT]
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

GAIN = 0.05
RULE_GROUPS = ("MTL", "DGM")
READ_GROUPS = ("VENT", "MTL", "DGM")  # the rule's groups and the check's
ANAT = (("MT", "MTL"), ("DG", "DGM"))  # the intensity bar: anatomical crop, its own group
PARITY_TOL = 0.005
VENT_RAW_CHECK = 0.50
TOKEN_TOL = 1e-3
SIZE, PATCH = 112, 16
GRID = SIZE // PATCH  # tokens per axis
WINDOW = (0.05, 99.95)
PARCELS = "GEO16"  # the rule's sets: each parcel's tokens side by side (A1)
AVERAGED = "AVG16"  # described: each parcel's tokens averaged (the version first written)
TWINS = (0, 1, 2)  # model seeds of the random-weight twins; seed 0 is the rule's
NULL_SEED = 211
RESAMPLES, RESAMPLE_SEED = 1000, 211
FINGERPRINT_SEED = 211
BATCH = 4
SPLITS = ("train", "val", "test")
SEGMENTERS_191 = {"MTL": 0.32, "DGM": 0.51}
CODES_179 = {"C20": {"MTL": "about 0", "DGM": "about 0"}, "dense label-free": {"MTL": ".04-.05", "DGM": ".01-.03"}}


def adapter():
    try:
        import three_dino as TD  # the cluster's copy of models/three_dino.py
    except ImportError:
        import models.three_dino as TD
    return TD


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def load_model(repo, weights, seed=None, device=None):
    """3DINO-ViT from `weights` (the upstream .pth on the PC, or the exported backbone folder), or with random weights
    (model seed `seed`); float32, evaluation mode, TF32 off so machines compute the same numbers."""
    import torch

    os.environ.setdefault("XFORMERS_DISABLED", "1")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cli = argparse.Namespace(three_dino_repo=str(repo), three_dino_weights=str(weights), random_init=seed is not None,
                             model_seed=0 if seed is None else int(seed), device=device, dtype="float32",
                             patch_size=None)
    model, dev, _, config = adapter().load_encoder(cli)
    if config.patch_size != PATCH:
        raise ValueError(f"3DINO's patch is {config.patch_size}, not {PATCH}")
    return model, dev


def domain_box(domain):
    """The bounding box of stage 156's domain: one crop for every subject."""
    idx = np.argwhere(domain)
    lo, hi = idx.min(0), idx.max(0) + 1
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def prepared(volumes, box, device):
    """(B, X, Y, Z) bank T1 -> 3DINO's input (B, 1, 112, 112, 112): each scan's outside-brain voxels (exactly 0) set to
    its lowest brain value, cropped to the shared box, then the adapter's prepare_volumes (0.05-99.95 percentile window
    to [-1, 1], trilinear resize)."""
    import torch

    x = np.asarray(volumes, np.float32)[(slice(None),) + tuple(box)].copy()
    for v in x:
        brain = v != 0
        if brain.any():
            v[~brain] = v[brain].min()
    t = torch.from_numpy(x)[:, None].to(device)
    cli = argparse.Namespace(window="per_volume", window_pct=list(WINDOW), volume_size=SIZE)
    return adapter().prepare_volumes(t, cli, None)


def tokens(model, x):
    """The class token (B, 1024) and the patch tokens (B, 343, 1024), in C order over the scan's three axes."""
    import torch

    with torch.no_grad():
        hidden = model(pixel_values=x).last_hidden_state.float()
    if hidden.shape[1] != 1 + GRID ** 3:
        raise ValueError(f"3DINO returned {hidden.shape[1]} tokens, not {1 + GRID ** 3}")
    return hidden[:, 0].cpu().numpy(), hidden[:, 1:].cpu().numpy()


def token_of_voxels(shape):
    """Each voxel of the crop box -> the token covering it, as the resize to 112^3 and the 16^3 patches place it."""
    axes = [np.minimum(((np.arange(n) + 0.5) * GRID / n).astype(int), GRID - 1) for n in shape]
    tx, ty, tz = np.meshgrid(*axes, indexing="ij")
    return (tx * GRID + ty) * GRID + tz


def parcel_weights(labels, k):
    """(k, 343): the share of each parcel's voxels that each token covers (labels cropped to the box; rows sum to 1)."""
    tok = token_of_voxels(labels.shape)
    w = np.zeros((k, GRID ** 3))
    m = labels >= 0
    np.add.at(w, (labels[m].astype(int), tok[m]), 1.0)
    if (w.sum(1) == 0).any():
        raise ValueError("a parcel has no voxel in the box")
    return w / w.sum(1, keepdims=True)


def token_owner(labels, k):
    """(343,): each token's parcel, the one holding most of its voxels (ties to the lower number); -1 for a token
    covering no parcel voxel."""
    tok = token_of_voxels(labels.shape)
    counts = np.zeros((k, GRID ** 3), int)
    m = labels >= 0
    np.add.at(counts, (labels[m].astype(int), tok[m]), 1)
    owner = counts.argmax(0)
    owner[counts.sum(0) == 0] = -1
    return owner


def extract(model, device, bank, box, weights, owner, chunk=BATCH):
    """{split: (class token (n, 1024), mean token (n, 1024), averaged parcels (n, k, 1024), brain tokens (n, b, 1024)
    in token order)} for every bank subject, in bank order; and whether every token was finite."""
    keep = np.flatnonzero(owner >= 0)
    out, finite = {}, True
    for sp in SPLITS:
        arr = np.load(Path(bank) / f"{sp}_t1.npy", mmap_mode="r")
        cls, mean, par, dense = [], [], [], []
        for start in range(0, len(arr), chunk):
            c, p = tokens(model, prepared(arr[start:start + chunk], box, device))
            finite = finite and bool(np.isfinite(c).all() and np.isfinite(p).all())
            cls.append(c)
            mean.append(p.mean(1))
            par.append(np.einsum("kt,btc->bkc", weights, p))
            dense.append(p[:, keep])
        out[sp] = (np.concatenate(cls), np.concatenate(mean), np.concatenate(par), np.concatenate(dense))
    return out, finite


def feature_sets(per, where, subjects, k, owner):
    """Each set's 64 components (stage 156's pcs: fitted on the bank's training split, applied to the subjects): each
    parcel's tokens side by side (the rule), each parcel's averaged tokens, every brain token side by side (ALL), and
    the class and mean tokens."""
    import region_adni as R

    own = owner[owner >= 0]
    names = [("CLS", lambda t: t[0]), ("MEAN", lambda t: t[1]), ("ALL", lambda t: t[3].reshape(len(t[3]), -1))]
    names += [(f"{AVERAGED}_{i:02d}", (lambda i: lambda t: t[2][:, i])(i)) for i in range(k)]
    names += [(f"{PARCELS}_{i:02d}", (lambda i: lambda t: t[3][:, own == i].reshape(len(t[3]), -1))(i))
              for i in range(k)]
    sets = {}
    for name, get in names:
        split = {sp: get(per[sp]) for sp in per}
        rows = np.stack([split[where[s][0]][where[s][1]] for s in subjects])
        sets[name] = R.pcs(split["train"], rows)
    return sets


def fingerprint(model, device):
    """The model's tokens for a fixed synthetic volume (no ADNI data): the class token's first 64 numbers and a spread
    of patch-token numbers."""
    from scipy import ndimage

    rng = np.random.default_rng(FINGERPRINT_SEED)
    v = ndimage.gaussian_filter(rng.standard_normal((96, 96, 96)), 3.0).astype(np.float32)
    v[((np.indices(v.shape) - 47.5) ** 2).sum(0) >= 40 ** 2] = 0
    c, p = tokens(model, prepared(v[None], (slice(8, 88),) * 3, device))
    return np.concatenate([c[0, :64], p[0, ::29, ::61].ravel()]).astype(np.float64)


def kernel_pred(features, target, seed=0):
    """crop_gate.kernel_r2's cross-fitted kernel ridge: the standardized target and its out-of-fold prediction."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

    import crop_gate as G

    t = G.standardized(target.reshape(-1, 1))[:, 0]
    folds = KFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), G.GRID, cv=3), G.standardized(features), t, cv=folds)
    return t, p


def r2(t, p, idx=None):
    if idx is not None:
        t, p = t[idx], p[idx]
    return float(1 - np.mean((t - p) ** 2) / t.var())


def read_task(task):
    key, kind, j, x, y = task
    t, p = kernel_pred(x, y)
    return key, kind, j, t, p


def group_reads(preds, groups, weights, idx=None):
    """{kind: {g: read}} from {(kind, j): (t, p)}, columns weighted by their variance as read_crop does."""
    import region_adni as R

    out = {}
    for kind in ("raw", "unique"):
        out[kind] = {}
        for g, cols in groups.items():
            vals = [r2(*preds[(kind, j)], idx) for j in cols]
            out[kind][g] = R.weighted(vals, weights[kind][cols]) if len(cols) > 1 else vals[0]
    return out


def best_parcel(reads, g, kind="unique", prefix=PARCELS):
    """The parcel (GEO16_xx, or AVG16_xx) with the highest read of group g, and that read."""
    name = max((c for c in reads if c.startswith(prefix)), key=lambda c: reads[c][kind][g])
    return name, reads[name][kind][g]


def interval(fn, n):
    rng = np.random.default_rng(RESAMPLE_SEED)
    draws = [fn(rng.integers(0, n, n)) for _ in range(RESAMPLES)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def verdicts(pre, twin, bar):
    """R211 per group from (parcel, read) pairs: the pretrained best parcel against the twin's best and the T1 bar."""
    per = {}
    for g in RULE_GROUPS:
        need = max(twin[g][1], bar[g]) + GAIN
        per[g] = {"parcel": pre[g][0], "read": pre[g][1], "twin_parcel": twin[g][0], "twin": twin[g][1],
                  "bar": bar[g], "gain_twin": pre[g][1] - twin[g][1], "gain_bar": pre[g][1] - bar[g],
                  "needs": need, "reads": bool(pre[g][1] >= need)}
    up = [g for g in RULE_GROUPS if per[g]["reads"]]
    if len(up) == len(RULE_GROUPS):
        verdict = f"it reads them ({', '.join(up)})"
    elif up:
        verdict = f"partly ({up[0]})"
    else:
        verdict = "it does not"
    return per, verdict


def export(a):
    """PC: the pretrained backbone saved as weights and settings (the adapter's save_pretrained), and its fingerprint."""
    import torch

    model, device = load_model(a.repo, a.weights, None, a.device)
    out = Path(a.out)
    model.save_pretrained(out)
    fp = fingerprint(model, device)
    (out / "parity211.json").write_text(json.dumps({
        "model_sha256": sha256(out / "model.pt"), "sample": fp.tolist(), "torch": torch.__version__,
        "upstream_vision_transformer_sha256": sha256(Path(a.repo) / "dinov2/models/vision_transformer.py"),
        "adapter_sha256": sha256(adapter().__file__), "source_weights_sha256": sha256(a.weights)}, indent=1) + "\n")
    print(f"exported to {out}: model.pt {sha256(out / 'model.pt')[:12]}, fingerprint of {len(fp)} numbers", flush=True)


def score(out, a):
    import torch
    from joblib import Parallel, delayed

    import region_adni as R
    import score179 as S

    report = {"stage": 211, "part": "adni"}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage 211 stops: {reason}")

    if a.twins < 1:
        raise SystemExit("the rule needs twin 0")
    work = Path(a.work)
    z, _, ff, _ = R.load_work(work)
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only: every bank subject, in split order
        subjects = np.array(list(R.bank_index(a.bank)))
        z_re = z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    print(f"subjects: {len(subjects)}, stage 156's targets rebuilt exactly", flush=True)
    unique = R.unique_parts(z, groups, a.jobs)

    cached = json.loads(Path(a.cached156).read_text())["sets"]["ANAT"]["step_a"]["regions"]
    rows = Parallel(n_jobs=min(a.jobs, len(ANAT)), backend="loky")(
        delayed(R.read_crop)(c, "T1", ff[f"{c}_T1"], z, unique, groups, cached[c]["T1"]["voxels"]) for c, _ in ANAT)
    report["parity156"] = {}
    for (c, g), (_, _, row) in zip(ANAT, rows):
        then = cached[c]["T1"]["unique"][g]
        report["parity156"][c] = {"group": g, "now": row["unique"][g], "stage156": then}
        if abs(row["unique"][g] - then) > PARITY_TOL:
            stop(f"stage 156's {c}-{g} T1 read does not recompute: {row['unique'][g]:.4f} against {then:.4f}")
    bar = {g: cached[c]["T1"]["unique"][g] for c, g in ANAT}
    print("the intensity bar recomputes: " + ", ".join(
        f"{c}-{p['group']} {p['now']:.4f} (stage 156 {p['stage156']:.4f})" for c, p in report["parity156"].items()),
        flush=True)

    expect = json.loads(Path(a.parity).read_text())
    if sha256(Path(a.encoder) / "model.pt") != expect["model_sha256"]:
        stop("the exported 3DINO weights differ from the PC's")
    model, device = load_model(a.repo, a.encoder, None, a.device)
    fp = fingerprint(model, device)
    ref = np.array(expect["sample"])
    diff = float(np.abs(fp - ref).max() / ref.std())
    report["model"] = {"weights_sha256": expect["model_sha256"][:16], "fingerprint_difference": diff,
                       "torch_here": torch.__version__, "torch_pc": expect["torch"],
                       "device": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu"}
    if diff > TOKEN_TOL:
        stop(f"3DINO's tokens differ from the PC's for the fixed volume (largest difference {diff:.2e} of their spread)")
    print(f"3DINO: weights {expect['model_sha256'][:12]} as the PC's; fixed-volume tokens within {diff:.1e} of the "
          f"PC's", flush=True)

    parcels = np.load(work / "parcels.npz")
    domain = parcels["domain"].astype(bool)
    labels = parcels[PARCELS]
    k = int(labels.max()) + 1
    missing = [f"{PARCELS}_{i:02d}_T1" for i in range(k) if f"{PARCELS}_{i:02d}_T1" not in ff]
    if missing:
        stop(f"stage 156's work folder lacks the T1 components of {missing[:3]}")
    box = domain_box(domain)
    if (labels[~domain] >= 0).any():
        stop("a parcel voxel lies outside the domain")
    w = parcel_weights(labels[box], k)
    owner = token_owner(labels[box], k)
    owned = [int((owner == i).sum()) for i in range(k)]
    if min(owned) == 0:
        stop(f"a parcel holds most of no token ({owned})")
    report["box"] = {"shape": [s.stop - s.start for s in box], "token_mm": [
        2.0 * (s.stop - s.start) / GRID for s in box], "tokens_per_parcel": [int((r > 0).sum()) for r in w],
        "owned_per_parcel": owned, "brain_tokens": int((owner >= 0).sum())}
    print(f"box {report['box']['shape']} voxels of the bank; a token covers about "
          f"{np.mean(report['box']['token_mm']):.0f} mm; {k} parcels holding {min(owned)}-{max(owned)} tokens each, "
          f"{report['box']['brain_tokens']} brain tokens", flush=True)

    where = R.bank_index(a.bank)
    models = [("pretrained", None)] + [(f"twin{s}", s) for s in TWINS[:a.twins]]
    feats = {}
    for name, seed in models:
        if seed is not None:
            model, device = load_model(a.repo, a.encoder, seed, a.device)
        per, finite = extract(model, device, a.bank, box, w, owner)
        if not finite:
            stop(f"{name}: a token is not finite")
        feats[name] = feature_sets(per, where, subjects, k, owner)
        del model, per
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"{name}: tokens for every bank subject; {len(feats[name])} feature sets of 64 components", flush=True)
    if a.features_out:
        np.savez(a.features_out, **{f"{m}__{c}": v for m, sets in feats.items() for c, v in sets.items()})

    perm = np.random.default_rng(NULL_SEED).permutation(len(subjects))
    sets = {(m, c): x for m, s in feats.items() for c, x in s.items()}
    sets.update({("T1", f"{PARCELS}_{i:02d}"): ff[f"{PARCELS}_{i:02d}_T1"] for i in range(k)})
    sets.update({("null", c): x[perm] for c, x in feats["pretrained"].items() if c.startswith(PARCELS)})
    read = {g: groups[g] for g in READ_GROUPS}
    cols = [j for g in READ_GROUPS for j in groups[g]]
    tasks = [(key, kind, j, x, (z if kind == "raw" else unique)[:, j])
             for key, x in sets.items() for kind in ("raw", "unique") for j in cols]
    print(f"reading {len(sets)} feature sets ({len(tasks)} kernel reads)", flush=True)
    done = Parallel(n_jobs=a.jobs, backend="loky")(delayed(read_task)(t) for t in tasks)
    preds = {}
    for key, kind, j, t, p in done:
        preds.setdefault(key, {})[(kind, j)] = (t, p)
    weights = {"raw": z.var(0), "unique": unique.var(0)}
    reads = {}
    for (m, c), pr in preds.items():
        reads.setdefault(m, {})[c] = group_reads(pr, read, weights)
    report.update(groups=list(READ_GROUPS), subjects=int(len(subjects)), reads=reads, bar=bar,
                  segmenters_191=SEGMENTERS_191, codes_179=CODES_179)

    vent = best_parcel(reads["pretrained"], "VENT", "raw")
    report["vent_check"] = {"parcel": vent[0], "raw": vent[1], "needs": VENT_RAW_CHECK}
    if vent[1] < VENT_RAW_CHECK:
        stop(f"the pretrained model's best parcel reads VENT's raw measures at {vent[1]:.2f} (needs "
             f"{VENT_RAW_CHECK:.2f}): the input is likely wrong")
    print(f"check: VENT raw {vent[1]:.2f} from {vent[0]}", flush=True)

    best = {m: {g: best_parcel(reads[m], g) for g in READ_GROUPS} for m in reads}
    per, verdict = verdicts(best["pretrained"], best["twin0"], bar)
    n = len(subjects)
    for g in RULE_GROUPS:
        pre, twin = preds[("pretrained", per[g]["parcel"])], preds[("twin0", per[g]["twin_parcel"])]
        sub = {g: groups[g]}
        per[g]["interval"] = interval(lambda idx: group_reads(pre, sub, weights, idx)["unique"][g], n)
        per[g]["gain_twin_interval"] = interval(lambda idx: group_reads(pre, sub, weights, idx)["unique"][g]
                                                - group_reads(twin, sub, weights, idx)["unique"][g], n)
    report["best"] = {m: {g: list(v) for g, v in b.items()} for m, b in best.items()}
    report["best_averaged"] = {m: {g: list(best_parcel(reads[m], g, prefix=AVERAGED)) for g in READ_GROUPS}
                               for m in reads if any(c.startswith(AVERAGED) for c in reads[m])}
    report["r211"] = {"groups": per, "verdict": verdict}
    save()
    print(f"R211: {verdict}", flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 211: stopped: {rep['stopped']}\n"
    else:
        groups, best = rep["groups"], rep["best"]
        lines = [f"== Stage 211, ADNI: 3DINO-ViT (pretrained on about 100,000 3D scans), frozen; each {PARCELS} grid "
                 f"parcel's tokens read side by side (amendment A1); {rep['subjects']} subjects",
                 "-- checks: subjects rebuilt; the intensity bar recomputed (" + ", ".join(
                     f"{c}-{p['group']} {p['now']:.4f} vs {p['stage156']:.4f}" for c, p in rep["parity156"].items())
                 + f"); weights {rep['model']['weights_sha256'][:12]} as the PC's, fixed-volume tokens within "
                 f"{rep['model']['fingerprint_difference']:.1e} (torch {rep['model']['torch_here']} on "
                 f"{rep['model']['device']}, PC {rep['model']['torch_pc']}); VENT raw "
                 f"{rep['vent_check']['raw']:.2f} from {rep['vent_check']['parcel']} (needs .50)",
                 f"-- box {rep['box']['shape']} bank voxels; a token covers about "
                 f"{np.mean(rep['box']['token_mm']):.0f} mm; {rep['box']['brain_tokens']} brain tokens, "
                 f"{min(rep['box']['owned_per_parcel'])}-{max(rep['box']['owned_per_parcel'])} per parcel "
                 f"(each parcel overlaps {min(rep['box']['tokens_per_parcel'])}-{max(rep['box']['tokens_per_parcel'])})"]
        for kind in ("unique", "raw"):
            lines.append(f"-- {kind} parts, {', '.join(groups)} in each column: best {PARCELS} parcel, tokens side by "
                         f"side (the rule) | described: best averaged parcel ({AVERAGED}), every brain token (ALL), "
                         f"class token, mean token")
            lines.append(f"   {'model':11s}{'dense parcel (the rule)':>48s}{'averaged parcel':>48s}{'ALL':>24s}"
                         f"{'CLS':>24s}{'MEAN':>24s}")
            for m, r in rep["reads"].items():
                cols = []
                for prefix in (PARCELS, AVERAGED):
                    if any(c.startswith(prefix) for c in r):
                        cells = []
                        for g in groups:
                            c = max((c for c in r if c.startswith(prefix)), key=lambda c: r[c][kind][g])
                            cells.append(f"{r[c][kind][g]:+7.3f} ({c[-2:]})")
                        cols.append("".join(f"{x:>16s}" for x in cells))
                    else:
                        cols.append(f"{'':48s}")
                whole = ["".join(f"{r[w][kind][g]:+8.3f}" for g in groups) if w in r else f"{'':24s}"
                         for w in ("ALL", "CLS", "MEAN")]
                lines.append(f"   {m:11s}" + "".join(cols) + "".join(f"{x:>24s}" for x in whole))
        lines.append("-- beside: anatomical T1 components " + ", ".join(f"{g} {v:.3f}" for g, v in rep["bar"].items())
                     + "; our 20-unit codes about 0 for both; stage 179's label-free dense code MTL .04-.05, DGM "
                     ".01-.03; two segmenters (stage 191) " + ", ".join(
                         f"{g} {v:.2f}" for g, v in rep["segmenters_191"].items()))
        for g in RULE_GROUPS:
            v = rep["r211"]["groups"][g]
            lo, hi = v["interval"]
            glo, ghi = v["gain_twin_interval"]
            lines.append(f"rule R211 {g}: 3DINO {v['read']:+.3f} [{lo:+.3f}, {hi:+.3f}] ({v['parcel']}) against twin "
                         f"{v['twin']:+.3f} ({v['twin_parcel']}; gain {v['gain_twin']:+.3f} [{glo:+.3f}, {ghi:+.3f}]) "
                         f"and the T1 bar {v['bar']:.3f}; needs {v['needs']:.3f} -> "
                         f"{'reads' if v['reads'] else 'no'}; selection null's best "
                         f"{rep['best']['null'][g][1]:+.3f}")
        lines.append(f"rule R211: {rep['r211']['verdict']}")
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("out")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        rules(a.out, a.summary)
        return
    if argv and argv[0] == "export":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("--repo", required=True)
        p.add_argument("--weights", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--device")
        export(p.parse_args(argv))
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--work", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--cached156", required=True)
    p.add_argument("--encoder", required=True, help="the exported backbone folder (model.pt, config.json)")
    p.add_argument("--repo", required=True, help="the upstream 3DINO code (its dinov2 package)")
    p.add_argument("--parity", required=True, help="parity211.json written by the PC's export")
    for key in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{key}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--device")
    p.add_argument("--twins", type=int, default=len(TWINS), help="how many twins to run (the stand-in test may use 1)")
    p.add_argument("--features-out", help="the subjects' 64-component features (cluster only)")
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
