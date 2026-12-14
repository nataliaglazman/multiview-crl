"""Stage 183 (rules in causal/stage183/NOTES.md, written 11 Dec 2026 before any of this stage's ADNI code ran): on
ADNI at 2 mm, where does the 20-unit contrastive network lose the own parts of FreeSurfer's measure groups? In the
backbone during training, after the backbone (the pooling and the head), or nowhere? And does a 64-unit code recover
what the 20-unit code drops? No training.

Per target t (stage 156's measure groups, ASYM split into its hippocampus and lateral-ventricle columns), its own part
at stage 158's k = 1 (each column minus its cross-fitted kernel prediction from the first shared score), read in t's
home crop, per view and seed:
  IMG    the crop's image: stage 156's 64 training-split principal components (the gate: is it in the scan?)
  MAP0   the untrained twin's backbone map over the crop's cells (a 4^3 block of the 2 mm grid is a cell of the
         crop when at least half of it is), each feature standardized on the bank's training split, 64 components
  MAP    the trained backbone's map, the same way
  CODE   the 20-unit code, as stage 156 read it (stage 131's export, gauge recomputed)
  C64    stage 150's 64-unit 2 mm code of the same seed
Described: POOL (TailCode's gauged pooled vector, 64 components), GAP (the map's average, 64 features), FLOOR (each
run's untrained code, stage 156's, if built), REF (the first shared score itself), and a cross-validated linear ridge
on 256 components of every multi-feature source. Every reading is stage 156's kernel R2 (crop_gate.kernel_r2) on the
same five folds; a target's reading is the variance-weighted mean over its columns (stage 156's u).

    python where_lost.py simulate OUT.json [--draws 25] [--jobs 4]
                         PC: the readout's paired null, its power and its width charge, on synthetic sources only
    python where_lost.py export WORK RUN [RUN ...] [--exports DIR] [--batch 8]
                         cluster: each run's and its untrained twin's maps over the home crops, pooled vectors and
                         codes, per subject (WORK stays on the cluster)
    python where_lost.py score OUT.json WORK156 WORK158 WORK --bank B --manifest M --anchors A --freesurfer F
                         [--stage150 DIR] [--jobs 16]
                         cluster, CPU: the readings; OUT.json holds aggregates only
    python where_lost.py rules [--adni OUT.json] [--sim SIM.json] [--summary TXT]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crop_gate as G  # noqa: E402
import region_adni as RA  # noqa: E402
import shared_atrophy as SA  # noqa: E402

SEEDS = (42, 1, 2)
RUN = "adni_n4_96_codebatch_predict1_c20_20k_j3_s{}"
WIDE = "c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s{}.npz"
VIEWS = RA.VIEWS
SPLITS = ("train", "val", "test")
K = 1
COMPONENTS = 64
STORED = 256
CELL = 4
CELL_SHARE = 0.5
GATE = 0.10
MARGIN = 0.05
MAJORITY = 2
TOLERANCE = 1e-6
CODE_MIN_R = 0.999
# target -> (stage 156's group, the column within it or None for all, its home crop); fixed before any reading
TARGETS = {
    "VENT": ("VENT", None, "V"),
    "MTL": ("MTL", None, "MT"),
    "DGM": ("DGM", None, "DG"),
    "WMH": ("WMH", None, "PV"),
    "THICK": ("THICK", None, "CX"),
    "ASYM_H": ("ASYM", 0, "MT"),
    "ASYM_V": ("ASYM", 1, "V"),
    "PF": ("PF", None, "CB"),
}
# the posterior fossa (stages 185 and 186: the contrastive blind spot), built as stage 156 builds its columns; its own
# parts are taken against the same first shared score, which uses stage 156's columns only
PF_CODES = ("ST17SV", "ST76SV", "ST18SV", "ST77SV", "ST1SV", "ST9SV")
PARITY_TARGETS = ("VENT", "MTL", "DGM", "WMH", "THICK")
HOME_CROPS = tuple(sorted({t[2] for t in TARGETS.values()}))
STEPS = {"B": ("MAP", "MAP0"), "A": ("CODE", "MAP"), "W": ("C64", "CODE")}
DESCRIBED_STEPS = {"P": ("POOL", "MAP"), "H": ("CODE", "POOL")}

# the simulation: paired readings of synthetic sources at ADNI's n
N_ADNI = 1019
LATENT = 8
FEATURE_NOISE = 0.5
RHOS = (0.15, 0.3, 0.5)
LOSSES = (0.3, 0.6)
CANDIDATES = (0.02, 0.03, 0.04, 0.05, 0.06)
SIM_SEED = 183000


# --- shared pieces ----------------------------------------------------------------------------------------------------


def cell_masks(anat, names, share=CELL_SHARE, cell=CELL):
    """Each crop's cells on the map grid: a cell x cell x cell block of the 2 mm grid is in the crop when at least
    `share` of it is."""
    out = {}
    for c in names:
        m = np.asarray(anat[c], np.float32)
        d, h, w = (s // cell for s in m.shape)
        frac = m[: d * cell, : h * cell, : w * cell].reshape(d, cell, h, cell, w, cell).mean((1, 3, 5))
        out[c] = frac >= share
    return out


def components(train, rows, k):
    """Stage 156's pcs with k components, on features standardized over the training rows (constant features
    dropped); returns the rows' scores and the number of features kept."""
    train = np.asarray(train, np.float64)
    mean, sd = train.mean(0), train.std(0)
    keep = sd > 1e-6
    xt = (train[:, keep] - mean[keep]) / sd[keep]
    xr = (np.asarray(rows, np.float64)[:, keep] - mean[keep]) / sd[keep]
    vals, vecs = np.linalg.eigh(xt @ xt.T)
    order = np.argsort(vals)[::-1][: min(k, len(vals) - 1, int(keep.sum()))]  # at most the training rows' rank
    order = order[vals[order] > 1e-9 * vals.max()]
    basis = (xt.T @ vecs[:, order]) / np.sqrt(np.maximum(vals[order], 1e-12))
    return (xr @ basis).astype(np.float32), int(keep.sum())


def ridge_r2(features, target, seed=0):
    """A described check: cross-validated linear ridge (alpha by inner CV), the same five folds."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict

    target = G.standardized(np.asarray(target).reshape(-1, 1))[:, 0]
    folds = KFold(5, shuffle=True, random_state=seed)
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 5, 15)), G.standardized(features), target, cv=folds)
    return float(1 - np.mean((target - pred) ** 2) / target.var())


# --- the simulation (PC) ----------------------------------------------------------------------------------------------


def simulated_sources(seed, n, rho):
    """A target with ceiling rho on one latent column, and sources that hold the latent through random nonlinear
    embeddings with noise: two equally informative 64-column sources, lossy ones (the target's latent partly replaced
    by noise), and a 20-column source beside the same 20 columns plus 44 columns of unrelated structure."""
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((n, LATENT))
    y = np.sqrt(rho) * latent[:, 0] + np.sqrt(1 - rho) * rng.standard_normal(n)

    def embed(z, width):
        a = rng.standard_normal((z.shape[1], width)) / np.sqrt(z.shape[1])
        return np.tanh(z @ a) + FEATURE_NOISE * rng.standard_normal((len(z), width))

    out = {"one": embed(latent, COMPONENTS), "two": embed(latent, COMPONENTS)}
    for q in LOSSES:
        lossy = latent.copy()
        lossy[:, 0] = np.sqrt(1 - q) * latent[:, 0] + np.sqrt(q) * rng.standard_normal(n)
        out[f"lossy{q}"] = embed(lossy, COMPONENTS)
    narrow = embed(latent, 20)
    out["narrow"] = narrow
    out["wide"] = np.hstack([narrow, embed(rng.standard_normal((n, LATENT)), COMPONENTS - 20)])
    return y, out


def simulate_one(seed, n, rho):
    y, sources = simulated_sources(seed, n, rho)
    return {k: G.kernel_r2(x, y) for k, x in sources.items()}


def summarize_simulation(rows, tasks):
    levels = {}
    for rho in sorted({r for _, r in tasks}):
        rs = [row for (_, r), row in zip(tasks, rows) if r == rho]
        one = np.array([r["one"] for r in rs])
        null = one - np.array([r["two"] for r in rs])
        width = np.array([r["wide"] - r["narrow"] for r in rs])
        level = {
            "draws": len(rs),
            "r2_one": float(one.mean()),
            "r2_narrow": float(np.mean([r["narrow"] for r in rs])),
            "null_mean": float(null.mean()),
            "null_sd": float(null.std(ddof=1)),
            "null_q95_abs": float(np.quantile(np.abs(null), 0.95)),
            "null_max_abs": float(np.abs(null).max()),
            "width_charge_mean": float(width.mean()),
            "width_charge_sd": float(width.std(ddof=1)),
            "false_loss": {f"{m:.2f}": float(np.mean(null <= -m)) for m in CANDIDATES},
            "loss": {},
        }
        for q in LOSSES:
            drop = np.array([r[f"lossy{q}"] for r in rs]) - one
            level["loss"][str(q)] = {
                "mean": float(drop.mean()),
                "sd": float(drop.std(ddof=1)),
                "detected": {f"{m:.2f}": float(np.mean(drop <= -m)) for m in CANDIDATES},
            }
        levels[f"{rho}"] = level
    return levels


def chosen_margin(levels):
    """The smallest candidate m whose paired null falls at or below -m in at most 5% of draws at every level, and
    whose |null| exceeds m in at most 5% (the margin is used in both directions)."""
    for m in CANDIDATES:
        key = f"{m:.2f}"
        if all(lv["false_loss"][key] <= 0.05 and lv["null_q95_abs"] <= m for lv in levels.values()):
            return m
    return None


def rule_false_rate(p):
    """At most 2 of 3 seeds each losing with probability p (views treated as one, the correlated case)."""
    return 3 * p ** 2 - 2 * p ** 3


def simulate(out, draws, jobs, n=N_ADNI):
    from joblib import Parallel, delayed

    tasks = [(SIM_SEED + 1000 * i + d, rho) for i, rho in enumerate(RHOS) for d in range(draws)]
    rows = Parallel(n_jobs=jobs, backend="loky", verbose=5)(delayed(simulate_one)(s, n, rho) for s, rho in tasks)
    levels = summarize_simulation(rows, tasks)
    m = chosen_margin(levels)
    report = {"stage": 183, "n": n, "draws": draws, "rhos": list(RHOS), "losses": list(LOSSES),
              "latent": LATENT, "feature_noise": FEATURE_NOISE, "levels": levels, "margin": m}
    if m is not None:
        worst = max(lv["false_loss"][f"{m:.2f}"] for lv in levels.values())
        report["rule_false_rate_bound"] = rule_false_rate(worst)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print("SIMULATION", out, "margin", m, flush=True)
    return report


# --- the export (cluster) ---------------------------------------------------------------------------------------------


def bank_ids(bank):
    return np.concatenate([np.load(Path(bank) / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS])


def network_rows(model, pool, banks, device, masks, batch):
    """Per split, each view's map over each crop's cells (C x cells, flattened), the map's average, and with a pool
    the gauged pooled vector and the code (the head's first pool.units outputs, as warm.features)."""
    import torch

    flat = {c: torch.from_numpy(np.flatnonzero(m.ravel())) for c, m in masks.items()}
    out = {}
    with torch.no_grad():
        model.eval()
        if pool is not None:
            pool.eval()
        for split, bank in banks.items():
            rows = {}
            for start in range(0, len(bank), batch):
                x = bank.images(np.arange(start, min(start + batch, len(bank))), device)
                h = model._encode(x, 2, None)
                if tuple(h.shape[2:]) != tuple(next(iter(masks.values())).shape):
                    raise SystemExit(f"the map is {tuple(h.shape[2:])}, the cell masks {next(iter(masks.values())).shape}")
                parts = h.chunk(2)
                pooled = pool.pooled(h) if pool is not None else None
                for vi, v in enumerate(VIEWS):
                    part = parts[vi]
                    for c, idx in flat.items():
                        cells = part.flatten(2)[:, :, idx.to(part.device)]
                        rows.setdefault(f"map_{c}_{v}", []).append(cells.flatten(1).cpu().numpy().astype(np.float32))
                    rows.setdefault(f"gap_{v}", []).append(part.mean((2, 3, 4)).cpu().numpy().astype(np.float32))
                    if pooled is not None:
                        p = pooled[vi]
                        rows.setdefault(f"pool_{v}", []).append(p.cpu().numpy().astype(np.float32))
                        code = pool.head(p)[:, : pool.units]
                        rows.setdefault(f"code_{v}", []).append(code.cpu().numpy().astype(np.float32))
            out[split] = {k: np.concatenate(v) for k, v in rows.items()}
            print(f"  {split}: {len(bank)} subjects", flush=True)
    return out


def reduce_rows(per_split, stored=STORED):
    """Concatenate the splits (train, val, test: the bank's order) and reduce every map and pooled vector to `stored`
    components fitted on the training split. Codes and averages stay as they are."""
    arrays, kept = {}, {}
    for key in per_split["train"]:
        rows = np.concatenate([per_split[s][key] for s in SPLITS])
        if key.startswith(("map_", "pool_")):
            arrays[key], kept[key] = components(per_split["train"][key], rows, stored)
        else:
            arrays[key] = rows
    return arrays, kept


def code_parity(arrays, export_path):
    """This export's codes against stage 131's (same subjects, same order): the largest absolute difference and the
    lowest correlation of a unit with itself over subjects (stage 131's ran on an A100, whose convolutions use TF32)."""
    d = np.load(export_path)
    theirs = np.concatenate([d[f"code_{s}"] for s in SPLITS], axis=1).astype(np.float64)
    ids = np.concatenate([d[f"ids_{s}"].astype(str) for s in SPLITS])
    ours = np.stack([arrays[f"code_{v}"] for v in VIEWS]).astype(np.float64)
    if not np.array_equal(ids, arrays["ids"]):
        raise SystemExit(f"{export_path}: its subjects differ from the bank's")
    if ours.shape != theirs.shape:
        raise SystemExit(f"{export_path}: codes {theirs.shape} against this export's {ours.shape}")
    corr = [np.corrcoef(ours[v, :, u], theirs[v, :, u])[0, 1] for v in range(ours.shape[0]) for u in range(ours.shape[2])]
    return {"max_abs": float(np.max(np.abs(ours - theirs))), "min_unit_r": float(np.min(corr))}


def export(work, runs, exports=None, batch=8):
    import code_audit
    import torch
    import warm

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    device = warm.pick_device()
    masks = cell_masks(dict(np.load(HERE / "crops_anat.npz")), HOME_CROPS)
    facts = {"cells": {c: int(m.sum()) for c, m in masks.items()}, "device": str(device), "runs": {}}
    for run in map(Path, runs):
        for trained in (True, False):
            name = f"{run.name}_{'trained' if trained else 'untrained'}"
            out = work / f"{name}.npz"
            if out.exists():
                print("reuse", out.name, flush=True)
                meta = json.loads(str(np.load(out)["meta"]))
                facts["runs"][name] = {k: v for k, v in meta.items() if k != "bank"}
                continue
            report, model, pool, residual, step = code_audit.load_run(run, device, trained=trained)
            a = report["args"]
            if str(a.get("real")) != "True":
                raise SystemExit(f"{run.name}: not a --real run")
            banks = {s: warm.Bank(a["bank"], s, a["t1key"], None, residual, real=True) for s in SPLITS}
            if trained:
                if pool is None:
                    raise SystemExit(f"{run.name}: the code must come from TailCode's head")
                pool = warm.recalibrated_pool(model, pool, banks["train"], device)
            per_split = network_rows(model, pool if trained else None, banks, device, masks, batch)
            arrays, kept = reduce_rows(per_split)
            arrays["ids"] = bank_ids(a["bank"])
            n = sum(len(b) for b in banks.values())
            if len(arrays["ids"]) != n:
                raise SystemExit(f"{run.name}: {n} rows for {len(arrays['ids'])} IDs")
            meta = {"run": run.name, "trained": trained, "step": int(step), "bank": a["bank"], "residual": residual,
                    "kept_features": kept}
            if trained and exports is not None:
                meta["code_parity"] = code_parity(arrays, Path(exports) / f"{run.name}.npz")
                if meta["code_parity"]["min_unit_r"] < CODE_MIN_R:
                    raise SystemExit(f"{run.name}: its codes are not stage 131's: {meta['code_parity']}")
            tmp = work / f"{name}.partial.npz"
            np.savez(tmp, **arrays, meta=json.dumps(meta))
            os.replace(tmp, out)
            facts["runs"][name] = {k: v for k, v in meta.items() if k != "bank"}
            print("EXPORT", name, {k: v.shape for k, v in arrays.items() if k != "ids"}, "step", step,
                  "code parity", meta.get("code_parity"), flush=True)
            del model, pool
    (work / "export_facts.json").write_text(json.dumps(facts, indent=1) + "\n")


# --- the score (cluster) ----------------------------------------------------------------------------------------------


def kept_subjects(a):
    """Stage 156's subjects and measures, recomputed with its pinned code (region_adni.prepare's selection): the bank's
    subjects (train, val, test) with a same-visit FreeSurfer row, an acquisition row and every measure finite."""
    import adni_anchors as A
    import adni_audit as AU
    import name_content as N
    import shared_measures as SM

    all_ids = bank_ids(a.bank)
    _, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    raw, _, _ = SM.raw_measures(a.anchors, a.freesurfer)
    lobes = RA.lobe_codes(json.loads((HERE / "measure_names.json").read_text()))
    info, _ = AU.subjects(a.manifest, a.anchors)
    present = [s for s in all_ids if s in info]
    lab = AU.label_codes(info, present)
    acq_of = dict(zip(present, np.concatenate([AU.one_hot(*lab[k]) for k in N.ACQUISITION], 1)))
    rows = {}
    for s in all_ids:
        if s in near and s in raw and s in acq_of:
            r = RA.measure_row(raw[s][0], raw[s][1], lobes)
            if np.isfinite(r).all():
                rows[s] = r
    subjects = np.array([s for s in all_ids if s in rows])
    z_raw = np.array([rows[s] for s in subjects], np.float64)
    acq = np.array([acq_of[s] for s in subjects])
    pf = np.array([[np.log(raw[s][1].get(c, np.nan)) if raw[s][1].get(c, np.nan) > 0 else np.nan for c in PF_CODES]
                   for s in subjects], np.float64)
    pf = G.standardized(RA.residualized(pf, acq)) if np.isfinite(pf).all() else None
    return all_ids, subjects, G.standardized(RA.residualized(z_raw, acq)), pf


def target_columns(groups):
    """target -> (its columns, its home crop), for the targets whose group is present."""
    out = {}
    for t, (g, j, crop) in TARGETS.items():
        if g in groups:
            out[t] = (list(groups[g]) if j is None else [groups[g][j]], crop)
    return out


def pf_own_parts(pf, scores, jobs=1):
    """The posterior fossa's own parts: each column minus its cross-fitted kernel prediction from the shared score
    (stage 158's own_parts, the same folds)."""
    from joblib import Parallel, delayed

    return np.column_stack(Parallel(n_jobs=jobs, backend="loky")(delayed(G.residual)(pf[:, j], scores)
                                                                for j in range(pf.shape[1])))


def code_rows(path, all_ids, positions):
    """A width export's codes (2, n, d) for the kept subjects, aligned by ID."""
    d = np.load(path)
    ids = np.concatenate([d[f"ids_{s}"].astype(str) for s in SPLITS])
    if not np.array_equal(ids, all_ids):
        raise SystemExit(f"{path}: its subjects differ from the bank's")
    code = np.concatenate([d[f"code_{s}"] for s in SPLITS], axis=1)
    return code[:, positions].astype(np.float64)


def sources_for(codes, nets, feats, positions, stage150=None, all_ids=None):
    """(name, seed or None, crop or None, view) -> the features of each source on the kept subjects."""
    src = {}
    for v in VIEWS:
        for c in HOME_CROPS:
            src[("IMG", None, c, v)] = feats[f"{c}_{v}"]
    for s in SEEDS:
        tr, un = nets.get((s, True)), nets.get((s, False))
        for vi, v in enumerate(VIEWS):
            for c in HOME_CROPS:
                if tr is not None:
                    src[("MAP", s, c, v)] = tr[f"map_{c}_{v}"][positions, :COMPONENTS]
                if un is not None:
                    src[("MAP0", s, c, v)] = un[f"map_{c}_{v}"][positions, :COMPONENTS]
            if tr is not None:
                src[("POOL", s, None, v)] = tr[f"pool_{v}"][positions, :COMPONENTS]
                src[("GAP", s, None, v)] = tr[f"gap_{v}"][positions]
            if f"C20_s{s}" in codes:
                src[("CODE", s, None, v)] = codes[f"C20_s{s}"][vi]
            if f"FLOOR_s{s}" in codes:
                src[("FLOOR", s, None, v)] = codes[f"FLOOR_s{s}"][vi]
            if f"C64_s{s}" in codes:
                src[("C64", s, None, v)] = codes[f"C64_s{s}"][vi]
            elif stage150 is not None and (Path(stage150) / WIDE.format(s)).exists():
                src[("C64", s, None, v)] = code_rows(Path(stage150) / WIDE.format(s), all_ids, positions)[vi]
    return src


def wide_sources(nets, positions):
    """The described ridge check's inputs: 256 components of each map and pooled vector."""
    out = {}
    for (s, trained), arr in nets.items():
        name = "MAP" if trained else "MAP0"
        for v in VIEWS:
            for c in HOME_CROPS:
                out[(name, s, c, v)] = arr[f"map_{c}_{v}"][positions]
            if trained:
                out[("POOL", s, None, v)] = arr[f"pool_{v}"][positions]
    return out


def read_tasks(src, columns):
    """Every (source key, target column) pair the readings need: crop-bound sources only in their crop's targets."""
    tasks = set()
    for t, (cols, crop) in columns.items():
        for key in src:
            if key[2] is None or key[2] == crop:
                tasks.update((key, j) for j in cols + ["ref"])
    return sorted(tasks, key=lambda kj: (str(kj[0]), str(kj[1])))


def readings(src, columns, own, ref, jobs, reader=None):
    from joblib import Parallel, delayed

    reader = reader or G.kernel_r2
    tasks = read_tasks(src, columns)

    def target(j):
        return ref if j == "ref" else own[:, j]

    vals = Parallel(n_jobs=jobs, backend="loky", verbose=2)(delayed(reader)(src[k], target(j)) for k, j in tasks)
    return dict(zip(tasks, vals))


def key_name(key):
    name, seed, _, _ = key
    return name if seed is None else f"{name}_s{seed}"


def assemble(r2, src, columns, own):
    """target -> view -> source name -> u (the variance-weighted mean over the target's columns), plus REF."""
    out = {}
    for t, (cols, crop) in columns.items():
        entry = {"crop": crop, "columns": len(cols), "views": {}, "ref": {}}
        w = own[:, cols].var(0)
        for v in VIEWS:
            row, ref = {}, {}
            for key in src:
                if key[3] != v or (key[2] is not None and key[2] != crop):
                    continue
                vals = [r2[(key, j)] for j in cols]
                row[key_name(key)] = RA.weighted(vals, w) if len(cols) > 1 else vals[0]
                ref[key_name(key)] = r2[(key, "ref")]
            entry["views"][v] = row
            entry["ref"][v] = ref
        out[t] = entry
    return out


def stage158_parity(targets, work158):
    """Largest difference between this stage's IMG readings and stage 158's step A (k = 1) for the whole groups."""
    path = Path(work158) / "ANAT.json"
    if not path.exists():
        return None
    regions = json.loads(path.read_text())["step_a"]["regions"]
    diffs = []
    for t in PARITY_TARGETS:
        g, _, crop = TARGETS[t]
        for v in VIEWS:
            diffs.append(abs(targets[t]["views"][v]["IMG"] - regions[crop][v]["unique"][g]))
    return float(max(diffs))


def score(out, work156, work158, work, a, jobs):
    work156, work158, work = Path(work156), Path(work158), Path(work)
    z, codes, feats, _ = RA.load_work(work156)
    facts = json.loads((work156 / "facts.json").read_text())
    groups = RA.column_groups()
    all_ids, subjects, z_check, pf = kept_subjects(a)
    parity = {"subjects": int(len(subjects)), "z_max_abs": float(np.max(np.abs(z_check - z)))
              if z_check.shape == z.shape else None}
    if parity["z_max_abs"] is None or parity["z_max_abs"] > 1e-9:
        raise SystemExit(f"the recomputed subjects and measures differ from stage 156's: {parity}")
    where = {s: i for i, s in enumerate(all_ids)}
    positions = np.array([where[s] for s in subjects])
    own = SA.own_parts(z, groups, K, jobs)
    old = work158 / "own_k1.npy"
    parity["own_k1_max_abs"] = float(np.max(np.abs(np.load(old) - own))) if old.exists() else None
    scores, share = SA.shared_scores(z, groups, K)
    ref = scores[:, 0]
    groups = dict(groups)
    if pf is not None:
        groups["PF"] = list(range(own.shape[1], own.shape[1] + pf.shape[1]))
        own = np.hstack([own, pf_own_parts(pf, scores, jobs)])
    parity["pf_read"] = pf is not None
    nets, export_facts = {}, json.loads((work / "export_facts.json").read_text())
    for s in SEEDS:
        for trained in (True, False):
            path = work / f"{RUN.format(s)}_{'trained' if trained else 'untrained'}.npz"
            if path.exists():
                d = np.load(path)
                if not np.array_equal(d["ids"].astype(str), all_ids):
                    raise SystemExit(f"{path.name}: its subjects differ from the bank's")
                nets[(s, trained)] = {k: d[k] for k in d.files if k not in ("ids", "meta")}
    src = sources_for(codes, nets, feats, positions, a.stage150, all_ids)
    columns = target_columns(groups)
    r2 = readings(src, columns, own, ref, jobs)
    targets = assemble(r2, src, columns, own)
    parity["stage158_img_max_abs"] = stage158_parity(targets, work158)
    wide = wide_sources(nets, positions)
    wide.update({k: v for k, v in src.items() if k[0] in ("IMG", "CODE", "C64", "FLOOR", "GAP")})
    r2w = readings(wide, columns, own, ref, jobs, reader=ridge_r2)
    ridge = assemble(r2w, wide, columns, own)
    report = {
        "stage": 183,
        "subjects": facts["subjects"],
        "parity": parity,
        "export": export_facts,
        "share": [float(x) for x in share[:3]],
        "settings": {"k": K, "components": COMPONENTS, "stored": STORED, "cell_share": CELL_SHARE, "gate": GATE,
                     "margin": MARGIN, "majority": MAJORITY, "targets": {t: list(v) for t, v in TARGETS.items()}},
        "sources": sorted({key_name(k) for k in src}),
        "targets": targets,
        "ridge256": ridge,
    }
    report["verdicts"] = verdicts(report)
    text = json.dumps(report, indent=1, default=float)
    if RA.SUBJECT_ID.search(text):
        raise SystemExit("the report holds something shaped like a subject ID")
    Path(out).write_text(text + "\n")
    print("SCORE", out, flush=True)
    return report


# --- the rules (PC) ---------------------------------------------------------------------------------------------------


def difference(views, high, low, seed):
    """Per view, high minus low for one seed; None where a source is missing."""
    out = {}
    for v, row in views.items():
        h = row.get(high if high in ("IMG",) else f"{high}_s{seed}")
        lo = row.get(low if low in ("IMG",) else f"{low}_s{seed}")
        out[v] = None if h is None or lo is None else h - lo
    return out


def step_call(views, high, low, margin=MARGIN, majority=MAJORITY, gain=False):
    """'loses' when the step's difference is at most -margin in both views in at least `majority` seeds; 'keeps' when
    it is above -margin in both views in at least `majority` seeds; otherwise 'unresolved'. With gain=True the
    question is whether `high` adds: 'recovers' at +margin or more in both views, 'does not' below +margin in both."""
    hits = misses = seeds = 0
    per_seed = {}
    for s in SEEDS:
        d = difference(views, high, low, s)
        if any(x is None for x in d.values()):
            continue
        seeds += 1
        per_seed[str(s)] = d
        if gain:
            hits += all(x >= margin for x in d.values())
            misses += all(x < margin for x in d.values())
        else:
            hits += all(x <= -margin for x in d.values())
            misses += all(x > -margin for x in d.values())
    if seeds < majority:
        call = "not read"
    elif hits >= majority:
        call = "recovers" if gain else "loses"
    elif misses >= majority:
        call = "does not" if gain else "keeps"
    else:
        call = "unresolved"
    return {"call": call, "seeds": seeds, "per_seed": per_seed}


def gated(entry, gate=GATE):
    return all(entry["views"][v]["IMG"] >= gate for v in VIEWS)


def overall(calls, positive, negative):
    """Across gated targets: `positive` for at least half (and at least one), `negative` for every one."""
    n = len(calls)
    if n == 0:
        return "no gated target"
    pos = sum(c == positive for c in calls)
    if pos >= max(1, (n + 1) // 2):
        return "yes"
    if all(c == negative for c in calls):
        return "no"
    return "partly"


def verdicts(report, margin=None):
    margin = MARGIN if margin is None else margin
    out = {"targets": {}, "gated": []}
    for t, entry in report["targets"].items():
        views = entry["views"]
        row = {"gate": gated(entry), "img_lower": min(views[v]["IMG"] for v in VIEWS)}
        if row["gate"]:
            out["gated"].append(t)
            row["B"] = step_call(views, "MAP", "MAP0", margin)
            row["A"] = step_call(views, "CODE", "MAP", margin)
            row["W"] = step_call(views, "C64", "CODE", margin, gain=True) if row["A"]["call"] == "loses" else None
            row["P"] = step_call(views, "POOL", "MAP", margin)
            row["H"] = step_call(views, "CODE", "POOL", margin)
        out["targets"][t] = row
    g = out["gated"]
    out["S183"] = overall([out["targets"][t]["B"]["call"] for t in g], "loses", "keeps")
    out["A183"] = overall([out["targets"][t]["A"]["call"] for t in g], "loses", "keeps")
    lost = [t for t in g if out["targets"][t]["A"]["call"] == "loses"]
    w = [out["targets"][t]["W"]["call"] for t in lost]
    out["W183"] = "not read (A loses no gated target)" if not lost else overall(w, "recovers", "does not")
    out["margin"] = margin
    return out


WORDS = {
    "S183": {"yes": "training removes them from the backbone (suppression)",
             "no": "training removes none of them from the backbone (no suppression)",
             "partly": "unresolved: the backbone loses some, not most"},
    "A183": {"yes": "the 20-unit code drops what its own backbone holds",
             "no": "the 20-unit code keeps what its backbone holds",
             "partly": "unresolved: the code drops some, not most"},
    "W183": {"yes": "the 64-unit code recovers most of what the 20-unit code drops (width)",
             "no": "the 64-unit code recovers none of it (not width; the pooling or the objective)",
             "partly": "unresolved: the 64-unit code recovers some"},
}


def fmt(x):
    return "  -  " if x is None else f"{x:+.3f}" if x < 0 else f" {x:.3f}"


def parity_failures(report):
    """Every parity check the rules require; a missing comparison file is a failure too."""
    p, out = report["parity"], []
    if p.get("z_max_abs") is None or p["z_max_abs"] > 1e-9:
        out.append(f"measures {p.get('z_max_abs')}")
    for k in ("own_k1_max_abs", "stage158_img_max_abs"):
        if p.get(k) is None or p[k] > TOLERANCE:
            out.append(f"{k} {p.get(k)}")
    runs = report["export"]["runs"]
    for s in SEEDS:
        r = runs.get(f"{RUN.format(s)}_trained", {}).get("code_parity")
        if r is None or r["min_unit_r"] < CODE_MIN_R:
            out.append(f"code parity s{s} {r}")
    return out


def describe(report, lines):
    v = report["verdicts"]
    p = report["parity"]
    lines.append(f"subjects {report['subjects'].get('with_every_measure')}; parity: measures {p['z_max_abs']:.1e}, "
                 f"own parts {p['own_k1_max_abs']}, IMG vs stage 158 {p['stage158_img_max_abs']}")
    codes = {k: r.get("code_parity") for k, r in report["export"]["runs"].items() if r.get("code_parity")}
    lines.append("code parity with stage 131 (lowest unit r, largest difference): "
                 + ", ".join(f"{k.split('_s')[-1].split('_')[0]} {x['min_unit_r']:.5f} {x['max_abs']:.1e}"
                             for k, x in codes.items()))
    failures = parity_failures(report)
    if failures:
        lines.append("PARITY FAILED (" + "; ".join(failures) + "): the verdicts below are not read")
    lines.append(f"margin m = {v['margin']}; gate: IMG >= {GATE} in both views")
    if not p.get("pf_read", True):
        lines.append("PF: not read (a subject lacks one of its six FreeSurfer values)")
    lines.append("")
    names = ["IMG", "MAP0", "MAP", "POOL", "CODE", "C64", "FLOOR", "GAP"]
    for t, entry in report["targets"].items():
        row = v["targets"][t]
        lines.append(f"{t} in {entry['crop']} ({entry['columns']} columns): gate {'passes' if row['gate'] else 'fails'}"
                     f" (IMG lower view {row['img_lower']:.3f})")
        for view, vals in entry["views"].items():
            cells = []
            for n in names:
                ks = [k for k in vals if k == n or k.startswith(n + "_s")]
                if ks:
                    cells.append(f"{n} " + "/".join(f"{vals[k]:.3f}" for k in sorted(ks)))
            lines.append(f"  {view}: " + "; ".join(cells))
        if row["gate"]:
            for step in ("B", "A", "W", "P", "H"):
                r = row.get(step)
                if r is None:
                    continue
                per = "; ".join(f"s{s} " + "/".join(fmt(x) for x in d.values()) for s, d in r["per_seed"].items())
                lines.append(f"  {step}: {r['call']} ({per})")
    lines.append("")
    if failures:
        lines.append("Rules S183, A183 and W183: not read (parity failed)")
        return
    for rule in ("S183", "A183", "W183"):
        word = WORDS[rule].get(v[rule], v[rule])
        lines.append(f"Rule {rule}: {v[rule]}: {word}")


def describe_sim(sim, lines):
    lines.append(f"Simulation: n = {sim['n']}, {sim['draws']} draws per level; chosen margin {sim['margin']}"
                 + (f"; rule-level false-loss bound {sim['rule_false_rate_bound']:.4f}" if "rule_false_rate_bound" in sim
                    else ""))
    for rho, lv in sim["levels"].items():
        m = f"{sim['margin']:.2f}" if sim["margin"] is not None else "0.04"
        loss = "; ".join(f"q {q}: drop {d['mean']:+.3f} (detected {d['detected'][m]:.2f})" for q, d in lv["loss"].items())
        lines.append(f"  rho {rho}: R2 {lv['r2_one']:.3f} (narrow {lv['r2_narrow']:.3f}); null sd {lv['null_sd']:.3f}, "
                     f"|null| 95% {lv['null_q95_abs']:.3f}, max {lv['null_max_abs']:.3f}; P(null <= -m) "
                     f"{lv['false_loss'][m]:.2f}; width charge {lv['width_charge_mean']:+.3f}; {loss}")


def rules(adni=None, sim=None, summary=None):
    lines = ["Stage 183: where the 2 mm contrastive network loses the own parts of FreeSurfer's measure groups", ""]
    if sim is not None and Path(sim).exists():
        describe_sim(json.loads(Path(sim).read_text()), lines)
        lines.append("")
    if adni is not None and Path(adni).exists():
        describe(json.loads(Path(adni).read_text()), lines)
    text = "\n".join(lines) + "\n"
    if summary is not None:
        Path(summary).write_text(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("out", type=Path)
    s.add_argument("--draws", type=int, default=25)
    s.add_argument("--jobs", type=int, default=4)
    e = sub.add_parser("export")
    e.add_argument("work", type=Path)
    e.add_argument("runs", nargs="+")
    e.add_argument("--exports")
    e.add_argument("--batch", type=int, default=8)
    c = sub.add_parser("score")
    c.add_argument("out", type=Path)
    c.add_argument("work156", type=Path)
    c.add_argument("work158", type=Path)
    c.add_argument("work", type=Path)
    for k in ("bank", "manifest", "anchors", "freesurfer"):
        c.add_argument(f"--{k}", required=True)
    c.add_argument("--stage150")
    c.add_argument("--jobs", type=int, default=16)
    r = sub.add_parser("rules")
    r.add_argument("--adni", type=Path)
    r.add_argument("--sim", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "simulate":
        simulate(a.out, a.draws, a.jobs)
    elif a.cmd == "export":
        export(a.work, a.runs, a.exports, a.batch)
    elif a.cmd == "score":
        score(a.out, a.work156, a.work158, a.work, a, a.jobs)
    else:
        rules(a.adni, a.sim, a.summary)


if __name__ == "__main__":
    main()
