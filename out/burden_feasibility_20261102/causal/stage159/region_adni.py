"""Stage 156 (rules in HANDOFF section 6, written 8 Dec about 09:45 and part D about 10:40, before this code ran): region
sub-blocks on ADNI at 2 mm. Stage 145's step A and stage 149's read map, with groups of columns in place of single
factors, so the same code runs on the synthetic bank (the parity check; one column per group) and on ADNI (FreeSurfer
measure groups); part D's crop training with shared slots (slots.py) on both.

    python region_adni.py parity OUT_DIR [--jobs 6]                       PC: stage 145's step A and stage 149's ceiling
                                                                          and codes, through this code
    python region_adni.py synthetic OUT.json [--jobs 6]                   PC: part D on stage 145's crops (rules D1, D2)
    python region_adni.py score OUT.json WORK_DIR --exports DIR --ae96 NPZ --ae96-untrained NPZ --floors DIR
        --stage150 DIR --bank DIR --manifest CSV --anchors CSV --freesurfer CSV --demographics CSV --apoe CSV
        --plasma CSV --mmse CSV --tables DIR [--jobs 16]                  cluster, CPU: everything on ADNI
    python region_adni.py rules [--adni SCORE.json] [--synthetic D.json] [--parity DIR] [--summary TXT] [--figures DIR]

Everything written to OUT.json is an aggregate over subjects. WORK_DIR (cluster only) holds the per-subject inputs.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crop_gate as G  # noqa: E402
import factor_map as F  # noqa: E402
import read_map as M  # noqa: E402
import region_map as R  # noqa: E402
import slots as SL  # noqa: E402

VIEWS = ("T1", "FLAIR")
OTHER = {"T1": "FLAIR", "FLAIR": "T1"}
BANK_KEYS = {"T1": "t1", "FLAIR": "flair"}
SHOWS = 0.10
NEAR, LINES = 0.03, (0.08, 0.12)
SEED = 156
COMPONENTS = 64
MIN_PIECES = 3
CARRIED = 2  # of the three C20 seeds
SEEDS = (42, 1, 2)
EXPORT = "adni_n4_96_codebatch_predict1_c20_20k_j3_s{}"
WIDER = {"C32": "c32/exports/adni_n4_96_codebatch_predict1_c32_20k_j3_s{}",
         "C64": "c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s{}"}
GEO = {"GEO8": 8, "GEO16": 16}
SETS = ("ANAT", "GEO8", "GEO16")
GATED = ("ANAT", "GEO8")  # GEO16 is described: step A only
DOMAIN = 0.02
IMAGE_UNITS = 20
BOOT, PERMS = 2000, 1000
D_SEEDS_SYN = (156, 157, 158, 159, 160)
D_SEEDS_ADNI = (156, 157, 158)
D_SLOTS_PER_GROUP = 2
TOLERANCE = 1e-6
SUBJECT_ID = re.compile(r"\d{3}_S_\d{3,5}")

# --- the measure groups, fixed in the rules -------------------------------------------------------------------------
LOBES = {
    "frontal": ("SuperiorFrontal", "RostralMiddleFrontal", "CaudalMiddleFrontal", "ParsOpercularis", "ParsTriangularis",
                "ParsOrbitalis", "LateralOrbitofrontal", "MedialOrbitofrontal", "Precentral", "Paracentral",
                "FrontalPole"),
    "parietal": ("SuperiorParietal", "InferiorParietal", "Supramarginal", "Postcentral", "Precuneus"),
    "occipital": ("LateralOccipital", "Lingual", "Cuneus", "Pericalcarine"),
    "temporal": ("SuperiorTemporal", "MiddleTemporal", "InferiorTemporal", "Bankssts", "TransverseTemporal",
                 "TemporalPole", "Fusiform"),
}
GROUPS = {
    "GLOBAL": [("log", "ST10CV"), ("log", "ST154SV"), ("log", "ST155SV"), ("log", "ST152SV")],
    "VENT": [("log", c) for c in ("ST37SV", "ST96SV", "ST30SV", "ST89SV", "ST127SV", "ST9SV")],
    "MTL": [("log", "ST29SV"), ("log", "ST88SV"), ("log", "ST12SV"), ("log", "ST71SV"), ("log", "ST24CV"),
            ("raw", "ST24TA"), ("log", "ST83CV"), ("raw", "ST83TA"), ("log", "ST44CV"), ("raw", "ST44TA"),
            ("log", "ST103CV"), ("raw", "ST103TA")],
    "THICK": [("lobe", lobe) for lobe in LOBES],
    "DGM": [("log", c) for c in ("ST61SV", "ST120SV", "ST16SV", "ST75SV", "ST53SV", "ST112SV", "ST42SV", "ST101SV")],
    "WMH": [("log1p", "ST128SV")],
    "ASYM": [("asym", ("ST29SV", "ST88SV")), ("asym", ("ST37SV", "ST96SV"))],
}
MEMORY = "adas13"  # stage 148's labels have no ADNI-Mem composite, so ADAS-Cog 13 (the rules' fallback)
STEP_C_LABELS = ("impaired", "ad", "mmse", "apoe4", "ptau217", "ab42_40", "nfl", "gfap", "adas13", "cdrsb", "faq",
                 "moca", "ravlt_immediate", "ravlt_delayed", "logical_memory_delayed", "animal_fluency", "trails_b",
                 "gds", "tau_meta_temporal", "tau_entorhinal", "csf_abeta42", "csf_ptau", "csf_tau")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- the generic core: groups of columns in place of factors --------------------------------------------------------


def cols_of(groups):
    return {g: list(c) for g, c in groups.items()}


def weighted(r2s, weights):
    w = np.asarray(weights, np.float64)
    return float(np.sum(w * np.asarray(r2s)) / np.sum(w))


def unique_parts(z, groups, jobs=1):
    """Each column minus its cross-fitted kernel-ridge prediction from every other group's columns."""
    from joblib import Parallel, delayed

    tasks = []
    for g, cols in groups.items():
        others = [k for k in range(z.shape[1]) if k not in cols]
        tasks += [(j, others) for j in cols]
    res = Parallel(n_jobs=jobs, backend="loky")(delayed(G.residual)(z[:, j], z[:, o]) for j, o in tasks)
    out = np.empty_like(z, dtype=np.float64)
    for (j, _), r in zip(tasks, res):
        out[:, j] = r
    return out


def read_crop(crop, view, feats, z, unique, groups, voxels):
    row = {"voxels": int(voxels), "raw": {}, "unique": {}}
    for g, cols in groups.items():
        raw = [G.kernel_r2(feats, z[:, j]) for j in cols]
        uni = [G.kernel_r2(feats, unique[:, j]) for j in cols]
        row["raw"][g] = weighted(raw, z[:, cols].var(0)) if len(cols) > 1 else raw[0]
        row["unique"][g] = weighted(uni, unique[:, cols].var(0)) if len(cols) > 1 else uni[0]
    return crop, view, row


def signatures(regions, crops, names, threshold=SHOWS):
    return {g: [r for r in crops if all(regions[r][v]["unique"][g] >= threshold for v in regions[r])] for g in names}


def pieces_from(sig, names):
    groups = {}
    for g in names:
        key = tuple(sig[g])
        if key:
            groups.setdefault(key, []).append(g)
    order = sorted(groups.items(), key=lambda kv: (-len(kv[0]), names.index(kv[1][0])))
    return [{"signature": list(s), "factors": gs} for s, gs in order]


def lattice_targets(z, groups, pieces):
    out = []
    for p, up in zip(pieces, F.above(pieces)):
        given = [j for g in up for j in groups[g]]
        cols = []
        for g in p["factors"]:
            for j in groups[g]:
                cols.append(G.residual(z[:, j], z[:, given]) if given else G.standardized(z[:, [j]])[:, 0])
        out.append(np.stack(cols, 1))
    return out


def step_a(feats, crops, z, groups, voxels, jobs, unique=None):
    from joblib import Parallel, delayed

    names = list(groups)
    if unique is None:
        unique = unique_parts(z, groups, jobs)
    rows = Parallel(n_jobs=jobs, backend="loky")(
        delayed(read_crop)(c, v, feats[f"{c}_{v}"], z, unique, groups, voxels[c]) for c in crops for v in VIEWS)
    regions = {c: {} for c in crops}
    for c, v, row in rows:
        regions[c][v] = row
    sig = signatures(regions, crops, names)
    pieces = pieces_from(sig, names)
    report = {"crops": list(crops), "groups": {g: len(c) for g, c in groups.items()}, "shows": SHOWS,
              "regions": regions, "signatures": sig, "pieces": pieces, "above": F.above(pieces),
              "unseen": [g for g in names if not sig[g]]}
    return report, unique


def score_pieces(zw, z, groups, bases, step):
    rows = []
    for i, (p, d) in enumerate(zip(step["pieces"], R.find_pieces(bases, step["pieces"]))):
        t = step["_targets"][i]
        whole = float(np.mean([G.kernel_r2(zw, t[:, j]) for j in range(t.shape[1])]))
        row = {"factors": p["factors"], "dims": int(d.shape[1]), "whole": whole, "part": None, "coverage": None,
               "own": None, "full": None, "purity": None, "recovered": False, "directions": d.tolist()}
        if d.shape[1]:
            code = zw @ d
            part = float(np.mean([G.kernel_r2(code, t[:, j]) for j in range(t.shape[1])]))
            allowed = [j for g in p["factors"] + step["above"][i] for j in groups[g]]
            own = float(np.mean([G.kernel_r2(z[:, allowed], code[:, k]) for k in range(code.shape[1])]))
            full = float(np.mean([G.kernel_r2(z, code[:, k]) for k in range(code.shape[1])]))
            row.update(part=part, own=own, full=full, coverage=part / whole if whole >= R.READ else None,
                       purity=own / full if full >= R.READ else None)
            row["recovered"] = R.is_recovered(row)
        rows.append(row)
    return rows


def score_view(zw, z, groups, view, feats, step):
    bases, crops, cov = {}, {}, {}
    for c in step["crops"]:
        basis, r2, e, cc = M.read_subspace(feats[f"{c}_{OTHER[view]}"], zw)
        bases[c] = basis
        cov[c] = (e, cc)
        crops[c] = {"rank": int(basis.shape[1]), "r2": sorted((float(x) for x in r2), reverse=True)}
    pieces = score_pieces(zw, z, groups, bases, step)
    for p in pieces:
        d = np.asarray(p["directions"]).reshape(zw.shape[1], -1)
        p["read"] = {c: (float(np.mean([M.read_r2(d[:, k], *cov[c]) for k in range(d.shape[1])]))
                         if d.shape[1] else None) for c in step["crops"]}
    return {"units": int(zw.shape[1]), "crops": crops, "overlaps": R.overlaps(bases), "pieces": pieces}


def score_code(name, family, seed, emb, z, groups, feats, step):
    record = {"bundle": name, "family": family, "seed": seed, "views": {}}
    for view in VIEWS:
        zw = R.whiten(emb[view], R.REVISIONS[1])
        record["views"][view] = score_view(zw, z, groups, view, feats, step)
    return M.finish(record)


def ceiling_codes(z, seed, noise=3):
    rng = np.random.default_rng(seed)
    wide = np.column_stack([G.standardized(z), rng.standard_normal((len(z), noise))])
    q = np.linalg.qr(rng.standard_normal((wide.shape[1], wide.shape[1])))[0]
    b = wide @ q
    return {"a": z, "b": b, "c": np.tanh(G.standardized(b))}


def run_codes(tasks, z, groups, feats, step, jobs):
    """tasks: [(name, family, seed, {view: code})]."""
    from joblib import Parallel, delayed

    public = {k: v for k, v in step.items() if not k.startswith("_")}
    public["_targets"] = step["_targets"]
    return Parallel(n_jobs=jobs, backend="loky")(
        delayed(score_code)(n, f, s, e, z, groups, feats, public) for n, f, s, e in tasks)


def gate_need(n):
    """ADNI's rule: every piece but at most one, and at least 3."""
    return max(MIN_PIECES, n - 1)


def gate(ceiling, n):
    by = {c["family"]: c for c in ceiling}
    a, b = by["CEILING_A"]["recovered"], by["CEILING_B"]["recovered"]
    need = gate_need(n)
    return [x and y for x, y in zip(a, b)], sum(a) >= need and sum(b) >= need


# --- parity: the synthetic bank through this code --------------------------------------------------------------------


def compare(new, old, path=""):
    if isinstance(old, dict):
        out = [f"{path}: keys {sorted(set(old) ^ set(new))}"] if set(old) - set(new) else []
        for k in old:
            if k in new:
                out += compare(new[k], old[k], f"{path}.{k}")
        return out
    if isinstance(old, list):
        if len(old) != len(new):
            return [f"{path}: length {len(new)} vs {len(old)}"]
        return [m for i, (x, y) in enumerate(zip(new, old)) for m in compare(x, y, f"{path}[{i}]")]
    if isinstance(old, (int, float)) and not isinstance(old, bool) and old is not None:
        return [] if new is not None and abs(float(new) - float(old)) <= TOLERANCE else [f"{path}: {new} vs {old}"]
    return [] if new == old else [f"{path}: {new} vs {old}"]


def synthetic_problem():
    z = F.factors("test")
    groups = {f: [j] for j, f in enumerate(G.NAMES)}
    feats = dict(np.load(R.PCS))
    masks = G.masks(revision=1)
    return z, groups, feats, {c: int(masks[c].sum()) for c in F.CROPS}


def stage145_bundles():
    root = HERE.parent
    out = []
    for name in json.loads((root / "stage145" / "region_map_codes.json").read_text())["codes"]:
        here, there = root / "stage145" / name["bundle"], root / name["bundle"]
        out.append(here if here.exists() else there)
    return out


def parity_passed(lines):
    """Every check line reads "NAME: matches ..." ("46 mismatches" also holds "matches", so a substring test cannot)."""
    return all(line.split(": ", 1)[1].startswith("matches") for line in lines)


def parity(out_dir, jobs):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    z, groups, feats, voxels = synthetic_problem()
    step, _ = step_a(feats, list(F.CROPS), z, groups, voxels, jobs)
    lines = []
    old = json.loads(R.STEP_A.read_text())
    for key in ("regions", "signatures", "pieces", "above", "unseen"):
        bad = compare(step[key], old[key], key)
        lines.append(f"step A {key}: {'matches' if not bad else f'{len(bad)} mismatches, first {bad[:3]}'}")
    targets = lattice_targets(z, groups, step["pieces"])
    ref = np.load(R.TARGETS, allow_pickle=True)
    worst = max(float(np.max(np.abs(targets[i] - ref[f"piece{i}"]))) for i in range(len(targets)))
    lines.append(f"lattice targets: {'matches' if worst <= TOLERANCE else 'differs'} (largest difference {worst:.1e})")
    step["_targets"] = targets
    codes = ceiling_codes(z, M.SEED)
    ceiling = run_codes([(f"ceiling ({k})", f"CEILING_{k.upper()}", None, {v: codes[k] for v in VIEWS})
                         for k in ("a", "b", "c")], z, groups, feats, step, jobs)
    oldc = {c["family"]: c for c in json.loads((HERE.parent / "stage149" / "ceiling.json").read_text())["codes"]}
    for c in ceiling:
        bad = compare({k: c[k] for k in ("recovered", "views")}, {k: oldc[c["family"]][k] for k in ("recovered", "views")},
                      c["family"])
        lines.append(f"stage 149 ceiling {c['family']}: {'matches' if not bad else f'{len(bad)} mismatches, first {bad[:3]}'}")
    tasks = []
    for path in stage145_bundles():
        b = np.load(path, allow_pickle=True)
        if not np.allclose(np.asarray(b["z_content"], np.float64), z, atol=1e-3):
            raise SystemExit(f"{path}: not the bank's test subjects in order")
        tasks.append((path.name, R.family(path.name), R.seed_of(path.stem), {v: b[R.EMB[v]] for v in VIEWS}))
    codes_new = run_codes(tasks, z, groups, feats, step, jobs)
    oldk = {c["bundle"]: c for c in json.loads((HERE.parent / "stage149" / "read_map_codes.json").read_text())["codes"]}
    bad = []
    for c in codes_new:
        bad += compare({k: c[k] for k in ("recovered", "views")}, {k: oldk[c["bundle"]][k] for k in ("recovered", "views")},
                       c["bundle"])
    lines.append(f"stage 149 codes ({len(codes_new)} of {len(oldk)}): "
                 + ("matches" if not bad and len(codes_new) == len(oldk) else f"{len(bad)} mismatches, first {bad[:3]}"))
    passed = parity_passed(lines)
    lines.append(f"parity: {'passes' if passed else 'FAILS: nothing is submitted (stage 156 rules)'}")
    text = "\n".join(lines)
    print(text)
    (out_dir / "parity.txt").write_text(text + "\n")
    return passed


# --- part D on the synthetic bank ------------------------------------------------------------------------------------


def synthetic_train_features(path):
    if Path(path).exists():
        return dict(np.load(path))
    masks = G.masks(revision=1)
    feats = {f"{c}_{v}": G.crop_features(G.VIEWS[v], masks[c], "train") for c in F.CROPS for v in VIEWS}
    np.savez(path, **feats)
    return feats


def d_run(arm, seed, train_feats, test_feats, pieces, crops, widths, z, groups, targets, above, untrained=False):
    import torch

    torch.set_num_threads(1)
    trained, init, lay, info = SL.train(train_feats, pieces, crops, widths, VIEWS, arm, seed, return_untrained=True)
    emb = (init if untrained else trained)(test_feats)
    rows = SL.score(emb, lay, pieces, above, targets, z, cols_of(groups), VIEWS, G.kernel_r2)
    return {"arm": "UNTRAINED" if untrained else arm, "seed": seed, "info": info, "pieces": rows}


def synthetic(out, jobs):
    from joblib import Parallel, delayed

    z, groups, test_feats, _ = synthetic_problem()
    step = json.loads(R.STEP_A.read_text())
    pieces, above = step["pieces"], step["above"]
    widths = [len(p["factors"]) for p in pieces]
    targets = [np.load(R.TARGETS, allow_pickle=True)[f"piece{i}"] for i in range(len(pieces))]
    train_feats = synthetic_train_features(Path(out).parent / "crop_train.npz")
    tasks = [(arm, s, False) for arm in SL.ARMS for s in D_SEEDS_SYN] + [("SAME", D_SEEDS_SYN[0], True)]
    runs = Parallel(n_jobs=jobs, backend="loky")(
        delayed(d_run)(arm, s, train_feats, test_feats, pieces, list(F.CROPS), widths, z, groups, targets, above, u)
        for arm, s, u in tasks)
    report = {"stage": 156, "part": "D-synthetic", "pieces": pieces, "widths": widths, "seeds": list(D_SEEDS_SYN),
              "runs": runs}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def d_verdicts(report, shared=None):
    pieces = report["pieces"]
    shared = shared if shared is not None else [i for i, p in enumerate(pieces) if len(p["signature"]) > 1]
    local = [i for i, p in enumerate(pieces) if len(p["signature"]) == 1]
    by = {(r["arm"], r["seed"]): r for r in report["runs"]}
    seeds = report["seeds"]
    deltas = [float(np.mean([by[("ALL", s)]["pieces"][i]["recovery"] - by[("SAME", s)]["pieces"][i]["recovery"]
                             for i in shared])) for s in seeds]
    gains = {" + ".join(pieces[i]["factors"]): [by[("ALL", s)]["pieces"][i]["gain"]["mean"] for s in seeds]
             for i in local}
    same_gains = {" + ".join(pieces[i]["factors"]): [by[("SAME", s)]["pieces"][i]["gain"]["mean"] for s in seeds]
                  for i in local}
    return deltas, gains, same_gains


# --- ADNI: the inputs (cluster) -------------------------------------------------------------------------------------


def lobe_codes(names):
    """lobe -> [(TA code, SA code)] over both hemispheres, from measure_names.json."""
    by = {v: k for k, v in names.items()}
    out = {}
    for lobe, regions in LOBES.items():
        pairs = []
        for side in ("Left", "Right"):
            for r in regions:
                ta, sa = by.get(f"{side}{r} thick"), by.get(f"{side}{r} area")
                if ta is None or sa is None:
                    raise SystemExit(f"no thickness or area code for {side}{r}")
                pairs.append((ta, sa))
        out[lobe] = pairs
    return out


def measure_row(icv, values, lobes):
    """One subject's measure columns in GROUPS' order (nan where missing)."""
    def get(code):
        return icv if code == "ST10CV" else values.get(code, np.nan)

    row = []
    for g, items in GROUPS.items():
        for kind, what in items:
            if kind == "log":
                x = get(what)
                row.append(np.log(x) if np.isfinite(x) and x > 0 else np.nan)
            elif kind == "raw":
                row.append(get(what))
            elif kind == "log1p":
                x = get(what)
                row.append(np.log1p(x) if np.isfinite(x) and x >= 0 else np.nan)
            elif kind == "asym":
                left, right = get(what[0]), get(what[1])
                row.append((left - right) / (left + right) if np.isfinite(left + right) and left + right > 0 else np.nan)
            else:
                ta = np.array([get(t) for t, _ in lobes[what]])
                sa = np.array([get(s) for _, s in lobes[what]])
                row.append(float(np.sum(ta * sa) / np.sum(sa)) if np.isfinite(ta).all() and np.isfinite(sa).all()
                           else np.nan)
    return row


def column_groups():
    out, j = {}, 0
    for g, items in GROUPS.items():
        out[g] = list(range(j, j + len(items)))
        j += len(items)
    return out


def residualized(s, acq, seed=SEED):
    """stage 154's residualized: s minus its out-of-fold ridge prediction from the acquisition one-hots."""
    from sklearn.linear_model import RidgeCV

    import code_to_code as T
    import name_content as N

    s = np.asarray(s, dtype=np.float64).reshape(len(s), -1)
    acq = np.asarray(acq, dtype=np.float64)
    pred = np.zeros(s.shape)
    for held in T.fold_list(len(s), seed=seed):
        fit = np.setdiff1d(np.arange(len(s)), held)
        mean, sd = acq[fit].mean(0), acq[fit].std(0)
        sd[sd < 1e-8] = 1.0
        model = RidgeCV(alphas=N.ALPHAS, alpha_per_target=True).fit((acq[fit] - mean) / sd, s[fit])
        pred[held] = np.asarray(model.predict((acq[held] - mean) / sd)).reshape(len(held), -1)
    return s - pred


def bank_index(bank):
    where = {}
    for split in ("train", "val", "test"):
        for i, s in enumerate(np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)):
            where[s] = (split, i)
    return where


def crop_voxels(bank, masks, chunk=64):
    """Per split and view, each crop's voxels for every subject of the split: {(split, view): {crop: (n, voxels)}};
    with the domain statistics (sum and sum of squares over the training subjects, per view)."""
    out, stats = {}, {}
    for split in ("train", "val", "test"):
        for view, key in BANK_KEYS.items():
            arr = np.load(Path(bank) / f"{split}_{key}.npy", mmap_mode="r")
            parts = {c: [] for c in masks}
            if split == "train":
                s1 = np.zeros(arr.shape[1:], np.float64)
                s2 = np.zeros(arr.shape[1:], np.float64)
                s0 = np.zeros(arr.shape[1:], np.int32)
            for start in range(0, len(arr), chunk):
                x = np.asarray(arr[start:start + chunk], np.float32)
                for c, m in masks.items():
                    parts[c].append(x[:, m])
                if split == "train":
                    s1 += x.sum(0)
                    s2 += (x.astype(np.float64) ** 2).sum(0)
                    s0 += (x != 0).sum(0)
            out[(split, view)] = {c: np.concatenate(v) for c, v in parts.items()}
            if split == "train":
                stats[view] = (s1, s2, len(arr), s0)
    return out, stats


def pcs(train, rows):
    """stage 137's crop_features on arrays: the training subjects' top 64 components, applied to `rows`."""
    xt = np.asarray(train, np.float32)
    mean = xt.mean(0)
    xt = xt - mean
    vals, vecs = np.linalg.eigh((xt @ xt.T).astype(np.float64))
    order = np.argsort(vals)[::-1][:COMPONENTS]
    basis = (xt.T @ vecs[:, order]) / np.sqrt(np.maximum(vals[order], 1e-12))
    return ((np.asarray(rows, np.float32) - mean) @ basis).astype(np.float64)


def geometric(domain, k):
    from sklearn.cluster import KMeans

    xyz = np.argwhere(domain).astype(np.float64)
    labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(xyz)
    out = np.full(domain.shape, -1, np.int16)
    out[domain] = labels
    return out


def prepare(a, work):
    """Every per-subject input, saved in WORK_DIR (cluster only); returns the aggregate facts."""
    import adni_anchors as A
    import adni_audit as AU
    import added_value as V
    import biomarker_graph as BG
    import more_labels as ML
    import name_content as N
    import shared_measures as SM

    codes = {f"C20_s{s}": f"{a.exports}/{EXPORT.format(s)}.npz" for s in SEEDS}
    codes.update({"AE96": a.ae96, "AE96_UNTRAINED": a.ae96_untrained})
    floors = {f"FLOOR_s{s}": Path(a.floors) / f"{EXPORT.format(s)}.npz" for s in SEEDS}
    codes.update({k: str(p) for k, p in floors.items() if p.exists()})
    for fam, pattern in WIDER.items():
        for s in SEEDS:
            p = Path(a.stage150) / f"{pattern.format(s)}.npz"
            if p.exists():
                codes[f"{fam}_s{s}"] = str(p)
    reps, (ids_tr, ids_he) = A.representations(codes, {}, [], a.bank)
    all_ids = np.concatenate([ids_tr, ids_he]).astype(str)
    facts = {"codes": sorted(reps), "floors_found": sorted(k for k, p in floors.items() if p.exists())}
    values, near, identity = A.load_anchors(a.anchors, manifest=a.manifest)
    raw, _, raw_counts = SM.raw_measures(a.anchors, a.freesurfer)
    names = json.loads((HERE / "measure_names.json").read_text())
    lobes = lobe_codes(names)
    info, _ = AU.subjects(a.manifest, a.anchors)
    present = [s for s in all_ids if s in info]
    lab = AU.label_codes(info, present)
    acq_of = dict(zip(present, np.concatenate([AU.one_hot(*lab[k]) for k in N.ACQUISITION], 1)))
    rows, ok = {}, []
    for s in all_ids:
        if s in near and s in raw and s in acq_of:
            r = measure_row(raw[s][0], raw[s][1], lobes)
            if np.isfinite(r).all():
                rows[s] = r
                ok.append(s)
    keep = np.array([i for i, s in enumerate(all_ids) if s in rows])
    subjects = all_ids[keep]
    facts["subjects"] = {"bank": len(all_ids), "same_visit": int(sum(s in near for s in all_ids)),
                         "with_freesurfer": int(sum(s in near and s in raw for s in all_ids)),
                         "with_every_measure": len(subjects), "train": int(sum(i < len(ids_tr) for i in keep)),
                         "identity": identity, "freesurfer_counts": raw_counts}
    z_raw = np.array([rows[s] for s in subjects], np.float64)
    acq = np.array([acq_of[s] for s in subjects])
    z = G.standardized(residualized(z_raw, acq))
    groups = column_groups()
    # codes on the kept subjects
    code_arrays = {}
    for label, (_, _, _, tr, he) in reps.items():
        both = np.concatenate([np.asarray(tr), np.asarray(he)], axis=1)[:, keep]
        if label == "image":
            both = both[:, :, :IMAGE_UNITS]
        code_arrays[label] = both.astype(np.float64)
    # crops
    anat = dict(np.load(HERE / "crops_anat.npz"))
    vox, stats = crop_voxels(a.bank, anat)
    s1, s2, n, s0 = stats["T1"]
    sd_t1 = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0))
    s1f, s2f, nf, _ = stats["FLAIR"]
    sd_fl = np.sqrt(np.maximum(s2f / nf - (s1f / nf) ** 2, 0))
    sd = np.maximum(sd_t1, sd_fl)
    domain = sd > DOMAIN * sd.max()
    brain = s0 / n >= 0.5
    facts["alignment"] = {c: {"voxels": int(m.sum()), "in_bank_population": float((m & brain).sum() / m.sum()),
                              "in_domain": float((m & domain).sum() / m.sum())} for c, m in anat.items()}
    parcels = {name: geometric(domain, k) for name, k in GEO.items()}
    geo_masks = {f"{name}_{i:02d}": parcels[name] == i for name in GEO for i in range(GEO[name])}
    gvox, _ = crop_voxels(a.bank, geo_masks)
    where = bank_index(a.bank)
    feats = {}
    for set_name, masks, source in (("ANAT", anat, vox), ("GEO", geo_masks, gvox)):
        for c in masks:
            for v in VIEWS:
                per = {sp: source[(sp, v)][c] for sp in ("train", "val", "test")}
                rows_x = np.stack([per[where[s][0]][where[s][1]] for s in subjects])
                feats[f"{c}_{v}"] = pcs(per["train"], rows_x)
    facts["crops"] = {"ANAT": {c: int(m.sum()) for c, m in anat.items()},
                      **{name: {f"{name}_{i:02d}": int((parcels[name] == i).sum()) for i in range(k)}
                         for name, k in GEO.items()}}
    facts["domain_voxels"] = int(domain.sum())
    # labels for step C and the geometry of stage 154
    vals, _ = V.clinical(a.anchors, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
    main = BG.main_subjects(a.anchors, a.manifest)
    more, _ = ML.targets(a.tables, {s: main[s] for s in subjects if s in main})
    labels, base = [], []
    for s in subjects:
        c, m = vals.get(s, {}), more.get(s, {})
        dx = c.get("diagnosis", np.nan)
        row = {"impaired": float(dx in (1.0, 2.0)) if np.isfinite(dx) else np.nan,
               "ad": float(dx == 2.0) if np.isfinite(dx) else np.nan}
        for k in ("mmse", "apoe4", "ptau217", "ab42_40", "nfl", "gfap"):
            row[k] = c.get(k, np.nan)
        for k in STEP_C_LABELS:
            if k not in row:
                row[k] = m.get(k, np.nan)
        labels.append([row[k] for k in STEP_C_LABELS])
        base.append([c.get("age", np.nan), c.get("male", np.nan)])
    volumes = N.bank_volumes(a.bank, list(subjects))
    geometry = np.array([sum((N.geometry_of(volumes[key][i]) for key in N.BANK_VIEWS), [])
                         for i in range(len(subjects))], np.float64)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "inputs.npz", z=z, acq=acq, labels=np.array(labels, np.float64), base=np.array(base, np.float64),
             geometry=geometry, **{f"code__{k}": v for k, v in code_arrays.items()},
             **{f"feat__{k}": v for k, v in feats.items()})
    np.savez_compressed(work / "parcels.npz", **parcels, domain=domain)
    facts["labels_present"] = {k: int(np.isfinite(np.array(labels)[:, j]).sum()) for j, k in enumerate(STEP_C_LABELS)}
    facts["memory_label"] = MEMORY
    (work / "facts.json").write_text(json.dumps(facts, indent=1, default=str) + "\n")
    print(f"prepared: {len(subjects)} subjects, {len(code_arrays)} representations, {len(feats)} crop features",
          flush=True)
    return facts


def load_work(work):
    d = np.load(Path(work) / "inputs.npz")
    codes = {k[6:]: d[k] for k in d.files if k.startswith("code__")}
    feats = {k[6:]: d[k] for k in d.files if k.startswith("feat__")}
    return d["z"], codes, feats, d


def set_crops(set_name, feats):
    if set_name == "ANAT":
        return [c for c in json.loads((HERE / "crops.json").read_text())["order"] if f"{c}_T1" in feats]
    return sorted({k.rsplit("_", 1)[0] for k in feats if k.startswith(set_name + "_")})


def family_of(label):
    return label.rsplit("_s", 1)[0] if re.search(r"_s\d+$", label) else label.upper()


def seed_of(label):
    m = re.search(r"_s(\d+)$", label)
    return int(m.group(1)) if m else None


# --- step C (cluster) -------------------------------------------------------------------------------------------------


def base_q(base):
    q, r = np.linalg.qr(np.column_stack([np.ones(len(base)), base]))
    keep = np.abs(np.diag(r)) > 1e-9 * np.abs(np.diag(r)).max()
    return q[:, keep]


def partial_r2(y, base, x, q=None):
    """1 - SSE(y ~ base + x) / SSE(y ~ base), by least squares with an intercept (Frisch-Waugh: y and x residualized
    on [1, base], then y's residual on x's)."""
    q = base_q(base) if q is None else q
    ry = y - q @ (q.T @ y)
    rx = x - q @ (q.T @ x)
    beta, *_ = np.linalg.lstsq(rx, ry, rcond=None)
    fitted = rx @ beta
    return float(fitted @ fitted / (ry @ ry))


def step_c(record, code, labels, base, carried, permutations=PERMS):
    """For each carried piece with directions in a view: partial R2 of every label given base, permutation p; and
    for MEMORY, the paired bootstrap of MTL's piece against every other carried piece (mean over the views)."""
    rng = np.random.default_rng(SEED)
    out = {"pieces": {}, "memory": None}
    piece_codes = {}
    for i in carried:
        for v_index, view in enumerate(VIEWS):
            d = np.asarray(record["views"][view]["pieces"][i]["directions"]).reshape(-1)
            units = record["views"][view]["units"]
            d = d.reshape(units, -1)
            if not d.shape[1]:
                continue
            zw = R.whiten(code[v_index], R.REVISIONS[1])
            piece_codes[(i, view)] = zw @ d
    for (i, view), x in piece_codes.items():
        rows = {}
        for j, name in enumerate(STEP_C_LABELS):
            y = labels[:, j]
            ok = np.isfinite(y) & np.isfinite(base).all(1)
            if ok.sum() < 50 or np.nanstd(y[ok]) == 0:
                continue
            q = base_q(base[ok])
            obs = partial_r2(y[ok], base[ok], x[ok], q)
            null = np.array([partial_r2(y[ok], base[ok], x[ok][rng.permutation(ok.sum())], q)
                             for _ in range(permutations)])
            rows[name] = {"partial_r2": obs, "p": float((1 + (null >= obs).sum()) / (1 + permutations)),
                          "n": int(ok.sum())}
        out["pieces"][f"{i}_{view}"] = rows
    return out, piece_codes


def memory_test(piece_codes, labels, base, mtl, carried, boot=BOOT):
    """MTL's piece against every other carried piece for MEMORY: per other piece, the paired bootstrap of the
    difference in partial R2 (mean over the views where both have directions)."""
    j = STEP_C_LABELS.index(MEMORY)
    y = labels[:, j]
    ok = np.where(np.isfinite(y) & np.isfinite(base).all(1))[0]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ok), (boot, len(ok)))
    out = {}
    for other in carried:
        if other == mtl:
            continue
        views = [v for v in VIEWS if (mtl, v) in piece_codes and (other, v) in piece_codes]
        if not views:
            out[str(other)] = {"views": 0}
            continue

        def diff(rows):
            return float(np.mean([partial_r2(y[rows], base[rows], piece_codes[(mtl, v)][rows])
                                  - partial_r2(y[rows], base[rows], piece_codes[(other, v)][rows]) for v in views]))

        point = diff(ok)
        samples = np.array([diff(ok[i]) for i in idx])
        out[str(other)] = {"views": len(views), "point": point, "lo": float(np.percentile(samples, 2.5)),
                           "hi": float(np.percentile(samples, 97.5))}
    return out


def benjamini_hochberg(ps):
    ps = np.asarray(ps, np.float64)
    order = np.argsort(ps)
    q = ps[order] * len(ps) / (np.arange(len(ps)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


# --- part D on ADNI (cluster; described) ------------------------------------------------------------------------------


def d_adni(z, groups, feats, step, jobs):
    from joblib import Parallel, delayed

    import code_to_code as T

    pieces, above = step["pieces"], step["above"]
    crops = step["crops"]
    widths = [D_SLOTS_PER_GROUP * len(p["factors"]) for p in pieces]
    folds = T.fold_list(len(z), seed=SEED)

    def one(arm, seed):
        import torch

        torch.set_num_threads(1)
        emb = None
        for held in folds:
            fit = np.setdiff1d(np.arange(len(z)), held)
            trained, lay, info = SL.train({k: v[fit] for k, v in feats.items()}, pieces, crops, widths, VIEWS, arm,
                                          seed)
            e = trained({k: v[held] for k, v in feats.items()})
            if emb is None:
                emb = {k: np.zeros((len(z), x.shape[1])) for k, x in e.items()}
            for k, x in e.items():
                emb[k][held] = x
        rows = SL.score(emb, lay, pieces, above, step["_targets"], z, cols_of(groups), VIEWS, G.kernel_r2)
        return {"arm": arm, "seed": seed, "info": info, "pieces": rows}

    runs = Parallel(n_jobs=jobs, backend="loky")(delayed(one)(arm, s) for arm in SL.ARMS for s in D_SEEDS_ADNI)
    return {"pieces": pieces, "widths": widths, "seeds": list(D_SEEDS_ADNI), "runs": runs}


# --- the ADNI score (cluster) ------------------------------------------------------------------------------------------


def adni_score(out, work, a, jobs):
    work = Path(work)
    if not (work / "inputs.npz").exists():
        prepare(a, work)
    facts = json.loads((work / "facts.json").read_text())
    z, codes, feats, d = load_work(work)
    groups = column_groups()
    report = {"stage": 156, "facts": facts, "groups": {g: [GROUPS[g][k][1] if isinstance(GROUPS[g][k][1], str)
                                                            else list(GROUPS[g][k][1]) for k in range(len(c))]
                                                        for g, c in groups.items()},
              "sets": {}}
    unique = None
    for set_name in SETS:
        crops = set_crops(set_name, feats)
        cache = work / f"{set_name}.json"
        if cache.exists():
            report["sets"][set_name] = json.loads(cache.read_text())
            continue
        voxels = facts["crops"][set_name]
        step, unique = step_a(feats, crops, z, groups, voxels, jobs, unique)
        entry = {"step_a": step}
        print(f"{set_name}: {len(step['pieces'])} pieces: "
              + " | ".join(" + ".join(p["factors"]) for p in step["pieces"]), flush=True)
        n = len(step["pieces"])
        if set_name in GATED and n >= MIN_PIECES:
            step["_targets"] = lattice_targets(z, groups, step["pieces"])
            cc = ceiling_codes(z, SEED)
            ceiling = run_codes([(f"ceiling ({k})", f"CEILING_{k.upper()}", None, {v: cc[k] for v in VIEWS})
                                 for k in ("a", "b", "c")], z, groups, feats, step, jobs)
            kept, passed = gate(ceiling, n)
            entry.update(ceiling=ceiling, kept=kept, passed=passed, need=gate_need(n))
            print(f"{set_name}: gate {'passes' if passed else 'fails'}", flush=True)
            if passed:
                tasks = [(label, family_of(label), seed_of(label), {v: codes[label][i] for i, v in enumerate(VIEWS)})
                         for label in sorted(codes)]
                records = run_codes(tasks, z, groups, feats, step, jobs)
                entry["codes"] = records
                entry["step_c"] = step_c_all(records, codes, d, kept, step)
                entry["geometry"] = geometry_reading(records, codes, d["geometry"])
            if set_name == "ANAT" and "_targets" in step:
                entry["D"] = d_adni(z, groups, feats, step, jobs)
        step.pop("_targets", None)
        cache.write_text(json.dumps(entry, default=float) + "\n")
        report["sets"][set_name] = entry
    report["anat_vs_geo"] = anat_vs_geo(report)
    text = json.dumps(report, indent=1, default=float)
    if SUBJECT_ID.search(text):
        raise SystemExit("the report holds something shaped like a subject ID")
    Path(out).write_text(text + "\n")
    print("SCORE", out, flush=True)


def carried_pieces(records, kept):
    c20 = [r for r in records if r["family"] == "C20"]
    floor = [r for r in records if r["family"] == "FLOOR"]
    out = []
    for i, k in enumerate(kept):
        if not k:
            continue
        if sum(r["recovered"][i] for r in c20) >= CARRIED and not (floor and all(r["recovered"][i] for r in floor)):
            out.append(i)
    return out


def step_c_all(records, codes, d, kept, step):
    labels, base = d["labels"], np.column_stack([d["acq"], d["base"]])
    carried = carried_pieces(records, kept)
    mtl = next((i for i in carried if "MTL" in step["pieces"][i]["factors"]), None)
    out = {"carried": carried, "mtl_piece": mtl, "labels": list(STEP_C_LABELS), "memory": MEMORY, "per_code": {}}
    for r in records:
        if r["family"] not in ("C20", "AE96"):
            continue
        res, piece_codes = step_c(r, codes[r["bundle"]], labels, base, carried)
        if mtl is not None and r["family"] == "C20":
            res["memory"] = memory_test(piece_codes, labels, base, mtl, carried)
        ps = [(k, lab, x["p"]) for k, rows in res["pieces"].items() for lab, x in rows.items()]
        if ps:
            q = benjamini_hochberg([p for _, _, p in ps])
            for (k, lab, _), qq in zip(ps, q):
                res["pieces"][k][lab]["q"] = float(qq)
        out["per_code"][r["bundle"]] = res
    return out


def geometry_reading(records, codes, geometry):
    out = {}
    for r in records:
        if r["family"] not in ("C20", "AE96", "AE96_UNTRAINED"):
            continue
        row = {}
        for v_index, view in enumerate(VIEWS):
            zw = R.whiten(codes[r["bundle"]][v_index], R.REVISIONS[1])
            for i, p in enumerate(r["views"][view]["pieces"]):
                dd = np.asarray(p["directions"]).reshape(zw.shape[1], -1)
                if dd.shape[1]:
                    x = zw @ dd
                    row[f"{i}_{view}"] = float(np.mean([G.kernel_r2(geometry, x[:, k]) for k in range(x.shape[1])]))
        out[r["bundle"]] = row
    return out


def anat_vs_geo(report):
    """Per code and view: for each ANAT piece and each GEO8 piece with directions, the cosines of their principal
    angles in the whitened code (= the canonical correlations of the two projections); the first one."""
    a, g = report["sets"].get("ANAT", {}), report["sets"].get("GEO8", {})
    if "codes" not in a or "codes" not in g:
        return None
    gb = {r["bundle"]: r for r in g["codes"]}
    out = {}
    for r in a["codes"]:
        if r["bundle"] not in gb:
            continue
        row = {}
        for view in VIEWS:
            for i, p in enumerate(r["views"][view]["pieces"]):
                da = np.asarray(p["directions"]).reshape(r["views"][view]["units"], -1)
                for j, q in enumerate(gb[r["bundle"]]["views"][view]["pieces"]):
                    dg = np.asarray(q["directions"]).reshape(r["views"][view]["units"], -1)
                    if da.shape[1] and dg.shape[1]:
                        row[f"A{i}-G{j}_{view}"] = float(np.linalg.svd(da.T @ dg, compute_uv=False)[0])
        out[r["bundle"]] = row
    return out


# --- the rules (PC) ----------------------------------------------------------------------------------------------------


def outcome_a(n):
    if n >= 4:
        return "the regions separate sub-combinations of the measures"
    if n <= 2:
        return "they do not"
    return "unresolved"


def outcome_b(carried, n):
    if n and carried == n:
        return "the contrastive code carries the anatomical pieces, found from the images without labels"
    if carried <= n / 2:
        return "it does not"
    return "unresolved"


def lower(regions, crop, g):
    return min(regions[crop][v]["unique"][g] for v in VIEWS)


def describe_step_a(name, step, lines):
    names = list(step["groups"])
    n = len(step["pieces"])
    lines.append(f"-- {name}, step A: {len(step['crops'])} crops, {n} pieces"
                 + (f"; shows nowhere: {', '.join(step['unseen'])}" if step["unseen"] else ""))
    for p, up in zip(step["pieces"], step["above"]):
        lines.append(f"   {' + '.join(p['factors']):24s} shows in {len(p['signature']):2d}: {' '.join(p['signature'])}"
                     f"  given {', '.join(up) or '(nothing)'}")
    lines.append(f"   unique R2 (lower view; * shows)  " + "".join(f"{c[-6:]:>8s}" for c in step["crops"]))
    for g in names:
        cells = "".join(f"{lower(step['regions'], c, g):+7.2f}{'*' if c in step['signatures'][g] else ' '}"
                        for c in step["crops"])
        lines.append(f"   {g:32s} {cells}")
    near = [(g, c, lower(step["regions"], c, g)) for g in names for c in step["crops"]
            if abs(lower(step["regions"], c, g) - SHOWS) <= NEAR]
    lines.append(f"   stability: {len(near)} group-crop entries within {NEAR} of the line"
                 + "".join(f"; {g} {c} {x:+.3f}" for g, c, x in near[:6]))
    for line in LINES:
        pieces = pieces_from(signatures(step["regions"], step["crops"], names, line), names)
        lines.append(f"   at line {line:.2f}: {len(pieces)} pieces: " + " | ".join(" + ".join(p["factors"])
                                                                              for p in pieces))
    return n


def describe_codes(name, entry, lines):
    step = entry["step_a"]
    names = [" + ".join(p["factors"]) for p in step["pieces"]]
    lines.append(f"-- {name}, the gate (every piece but at most one, at least {MIN_PIECES}: {entry['need']} of "
                 f"{len(names)}, in both views, in (a) and (b))")
    for c in entry["ceiling"]:
        lines.append(f"   {c['bundle']:12s} " + ", ".join(f"{n} {'yes' if r else 'no'}"
                                                         for n, r in zip(names, c["recovered"])))
        for v in VIEWS:
            ps = c["views"][v]["pieces"]
            lines.append(f"      reading {OTHER[v]:5s} crops: dims {' '.join(str(p['dims']) for p in ps)} | coverage "
                         + " ".join('-' if p['coverage'] is None else f"{p['coverage']:.2f}" for p in ps)
                         + " | purity " + " ".join('-' if p['purity'] is None else f"{p['purity']:.2f}" for p in ps))
    lines.append(f"gate {name}: {'passes' if entry['passed'] else 'fails: no code is read with this set'}; kept: "
                 + (", ".join(n for n, k in zip(names, entry["kept"]) if k) or "none"))
    if not entry["passed"]:
        return None
    by = {}
    for c in entry["codes"]:
        by.setdefault(c["family"], []).append(c)
    lines.append("   pieces recovered (both views), per family")
    for fam in ("C20", "AE96", "AE96_UNTRAINED", "FLOOR", "C32", "C64", "IMAGE"):
        if fam in by:
            lines.append(f"   {fam:15s} ({len(by[fam])}): " + ", ".join(
                f"{n} {sum(c['recovered'][i] for c in by[fam])}" for i, n in enumerate(names)))
    kept = entry["kept"]
    floor = by.get("FLOOR", [])
    excluded = [i for i, k in enumerate(kept) if k and floor and all(c["recovered"][i] for c in floor)]
    counted = [i for i, k in enumerate(kept) if k and i not in excluded]
    carried = [i for i in counted if sum(c["recovered"][i] for c in by.get("C20", [])) >= CARRIED]
    lines.append(f"rule B156 ({name}): {len(carried)} of {len(counted)} pieces carried (recovered in at least {CARRIED} "
                 f"of {len(by.get('C20', []))} C20 codes): {outcome_b(len(carried), len(counted))}"
                 + (f"; recovered by every floor, so counted in no verdict: {', '.join(names[i] for i in excluded)}"
                    if excluded else ""))
    ae = by.get("AE96", [])
    lines.append(f"R156 ({name}, described: one autoencoder seed): " + "; ".join(
        f"{names[i]}: C20 {'carries' if i in carried else 'does not carry'}, AE96 "
        f"{'recovers' if ae and ae[0]['recovered'][i] else 'does not recover'}" for i in counted))
    lines.append("   per piece, median over codes and views (C20): dims, coverage, purity, whole")
    for i, n in enumerate(names):
        vals = [c["views"][v]["pieces"][i] for c in by.get("C20", []) for v in VIEWS]
        med = lambda k: np.nanmedian([np.nan if x[k] is None else x[k] for x in vals])  # noqa: E731
        lines.append(f"      {n:24s} dims {med('dims'):.0f}  coverage {med('coverage'):.2f}  purity "
                     f"{med('purity'):.2f}  whole {med('whole'):.2f}")
    lines.append("   the region-to-code table (median read R2 of each piece's directions per crop; * signature)")
    for fam in ("C20", "AE96"):
        if fam not in by:
            continue
        lines.append(f"   {fam:27s}" + "".join(f"{c[-6:]:>8s}" for c in step["crops"]))
        for i, n in enumerate(names):
            cells = []
            for c in step["crops"]:
                x = [k["views"][v]["pieces"][i]["read"][c] for k in by[fam] for v in VIEWS]
                x = [y for y in x if y is not None]
                cells.append(f"{np.median(x):7.2f}{'*' if c in step['pieces'][i]['signature'] else ' '}"
                             if x else "     - ")
            lines.append(f"      {n:24s}" + "".join(cells))
    return carried, names


def describe_c(entry, names, lines):
    c = entry.get("step_c")
    if not c:
        return
    lines.append(f"-- step C: carried pieces {', '.join(names[i] for i in c['carried']) or 'none'}; memory label "
                 f"{c['memory']}")
    mtl = c["mtl_piece"]
    if mtl is None:
        lines.append("rule M156: MTL's piece is not carried, so it does not apply")
    else:
        larger = smaller = 0
        for bundle, res in c["per_code"].items():
            if not bundle.startswith("C20") or res.get("memory") is None:
                continue
            m = res["memory"]
            others = [x for x in m.values() if x.get("views")]
            if others and all(x["lo"] > 0 for x in others):
                larger += 1
            if any(x.get("views") and x["hi"] < 0 for x in m.values()):
                smaller += 1
            lines.append(f"   {bundle}: MTL minus " + ", ".join(
                f"{names[int(k)]} {x['point']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]" if x.get("views") else
                f"{names[int(k)]} (no views)" for k, x in m.items()))
        verdict = ("the medial-temporal sub-block carries memory over the others" if larger >= 2 else
                   "it does not" if smaller >= 2 else "unresolved")
        lines.append(f"rule M156: larger in {larger} of 3 seeds, below another in {smaller}: {verdict}")
    lines.append("   described: labels with q < .05 (BH over pieces x labels x views, per code)")
    for bundle, res in c["per_code"].items():
        hits = [f"{names[int(k.split('_')[0])]}[{k.split('_')[1]}] {lab} {x['partial_r2']:.3f}"
                for k, rows in res["pieces"].items() for lab, x in rows.items() if x.get("q", 1) < 0.05]
        lines.append(f"   {bundle}: " + ("; ".join(hits) if hits else "none"))


def verdict_d1_adni(deltas):
    """D1 on ADNI (3 seeds): median ALL - SAME on the shared blocks >= .05 with every seed > 0."""
    med = float(np.median(deltas))
    if med >= 0.05 and all(d > 0 for d in deltas):
        return med, "the cross-region losses improve the shared blocks"
    if med <= 0.01:
        return med, "they do not"
    return med, "unresolved"


def verdict_d2_adni(gains):
    """D2 on ADNI (3 seeds): every local piece's gain in ALL >= .10 in at least 2 of 3 seeds."""
    if all(sum(g >= 0.10 for g in gs) >= 2 for gs in gains.values()):
        return "the local slots add information beyond the shared ones"
    if any(sum(g < 0.05 for g in gs) >= 2 for gs in gains.values()):
        return "they do not"
    return "unresolved"


def verdict_d3(recovery, need):
    """D3, per local piece: its own slot's recovery of its lattice target (its unique part) in ALL, per seed."""
    if sum(r >= 0.10 for r in recovery) >= need:
        return "holds its own part"
    if sum(r < 0.05 for r in recovery) >= need:
        return "does not hold its own part"
    return "unresolved"


def describe_d(report, lines, label, ruled, adni=False):
    deltas, gains, same_gains = d_verdicts(report)
    names = [" + ".join(p["factors"]) for p in report["pieces"]]
    by = {(r["arm"], r["seed"]): r for r in report["runs"]}
    lines.append(f"-- {label}: blocks " + ", ".join(f"{n} {w} ({' '.join(p['signature'])})"
                                                  for n, w, p in zip(names, report["widths"], report["pieces"])))
    for arm in ("SAME", "ALL", "UNTRAINED"):
        runs = [r for r in report["runs"] if r["arm"] == arm]
        if not runs:
            continue
        lines.append(f"   {arm:9s} recovery (median over seeds): " + ", ".join(
            f"{n} {np.median([r['pieces'][i]['recovery'] for r in runs]):.2f}" for i, n in enumerate(names)))
    lines.append("   per seed, ALL minus SAME on the shared blocks: " + " ".join(f"{x:+.3f}" for x in deltas))
    med, v1 = (verdict_d1_adni if adni else SL.verdict_d1)(deltas)
    lines.append(f"{'rule D1' if ruled else 'D1 (described)'}: median {med:+.3f}: {v1 if ruled else '(no verdict)'}")
    for n, g in gains.items():
        lines.append(f"   local {n}: gain in ALL " + " ".join(f"{x:+.3f}" for x in g) + " | in SAME "
                     + " ".join(f"{x:+.3f}" for x in same_gains[n]))
    if gains:
        lines.append(f"{'rule D2' if ruled else 'D2 (described)'}: "
                     f"{(verdict_d2_adni if adni else SL.verdict_d2)(gains) if ruled else '(no verdict)'}")
    by_all = {r["seed"]: r for r in report["runs"] if r["arm"] == "ALL"}
    for i, p in enumerate(report["pieces"]):
        if len(p["signature"]) != 1:
            continue
        rec = [by_all[s]["pieces"][i]["recovery"] for s in report["seeds"]]
        need = 2 if adni else 3
        lines.append(f"{'rule D3' if adni else 'D3 (described; written after this result)'} ({names[i]}): own slot's "
                     f"recovery in ALL " + " ".join(f"{x:+.3f}" for x in rec) + f": {verdict_d3(rec, need)}")
    agreement = {}
    for arm in ("SAME", "ALL"):
        runs = [r for r in report["runs"] if r["arm"] == arm]
        for i, n in enumerate(names):
            xs = [x for r in runs for x in r["pieces"][i]["agreement"].values()]
            if xs:
                agreement.setdefault(n, {})[arm] = float(np.median(xs))
    if agreement:
        lines.append("   agreement between crops' copies (first canonical correlation, median): " + "; ".join(
            f"{n} SAME {a.get('SAME', np.nan):.2f} ALL {a.get('ALL', np.nan):.2f}" for n, a in agreement.items()))


def rules(adni=None, synthetic_path=None, parity_dir=None, summary=None):
    lines = ["== Stage 156: region sub-blocks on ADNI at 2 mm, and part D (crop training with shared slots)"]
    if parity_dir and (Path(parity_dir) / "parity.txt").exists():
        lines.append("-- " + (Path(parity_dir) / "parity.txt").read_text().strip().splitlines()[-1])
    if synthetic_path and Path(synthetic_path).exists():
        describe_d(json.loads(Path(synthetic_path).read_text()), lines, "part D on the synthetic bank", True)
    if adni and Path(adni).exists():
        rep = json.loads(Path(adni).read_text())
        f = rep["facts"]
        lines.append(f"-- ADNI subjects: {f['subjects']['with_every_measure']} with every measure (bank "
                     f"{f['subjects']['bank']}, same-visit {f['subjects']['same_visit']}, with FreeSurfer "
                     f"{f['subjects']['with_freesurfer']}); representations {', '.join(f['codes'])}")
        lines.append("-- ANAT crops against the bank's population (share of each crop's voxels in it): " + ", ".join(
            f"{c} {x['voxels']} vox {x['in_bank_population']:.2f}" for c, x in f["alignment"].items()))
        for set_name in SETS:
            entry = rep["sets"].get(set_name)
            if not entry:
                continue
            n = describe_step_a(set_name, entry["step_a"], lines)
            if set_name in GATED:
                lines.append(f"rule A156 ({set_name}): {n} pieces: {outcome_a(n)}")
            if "ceiling" in entry:
                res = describe_codes(set_name, entry, lines)
                if res:
                    describe_c(entry, res[1], lines)
            if "D" in entry:
                describe_d(entry["D"], lines, "part D on ADNI (ANAT; ruled 8 Dec 13:28, before its result)",
                           True, adni=True)
        if rep.get("anat_vs_geo"):
            lines.append("-- ANAT against GEO8 pieces (first canonical correlation, median over C20 codes and views)")
            keys = sorted({k.rsplit("_", 1)[0] for row in rep["anat_vs_geo"].values() for k in row})
            c20 = [b for b in rep["anat_vs_geo"] if b.startswith("C20")]
            for k in keys:
                xs = [rep["anat_vs_geo"][b][f"{k}_{v}"] for b in c20 for v in VIEWS if f"{k}_{v}" in rep["anat_vs_geo"][b]]
                if xs:
                    lines.append(f"   {k}: {np.median(xs):.2f}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("parity")
    q.add_argument("out", type=Path)
    q.add_argument("--jobs", type=int, default=6)
    s = sub.add_parser("synthetic")
    s.add_argument("out", type=Path)
    s.add_argument("--jobs", type=int, default=6)
    c = sub.add_parser("score")
    c.add_argument("out", type=Path)
    c.add_argument("work", type=Path)
    for k in ("exports", "ae96", "ae96-untrained", "floors", "stage150", "bank", "manifest", "anchors", "freesurfer",
              "demographics", "apoe", "plasma", "mmse", "tables"):
        c.add_argument(f"--{k}", required=True)
    c.add_argument("--jobs", type=int, default=16)
    r = sub.add_parser("rules")
    r.add_argument("--adni", type=Path)
    r.add_argument("--synthetic", type=Path)
    r.add_argument("--parity", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "parity":
        sys.exit(0 if parity(a.out, a.jobs) else 1)
    elif a.cmd == "synthetic":
        synthetic(a.out, a.jobs)
    elif a.cmd == "score":
        adni_score(a.out, a.work, a, a.jobs)
    else:
        rules(a.adni, a.synthetic, a.parity, a.summary)


if __name__ == "__main__":
    main()
