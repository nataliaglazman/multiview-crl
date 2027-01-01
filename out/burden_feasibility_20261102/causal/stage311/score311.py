"""Stage 311 (rules in causal/stage311/NOTES.md, written 22 Dec 2026 11:45, before this code or any result): at 1 mm,
what fine detail does the contrastive code keep that the autoencoder misses, and where in the brain is it? No training.

  python score311.py score OUT_DIR --adni DIR --bank DIR --anchors CSV --freesurfer CSV --manifest CSV
      --demographics CSV --apoe CSV --plasma CSV --mmse CSV --tables146 DIR --tables173 DIR --ashs CSV   # cluster, CPU
  python score311.py rules --score score.json --sim sim_summary.json [--out DIR]                         # PC

score writes OUT_DIR/score.json and OUT_DIR/maps.npz: aggregates over at least 156 people, no subject ID. Codes, the
predicted parts and the directions' scores stay in memory on the cluster.
"""

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import split311 as X

CODES = {  # name -> path under adni/, one file a seed
    "C1": "stage210/exports/adni_n4_192_codebatch_predict1_c64_20k_j6_s{}.npz",
    "A1": "stage180/ae192_u64_s{}/trained.npz",
    "C2": "stage150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s{}.npz",
    "A2": "stage175/ae96_u64_s{}/trained.npz",
    "C1_20": "stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s{}.npz",
    "A1_20": "stage157/ae192_u20_s{}/trained.npz",
    "C2_20": "stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{}.npz",
    "A2_20": "stage157/ae96_u20_s{}/trained.npz",
    "ae512": "stage175/ae96_u512_s{}/trained.npz"}
STOPPED = {  # early-stopped runs: the step is in the file name
    "B1": ("stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{}_step{}k.npz",
           {42: 16, 1: 10, 2: 12}),
    "Rstop": ("stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{}_step{}k.npz",
              {42: 8, 1: 16, 2: 8})}
UNITS = {"C1": 64, "A1": 64, "C2": 64, "A2": 64, "C1_20": 20, "A1_20": 20, "C2_20": 20, "A2_20": 20, "ae512": 512,
         "B1": 512, "Rstop": 512}
C1_SHA = {42: "62a7462e1162", 1: "81a76ce5dc64", 2: "6a056b98c51f"}  # stage 210's record (gate I)
G207 = {42: (0.085780, 0.096155), 1: (0.067407, 0.076396), 2: (0.104491, 0.096657)}  # stage 207's g (gate R)
GATE_R = 0.002
PEOPLE = (1121, 431)
ARMS = {  # arm -> (kind, the other 1 mm model, the 2 mm codes, bridge, control, wide 2 mm codes)
    "C1": ("C1", "A1", ("C2", "A2"), "B1", True, ("Rstop", "ae512")),
    "A1": ("A1", "C1", ("C2", "A2"), "B1", True, ("Rstop", "ae512")),
    "C1_20": ("C1_20", "A1_20", ("C2_20", "A2_20"), None, False, None),
    "A1_20": ("A1_20", "C1_20", ("C2_20", "A2_20"), None, False, None),
    "B1": ("B1", "A1", ("Rstop", "ae512"), None, False, None)}
MAPPED = ("C1", "A1")
RIDGE = np.logspace(-3, 5, 17)  # stage 143's family readout
CHUNK, MASK_SCANS, MASK_SHARE, CROP = 32, 64, 0.95, 64
ID_PATTERN = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")


# --- codes ---------------------------------------------------------------------------------------------------------


def path_of(adni, name, seed):
    if name in STOPPED:
        pattern, steps = STOPPED[name]
        return Path(adni) / pattern.format(seed, steps[seed])
    return Path(adni) / CODES[name].format(seed)


def load(adni, names=None):
    """name -> seed -> (training (2, n, units), new (2, m, units)), each unit standardized on the training people, and
    the people every file shares (gate I)."""
    codes, ids = {}, None
    for name in names or UNITS:
        codes[name] = {}
        for s in X.SEEDS:
            with np.load(path_of(adni, name, s), allow_pickle=True) as d:
                these = (d["ids_train"].astype(str), np.concatenate([d["ids_val"], d["ids_test"]]).astype(str))
                tr = np.asarray(d["code_train"], dtype=np.float64)
                new = np.concatenate([d["code_val"], d["code_test"]], axis=1).astype(np.float64)
            if ids is None:
                ids = these
            elif not (np.array_equal(ids[0], these[0]) and np.array_equal(ids[1], these[1])):
                raise SystemExit(f"gate I fails: {name} seed {s} holds other people, or another order")
            if tr.shape != (2, len(ids[0]), UNITS[name]) or new.shape != (2, len(ids[1]), UNITS[name]):
                raise SystemExit(f"gate I fails: {name} seed {s} has shapes {tr.shape} and {new.shape}")
            if not (np.isfinite(tr).all() and np.isfinite(new).all()):
                raise SystemExit(f"gate I fails: {name} seed {s} holds a value that is not finite")
            pairs = [X.standardized(tr[v], new[v]) for v in range(2)]
            codes[name][s] = (np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs]))
    return codes, ids


def gate_i(adni, ids):
    sha = {s: hashlib.sha256(path_of(adni, "C1", s).read_bytes()).hexdigest()[:12] for s in X.SEEDS}
    return {"people": [len(ids[0]), len(ids[1])], "c1_sha": {str(s): x for s, x in sha.items()},
            "passes": (len(ids[0]), len(ids[1])) == PEOPLE and sha == C1_SHA}


# --- the split (one process a target) ------------------------------------------------------------------------------

_W = {}


def start_worker(adni):
    codes, ids = load(adni)
    _W.update(codes=codes, labels=X.fold_labels(len(ids[0])), counts=X.resample_counts(len(ids[1])))


def one_target(job):
    arm, seed, v = job
    kind, other, coarse, bridge, control, wide = ARMS[arm]
    numbers, part, hyper = X.study(_W["codes"], kind, other, coarse, seed, v, _W["labels"], _W["counts"], bridge=bridge,
                                   control=control, wide=wide)
    return arm, seed, v, numbers, part if arm in MAPPED else None, hyper


def one_207(job):
    """Stage 207's 1 mm added share, with its grid and codes (gate R)."""
    seed, v = job
    rest = [s for s in X.SEEDS if s != seed]
    t = X.Target(tuple(_W["codes"]["C1_20"][seed][i][v] for i in (0, 1)), _W["labels"], _W["counts"], X.GRID207)
    first = t.step(t.z, X.join(_W["codes"], [("C2_20", s) for s in rest], v))
    return seed, v, t.step(first["left"], X.join(_W["codes"], [("C1_20", s) for s in rest], v))["share"]


def split_all(adni, processes, log):
    jobs = [(arm, s, v) for arm in ARMS for s in X.SEEDS for v in range(2)]
    jobs.sort(key=lambda j: not ARMS[j[0]][4])  # the long ones first
    with get_context("spawn").Pool(processes, initializer=start_worker, initargs=(str(adni),)) as pool:
        seen = pool.map(one_207, [(s, v) for s in X.SEEDS for v in range(2)], chunksize=1)
        diffs = {f"{s}_{X.VIEWS[v]}": [g, G207[s][v]] for s, v, g in seen}
        worst = max(abs(a - b) for a, b in diffs.values())
        gate = {"shares": diffs, "largest_difference": worst, "passes": worst <= GATE_R}
        log(f"gate R: stage 207's six shares repeated within {worst:.6f}")
        results = []
        for r in pool.imap_unordered(one_target, jobs, chunksize=1):
            results.append(r)
            log(f"split {r[0]} seed {r[1]} {X.VIEWS[r[2]]}: " + ", ".join(
                f"{k} {r[3][k][0]:.3f}" for k in ("coarse", "both", "only", "rest")))
    return gate, results


def aggregate(results):
    """Every number: the median over seeds of the mean over scans, with intervals; the rules' differences and ratios on
    the same resamples."""
    per, out, boots = {}, {}, {}
    for arm, s, v, numbers, _, hyper in results:
        for name, value in numbers.items():
            per.setdefault((arm, name), {})[(s, v)] = value
        per.setdefault((arm, "hyper"), {})[(s, v)] = hyper
    for (arm, name), vals in per.items():
        if name == "hyper":
            out.setdefault(arm, {})["hyper"] = {f"{s}_{X.VIEWS[v]}": [list(h) for h in hs] for (s, v), hs in vals.items()}
            continue
        point, boot, seeds = X.over_seeds(vals)
        boots[(arm, name)] = (point, boot)
        views = {X.VIEWS[v]: float(np.median([vals[(s, v)][0] for s in X.SEEDS])) for v in range(2)}
        out.setdefault(arm, {})[name] = {"point": point, "interval": X.interval(boot), "seeds": seeds, "views": views}
    rules = {}
    for tag, c, a in (("main", "C1", "A1"), ("units_20", "C1_20", "A1_20")):
        (pc, bc), (pa, ba) = boots[(c, "only")], boots[(a, "only")]
        rules[f"D_{tag}"] = {"point": pc - pa, "interval": X.interval(bc - ba)}
    for arm in MAPPED:
        (po, bo), (pb, bb) = boots[(arm, "only")], boots[(arm, "bridge")]
        safe = np.where(np.abs(bo) < 1e-6, 1e-6, bo)
        rules[f"rho_{arm}"] = {"point": pb / po, "interval": X.interval(bb / safe)}
        px, bx = boots[(arm, "only_from_other_scan")]
        rules[f"other_scan_{arm}"] = {"point": px / po, "interval": X.interval(bx / safe)}
    return out, rules


# --- directions, scans ---------------------------------------------------------------------------------------------


def all_directions(results):
    """arm -> view -> split311.directions(...), and the parts themselves: (arm, view) -> seed -> (training, new)."""
    parts = {}
    for arm, s, v, _, part, _ in results:
        if part is not None:
            parts.setdefault((arm, v), {})[s] = part
    return {arm: {v: X.directions(parts[(arm, v)]) for v in range(2)} for arm in MAPPED}, parts


def column(arm, v, d):
    return f"{arm}_{X.VIEWS[v]}_d{d + 1}"


def scan(images, i):
    volume, brain = X.standard_volume(images[i])
    mean, detail, count = X.block_maps(volume, brain)
    return volume, mean, detail, count


def whole_blocks(images, i):
    """Which 2 mm blocks lie entirely inside the brain."""
    return X.pool2((np.asarray(images[i]) != 0).astype(np.float32)) == 8


def fill(values, valid):
    """People whose block holds too little brain take the chunk's mean there."""
    k = np.maximum(valid.sum(0), 1)
    mean = (values * valid).sum(0) / k
    return np.where(valid, values, mean)


def scan_pass(bank, scores, ids, threads, log):
    """One pass over every 1 mm scan. scores: view index -> (names, (people, columns)). For every column: its
    correlation with each 2 mm block's brightness and fine detail (all people; the new people alone), and the average
    1 mm scan of the highest and the lowest fifth of people. Also each scan's sharpness and the average scan."""
    n_train = len(ids[0])
    all_ids = np.concatenate(ids)
    pool = ThreadPoolExecutor(threads)
    files = {v: [(split, np.load(Path(bank) / f"{split}_{X.VIEWS[v].lower()}.npy", mmap_mode="r"))
                 for split in ("train", "val", "test")] for v in range(2)}
    order = np.concatenate([np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
                            for split in ("train", "val", "test")])
    if not np.array_equal(order, all_ids):
        raise SystemExit("gate I fails: the 1 mm scans are of other people, or in another order")
    full = 0
    for v in range(2):
        first = files[v][0][1]
        k = min(MASK_SCANS, len(first))
        full = full + np.mean(list(pool.map(lambda i: whole_blocks(first, i), range(k))), 0)  # noqa: B023
    mask = full / 2 >= MASK_SHARE
    log(f"mask: {int(mask.sum())} blocks of 2 mm")
    out = {"mask": mask, "blocks": int(mask.sum())}
    sharp = np.zeros((len(all_ids), 2))
    for v in range(2):
        names, u = scores[v]
        own = [j for j, n in enumerate(names) if "_seed" not in n]  # averages for the directions, not each seed's
        top = u[:, own] >= np.quantile(u[:, own], 0.8, axis=0)
        low = u[:, own] <= np.quantile(u[:, own], 0.2, axis=0)
        maps = {(m, part): X.Correlation(int(mask.sum()), len(names)) for m in ("brightness", "detail")
                for part in ("train", "new")}
        shape = files[v][0][1].shape[1:]
        average = np.zeros(shape, dtype=np.float64)
        high_sum = np.zeros((len(own),) + shape, dtype=np.float32)
        low_sum = np.zeros((len(own),) + shape, dtype=np.float32)
        at = 0
        for split, images in files[v]:
            for start in range(0, len(images), CHUNK):
                index = range(start, min(start + CHUNK, len(images)))
                got = list(pool.map(lambda i: scan(images, i), index))  # noqa: B023
                rows = at + np.arange(start, start + len(got))
                valid = np.stack([g[3][mask] >= 4 for g in got])
                part = "train" if rows[0] < n_train else "new"
                for m, k in (("brightness", 1), ("detail", 2)):
                    values = np.stack([g[k][mask] for g in got])
                    if m == "detail":
                        sharp[rows, v] = [np.exp(x[ok]).mean() - X.EPS_DETAIL for x, ok in zip(values, valid)]
                    maps[(m, part)].add(fill(values, valid), u[rows])
                for r, g in zip(rows, got):
                    average += g[0]
                    for j in np.flatnonzero(top[r]):
                        high_sum[j] += g[0]
                    for j in np.flatnonzero(low[r]):
                        low_sum[j] += g[0]
            at += len(images)
            log(f"scans: {X.VIEWS[v]} {split} read")
        out[X.VIEWS[v]] = {
            "names": names, "own": [names[j] for j in own], "average": (average / at).astype(np.float32),
            "high": high_sum / top.sum(0)[:, None, None, None], "low": low_sum / low.sum(0)[:, None, None, None],
            "group": [int(top.sum(0).min()), int(low.sum(0).min())],
            "maps": {m: {"all": maps[(m, "train")].plus(maps[(m, "new")]).r(), "new": maps[(m, "new")].r()}
                     for m in ("brightness", "detail")}}
    pool.shutdown()
    return out, sharp


def to_volume(values, mask):
    out = np.zeros(mask.shape, dtype=np.float32)
    out[mask] = values
    return out


def describe_maps(passed, crop=CROP):
    """The maps' summaries, and the arrays that go back: maps, averages and crops around each map's strongest block."""
    mask = passed["mask"]
    arrays, summary = {"mask": mask}, {"blocks": passed["blocks"]}
    for view in X.VIEWS:
        p = passed[view]
        arrays[f"average_{view}"] = p["average"].astype(np.float16)
        index = {n: j for j, n in enumerate(p["names"])}
        for j, n in enumerate(p["own"]):
            rec = {}
            for m in ("brightness", "detail"):
                r, r_new = p["maps"][m]["all"][index[n]], p["maps"][m]["new"][index[n]]
                vol = to_volume(r, mask)
                top = X.peaks(vol, mask)
                seeds = [p["maps"][m]["all"][index[f"{n}_seed{s}"]] for s in X.SEEDS]
                arrays[f"{n}_{m}"], arrays[f"{n}_{m}_new"] = vol.astype(np.float16), to_volume(r_new, mask).astype(
                    np.float16)
                rec[m] = {"peaks": top, "strongest": float(np.abs(r).max()), "mean_r2": float((r**2).mean()),
                          "mean_r2_new": float((r_new**2).mean()), "all_vs_new": float(np.corrcoef(r, r_new)[0, 1]),
                          "seeds": [float(np.corrcoef(seeds[i], seeds[j])[0, 1]) for i, j in ((0, 1), (0, 2), (1, 2))],
                          "at_peak_new": float(to_volume(r_new, mask)[tuple(top[0][0])])}
                for tag in ("high", "low"):
                    box, corner = X.crop_at(p[tag][j], top[0][0], crop)
                    arrays[f"{n}_{m}_{tag}"] = box.astype(np.float16)
                rec[m]["crop_corner"] = [int(c) for c in corner]
            rec["group"] = p["group"]
            summary[n] = rec
    return arrays, summary


# --- what predicts the part (rule 4, names) ------------------------------------------------------------------------


def read_share(x, y, fit, held):
    """The share of y's variance on the held rows that a ridge on x, fitted on the fit rows, predicts."""
    from sklearn.linear_model import RidgeCV

    mean, sd = x[fit].mean(0), x[fit].std(0)
    sd[sd < 1e-8] = 1.0
    p = RidgeCV(alphas=RIDGE).fit((x[fit] - mean) / sd, y[fit]).predict((x[held] - mean) / sd)
    return 1 - X.ss(y[held] - p) / X.ss(y[held])


def families(a, ids, sharp):
    """name -> (rows of all people, predictors): scanner settings, sharpness, both, and FreeSurfer's table."""
    import score287
    import swap_tests

    all_ids = np.concatenate(ids)
    table = swap_tests.acquisition_table(a.manifest, a.anchors, all_ids)
    rows = np.array([i for i, s in enumerate(all_ids) if s in table], dtype=int)
    settings = np.array([table[all_ids[i]] for i in rows], dtype=np.float64)
    logs = np.log(sharp)
    z = (logs - logs.mean(0)) / logs.std(0)
    quality = np.column_stack([z, z**2, z[:, :1] * z[:, 1:]])
    fs = score287.freesurfer_targets(a, ids)
    return {"scanner settings": (rows, settings), "sharpness": (np.arange(len(all_ids)), quality),
            "scanner and sharpness": (rows, np.column_stack([settings, quality[rows]])),
            "FreeSurfer": (fs["rows"], np.column_stack([fs["whole"], fs["log_icv"]]))}


def predicted_by(parts, codes, fams, n_train):
    """Per arm and family: how much of the 'only' part, and of the whole code, it predicts on the new people (the
    median over seeds of the mean over scans)."""
    out = {}
    for name, (rows, x) in fams.items():
        fit, held = np.flatnonzero(rows < n_train), np.flatnonzero(rows >= n_train)
        out[name] = {"people": [int(len(fit)), int(len(held))]}
        for arm in MAPPED:
            for tag in ("only", "whole"):
                per = {}
                for s in X.SEEDS:
                    for v in range(2):
                        y = parts[(arm, v)][s] if tag == "only" else tuple(codes[arm][s][i][v] for i in (0, 1))
                        per[(s, v)] = read_share(x, np.vstack(y)[rows], fit, held)
                seeds = [float(np.mean([per[(s, v)] for v in range(2)])) for s in X.SEEDS]
                out[name][f"{arm} {tag}"] = {"point": float(np.median(seeds)), "seeds": seeds}
    return out


# --- the job -------------------------------------------------------------------------------------------------------


def write(out_dir, out):
    tmp = Path(out_dir) / "score.json.part"
    tmp.write_text(json.dumps(out, indent=1))
    os.replace(tmp, Path(out_dir) / "score.json")


def score(a, names=True):
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    codes, ids = load(a.adni)
    n_train = len(ids[0])
    out = {"gate_I": gate_i(a.adni, ids), "resamples": X.BOOT, "grid": X.GRID}
    log(f"gate I: {len(codes)} sets of codes, three seeds each, {len(ids[0])} and {len(ids[1])} people in one order; "
        f"stage 210's files {'match' if out['gate_I']['passes'] else 'DO NOT MATCH'}")
    out["gate_R"], results = split_all(a.adni, a.processes, log)
    out["split"], out["rules"] = aggregate(results)
    write(out_dir, out)
    dirs, parts = all_directions(results)
    out["directions"], scores = {}, {}
    for v in range(2):
        columns, values = [], []
        for arm in MAPPED:
            s, share, agree, _ = dirs[arm][v]
            for d in range(X.N_DIR):
                columns.append(column(arm, v, d))
                values.append(s[:, d])
                out["directions"][columns[-1]] = {"share_of_part": float(share[d]),
                                                  "seeds_agree": [float(x) for x in agree[:, d]]}
        for arm in MAPPED:  # each seed's own contribution, to see whether the seeds' maps agree
            for s, piece in zip(X.SEEDS, dirs[arm][v][3]):
                for d in range(X.N_DIR):
                    columns.append(f"{column(arm, v, d)}_seed{s}")
                    values.append(piece[:, d])
        scores[v] = (columns, np.column_stack(values))
    write(out_dir, out)
    log("directions found")
    passed, sharp = scan_pass(a.bank, scores, ids, a.threads, log)
    arrays, out["maps"] = describe_maps(passed, a.crop)
    np.savez_compressed(out_dir / "maps.npz", **arrays)
    del passed
    write(out_dir, out)
    log("maps written")
    main = {n: scores[v][1][:, j] for v in range(2) for j, n in enumerate(scores[v][0]) if "_seed" not in n}
    out["sharpness"] = {"r_T1_FLAIR": float(np.corrcoef(np.log(sharp).T)[0, 1]), "r_with_directions": {
        n: [float(np.corrcoef(np.log(sharp[n_train:, v]), x[n_train:])[0, 1]) for v in range(2)] for n, x in
        main.items()}}
    if names:
        out["predicted_by"] = predicted_by(parts, codes, families(a, ids, sharp), n_train)
        write(out_dir, out)
        log("scanner, sharpness and FreeSurfer read")
        import score287

        out["names"] = score287.label_correlations(main, ids, a, n_train)
        log(f"names: {len(out['names']['labels'])} labels")
    out["seconds"] = round(time.time() - t0, 1)
    write(out_dir, out)
    if ID_PATTERN.search((out_dir / "score.json").read_text()):
        raise SystemExit("REFUSED: score.json holds a subject ID")
    log("SCORE written")


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def num(x, d=3, sign=False):
    text = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return re.sub(r"(?<![0-9])0\.", ".", text)


def show(rec, d=3, sign=False):
    return f"{num(rec['point'], d, sign)} [{num(rec['interval'][0], d, sign)}, {num(rec['interval'][1], d, sign)}]"


def rules(score_path, sim_path, out_dir=None):
    text = Path(score_path).read_text()
    sc, sim = json.loads(text), json.loads(Path(sim_path).read_text())
    out_dir = Path(out_dir or Path(score_path).parent)
    f, line = sim["f"], sim["L"]
    gates = {"I": sc["gate_I"]["passes"], "R": sc["gate_R"]["passes"], "N": sim["gate_N"],
             "S": not ID_PATTERN.search(text)}
    lines = ["== Stage 311: fine detail only the 1 mm contrastive code keeps (rules in NOTES.md)", "",
             "Gates: " + "; ".join(f"{k} {'passes' if v else 'FAILS'}" for k, v in gates.items())
             + f" (R: largest difference {sc['gate_R']['largest_difference']:.6f}); f = {num(f, 4)}, L = {num(line, 4)}"]
    res = {"gates": gates, "f": f, "L": line}
    if not all(gates.values()):
        lines.append("A gate fails: nothing is read.")
        return finish(lines, res, out_dir)
    c, a, r = sc["split"]["C1"], sc["split"]["A1"], sc["rules"]
    one = X.rule_1(c["only"]["point"], c["only"]["interval"][0], f, line, c["excess"]["interval"][0])
    mirror = X.rule_1(a["only"]["point"], a["only"]["interval"][0], f, line, a["excess"]["interval"][0])
    two = X.rule_2(r["D_main"]["point"], *r["D_main"]["interval"])
    res.update(rule_1=one, rule_1_autoencoder=mirror, rule_2=two)
    lines += ["", f"RULE 1, does the contrastive model keep fine detail the autoencoder misses? {one.upper()}. 'only' "
                  f"{show(c['only'])}, seeds {', '.join(num(x) for x in c['only']['seeds'])}; after one autoencoder seed "
                  f"another contrastive seed adds {show(c['after_other'])}, after one contrastive seed "
                  f"{show(c['after_own'])}, difference {show(c['excess'], sign=True)}",
              f"  the same for the autoencoder (described): {mirror.upper()}. 'only' {show(a['only'])}, seeds "
              f"{', '.join(num(x) for x in a['only']['seeds'])}; difference {show(a['excess'], sign=True)}",
              f"RULE 2, which keeps more of its own? {two.upper()}. D {show(r['D_main'], sign=True)}"]
    if one == "yes":
        three = X.rule_3(r["rho_C1"]["point"], *r["rho_C1"]["interval"])
        lines.append(f"RULE 3, the training or the network? {three.upper()}. The bridge predicts {show(c['bridge'])}, "
                     f"ρ {show(r['rho_C1'], 2)}")
    else:
        three = "not read"
        lines.append(f"RULE 3 is not read. The bridge predicts {show(c['bridge'])}, ρ {show(r['rho_C1'], 2)}")
    p = sc["predicted_by"]
    share = p["scanner and sharpness"]["C1 only"]["point"]
    four = "mostly the scanner" if share >= 0.5 else "not mostly the scanner we can measure"
    lines.append(f"RULE 4, the scanner? {four.upper()}. Scanner settings and sharpness predict {num(share)} of the part")
    res.update(rule_3=three, rule_4=four)
    lines += ["", "The split (share of each code's variance among the new people; median over seeds, mean of the scans):"]
    label = {"C1": "contrastive 1 mm, 64 units", "A1": "autoencoder 1 mm, 64 units", "C1_20": "contrastive 1 mm, 20 units",
             "A1_20": "autoencoder 1 mm, 20 units", "B1": "bridge 1 mm, 512 units"}
    for arm, s in sc["split"].items():
        lines.append(f"  {label[arm]:28s} " + "; ".join(f"{k} {show(s[k])}" for k in ("coarse", "both", "only", "rest"))
                     + f"; second look {num(s['second_look']['point'])}")
        lines.append(f"  {'':28s} 'only' by scan: " + ", ".join(f"{k} {num(x)}" for k, x in s["only"]["views"].items())
                     + f"; by seed: {', '.join(num(x) for x in s['only']['seeds'])}; from the other scan "
                     f"{show(s['only_from_other_scan'])}")
        if "only_wide" in s:
            lines.append(f"  {'':28s} with the widest 2 mm codes added: coarse {show(s['coarse_wide'])}, both "
                         f"{show(s['both_wide'])}, only {show(s['only_wide'])}")
    lines.append(f"  D at 20 units {show(r['D_units_20'], sign=True)}; the bridge predicts {show(a['bridge'])} of the "
                 f"autoencoder's 'only' (ρ {show(r['rho_A1'], 2)})")
    lines += ["", "What predicts the parts (new people; 'only' part, then the whole code):"]
    for name, rec in p.items():
        lines.append(f"  {name} ({rec['people'][1]} new people): " + "; ".join(
            f"{'contrastive' if arm == 'C1' else 'autoencoder'} {num(rec[f'{arm} only']['point'])} / "
            f"{num(rec[f'{arm} whole']['point'])}" for arm in MAPPED))
    lines += ["", "Directions (the three seeds' 'only' parts together):"]
    for n, d in sc["directions"].items():
        m = sc["maps"][n]
        lines.append(f"  {n}: {num(d['share_of_part'])} of the part; seeds agree r "
                     f"{', '.join(num(x, 2) for x in d['seeds_agree'])}; sharpness r (T1, FLAIR) "
                     f"{', '.join(num(x, 2, True) for x in sc['sharpness']['r_with_directions'][n])}")
        for k in ("brightness", "detail"):
            block, mni, peak = m[k]["peaks"][0]
            lines.append(f"      {k:10s} strongest r {num(peak, 2, True)} at MNI {tuple(round(x) for x in mni)} (new people "
                         f"{num(m[k]['at_peak_new'], 2, True)}); mean r² {m[k]['mean_r2'] * 1552:.1f} times chance; all vs "
                         f"new maps r {num(m[k]['all_vs_new'], 2)}; seeds' maps r "
                         f"{', '.join(num(x, 2) for x in m[k]['seeds'])}")
        names = top_names(sc, n)
        lines.append("      labels: " + "; ".join(f"{x['name']} {num(x['r'], 2, True)}{'*' if x['beyond'] else ''} "
                                                  f"(n {x['n']})" for x in names))
    return finish(lines, res, out_dir)


def top_names(sc, col, n=5):
    """The labels with the largest |z| = |r| sqrt(n - 3) on the held-out people; * marks |z| beyond the 95% bound for
    the largest of all labels (stage 287's reading)."""
    from statistics import NormalDist

    nm = sc["names"]
    j, readable = nm["columns"].index(col), nm.get("readable_names", {})
    bound = NormalDist().inv_cdf(1 - 0.05 / (2 * len(nm["labels"])))
    rows = sorted(((abs(r[j]) * np.sqrt(k - 3), r[j], lab, k) for r, lab, k in zip(nm["r_held"], nm["labels"],
                                                                                    nm["n_held"])), reverse=True)
    return [{"name": readable.get(lab, lab), "r": r, "n": k, "beyond": bool(z >= bound)} for z, r, lab, k in rows[:n]]


def finish(lines, res, out_dir):
    (Path(out_dir) / "rules.txt").write_text("\n".join(lines) + "\n")
    (Path(out_dir) / "rules.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))
    return res


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out_dir")
    for flag in ("--adni", "--bank", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma",
                 "--mmse", "--tables146", "--tables173", "--ashs"):
        s.add_argument(flag, required=True)
    s.add_argument("--processes", type=int, default=8)
    s.add_argument("--threads", type=int, default=12)
    s.add_argument("--crop", type=int, default=CROP)
    r = sub.add_parser("rules")
    r.add_argument("--score", required=True)
    r.add_argument("--sim", required=True)
    r.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "score":
        score(a)
    else:
        rules(a.score, a.sim, a.out)


if __name__ == "__main__":
    main()
