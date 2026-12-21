"""Stage 288 (rules in causal/stage288/NOTES.md, written 21 Dec before this code or any of its runs): E512's best setup
(stage 272's R_stop: stage 267's R, the scan alone, stopped by stage 267's rule) with a narrower dense code, beside the
autoencoder (stage 175's train_ae.py, its own early stopping) at the same widths.

  python score288.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster, CPU
  python score288.py rules SCORE --finals TXT [--summary TXT] [--json JSON]                           # PC

Sides (label SIDE_sSEED):
  C{w}      the contrastive code at width w at its stopping point (C512 = stage 272's R_stop);
  C{w}at20  the same run at step 20,000 (described);
  A{w}      the autoencoder at width w (A512, A64: stage 175's).
The measures: rule L's loss on the 156 test people (the trainer's InfoNCE in random batches of 32; the autoencoder's
reconstruction loss from ae_losses.json), stage 188's memorisation and stage 184's top-20 a (each code's top
min(20, w) components), stage 187's anatomy through stage 251's anatomy(). Stage 272's score272.py, adapted.

Run with PYTHONPATH=<stage260>:<stage222>:<stage251>:<stage187>[:<stage90>]:<stage root>:<stage288>:<shim>:.
Everything written is an aggregate over people.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
WIDTHS = (512, 256, 128, 64, 32, 16, 8)
REF_W = 512
NEW = WIDTHS[1:]
RULED = tuple(w for w in WIDTHS if w >= 32)  # rules M, B and S (their noise levels were set at 20 components)
AE_REUSED = (512, 64)  # stage 175's
CKPT_STEPS = tuple(range(2000, 20001, 2000))
LAST = 20000
REDUCED = 20
FAMILIES = ("C", "A")
NAMES = {"C": "contrastive (scan-only E512, stopped early)", "A": "autoencoder"}
RUN = "adni_n4_96_codebatch_predict0_c{w}_20k_j3_aeenc_scanonly_s{s}"
AE_RUN = "ae96_u{w}_s{s}"


def side(family, w, at20=False):
    return f"{family}{w}" + ("at20" if at20 else "")


C_SIDES = tuple(side("C", w) for w in WIDTHS)
C20_SIDES = tuple(side("C", w, True) for w in WIDTHS)
A_SIDES = tuple(side("A", w) for w in WIDTHS)
MEMORISED = C_SIDES + A_SIDES + C20_SIDES
AGREEING = C_SIDES + A_SIDES
ANATOMY = C_SIDES + A_SIDES + C20_SIDES
DIFFS = (tuple((side(f, w), side(f, REF_W)) for f in FAMILIES for w in NEW)  # rule A per family
         + tuple((side("C", w), side("A", w)) for w in WIDTHS)  # contrastive against autoencoder
         + tuple((side("C", w, True), side("C", w)) for w in WIDTHS))  # early stopping, described
CELLS = tuple((side(f, w), side(f, REF_W)) for f in FAMILIES for w in NEW)  # D = a(first) - a(second)
TABLES = ("whole", "own")

TAU = 0.1  # the recipe's temperature (reference/flags.txt)
BATCH = 32
SPLITS = 100  # random splits of a set into batches of 32, the same for every code
BATCHES_PER_SPLIT = 4  # the test people (156) hold four batches of 32
SPLIT_SEED = 288
D_STAR = 0.027  # stage 188's family-wise null drop
MARGIN_B = 0.08  # stage 188's simulation, as stages 266, 267 and 272 used it
MARGIN_S = 0.03  # stage 184's null at n = 1,552 with three seeds per side
COST, LEVEL, LEVEL_INTERVAL = 0.03, 0.01, 0.03  # stage 187's margins
TOL = 0.002
TOL_LOSS = 1e-4  # gates G_C and G_A
GATE_STOPS = {42: 8000, 1: 16000, 2: 8000}  # stage 272: R_stop's stopping points
GATE_C_DROPS = {42: 0.179809, 1: 0.234971, 2: 0.113000}  # stage 272: R_stop's own-part drops
GATE_C_M = {"whole": 0.280704, "own": 0.232381}  # stage 272: R_stop's held-out M
GATE_C_A = 0.968716  # stage 272: R_stop's median top-20 a (kernel)
GATE_A_M = {"whole": 0.240432, "own": 0.184586}  # stage 251: ae512's held-out M
GATE_A_DROPS = {42: 0.017227, 1: 0.008160, 2: 0.006073}  # stage 272: ae512's own-part drops
GATE_L = 0.5  # stage 222's L1
MIN_SEEDS = 2


def seed_of(label):
    return int(label.rsplit("_s", 1)[1])


def side_of(label):
    return label.rsplit("_s", 1)[0]


def labels_of(labels, s):
    return [k for k in labels if side_of(k) == s]


def width_of(s):
    return int(s[1:].replace("at20", ""))


def k_of(w):
    """The components read by memorisation and agreement: the top 20, or all of a narrower code."""
    return min(REDUCED, w)


def ckpt_export(root, w, s, step):
    stage = "stage272" if w == REF_W else "stage288"
    return Path(root) / stage / "exports_ckpt" / f"{RUN.format(w=w, s=s)}_step{step // 1000}k.npz"


def curve_path(root, w, s):
    return Path(root) / ("stage272/curves/R_s{s}.json" if w == REF_W else "stage288/curves/c{w}_s{s}.json").format(
        w=w, s=s)


def ae_dir(root, w, s):
    stage = "stage175" if w in AE_REUSED else "stage288/ae"
    return Path(root) / stage / AE_RUN.format(w=w, s=s)


# --- the stopping rule (stage 267's) ---------------------------------------------------------------------------------


def complete(curve):
    """A validation curve holds every evaluation, 0 to 20,000 every 2,000 steps, each finite."""
    return sorted(r["step"] for r in curve) == [0, *CKPT_STEPS] and all(np.isfinite(r["heldout_loss"]) for r in curve)


def stopping_point(curve):
    """Among checkpoints 2,000 to 20,000, the lowest held-out loss, the earlier on a tie."""
    rows = [(float(r["heldout_loss"]), int(r["step"])) for r in curve if r["step"] in CKPT_STEPS]
    return min(rows)[1] if rows else None


def curves_of(root):
    out = {}
    for w in WIDTHS:
        for s in SEEDS:
            p = curve_path(root, w, s)
            if p.exists():
                out[f"{w}_{s}"] = json.loads(p.read_text())["curve"]
    return out


def stops_of(curves):
    return {key: stopping_point(c) for key, c in curves.items() if complete(c)}


# --- the trainer's InfoNCE on exported codes ---------------------------------------------------------------------------


def infonce(t1, flair, tau=TAU):
    """The trainer's loss on one batch, (B, units) per view: each view standardised over the batch (SD with n - 1, plus
    1e-6), cosine, the other view's codes as negatives, cross-entropy in both directions, summed."""
    z = np.stack([t1, flair]).astype(np.float64)
    z = (z - z.mean(1, keepdims=True)) / (z.std(1, ddof=1, keepdims=True) + 1e-6)
    z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)
    s = z[0] @ z[1].T / tau

    def ce(m):
        top = m.max(1, keepdims=True)
        return float(np.mean(np.log(np.exp(m - top).sum(1)) + top[:, 0] - np.diag(m)))

    return ce(s) + ce(s.T)


def consecutive_loss(t1, flair, size=BATCH):
    """The trainer's held-out loss: consecutive batches of 32, the remainder left out."""
    n = len(t1)
    size = min(size, n)
    return float(np.mean([infonce(t1[i:i + size], flair[i:i + size]) for i in range(0, n - size + 1, size)]))


def split_plan(n, seed, splits=SPLITS, per=BATCHES_PER_SPLIT, size=BATCH):
    """Fixed random splits: each a list of `per` disjoint batches of `size` rows out of n (the rest left out)."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(n)[: per * size].reshape(per, size) for _ in range(splits)]


def random_loss(t1, flair, plan):
    return float(np.mean([np.mean([infonce(t1[b], flair[b]) for b in split]) for split in plan]))


def top1(z1, z2):
    """Cross-view top-1 among all rows (the trainer's cross_view_top1): views averaged."""
    z1, z2 = ((z - z.mean(0)) / (z.std(0) + 1e-8) for z in (z1, z2))
    z1 = z1 / (np.linalg.norm(z1, axis=1, keepdims=True) + 1e-12)
    z2 = z2 / (np.linalg.norm(z2, axis=1, keepdims=True) + 1e-12)
    sim = z1 @ z2.T
    truth = np.arange(len(sim))
    return float((np.mean(sim.argmax(1) == truth) + np.mean(sim.argmax(0) == truth)) / 2)


def contrastive_losses(root, curves, stops, n_train, n_val):
    """Per run: gate G_C at every checkpoint (the scorer's loss on the validation people in consecutive batches against
    the logged held-out loss) and each checkpoint export's recorded step; at the stopping point and at step 20,000,
    the loss on test, validation and training people in fixed random batches of 32, and top-1 among the test people."""
    out = {}
    plans = {}
    for key in curves:
        w, s = (int(x) for x in key.split("_"))
        logged = {int(r["step"]): float(r["heldout_loss"]) for r in curves[key]}
        rec = {"gaps": {}, "steps": {}}
        for step in CKPT_STEPS:
            p = ckpt_export(root, w, s, step)
            if not p.exists():
                continue
            with np.load(p) as d:
                rec["steps"][str(step)] = int(json.loads(str(d["meta"]))["step"])
                val = np.asarray(d["code_val"], dtype=np.float64)
                if step in logged:
                    rec["gaps"][str(step)] = abs(consecutive_loss(val[0], val[1]) - logged[step])
                if step in (stops.get(key), LAST):
                    train = np.asarray(d["code_train"], dtype=np.float64)
                    test = np.asarray(d["code_test"], dtype=np.float64)
                    sets = {"test": test, "val": val, "train": train}
                    for name, z in sets.items():
                        if name not in plans:
                            plans[name] = split_plan(z.shape[1], SPLIT_SEED + ("test", "val", "train").index(name))
                    loss = {name: random_loss(z[0], z[1], plans[name]) for name, z in sets.items()}
                    loss["top1_test"] = top1(test[0], test[1])
                    rec["stop" if step == stops.get(key) else "at20"] = loss
                    if step == stops.get(key) == LAST:
                        rec["at20"] = loss
        out[key] = rec
    return out


def ae_losses(root):
    """The autoencoders' recomputed losses (job_ae.sh's ae_losses.json): per run, each view's train / val / test loss,
    the value its training.json records and how it stopped."""
    p = Path(root) / "stage288" / "ae_losses.json"
    return json.loads(p.read_text()) if p.exists() else {}


# --- memorisation and agreement (cluster) ----------------------------------------------------------------------------


def reduced(codes, sides, n_train):
    """label -> the code's top min(20, w) principal components over every person, fitted on the training people
    (seed_stability.reduce), labelled SIDEpc_sSEED."""
    import seed_stability as S

    fit = np.arange(n_train)
    return {f"{side_of(k)}pc_s{seed_of(k)}": S.reduce(np.concatenate(codes[k], axis=1), fit, k_of(width_of(side_of(k))))
            for sd in sides for k in labels_of(codes, sd)}


def memorised(codes, n_train):
    """Stage 188's measure per side on its top min(20, w) components, each seed's own part against its own side's other
    seeds."""
    import memorisation as M

    labels = M.fold_labels(n_train)
    sides = [sd for sd in MEMORISED if labels_of(codes, sd)]
    red = reduced(codes, sides, n_train)
    out = {}
    for sd in sides:
        rows = {seed_of(k): r for k, r in red.items() if side_of(k) == f"{sd}pc"}
        if len(rows) < MIN_SEEDS:
            continue
        t = time.time()
        out[sd] = M.measure({s: (r[:, :n_train], r[:, n_train:]) for s, r in rows.items()}, labels)
        for seed, r in out[sd].items():
            print(M.seed_line(f"{sd} seed {seed}", r), flush=True)
        print(f"memorisation {sd}: {time.time() - t:.0f} s", flush=True)
    return out


def agreement_plan(labels):
    """Each seed of every AGREEING side predicts the other seeds' top components of its own side."""
    plan = {}
    for sd in AGREEING:
        mine = labels_of(labels, sd)
        for i in mine:
            plan[i] = [f"{sd}pc_s{seed_of(j)}" for j in mine if j != i]
    return {i: t for i, t in plan.items() if t}


def within(pairs, boots):
    """The within-side pairs relabelled so both ends carry one side: (X_sI, Xpc_sJ) -> (X_sI, X_sJ)."""
    wp, wb = {}, {}
    for (i, j), rec in pairs.items():
        if side_of(j) == f"{side_of(i)}pc":
            key = (i, f"{side_of(i)}_s{seed_of(j)}")
            wp[key] = rec
            if (i, j) in boots:
                wb[key] = boots[(i, j)]
    return wp, wb


def participation(code, n_train):
    import seeds260

    return seeds260.participation(code, n_train)


def agreement(codes, n_train):
    import seed_stability as S

    labels = [k for k in codes if side_of(k) in AGREEING]
    whole = {k: np.concatenate(codes[k], axis=1) for k in labels}
    n = next(iter(whole.values())).shape[1]
    allcodes = {**whole, **reduced(codes, [sd for sd in AGREEING if labels_of(labels, sd)], n_train)}
    pairs, boots, _ = S.plan_pairs(allcodes, agreement_plan(labels), S.fold_list(n), S.counts_of(n), S.READOUTS,
                                   log=True)
    wp, wb = within(pairs, boots)
    sides = {sd: len(labels_of(labels, sd)) for sd in AGREEING}
    cells = {f"{x}-{y}": S.comparison(wp, wb, x, y) for x, y in CELLS
             if sides.get(x, 0) >= MIN_SEEDS and sides.get(y, 0) >= MIN_SEEDS}
    alone = {sd: S.comparison(wp, wb, sd, sd)["C"] for sd in AGREEING if sides.get(sd, 0) >= MIN_SEEDS}
    pr = {k: participation(np.concatenate(codes[k], axis=1), n_train) for k in codes}
    return {"cells": cells, "sides": alone, "participation": pr}, S.flatten(pairs)


# --- anatomy (cluster) -----------------------------------------------------------------------------------------------


def arm_stats(r2, boot, r2h, booth, readable):
    """M per side (the seeds' median of the view-averaged R2), all people and held out; each seed's M; the
    differences, paired over the shared resamples (stage 272's arm_stats with this stage's sides)."""
    import score251
    import width as W

    out = {"readable": int(readable.sum()), "M": {}, "seeds": {}, "diffs": {}}
    per = {}
    for sd in ANATOMY:
        labs = [f"{sd}_s{s}" for s in SEEDS if f"{sd}_s{s}" in r2]
        if not labs:
            continue
        per[sd] = (W.per_measure(r2, boot, labs), W.per_measure(r2h, booth, labs))
        (p, s), (q, t) = per[sd]
        out["M"][sd] = {"seeds": len(labs), "all": score251.summary(p[readable].mean(), s[:, readable].mean(1)),
                        "heldout": score251.summary(q[readable].mean(), t[:, readable].mean(1))}
        for lab in labs:
            out["seeds"][lab] = {"all": score251.seed_m(r2, lab, readable), "heldout": score251.seed_m(r2h, lab, readable)}
    for x, y in DIFFS:
        if x in per and y in per:
            blk = {}
            for i, key in enumerate(("all", "heldout")):
                d, ds = per[x][i][0] - per[y][i][0], per[x][i][1] - per[y][i][1]
                blk[key] = score251.summary(d[readable].mean(), ds[:, readable].mean(1))
            out["diffs"][f"{x}-{y}"] = blk
    return out


def anatomy(codes, a):
    """Stage 187's readout: stage 251's anatomy(), the same calls in the same order, with this stage's arm_stats."""
    import adni_anchors as A
    import code_to_code as T
    import own_parts as O
    import retrain as RT
    import shared_measures as SM
    import width as W

    reps, ids = A.representations(codes, {}, [], a.bank2)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    n_tr, n = len(rows_tr), len(rows_tr) + len(rows_he)
    folds, idx, idx_he = T.fold_list(n), A.boot_indices(n, seed=181), A.boot_indices(n - n_tr, seed=181)
    out = {"subjects": {"train": n_tr, "heldout": n - n_tr}, "measures": len(names)}
    for k in (0, W.RULE_K):
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        y = np.vstack([y_tr, y_he])
        r2, boot, r2h, booth = RT.read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
        readable = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"]) >= W.READABLE
        key = "whole" if k == 0 else "own"
        out[key] = arm_stats(r2, boot, r2h, booth, readable)
        print(f"anatomy {key}: {out[key]['readable']} readable; M held out "
              f"{json.dumps({x: round(m['heldout']['point'], 4) for x, m in out[key]['M'].items()})}", flush=True)
    return out


def paths(root, stops):
    """label -> export path: C{w} at each seed's stopping point, C{w}at20 at step 20,000, A{w} the autoencoder's."""
    out = {}
    for w in WIDTHS:
        for s in SEEDS:
            key = f"{w}_{s}"
            if key in stops:
                out[f"{side('C', w)}_s{s}"] = ckpt_export(root, w, s, stops[key])
            out[f"{side('C', w, True)}_s{s}"] = ckpt_export(root, w, s, LAST)
            out[f"{side('A', w)}_s{s}"] = ae_dir(root, w, s) / "trained.npz"
    return out


def score(out, a):
    import seeds260

    curves = curves_of(a.adni)
    stops = stops_of(curves)
    print(f"curves {sorted(curves)}; stopping points {json.dumps(stops)}", flush=True)
    found = paths(a.adni, stops)
    present = {k: p for k, p in found.items() if p.exists()}
    missing = sorted(k for k in found if k not in present)
    codes, absent, (n_train, n_new) = seeds260.load(present)
    with np.load(next(iter(present.values()))) as d:
        n_val = int(d["code_val"].shape[1])
    print(f"loaded {sorted(codes)}; missing {missing}; {n_train} training and {n_new} new people ({n_val} validation)",
          flush=True)
    result = {"loaded": sorted(codes), "missing": missing, "subjects": {"train": n_train, "new": n_new, "val": n_val},
              "units": {k: int(v[0].shape[2]) for k, v in codes.items()}, "curves": curves, "stops": stops}
    t = time.time()
    result["losses"] = contrastive_losses(a.adni, curves, stops, n_train, n_val)
    result["ae_losses"] = ae_losses(a.adni)
    print(f"losses: {time.time() - t:.0f} s; largest gate G_C gap "
          f"{max((g for r in result['losses'].values() for g in r['gaps'].values()), default=float('nan')):.2e}",
          flush=True)
    Path(out).write_text(json.dumps(result, indent=1))
    result["memorisation"] = memorised(codes, n_train)
    Path(out).write_text(json.dumps(result, indent=1))
    result["agreement"], result["pairs"] = agreement(codes, n_train)
    Path(out).write_text(json.dumps(result, indent=1))
    result["anatomy"] = anatomy({k: str(present[k]) for k in present if side_of(k) in ANATOMY}, a)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) --------------------------------------------------------------------------------------------------


def word_l(arm, ref):
    """Rule L: every seed at w below (above) every seed at 512; needs three seeds on both sides."""
    if len(arm) < 3 or len(ref) < 3:
        return "described (fewer than three seeds)"
    if max(arm) < min(ref):
        return "lower loss"
    if min(arm) > max(ref):
        return "higher loss"
    return "no clear difference"


def word_a(d):
    if d["point"] <= -COST and d["hi"] < 0:
        return "costs anatomy"
    if d["point"] >= COST and d["lo"] > 0:
        return "gains anatomy"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "level"
    return "unresolved"


def word_b(delta):
    if delta >= MARGIN_B:
        return "less memorisation"
    if delta <= -MARGIN_B:
        return "more memorisation"
    return "no difference"


def word_s(d):
    if d["point"] <= -MARGIN_S and d["hi"] < 0:
        return "agrees less"
    if d["point"] >= MARGIN_S and d["lo"] > 0:
        return "agrees more"
    if abs(d["point"]) < MARGIN_S:
        return "no different"
    return "unresolved"


CROSS_WORDS = {"gains anatomy": "the contrastive code reads more", "costs anatomy": "the contrastive code reads less",
               "level": "level", "unresolved": "unresolved"}
GAINS = {"lower loss", "gains anatomy", "less memorisation", "agrees more"}
COSTS = {"higher loss", "costs anatomy", "more memorisation", "agrees less"}


def width_reading(words):
    """words: rule -> word (rule A once per table). better / worse / mixed / no different, with the words named."""
    gains = [f"{r}: {w}" for r, w in words.items() if w in GAINS]
    costs = [f"{r}: {w}" for r, w in words.items() if w in COSTS]
    if gains and costs:
        return "mixed", gains + costs
    if gains:
        return "better", gains
    if costs:
        return "worse", costs
    return "no different", []


def loss_answer(l_words):
    lower = [w for w, x in l_words.items() if x == "lower loss"]
    higher = [w for w, x in l_words.items() if x == "higher loss"]
    if lower:
        return f"optimised at a narrower width ({', '.join(str(w) for w in lower)} units)"
    if higher:
        return "not optimised by narrowing"
    return "no width changes it clearly"


def median_drop(rows):
    return float(np.median([r["own"]["drop"] for r in rows.values()]))


def loss_values(sc, family, w, seeds):
    """Rule L's per-seed losses: C, the InfoNCE on the test people at the stopping point; A, the test reconstruction
    loss, the two views' mean."""
    if family == "C":
        rows = sc["losses"]
        return {s: rows[f"{w}_{s}"]["stop"]["test"] for s in seeds if "stop" in rows.get(f"{w}_{s}", {})}
    rows = sc.get("ae_losses", {})
    return {s: float(np.mean([rows[AE_RUN.format(w=w, s=s)]["views"][v]["test"] for v in ("t1", "flair")]))
            for s in seeds if AE_RUN.format(w=w, s=s) in rows}


def finals_of(text):
    import score251

    return score251.finals_of(text)


def gate_l(finals, w, s):
    """Stage 222's L1 for one contrastive run: the training InfoNCE's 50-step average at step 20,000 at most half its
    step-50 value."""
    rec = finals.get(RUN.format(w=w, s=s), {})
    first = rec.get(50, {}).get("train", {}).get("global")
    last = rec.get(LAST, {}).get("train", {}).get("global")
    return {"first": first, "last": last, "passes": first is not None and last is not None and last <= GATE_L * first}


def seeds_kept(sc, finals):
    """Gate T (and L for C) per width and family: the seeds that count."""
    kept, why = {}, {}
    for w in WIDTHS:
        c = []
        for s in SEEDS:
            key = f"{w}_{s}"
            curve = sc["curves"].get(key)
            rec = sc["losses"].get(key, {})
            ok_curve = curve is not None and complete(curve)
            ok_steps = all(rec.get("steps", {}).get(str(t)) == t for t in CKPT_STEPS)
            ok_load = f"{side('C', w)}_s{s}" in sc["loaded"] and f"{side('C', w, True)}_s{s}" in sc["loaded"]
            gl = gate_l(finals, w, s)
            why[f"C{w}_s{s}"] = {"curve": ok_curve, "exports": ok_steps, "loaded": ok_load, "L": gl}
            if ok_curve and ok_steps and ok_load and gl["passes"]:
                c.append(s)
        kept[side("C", w)] = c
        a = []
        for s in SEEDS:
            rec = sc.get("ae_losses", {}).get(AE_RUN.format(w=w, s=s))
            ok_stop = rec is not None and all(rec["views"][v]["stopped"] == "patience" for v in ("t1", "flair"))
            ok_load = f"{side('A', w)}_s{s}" in sc["loaded"]
            why[f"A{w}_s{s}"] = {"patience": ok_stop, "loaded": ok_load}
            if ok_stop and ok_load:
                a.append(s)
        kept[side("A", w)] = a
    return kept, why


def gates(sc, finals):
    import memorisation as M

    mem, cells, an = sc.get("memorisation", {}), sc.get("agreement", {}).get("cells", {}), sc.get("anatomy", {})
    stops_ref = {s: sc["stops"].get(f"{REF_W}_{s}") for s in SEEDS}
    c_drops = {s: mem.get("C512", {}).get(str(s), {}).get("own", {}).get("drop") for s in SEEDS}
    c_m = {tb: an.get(tb, {}).get("M", {}).get("C512", {}).get("heldout", {}).get("point") for tb in TABLES}
    cell = next((cells[f"C{w}-C512"] for w in NEW if f"C{w}-C512" in cells), None)
    c_a = cell["A"]["kernel"]["a"]["median"] if cell else None
    a_m = {tb: an.get(tb, {}).get("M", {}).get("A512", {}).get("heldout", {}).get("point") for tb in TABLES}
    a_drops = {s: mem.get("A512", {}).get(str(s), {}).get("own", {}).get("drop") for s in SEEDS}
    close = lambda got, want: got is not None and abs(got - want) <= TOL  # noqa: E731
    r = (all(stops_ref[s] == GATE_STOPS[s] for s in SEEDS) and all(close(c_drops[s], GATE_C_DROPS[s]) for s in SEEDS)
         and all(close(c_m[tb], GATE_C_M[tb]) for tb in TABLES) and close(c_a, GATE_C_A)
         and all(close(a_m[tb], GATE_A_M[tb]) for tb in TABLES) and all(close(a_drops[s], GATE_A_DROPS[s]) for s in SEEDS))
    gaps = [g for rec in sc["losses"].values() for g in rec["gaps"].values()]
    n_ckpt = sum(len(rec["steps"]) for rec in sc["losses"].values())
    gc = bool(gaps) and len(gaps) == n_ckpt and max(gaps) <= TOL_LOSS
    ae_gaps = [rec["views"][v]["val_gap"] for rec in sc.get("ae_losses", {}).values() for v in ("t1", "flair")]
    ga = bool(ae_gaps) and max(ae_gaps) <= TOL_LOSS
    kept, why = seeds_kept(sc, finals)
    t = {sd: len(seeds) >= MIN_SEEDS for sd, seeds in kept.items()}
    gate_a = M.gate_a(mem["A512"], D_STAR) if "A512" in mem else False
    return {"R": bool(r), "R_values": {"stops": stops_ref, "C512_drops": c_drops, "C512_M": c_m, "C512_a": c_a,
                                       "A512_M": a_m, "A512_drops": a_drops},
            "G_C": gc, "G_C_largest": max(gaps) if gaps else None, "G_C_checked": len(gaps),
            "G_A": ga, "G_A_largest": max(ae_gaps) if ae_gaps else None, "G_A_checked": len(ae_gaps),
            "T": t, "kept": kept, "why": why, "A": gate_a}


def kept_rows(rows, seeds):
    return {k: v for k, v in rows.items() if int(k) in seeds}


def read_family(family, g, sc):
    """Rules L, A, M, B and S for each narrower width of one family against its 512-unit rung; the readings and the
    answers."""
    import memorisation as M

    mem, cells, an = sc["memorisation"], sc["agreement"]["cells"], sc["anatomy"]
    ref = side(family, REF_W)
    ref_seeds = g["kept"][ref]
    loss_ok = g["G_C"] if family == "C" else g["G_A"]
    ref_loss = loss_values(sc, family, REF_W, ref_seeds)
    ref_rows = kept_rows(mem[ref], ref_seeds) if ref in mem else {}
    out = {"reference": ref, "ref_seeds": ref_seeds, "ref_loss": ref_loss, "widths": {}}
    for w in NEW:
        sd = side(family, w)
        seeds = g["kept"][sd]
        if not g["T"][sd]:
            out["widths"][w] = {"seeds": seeds, "reading": "not read (gate T)"}
            continue
        loss = loss_values(sc, family, w, seeds)
        l_word = word_l(list(loss.values()), list(ref_loss.values())) if loss_ok else "not read (gate G)"
        change = (float(np.median(list(loss.values()))) / float(np.median(list(ref_loss.values()))) - 1
                  if loss and ref_loss else None)
        words = {"rule L": l_word}
        a_d = {tb: an[tb]["diffs"][f"{sd}-{ref}"]["heldout"] for tb in TABLES}
        for tb in TABLES:
            words[f"rule A ({tb})"] = word_a(a_d[tb])
        row = {"seeds": seeds, "loss": loss, "loss_change": change, "a_diffs": a_d}
        rows = kept_rows(mem[sd], seeds) if sd in mem else {}
        if w in RULED and rows:
            row["rule_m"] = M.verdict_m(rows, D_STAR) if g["A"] else "unresolved"
            row["ref_drop"], row["arm_drop"] = median_drop(ref_rows), median_drop(rows)
            row["delta_b"] = row["ref_drop"] - row["arm_drop"]
            words["rule B"] = word_b(row["delta_b"])
            cell = cells.get(f"{sd}-{ref}")
            if cell:
                row["s"] = cell["D"]
                row["a_arm"], row["a_ref"] = cell["C"]["kernel"]["a"]["median"], cell["A"]["kernel"]["a"]["median"]
                words["rule S"] = word_s(cell["D"])
        elif rows:
            row["drops"] = {k: r["own"]["drop"] for k, r in rows.items()}
        row["words"] = words
        row["reading"], row["named"] = width_reading(words)
        out["widths"][w] = row
    out["loss_answer"] = loss_answer({w: r["words"]["rule L"] for w, r in out["widths"].items() if "words" in r})
    for kind in ("better", "mixed", "worse", "no different"):
        out[kind] = [w for w, r in out["widths"].items() if r.get("reading") == kind]
    return out


def read_cross(sc):
    """At each width: rule A's words on M(C_w) - M(A_w), held out, each table."""
    an = sc["anatomy"]
    out = {}
    for w in WIDTHS:
        key = f"{side('C', w)}-{side('A', w)}"
        if key in an["whole"]["diffs"]:
            out[w] = {tb: {"d": an[tb]["diffs"][key]["heldout"], "word": CROSS_WORDS[word_a(an[tb]["diffs"][key]["heldout"])]}
                      for tb in TABLES}
    return out


def fmt(s):
    return f"{s['point']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


def seed_text(rows):
    return "; ".join(f"s{seed} own {r['own']['train']:.3f} → {r['own']['new']:.3f} (drop {r['own']['drop']:+.3f}, "
                     f"share {r['memorised_share']:.2f})" for seed, r in rows.items())


def described(sc, finals):
    """The lines no rule reads."""
    import memorisation as M

    lines = ["", "described:"]
    losses = sc["losses"]
    lines.append("   contrastive loss (the trainer's InfoNCE, fixed random batches of 32; seeds 42 / 1 / 2) at the "
                 "stopping point → at step 20,000: test | validation | training; top-1 among the 156 test people")
    for w in WIDTHS:
        for s in SEEDS:
            rec = losses.get(f"{w}_{s}", {})
            if "stop" in rec:
                a, b = rec["stop"], rec.get("at20", {})
                lines.append(
                    f"      C{w} s{s} (stop {sc['stops'].get(f'{w}_{s}')}): test {a['test']:.4f} → {b.get('test', float('nan')):.4f} | "
                    f"val {a['val']:.4f} → {b.get('val', float('nan')):.4f} | train {a['train']:.4f} → "
                    f"{b.get('train', float('nan')):.4f}; top-1 test {a['top1_test']:.3f} → {b.get('top1_test', float('nan')):.3f}")
    lines.append("   validation curves (the trainer's held-out InfoNCE on the 275 validation people; lowest marked *):")
    for key, curve in sorted(sc["curves"].items(), key=lambda kv: (-int(kv[0].split('_')[0]), kv[0])):
        stop = sc["stops"].get(key)
        lines.append(f"      C{key.replace('_', ' s')}: " + ", ".join(
            f"{r['step']}: {r['heldout_loss']:.4f}{'*' if r['step'] == stop else ''}"
            for r in sorted(curve, key=lambda r: r["step"]) if r["step"] > 0)
            + (f"; effective rank at the stop " + " / ".join(f"{x:.1f}" for x in next(
                r["effective_rank"].values() for r in curve if r["step"] == stop))
               if stop and "effective_rank" in curve[0] else ""))
    lines.append("   autoencoder reconstruction loss (T1 / FLAIR): train | val (recorded) | test; stopping epoch of "
                 "epochs run")
    for w in WIDTHS:
        for s in SEEDS:
            rec = sc.get("ae_losses", {}).get(AE_RUN.format(w=w, s=s))
            if rec:
                v = rec["views"]
                lines.append(f"      A{w} s{s}: " + " | ".join(
                    f"{name} " + " / ".join(f"{v[x][name]:.5f}" for x in ("t1", "flair")) for name in ("train", "val", "test"))
                    + " (recorded " + " / ".join(f"{v[x]['recorded_val']:.5f}" for x in ("t1", "flair")) + "); epochs "
                    + " / ".join(f"{v[x]['epoch']} of {v[x]['epochs_run']}" for x in ("t1", "flair")))
    mem = sc["memorisation"]
    for sd in MEMORISED:
        if sd in mem:
            k = k_of(width_of(sd))
            lines.append(f"   memorisation {sd} (top {k}; {M.verdict_m(mem[sd], D_STAR)} by d* {D_STAR}"
                         f"{', which was set at 20 components' if k < REDUCED else ''}; median drop "
                         f"{median_drop(mem[sd]):.3f}): {seed_text(mem[sd])}")
    ag = sc["agreement"]
    for sd, rec in ag.get("sides", {}).items():
        lines.append(f"   agreement {sd} (top {k_of(width_of(sd))}): a {rec['kernel']['a']['median']:.3f} "
                     f"({rec['kernel']['a']['min']:.3f}–{rec['kernel']['a']['max']:.3f})")
    pr = ag["participation"]
    for sd in ANATOMY:
        vals = [float(np.mean(pr[k])) for k in labels_of(pr, sd)]
        if vals:
            lines.append(f"   participation ratio {sd}: " + ", ".join(f"{x:.1f}" for x in vals))
    an = sc["anatomy"]
    for tb in TABLES:
        m = an[tb]["M"]
        lines.append(f"   M {tb} ({an[tb]['readable']} measures), held out / all: "
                     + "; ".join(f"{x} {m[x]['heldout']['point']:.4f} / {m[x]['all']['point']:.4f}" for x in m))
        for key, d in an[tb]["diffs"].items():
            lines.append(f"      {key}: held out {fmt(d['heldout'])}; all {fmt(d['all'])}")
    for run, rec in sorted(finals.items()):
        if "gpu" in rec:
            lines.append(f"   {run}: gpu {rec['gpu']}")
    return lines


def rules(score_path, finals_path, summary_path=None, json_path=None):
    sc = json.loads(Path(score_path).read_text())
    finals = finals_of(Path(finals_path).read_text())
    g = gates(sc, finals)
    v = {"gates": g, "families": {}, "cross": {}, "answers": {}}
    rv = g["R_values"]
    lines = ["Stage 288: E512's best setup at narrower dense codes, beside the autoencoder (rules in "
             "causal/stage288/NOTES.md)",
             f"people: {sc['subjects']}; missing exports: {sc['missing'] or 'none'}",
             f"rule L: every seed below (above) every seed at 512; d* {D_STAR}; rule B margin {MARGIN_B}; rule S margin "
             f"{MARGIN_S}; rule A margins {COST} / {LEVEL}; rules M, B, S at {', '.join(map(str, RULED))} units", "",
             f"gate R (the references, within {TOL}): {'passes' if g['R'] else 'FAILS'} (C512 stops {rv['stops']} "
             f"({GATE_STOPS}); drops {rv['C512_drops']} ({GATE_C_DROPS}); M {rv['C512_M']} ({GATE_C_M}); a "
             f"{rv['C512_a']} ({GATE_C_A}); A512 M {rv['A512_M']} ({GATE_A_M}); drops {rv['A512_drops']} "
             f"({GATE_A_DROPS}))",
             f"gate G_C (the loss code against the trainer's logged held-out loss, every checkpoint, within {TOL_LOSS}): "
             f"{'passes' if g['G_C'] else 'FAILS'} (largest {g['G_C_largest']}, {g['G_C_checked']} checkpoints)",
             f"gate G_A (the recomputed validation loss against training.json, within {TOL_LOSS}): "
             f"{'passes' if g['G_A'] else 'FAILS'} (largest {g['G_A_largest']}, {g['G_A_checked']} views)",
             "gate T (and L for C): " + "; ".join(f"{sd} {seeds}" for sd, seeds in g["kept"].items()),
             f"gate A (A512's own part drops by d* in at most one seed): {'passes' if g['A'] else 'FAILS'}", ""]
    for key, why in g["why"].items():
        bad = [k for k, x in why.items() if (x is False) or (isinstance(x, dict) and not x.get("passes", True))]
        if bad:
            lines.append(f"   {key} fails {bad}: {json.dumps(why)}")
    if not g["R"]:
        lines.append("NOT READ: gate R fails")
        v["answers"] = {f: "not read (gate R)" for f in FAMILIES}
    else:
        for family in FAMILIES:
            r = read_family(family, g, sc)
            v["families"][family] = r
            lines.append(f"FAMILY {family}: {NAMES[family]} (against {r['reference']}, seeds {r['ref_seeds']}; "
                         f"rule L's reference losses " + ", ".join(f"s{s} {x:.4f}" for s, x in r["ref_loss"].items()) + ")")
            for w, row in r["widths"].items():
                if "words" not in row:
                    lines.append(f"   {w} units: {row['reading']}")
                    continue
                two = " (two seeds)" if len(row["seeds"]) == 2 else ""
                lines.append(f"   {w} units{two}: rule L {row['words']['rule L'].upper()} (" + ", ".join(
                    f"s{s} {x:.4f}" for s, x in row["loss"].items())
                    + ("" if row["loss_change"] is None else f"; median change {row['loss_change']:+.1%}") + ")")
                for tb in TABLES:
                    lines.append(f"      rule A ({tb}): Δ_A = {fmt(row['a_diffs'][tb])} → {row['words'][f'rule A ({tb})'].upper()}")
                if "rule B" in row["words"]:
                    lines.append(f"      rule M: {row['rule_m'].upper()}; rule B: Δ_B = {row['ref_drop']:.3f} − "
                                 f"{row['arm_drop']:.3f} = {row['delta_b']:+.3f} → {row['words']['rule B'].upper()}")
                if "rule S" in row["words"]:
                    lines.append(f"      rule S: D = {fmt(row['s'])} → {row['words']['rule S'].upper()} (a "
                                 f"{row['a_arm']:.3f} against {row['a_ref']:.3f})")
                if "drops" in row:
                    lines.append(f"      (rules M, B, S not read at {w} units; own-part drops "
                                 + ", ".join(f"s{k} {x:+.3f}" for k, x in row["drops"].items()) + ")")
                lines.append(f"      READING: {row['reading'].upper()}" + (f" ({'; '.join(row['named'])})" if row["named"] else "")
                             + (" (rules L and A only)" if w not in RULED else ""))
            lines.append(f"   ANSWER, the loss: {r['loss_answer'].upper()}")
            lines.append("   ANSWER, other measures: " + "; ".join(
                f"{kind} {', '.join(map(str, r[kind])) or 'none'}" for kind in ("better", "mixed", "worse", "no different")))
            lines.append("")
            v["answers"][family] = {"loss": r["loss_answer"], **{k: r[k] for k in ("better", "mixed", "worse", "no different")}}
        cross = read_cross(sc)
        v["cross"] = cross
        lines.append("CONTRASTIVE AGAINST AUTOENCODER (held out, M(C_w) − M(A_w)):")
        for w, rec in cross.items():
            lines.append(f"   {w} units: " + "; ".join(f"{tb} {fmt(rec[tb]['d'])} → {rec[tb]['word'].upper()}" for tb in TABLES))
    lines += described(sc, finals)
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    if json_path:
        Path(json_path).write_text(json.dumps(v, indent=1, default=str) + "\n")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    s.add_argument("--adni", required=True)
    s.add_argument("--bank2", required=True)
    s.add_argument("--anchors", required=True)
    s.add_argument("--freesurfer", required=True)
    s.add_argument("--manifest", required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--finals", required=True)
    r.add_argument("--summary")
    r.add_argument("--json")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.finals, a.summary, a.json)


if __name__ == "__main__":
    main()
