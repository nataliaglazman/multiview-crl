"""Stage 327's reading (rules: causal/stage327/NOTES.md) of codes327.py's checkpoints. Cluster, CPU. Only totals leave: every
number written is an average over people, and no ID is written.

  python score327.py OUT --codes DIR --bank2 BANK --far VISITS --near VISITS --anchors CSV --freesurfer CSV --manifest CSV
      --rates rates.csv --exports319 DIR --curves319 DIR --score319 score.json [--workers 16]

OUT/reads.npz   every checkpoint's readings, the point first and then 1,000 resamples of the people (the same resamples for
                every checkpoint): L (anatomy that lasts), K (anatomy that changes), the middle third, M (all 192 measures),
                and per change measure the slope of the read change on FreeSurfer's, over everyone followed, stage 319's
                people alone, the new people alone and those whose scanner model stayed the same; and R2 of each of the
                192 measures (the point and the first 200 resamples)
OUT/gates.json  the checks against stage 319 and the counts of people
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import codes327 as C
import score319 as S319

DRAWS, PER, SEED = 1000, 200, 327
CHANGES = S319.CHANGES  # brain, ventricle, hippocampus, thickness, wmh
GROUPS = ("everyone", "stage 319's people", "new people", "same scanner")
QUANTITIES = ("L", "K", "middle", "M") + tuple(f"C {m}, {g}" for m in CHANGES for g in GROUPS)
G = argparse.Namespace()


def table(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def set_up(a):
    """Everything the workers share: who is read, on what, and the resamples."""
    import code_to_code as T
    import own_parts as O
    import shared_measures as SM
    import adni_anchors as AA

    first = np.load(C.file_of(a.codes, "S", C.SEEDS[0], 0))
    ids = {s: np.load(f"{a.bank2}/{s}_ids.npy", allow_pickle=True).astype(str) for s in C.SPLITS}
    for s in C.SPLITS:
        if first[f"code_{s}"].shape[1] != len(ids[s]):
            raise SystemExit(f"REFUSED: {s} codes of other people than the bank's")
    held_ids = np.concatenate([ids["val"], ids["test"]])
    far, near = table(Path(a.far) / "people.csv"), table(Path(a.near) / "people.csv")
    keep_far, keep_near = np.load(Path(a.far) / "keep.npy"), np.load(Path(a.near) / "keep.npy")
    far_ids, near_ids = np.array([p["subject"] for p in far]), np.array([p["subject"] for p in near])
    if set(far_ids) & set(near_ids):
        raise SystemExit("REFUSED: a person is in both two-visit banks")
    trained = set(far_ids[np.isin(far_ids, ids["train"]) & keep_far])
    # between people: stage 319's table and folds; read on everyone neither arm trained on
    values, main, _ = AA.load_anchors(a.anchors, manifest=a.manifest)
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids["train"], held_ids, {s for s in values if s in main})
    y_tr, y_he, _, _ = O.own(x_tr, x_he, 0)
    G.names, G.rows_tr, G.rows_he, G.y = names, rows_tr, rows_he, np.vstack([y_tr, y_he])
    G.folds = T.fold_list(len(G.y))
    readers = np.concatenate([ids["train"][rows_tr], held_ids[rows_he]])
    G.unseen = ~np.isin(readers, sorted(trained))
    G.heldout = np.arange(len(readers)) >= len(rows_tr)
    group = {r["measure"]: r["group"] for r in table(a.rates)}
    G.sets = {k: np.array([group.get(n) == g for n in names]) for k, g in (("L", "lasting"), ("K", "changing"), ("middle", "middle"))}
    G.sets["M"] = np.array([n in group for n in names])
    if [int(G.sets[k].sum()) for k in ("L", "K", "middle", "M")] != [64, 64, 64, 192]:
        raise SystemExit("REFUSED: the three thirds are not 64 measures each")
    # within people: readouts from the training split's people without a second visit in either bank
    fs = S319.freesurfer_by_uid(a.freesurfer)
    uid = {r["subject"]: r["fs_imageuid"] for r in table(a.anchors)}
    value = lambda v, m: np.nan if v is None else v[m]
    one = [fs(uid.get(s, "")) for s in ids["train"]]
    G.fit_y = {m: np.array([value(v, m) for v in one], float) for m in CHANGES}
    G.fit = ~np.isin(ids["train"], np.concatenate([far_ids, near_ids]))
    G.fit319 = ~np.isin(ids["train"], far_ids)
    followed_far = keep_far & ~np.isin(far_ids, ids["train"])
    G.far_rows, G.near_rows = np.flatnonzero(followed_far), np.flatnonzero(keep_near)
    two = [(fs(p["fs_uid1"]), fs(p["fs_uid2"])) for p in [far[i] for i in G.far_rows] + [near[i] for i in G.near_rows]]
    G.change = {m: np.array([value(b, m) - value(c, m) for c, b in two], float) for m in CHANGES}
    old = np.arange(len(two)) < len(G.far_rows)
    models = [(p["scanner1"], p["scanner2"]) for p in [far[i] for i in G.far_rows] + [near[i] for i in G.near_rows]]
    same = np.array([bool(x) and x == y for x, y in models])
    G.groups = dict(zip(GROUPS, (np.ones(len(two), bool), old, ~old, same)))
    followed = np.concatenate([far_ids[G.far_rows], near_ids[G.near_rows]])
    # one resample of the people, used wherever a person appears
    people = sorted(set(readers[G.unseen]) | set(followed))
    at = {s: i for i, s in enumerate(people)}
    n = len(people)
    w = np.vstack([np.ones(n), np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), DRAWS)])
    G.w_between, G.w_within = w[:, [at[s] for s in readers[G.unseen]]], w[:, [at[s] for s in followed]]
    # the same person's first visit in the new bank and in the one-visit bank (gate 4)
    everyone = {s: i for i, s in enumerate(np.concatenate([ids["train"], held_ids]))}
    G.twins = [(i, everyone[near_ids[i]]) for i in G.near_rows if near_ids[i] in everyone]
    G.codes = a.codes
    counts = {
        "read between people": int(G.unseen.sum()), "of them in the held-out splits": int((G.unseen & G.heldout).sum()),
        "trained on by the arms": len(trained), "fit the change readouts": int(G.fit.sum()),
        "followed": len(two), "followed, stage 319's people": int(old.sum()), "followed, new people": int((~old).sum()), "followed, same scanner": int(same.sum()),
        "new people whose visits do not line up": int((~keep_near).sum()),
        "with FreeSurfer's change": {m: {g: int((np.isfinite(G.change[m]) & k).sum()) for g, k in G.groups.items()} for m in CHANGES},
        "mean squared change, in the fitting people's spread": {
            m: {g: float(np.nanmean(G.change[m][k] ** 2) / np.nanvar(G.fit_y[m][G.fit])) for g, k in G.groups.items()} for m in CHANGES},
    }
    return counts


def r2_of(y, p, w):
    """draws x measures"""
    total = w.sum(1)[:, None]
    mean = w @ y / total
    return 1 - (w @ (y - p) ** 2) / (w @ y**2 - total * mean**2)


def slope_of(seen, true, w):
    """draws: the slope of the read change on the true one"""
    ok = np.isfinite(true)
    seen, true, w = seen[ok], true[ok], w[:, ok]
    total = w.sum(1)
    ms, mt = w @ seen / total, w @ true / total
    return (w @ (seen * true) / total - ms * mt) / (w @ true**2 / total - mt**2)


def predicted_change(z, fit):
    """Per measure: people followed x views, the readout's second visit minus its first."""
    out = {}
    for m in CHANGES:
        ok, d = fit & np.isfinite(G.fit_y[m]), []
        for v in range(2):
            read = S319.ridge(z["code_train"][v][ok].astype(np.float64), G.fit_y[m][ok])
            parts = [read(z[f"code_{g}2"][v][rows].astype(np.float64)) - read(z[f"code_{g}1"][v][rows].astype(np.float64))
                     for g, rows in (("far", G.far_rows), ("near", G.near_rows))]
            d.append(np.concatenate(parts))
        out[m] = np.stack(d, 1)
    return out


def one(job):
    """One checkpoint's readings, and what the gates need from it."""
    import recross as RC
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        with np.load(C.file_of(G.codes, *job)) as f:
            z = {k: f[k] for k in f.files if k.startswith("code")}
        held = np.concatenate([z["code_val"], z["code_test"]], 1)
        r2, r2_319 = [], []
        for v in range(2):
            x = np.concatenate([z["code_train"][v][G.rows_tr], held[v][G.rows_he]]).astype(np.float64)
            _, pred = RC.cross_predict(x, G.y, G.folds, standardize_y=False)
            p = pred["kernel"]
            r2.append(r2_of(G.y[G.unseen], p[G.unseen], G.w_between))
            r2_319.append(r2_of(G.y[G.heldout], p[G.heldout], np.ones((1, int(G.heldout.sum()))))[0])
        r2 = np.mean(r2, 0)
        reads = {k: r2[:, G.sets[k]].mean(1) for k in ("L", "K", "middle", "M")}
        seen = predicted_change(z, G.fit)
        for m in CHANGES:
            for g, k in G.groups.items():
                reads[f"C {m}, {g}"] = np.mean([slope_of(seen[m][k, v], G.change[m][k], G.w_within[:, k]) for v in range(2)], 0)
        old = G.groups[GROUPS[1]]
        again = predicted_change(z, G.fit319)  # stage 319's own readouts and people (gate 3)
        slopes_319 = {m: float(np.mean([slope_of(again[m][old, v], G.change[m][old], np.ones((1, int(old.sum()))))[0] for v in range(2)]))
                      for m in CHANGES}
        everyone = np.concatenate([z["code_train"], held], 1)
        rows, twins = (np.array(k) for k in zip(*G.twins))
        gauges = [S319.patterns(z["code_train"][v][G.fit]) for v in range(2)]
        twin = float(S319.steadiness(everyone[:, twins], z["code_near1"][:, rows], gauges, np.ones((1, len(rows))))[0])
    return job, np.stack([reads[q] for q in QUANTITIES]), r2[: PER + 1, G.sets["M"]], np.mean(r2_319, 0), slopes_319, twin


def same_codes(a, arm, seed, step):
    """Largest relative difference of a person's code from stage 319's stored one, the bank's people and both far visits."""
    name = C.NAME.format(arm=arm, seed=seed)
    bank = np.load(Path(a.exports319) / f"{name}_step{step:05d}.npz")
    both = np.load(Path(a.exports319) / f"{name}_step{step:05d}_visits.npz")
    worst = 0.0
    with np.load(C.file_of(a.codes, arm, seed, step)) as z:
        for ours, theirs in [(z[f"code_{s}"], bank[f"code_{s}"]) for s in C.SPLITS] + [(z[f"code_far{v}"], both[f"code_visit{v}"]) for v in (1, 2)]:
            worst = max(worst, float((np.linalg.norm(ours - theirs, axis=2) / np.linalg.norm(theirs, axis=2)).max()))
    return worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    for name in ("codes", "bank2", "far", "near", "anchors", "freesurfer", "manifest", "rates", "exports319", "curves319", "score319"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    counts = set_up(a)
    print("people", json.dumps(counts), flush=True)
    todo = C.jobs()
    reads, r2, r2_319, slopes, twin = [], [], [], {}, {}
    with ProcessPoolExecutor(a.workers) as pool:  # forked: the workers see G
        for k, (job, x, per, held, change, same) in enumerate(pool.map(one, todo), 1):
            reads.append(x)
            r2.append(per)
            r2_319.append(held)
            slopes[job], twin[job] = change, same
            if k % 16 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} checkpoints read ({time.time() - t0:.0f} s)", flush=True)
    stops = {(arm, s): json.loads((Path(a.curves319) / f"{arm}_s{s}.json").read_text())["stop"] for arm in C.ARMS for s in C.SEEDS}
    old, at = json.loads(Path(a.score319).read_text()), {j: i for i, j in enumerate(todo)}
    arm_m = {arm: float(np.median([r2_319[at[arm, s, stops[arm, s]]] for s in C.SEEDS], 0)[G.sets["M"]].mean()) for arm in C.ARMS}
    gates = {
        "1 codes: largest relative difference from stage 319's at the stops": max(same_codes(a, arm, s, k) for (arm, s), k in stops.items()),
        "2 anatomy M at the stops, here and in stage 319": {arm: [arm_m[arm], old["anatomy"]["whole"]["M"][arm]["heldout"]["point"]] for arm in C.ARMS},
        "3 change slopes at the stops, here and in stage 319": {
            f"{m} {arm}": [float(np.mean([slopes[arm, s, stops[arm, s]][m] for s in C.SEEDS])), old["change (described)"][m][arm]["slope"]]
            for m in CHANGES for arm in C.ARMS},
        "4 new people's first visit prepared again, lowest correlation of its codes at a trained checkpoint": min(v for j, v in twin.items() if j[2]),
        "stops": {f"{arm}_s{s}": k for (arm, s), k in stops.items()}, "people": counts,
    }
    np.savez_compressed(out / "reads.npz", reads=np.stack(reads).astype(np.float32), quantities=np.array(QUANTITIES), r2=np.stack(r2).astype(np.float32),
                        measures=np.array(G.names)[G.sets["M"]], jobs=np.array([f"{x}_{y}_{k}" for x, y, k in todo]))
    (out / "gates.json").write_text(json.dumps(gates, indent=1))
    print(f"SCORE {len(todo)} checkpoints in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
