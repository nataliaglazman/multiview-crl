"""Stage 319's scoring (rules: causal/stage319/NOTES.md). Totals only: no subject ID leaves the cluster.

  python score319.py score OUT.json --exports DIR --curves DIR --visits VISITS --anchors CSV
      --freesurfer CSV --manifest CSV --bank2 BANK          cluster, CPU; stage 251's folder and stage 187's on the path
  python score319.py rules SCORE.json OUT.txt               the two rules, in words

Steadiness: the correlation between a person's two visits, over the people neither arm trained on, of a code's 20 leading
patterns (found on the bank's training-split people without a second visit), averaged over patterns and scan types.
People whose two visits do not line up (visits319.py check: keep.npy) are in neither arm and are not scored.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ARMS, SEEDS, VIEWS = ("S", "F"), (42, 1, 2), ("T1", "FLAIR")
PATTERNS, DRAWS, MARGIN, GATE = 20, 2000, 0.03, 0.90
CHANGES = ("brain", "ventricle", "hippocampus", "thickness", "wmh")


def interval(samples):
    return [float(x) for x in np.percentile(samples, [2.5, 97.5])]


def patterns(codes):
    """(mean, directions) of one view's leading patterns."""
    mean = codes.mean(0)
    _, _, v = np.linalg.svd((codes - mean).astype(np.float64), full_matrices=False)
    return mean, v[:PATTERNS].T


def weighted_r(x, y, w):
    """Correlation per column of x and y under each row of weights w (draws x people): draws x columns."""
    w = w / w.sum(1, keepdims=True)
    mx, my = w @ x, w @ y
    cxy, vx, vy = w @ (x * y) - mx * my, w @ (x * x) - mx**2, w @ (y * y) - my**2
    return cxy / np.sqrt(np.clip(vx * vy, 1e-24, None))


def steadiness(first, second, gauges, weights):
    """Per draw: correlation between visits, averaged over patterns and both scan types."""
    out = 0.0
    for view, (mean, directions) in enumerate(gauges):
        a, b = (first[view] - mean) @ directions, (second[view] - mean) @ directions
        out = out + weighted_r(a, b, weights).mean(1) / len(gauges)
    return out


def finds_the_person(first, second, gauges):
    """Share of people whose second-visit code is nearest their own first-visit code among everyone's."""
    a, b = [], []
    for view, (mean, directions) in enumerate(gauges):
        p, q = (first[view] - mean) @ directions, (second[view] - mean) @ directions
        sd = p.std(0) + 1e-12
        a.append(p / sd)
        b.append(q / sd)
    a, b = np.concatenate(a, 1), np.concatenate(b, 1)
    a, b = (z / np.linalg.norm(z, axis=1, keepdims=True) for z in (a, b))
    return float(np.mean((b @ a.T).argmax(1) == np.arange(len(a))))


def ridge(x, y):
    """Ridge on standardized units, its penalty by 5-fold error over the fit people; returns a function of codes."""
    mean, sd = x.mean(0), x.std(0) + 1e-8
    z, target = (x - mean) / sd, y - y.mean()
    folds = np.arange(len(z)) % 5
    penalties = np.logspace(0, 5, 11)
    errors = np.zeros(len(penalties))
    for f in range(5):
        keep = folds != f
        zk, tk = z[keep], target[keep] - target[keep].mean()
        gram, xty = zk.T @ zk, zk.T @ tk
        values, vectors = np.linalg.eigh(gram)
        rotated = vectors.T @ xty
        for i, a in enumerate(penalties):
            w = vectors @ (rotated / (values + a))
            errors[i] += np.sum((z[~keep] @ w + target[keep].mean() - target[~keep]) ** 2)
    a = penalties[errors.argmin()]
    w = np.linalg.solve(z.T @ z + a * np.eye(z.shape[1]), z.T @ target)
    return lambda c: (c - mean) / sd @ w + y.mean()


def freesurfer_by_uid(path):
    import adni_anchors as AA

    by_image, _, columns = AA.freesurfer_rows(path)
    regions = AA.thickness_regions(columns)
    return lambda uid: AA.anchors_of(by_image[int(float(uid))], regions) if uid and int(float(uid)) in by_image else None


def load(a):
    """Every run's codes, checked against each other: the same people in the same order, the same network and step."""
    with open(Path(a.visits) / "people.csv", newline="") as f:
        people = list(csv.DictReader(f))
    runs, stops = {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            curve = json.loads((Path(a.curves) / f"{arm}_s{seed}.json").read_text())
            stops[arm, seed] = curve
            found = sorted(Path(a.exports).glob(f"*_visits_{arm}_*_s{seed}_step{curve['stop']:05d}.npz"))
            if len(found) != 1:
                raise SystemExit(f"REFUSED: {len(found)} exports of arm {arm} seed {seed} at step {curve['stop']}")
            bank, both = np.load(found[0]), np.load(found[0].with_name(found[0].stem + "_visits.npz"))
            m1, m2 = json.loads(str(bank["meta"])), json.loads(str(both["meta"]))
            if m1["step"] != curve["stop"] or m2["step"] != curve["stop"] or not m2["trained"] or m1["run"] != m2["run"]:
                raise SystemExit(f"REFUSED: arm {arm} seed {seed}: the exports disagree ({m1['step']}, {m2['step']})")
            if list(both["subjects"]) != [p["subject"] for p in people]:
                raise SystemExit("REFUSED: the visit codes are of other people than the bank's table")
            runs[arm, seed] = {k: bank[k] for k in bank.files if k != "meta"} | {k: both[k] for k in ("code_visit1", "code_visit2")}
            runs[arm, seed]["path"] = str(found[0])
    first = runs[ARMS[0], SEEDS[0]]
    for r in runs.values():
        for s in ("train", "val", "test"):
            if not np.array_equal(r[f"ids_{s}"], first[f"ids_{s}"]):
                raise SystemExit("REFUSED: the runs' bank people differ")
    return people, runs, stops


def score(a):
    people, runs, stops = load(a)
    first = runs[ARMS[0], SEEDS[0]]
    subjects = np.array([p["subject"] for p in people])
    keep, line_up = np.load(Path(a.visits) / "keep.npy"), np.load(Path(a.visits) / "alignment.npy").mean(1)
    trained = np.isin(subjects, first["ids_train"]) & keep
    scored = keep & ~np.isin(subjects, first["ids_train"])
    better = line_up >= np.median(line_up[scored])
    known = np.array([bool(p["scanner1"] and p["scanner2"]) for p in people])
    kept = np.array([p["scanner1"] == p["scanner2"] for p in people])
    others = ~np.isin(first["ids_train"], subjects)  # training-split people of the bank whom no arm trained on
    out = {"people": {"scored": int(scored.sum()), "trained": int(trained.sum()), "for the patterns": int(others.sum()),
                      "left out, visits do not line up": int((~keep).sum()),
                      "scored, scanner kept": int((scored & known & kept).sum()),
                      "scored, scanner changed": int((scored & known & ~kept).sum())},
           "stops": {f"{arm}_s{s}": {"stop": c["stop"], "last evaluation": c["last"], "loss at the stop": c["loss"],
                                     "effective rank at the stop": c["rank"]} for (arm, s), c in stops.items()}}
    rng = np.random.default_rng(319)
    n = int(scored.sum())
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), DRAWS)]).astype(float)
    bank_of = {s: i for i, s in enumerate(np.concatenate([first["ids_val"], first["ids_test"]]))}
    held = [(k, bank_of[s]) for k, s in enumerate(subjects) if s in bank_of and keep[k]]
    rows, twins = np.array([k for k, _ in held]), np.array([i for _, i in held])
    values, person, gates, change = {}, {}, {}, {}
    fs = freesurfer_by_uid(a.freesurfer)
    with open(a.anchors, newline="") as f:
        uid = {r["subject"]: r["fs_imageuid"] for r in csv.DictReader(f)}
    fit_values = [fs(uid.get(s, "")) for s in first["ids_train"][others]]
    both_values = [(fs(p["fs_uid1"]), fs(p["fs_uid2"])) for p in people]
    for key, r in runs.items():
        gauges = [patterns(r["code_train"][v][others]) for v in range(2)]
        c1, c2 = r["code_visit1"][:, scored], r["code_visit2"][:, scored]
        values[key] = steadiness(c1, c2, gauges, weights)
        person[key] = finds_the_person(c1, c2, gauges)
        again = [np.concatenate([r["code_val"], r["code_test"]], 1)[:, twins], r["code_visit1"][:, rows]]
        gates[key] = float(np.mean(steadiness(again[0], again[1], gauges, np.ones((1, len(rows))))))
        change[key] = follow_change(r, gauges, others, fit_values, both_values, scored)
        for name, group in (("scanner kept", known & kept), ("scanner changed", known & ~kept),
                            ("visits line up better", better), ("visits line up worse", ~better)):
            g = group[scored]
            if g.sum() >= 10:
                values[key + (name,)] = steadiness(c1[:, g], c2[:, g], gauges, np.ones((1, int(g.sum()))))
    out["gate 3: visit 1 prepared again, correlation of its codes"] = {f"{k[0]}_s{k[1]}": round(v, 4) for k, v in gates.items()}
    out["gate 3 passes"] = bool(min(gates.values()) >= GATE)
    diffs = {s: values["F", s] - values["S", s] for s in SEEDS}
    total = np.mean(list(diffs.values()), 0)
    out["steadiness"] = {
        "arms": {arm: float(np.mean([values[arm, s][0] for s in SEEDS])) for arm in ARMS},
        "seeds": {f"{arm}_s{s}": float(values[arm, s][0]) for arm in ARMS for s in SEEDS},
        "F minus S": {"point": float(total[0]), "interval": interval(total[1:]),
                      "seeds": {str(s): float(d[0]) for s, d in diffs.items()}},
        "by group (described)": {
            name: {arm: float(np.mean([values[arm, s, name][0] for s in SEEDS])) for arm in ARMS}
            for name in ("scanner kept", "scanner changed", "visits line up better", "visits line up worse")
            if (ARMS[0], SEEDS[0], name) in values},
    }
    out["finds the person among the scored (top-1)"] = {
        arm: float(np.mean([person[arm, s] for s in SEEDS])) for arm in ARMS} | {"chance": 1 / n}
    out["change (described)"] = {name: {arm: {stat: float(np.mean([change[arm, s][name][stat] for s in SEEDS]))
                                              for stat in ("r2", "slope")} for arm in ARMS} for name in CHANGES}
    out["change (described)"]["people"] = change["S", SEEDS[0]]["people"]
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("STEADINESS", json.dumps(out["steadiness"]["F minus S"]), flush=True)
    out["anatomy"] = anatomy(a, {f"{arm}_s{s}": runs[arm, s]["path"] for arm in ARMS for s in SEEDS})
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("SCORE", a.out, flush=True)


def follow_change(r, gauges, others, fit_values, both_values, scored):
    """Readouts of FreeSurfer fitted on one visit of the pattern people, applied to both visits of the scored people."""
    out = {"people": {}}
    for name in CHANGES:
        y = np.array([np.nan if v is None else v[name] for v in fit_values], float)
        y1, y2 = (np.array([np.nan if v[i] is None else v[i][name] for v in both_values], float) for i in range(2))
        use = np.isfinite(y1) & np.isfinite(y2) & scored
        ok = np.isfinite(y)
        true = (y2 - y1)[use]
        stats = []
        for view in range(2):
            read = ridge(r["code_train"][view][others][ok].astype(np.float64), y[ok])
            seen = read(r["code_visit2"][view][use].astype(np.float64)) - read(r["code_visit1"][view][use].astype(np.float64))
            stats.append((np.corrcoef(seen, true)[0, 1] ** 2, np.cov(seen, true)[0, 1] / true.var(ddof=1)))
        out[name] = {"r2": float(np.mean([s[0] for s in stats])), "slope": float(np.mean([s[1] for s in stats]))}
        out["people"][name] = int(use.sum())
    return out


def anatomy(a, codes):
    """Stage 251's anatomy(), unchanged, on this stage's two arms: its gap is F minus S."""
    import score251

    score251.SIDES, score251.SEEDS = ARMS, SEEDS
    score251.PIECES, score251.GAP, score251.DESCRIBED = {}, ("F", "S"), ()
    found = score251.anatomy(codes, a)
    return {k: {"readable": found[k]["readable"], "M": found[k]["M"], "F minus S": found[k]["G"]}
            for k in ("whole", "own")} | {"people": found["subjects"]}


def verdict(d):
    point, (lo, hi), seeds = d["point"], d["interval"], list(d["seeds"].values())
    if point >= MARGIN and lo > 0 and min(seeds) > 0:
        return "steadier"
    if lo > -MARGIN and hi < MARGIN:
        return "no difference"
    if point <= -MARGIN and hi < 0 and max(seeds) < 0:
        return "less steady"
    return "unresolved"


def rules(score_path, out_path):
    s = json.loads(Path(score_path).read_text())
    lines = [f"Stage 319 rules, {s['people']['scored']} scored people"]
    if not s["gate 3 passes"]:
        lines.append("Gate 3 FAILS: the first visits prepared again do not give the bank's codes: nothing is read.")
        Path(out_path).write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    d = s["steadiness"]["F minus S"]
    m = s["anatomy"]["whole"]["F minus S"]["heldout"]
    costs = m["point"] <= -MARGIN and m["hi"] < 0
    a = verdict(d)
    lines += [
        f"Steadiness S {s['steadiness']['arms']['S']:.3f}, F {s['steadiness']['arms']['F']:.3f}; F minus S "
        f"{d['point']:+.3f} [{d['interval'][0]:+.3f}, {d['interval'][1]:+.3f}], seeds "
        + ", ".join(f"{v:+.3f}" for v in d["seeds"].values()),
        f"Anatomy (whole, held out) F minus S {m['point']:+.3f} [{m['lo']:+.3f}, {m['hi']:+.3f}]",
        f"VERDICT: {a}, {'at the cost of anatomy' if costs else 'without losing anatomy'}",
    ]
    late = [k for k, v in s["stops"].items() if v["stop"] == v["last evaluation"]]
    if late:
        lines.append(f"Runs whose best evaluation is their last: {', '.join(late)}")
    Path(out_path).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="what", required=True)
    c = s.add_parser("score")
    c.add_argument("out")
    for name in ("exports", "curves", "visits", "bank2", "anchors", "freesurfer", "manifest"):
        c.add_argument(f"--{name}", required=True)
    r = s.add_parser("rules")
    r.add_argument("score")
    r.add_argument("out")
    a = p.parse_args()
    if a.what == "rules":
        rules(a.score, a.out)
    else:
        score(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
