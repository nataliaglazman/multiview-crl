"""Stage 232's noise check on simulated stand-ins (no ADNI data), run before the rules.

The stand-in is stage 225 A1's 40% graph at its size (303 subjects):
- tier 0: age, sex and APOE4, drawn as in stage 229's stand-in;
- the six biomarkers drawn given APOE4 and age from the correlation matrix stage 229 measured among APOE4, age and the
  biomarkers (an aggregate already on the PC), so their own structure is ADNI's;
- 32 boxes on A1's skeleton (seed 42), each .75-.90 explained by its parents, as stage 229's stand-in;
- the ten scores from one shared factor G: loadings .80-.90 on G for MMSE, ADAS-13, CDR-SB, FAQ and MoCA; .65-.70 on G
  plus .45-.55 on a memory factor for the RAVLT scores and logical memory; .60 on G plus .45 on an executive factor for
  animal fluency and Trails B. G takes 5% of its variance from age.

Worlds (the strength of tau PET set so meta-temporal tau PET's R2 with ADAS-13 given tier 0 is about ADNI's .35):
- F, the explanation: G is caused by tau PET (both measures equally) and age.
- F2: F at R2 about .15, near the .13 of R232a's strong pairs.
- FR: F with more redundant scores (loadings on G .92-.95 for the five global scores, .72-.80 for the rest).
- D, direct links: G is caused by age alone; tau PET causes ADAS-13's and MoCA's own parts directly.
- N, null: no biomarker causes a score.

Per world and replicate: the full graph's biomarker-score adjacencies (full sample; share of 80% subsamples); R232a
(strong pairs and the share independent given tier 0 and the other nine scores; described: given tier 0 and the other
tier-1 nodes); R232b (the composite in place of the ten scores: share of subsamples with a biomarker adjacent to it);
ADAS-13 alone (the other nine removed).

    python noise232.py OUT.json [--jobs 10] [--resamples 40] [--reps 2]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage229"), str(HERE.parent / "stage226"), str(HERE.parent / "stage225")]
import noise229 as N9  # noqa: E402
import score226 as S226  # noqa: E402
import score232 as S  # noqa: E402

REF40 = HERE.parent / "stage225" / "run_a1" / "score_cov40.json"
REF229 = HERE.parent / "stage229" / "run" / "score.json"
SCORES = ("mmse", "adas13", "cdrsb", "faq", "moca", "ravlt_immediate", "ravlt_delayed", "logical_memory_delayed",
          "animal_fluency", "trails_b")
LOAD = {"mmse": (0.85, None, 0), "adas13": (0.90, None, 0), "cdrsb": (0.85, None, 0), "faq": (0.80, None, 0),
        "moca": (0.88, None, 0), "ravlt_immediate": (0.70, "mem", 0.45), "ravlt_delayed": (0.65, "mem", 0.55),
        "logical_memory_delayed": (0.65, "mem", 0.45), "animal_fluency": (0.60, "exe", 0.45),
        "trails_b": (0.60, "exe", 0.45)}
LOAD_R = {"mmse": (0.92, None, 0), "adas13": (0.95, None, 0), "cdrsb": (0.92, None, 0), "faq": (0.88, None, 0),
          "moca": (0.93, None, 0), "ravlt_immediate": (0.80, "mem", 0.40), "ravlt_delayed": (0.75, "mem", 0.50),
          "logical_memory_delayed": (0.75, "mem", 0.40), "animal_fluency": (0.72, "exe", 0.40),
          "trails_b": (0.72, "exe", 0.40)}  # world FR: the same with more redundant scores
Q_AGE = 0.05
DIRECT = ("adas13", "moca")
WORLDS = {"F": 1, "F2": 2, "FR": 5, "D": 3, "N": 4}
TARGET = {"F": 0.35, "F2": 0.15, "FR": 0.35, "D": 0.35, "N": 0.0}


def bio_corr():
    b = json.loads(REF229.read_text())["b"]
    names = ["apoe4", "age"] + list(b["biomarkers"])
    corr = np.eye(len(names))
    for key, v in b["corr"].items():
        x, y = key.split(" ")
        corr[names.index(x), names.index(y)] = corr[names.index(y), names.index(x)] = v["r"]
    return names, corr


def scores_from(g, tau, age, world, w, rng, n):
    """The ten scores: loading on G and the group factor, plus (world D) tau PET in ADAS-13's and MoCA's own parts."""
    mem, exe = rng.standard_normal(n), rng.standard_normal(n)
    out = {}
    for s in SCORES:
        lg, grp, lgrp = (LOAD_R if world == "FR" else LOAD)[s]
        y = lg * g
        left = 1.0 - lg * lg
        if grp:
            y = y + lgrp * (mem if grp == "mem" else exe)
            left -= lgrp * lgrp
        if world == "D" and s in DIRECT:
            y = np.sqrt(1.0 - w * w) * y + w * tau  # the shared part shrunk so the score stays standardized
            left = (1.0 - w * w) * left
        out[s] = S226.standardize(y + np.sqrt(max(left, 0.02)) * rng.standard_normal(n))
    return out


def make_g(tau, age, world, w, rng, n):
    if world in ("F", "F2", "FR"):
        return w * tau + np.sqrt(Q_AGE) * age + np.sqrt(max(1.0 - w * w - Q_AGE, 0.02)) * rng.standard_normal(n)
    return np.sqrt(Q_AGE) * age + np.sqrt(1.0 - Q_AGE) * rng.standard_normal(n)


def draw_bio(apoe4, age, rng, n):
    names, corr = bio_corr()
    a = np.column_stack([S226.standardize(apoe4), S226.standardize(age)])
    saa, sba, sbb = corr[:2, :2], corr[2:, :2], corr[2:, 2:]
    b = sba @ np.linalg.inv(saa)
    cond = sbb - b @ sba.T
    x = a @ b.T + rng.standard_normal((n, len(names) - 2)) @ np.linalg.cholesky(cond).T
    return {nm: S226.standardize(x[:, k]) for k, nm in enumerate(names[2:])}


def world_data(world, w, rep, n=303):
    names, parents = N9.skeleton(REF40)
    sub = [v for v in names if S226.is_box(v) or v in ("age", "male", "apoe4")]
    par = {v: parents[v] & set(sub) for v in sub}
    rng = np.random.default_rng([232, WORLDS[world], rep])
    x0 = N9.generate(sub, par, n, rng, {})
    cols = {v: x0[:, k] for k, v in enumerate(sub)}
    cols.update(draw_bio(cols["apoe4"], cols["age"], rng, n))
    tau = S226.standardize(cols["tau_meta_temporal"] + cols["tau_entorhinal"])
    g = make_g(tau, S226.standardize(cols["age"]), world, w, rng, n)
    cols.update(scores_from(g, tau, cols["age"], world, w, rng, n))
    return np.column_stack([cols[v] for v in names]), names


def r2_adas(world, w, n=60000):
    data, names = world_data(world, w, 99, n)
    t0 = [names.index(c) for c in S.TIER0]
    return S226.partial_r2(data[:, names.index("tau_meta_temporal")], data[:, names.index("adas13")], data[:, t0])


def calibrate(world):
    """The tau weight w that gives meta-temporal tau PET's target R2 with ADAS-13 given tier 0 (bisection)."""
    if world == "N":
        return 0.0
    lo, hi = 0.0, 0.95
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if r2_adas(world, mid) < TARGET[world] else (lo, mid)
    return (lo + hi) / 2


def variants(data, names, bio):
    """The three graphs: the full one, the composite in place of the scores, ADAS-13 alone."""
    scores = [c for c in names if S.tier_of(c) == 2]
    keep = [k for k, c in enumerate(names) if S.tier_of(c) != 2]
    c, _, _ = S.composite(data[:, [names.index(s) for s in scores]], names=scores)
    return {"full": (data, names, set(scores)),
            "cog": (np.column_stack([data[:, keep], c]), [names[k] for k in keep] + [S.COG], {S.COG}),
            "alone": (np.column_stack([data[:, keep], data[:, names.index("adas13")]]),
                      [names[k] for k in keep] + ["adas13"], {"adas13"})}


def one_run(data, names, bio, targets, idx):
    adj, _, _ = S.run_pc_t(data if idx is None else data[idx], names)
    return S.bio_adjacent(adj, bio, targets)


def check_world(world, w, rep, jobs, resamples):
    from joblib import Parallel, delayed

    data, names = world_data(world, w, rep)
    bio = [c for c in names if c in S225_BIO]
    scores = [c for c in names if S.tier_of(c) == 2]
    corr = np.corrcoef(data.T)
    pairs = S.strong_pairs(data, names, bio, scores)
    tests = S.screen_tests(corr, names, len(data), pairs, bio, scores)
    va = S.verdict_a(tests)
    _, comp_w, comp_share = S.composite(data[:, [names.index(s) for s in scores]], names=scores)
    var = variants(data, names, bio)
    todo = [(v, None) for v in var] + [(v, r) for v in var for r in range(resamples)]
    res = Parallel(n_jobs=jobs, backend="loky")(
        delayed(one_run)(var[v][0], var[v][1], bio, var[v][2],
                         None if r is None else S.draw(len(data), [232, 9, WORLDS[world], rep, S.CODE[v], r]))
        for v, r in todo)
    out = {"world": world, "rep": rep, "w": w, "strong_pairs": len(pairs), "R232a": va,
           "other_tier1_independent": float(np.mean([t["other_tier1"]["independent"] for t in tests])) if tests else None,
           "top_pairs": [[t["biomarker"], t["score"], round(t["r2_tier0"], 3), round(t["other_scores"]["p"], 4),
                          round(t["other_tier1"]["p"], 4)] for t in tests[:6]],
           "composite_share": comp_share,
           "all_others_independent": float(np.mean([t["all_others"]["independent"] for t in tests])) if tests else None,
           "score_r2_on_others": {s: round(1 - 1 / np.linalg.inv(corr[np.ix_(si, si)])[k, k], 3)
                                  for k, s in enumerate(scores) for si in [[names.index(x) for x in scores]]}}
    for v in var:
        full = [x for (vv, r), x in zip(todo, res) if vv == v and r is None][0]
        subs = [x for (vv, r), x in zip(todo, res) if vv == v and r is not None]
        out[v] = {"full": full, "share": float(np.mean([bool(x) for x in subs])),
                  "per_biomarker": {b: float(np.mean([b in x for x in subs])) for b in bio}}
    return out


S225_BIO = ("ptau217", "ab42_40", "nfl", "gfap", "tau_meta_temporal", "tau_entorhinal")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--resamples", type=int, default=40)
    p.add_argument("--reps", type=int, default=2)
    a = p.parse_args(argv)
    t = time.time()
    rep = {"weights": {}, "realized_r2": {}, "rows": []}
    for world in WORLDS:
        w = calibrate(world)
        rep["weights"][world] = w
        rep["realized_r2"][world] = r2_adas(world, w) if world != "N" else r2_adas(world, 0.0)
        print(f"world {world}: tau weight {w:.3f}, meta-temporal tau PET - ADAS-13 R2 given tier 0 "
              f"{rep['realized_r2'][world]:.3f} (target {TARGET[world]:.2f})", flush=True)
    for world in WORLDS:
        for r in range(a.reps):
            row = check_world(world, rep["weights"][world], r, a.jobs, a.resamples)
            rep["rows"].append(row)
            print(f"{world} rep {r}: strong pairs {row['strong_pairs']}; R232a {row['R232a']['reading']} "
                  f"(share {row['R232a']['share']}); other tier-1 independent {row['other_tier1_independent']}; "
                  f"composite share {row['composite_share']:.2f}", flush=True)
            for v in ("full", "cog", "alone"):
                print(f"   {v}: full sample {row[v]['full']}; subsamples {row[v]['share']:.2f}; "
                      + ", ".join(f"{b} {f:.2f}" for b, f in row[v]["per_biomarker"].items() if f > 0), flush=True)
            print(f"   top pairs [biomarker, score, R2, p given other scores, p given other tier 1]: {row['top_pairs']}",
                  flush=True)
    rep["seconds"] = round(time.time() - t)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(f"done in {rep['seconds']} s")


if __name__ == "__main__":
    main()
