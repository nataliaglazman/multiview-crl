"""Stage 263's noise check on simulated stand-ins (no ADNI data), run before any ADNI result (plan in NOTES.md).

The clinical stand-in, 303 subjects, is stage 232's world F (noise232): age, sex and APOE4; the six biomarkers drawn
given APOE4 and age from the correlation matrix stage 229 measured; the ten scores from one factor G caused by tau PET
(stage 232's calibrated weight) and age; the composite and the merged tau PET node as the job builds them.

The image blocks, 20 columns per arm and seed:
- the atrophy direction: a disease part a z(G) + b z(NfL), common to both arms, plus each arm's own rest;
- head size (correlation .55 with sex) and an age direction (.50 with age), common to both arms;
- 17 more anatomy columns, each arm's own;
- reading noise of variance .10 on every column, each arm's and seed's own (an arm's seeds share all else).
a and b are set on 60,000 subjects so that the code block reads the composite at partial R2 .28 and NfL at .10 given
tier 0 (stage 232's 32 boxes, adjusted).

Worlds: N, neither block carries the disease part (false links); E, both carry it at the same strength (the null for
rule R263); A, the code carries it and the twin at a third of its R2 (power). Per replicate, both arms in seeds 42, 1 and
2 on the full sample and the job's own 100 subsamples (score232.draw(303, [232, s, 0, r])), through score263's graph
code: f per node, R263's deltas and word. The rules' change: if E reads "training adds links" in more than 5% of
replicates, the 1.0 line rises to the 95th percentile of E's smallest delta over the seeds, rounded up to .25.

    python noise263.py OUT.json [--jobs 4] [--reps E=100,A=40,N=40] [--resamples 100]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage232"), str(HERE.parent / "stage229"), str(HERE.parent / "stage226"),
                str(HERE.parent / "stage225")]
import noise232 as N2  # noqa: E402
import score232 as S  # noqa: E402
import score263 as G  # noqa: E402

N_SUB = 303
W_F = json.loads((HERE.parent / "stage232" / "noise232.json").read_text())["weights"]["F"]
READ_NOISE = 0.10
HEAD_R, AGE_R = 0.55, 0.50
TARGET = {"cognition": 0.28, "nfl": 0.10}
CAL_N = 60000
WORLDS = {"E": 2, "A": 3, "N": 1}
ARM_CODE = {"E512": 1, "U512": 2}
STRENGTH = {"N": {"E512": 0.0, "U512": 0.0}, "E": {"E512": 1.0, "U512": 1.0},
            "A": {"E512": 1.0, "U512": 1 / math.sqrt(3)}}
CLIN = ("age", "male", "apoe4", "ptau217", "ab42_40", "nfl", "gfap", "tau_pet")  # the job's order (A1's, merged)
OTHERS = list(CLIN) + ["cognition"]
NAMES = [G.IMAGE] + OTHERS
GROUPS = [list(range(G.K))] + [[G.K + i] for i in range(len(OTHERS))]


def parts(key, n):
    """The clinical columns (CLIN's order, then the composite), z(G), z(NfL), head size and the age direction."""
    rng = np.random.default_rng([263] + list(key))
    age = rng.standard_normal(n)
    male = (rng.random(n) < 0.45).astype(float)
    apoe4 = rng.choice([0.0, 1.0, 2.0], n, p=[0.52, 0.37, 0.11])
    bio = N2.draw_bio(apoe4, age, rng, n)
    tau = G.standardize(G.standardize(bio["tau_meta_temporal"]) + G.standardize(bio["tau_entorhinal"]))
    g = N2.make_g(tau, G.standardize(age), "F", W_F, rng, n)
    sc = N2.scores_from(g, tau, age, "F", W_F, rng, n)
    comp, _, _ = S.composite(np.column_stack([sc[s] for s in N2.SCORES]), names=list(N2.SCORES))
    cols = {"age": age, "male": male, "apoe4": apoe4, "tau_pet": tau, **bio}
    clin = np.column_stack([cols[c] for c in CLIN] + [comp])
    head = HEAD_R * G.standardize(male) + math.sqrt(1 - HEAD_R ** 2) * rng.standard_normal(n)
    agedir = AGE_R * G.standardize(age) + math.sqrt(1 - AGE_R ** 2) * rng.standard_normal(n)
    return clin, G.standardize(g), G.standardize(bio["nfl"]), head, agedir


def block(key, arm, seed, strength, zg, znfl, head, agedir, a, b, v):
    """One arm's block in one seed: (n, 20)."""
    n = len(zg)
    own = np.random.default_rng([263] + list(key) + [ARM_CODE[arm]]).standard_normal((n, G.K - 2))
    d = (strength * (a * zg + b * znfl) + math.sqrt(v + 1 - strength ** 2 * v) * own[:, 0]) / math.sqrt(v + 1)
    cols = np.column_stack([d, head, agedir, own[:, 1:]])
    noise = np.random.default_rng([263] + list(key) + [ARM_CODE[arm], seed]).standard_normal(cols.shape)
    return cols + math.sqrt(READ_NOISE) * noise


def block_r2(clin, blk, nodes=G.DISEASE):
    t0 = clin[:, :3]
    return {d: G.partial_r2(clin[:, OTHERS.index(d)], blk, t0) for d in nodes}


def calibrate():
    """a and b (G's and NfL's weights) giving the code block's targets on CAL_N subjects; v = var(a z(G) + b z(NfL))."""
    from scipy.optimize import least_squares

    clin, zg, znfl, head, agedir = parts((0, 0), CAL_N)

    def r2(p):
        v = float(np.var(p[0] * zg + p[1] * znfl))
        blk = block((0, 0), "E512", 42, 1.0, zg, znfl, head, agedir, p[0], p[1], v)
        return {d: x["r2"] for d, x in block_r2(clin, blk).items()}, v

    sol = least_squares(lambda p: [r2(p)[0][d] - t for d, t in TARGET.items()], x0=[0.8, 0.3],
                        bounds=([0.0, 0.0], [10.0, 10.0]), xtol=1e-10, ftol=1e-10)
    got, v = r2(sol.x)
    return float(sol.x[0]), float(sol.x[1]), v, got


def task(world, rep, arm, seed, a, b, v, resamples):
    key = (WORLDS[world], rep)
    clin, zg, znfl, head, agedir = parts(key, N_SUB)
    blk = block(key, arm, seed, STRENGTH[world][arm], zg, znfl, head, agedir, a, b, v)
    x = np.column_stack([blk, clin])
    draws = [None] + [S.draw(N_SUB, [S.SEED, int(seed), 0, r]) for r in range(resamples)]
    got = [G.image_graph(x, GROUPS, NAMES, None, idx) for idx in draws]
    sm = G.summarize(got[0], got[1:], OTHERS)
    return {"f": sm["f"], "full": sm["full_neighbours"],
            "r2_adjusted": {d: r["adjusted"] for d, r in block_r2(clin, blk).items()}}


def replicate_row(world, rep, res):
    """One replicate's arms and seeds: f per node, deltas, R263's word."""
    f = {arm: {str(s): res[(world, rep, arm, s)]["f"] for s in G.SEEDS} for arm in G.ARMS}
    deltas = [round(sum(f["E512"][str(s)][d] - f["U512"][str(s)][d] for d in G.DISEASE), 6) for s in G.SEEDS]
    return {"world": world, "rep": rep, "deltas": deltas, "verdict": G.verdict(deltas), "f": f,
            "full": {arm: {str(s): res[(world, rep, arm, s)]["full"] for s in G.SEEDS} for arm in G.ARMS},
            "r2_adjusted": {arm: {str(s): res[(world, rep, arm, s)]["r2_adjusted"] for s in G.SEEDS}
                            for arm in G.ARMS}}


def words_at(rows, line):
    out = {}
    for r in rows:
        w = ("training adds links" if all(d >= line for d in r["deltas"])
             else "training adds none" if sum(d < G.NONE for d in r["deltas"]) >= 2 else "unresolved")
        out[w] = out.get(w, 0) + 1
    return {w: c / len(rows) for w, c in sorted(out.items())}


def summarize_world(rows):
    mins = np.array([min(r["deltas"]) for r in rows])
    alld = np.array([d for r in rows for d in r["deltas"]])
    return {"replicates": len(rows), "words": words_at(rows, G.ADDS),
            "smallest_delta": {"mean": float(mins.mean()), "q05": float(np.quantile(mins, 0.05)),
                               "q50": float(np.quantile(mins, 0.5)), "q95": float(np.quantile(mins, 0.95))},
            "delta": {"mean": float(alld.mean()), "sd": float(alld.std()), "q05": float(np.quantile(alld, 0.05)),
                      "q95": float(np.quantile(alld, 0.95))},
            "f_mean": {arm: {d: float(np.mean([r["f"][arm][str(s)][d] for r in rows for s in G.SEEDS])) for d in OTHERS}
                       for arm in G.ARMS},
            "full_adjacent": {arm: {d: float(np.mean([d in r["full"][arm][str(s)] for r in rows for s in G.SEEDS]))
                                    for d in OTHERS} for arm in G.ARMS},
            "r2_adjusted_mean": {arm: {d: float(np.mean([r["r2_adjusted"][arm][str(s)][d] for r in rows
                                                         for s in G.SEEDS])) for d in G.DISEASE} for arm in G.ARMS}}


def main(argv=None):
    from joblib import Parallel, delayed

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--reps", default="E=100,A=40,N=40")
    p.add_argument("--resamples", type=int, default=G.RESAMPLES)
    p.add_argument("--batch", type=int, default=10, help="replicates per saved batch")
    a = p.parse_args(argv)
    reps = {k: int(v) for k, v in (x.split("=") for x in a.reps.split(","))}
    t = time.time()
    wa, wb, v, got = calibrate()
    rep = {"stage": 263, "part": "noise", "n": N_SUB, "resamples": a.resamples, "k": G.K, "tau_weight_F": W_F,
           "read_noise": READ_NOISE, "head_r": HEAD_R, "age_r": AGE_R, "target": TARGET,
           "calibration": {"a_cognition_factor": wa, "b_nfl": wb, "disease_part_variance": v, "n": CAL_N,
                           "code_block_r2": got}, "rows": []}
    print(f"calibrated on {CAL_N}: a {wa:.3f}, b {wb:.3f}; code block partial R2 given tier 0: "
          + ", ".join(f"{d} {x:.3f}" for d, x in got.items()) + f" ({time.time() - t:.0f} s)", flush=True)
    out = Path(a.out)
    for world, nrep in reps.items():
        for start in range(0, nrep, a.batch):
            todo = [(world, r, arm, s) for r in range(start, min(start + a.batch, nrep)) for arm in G.ARMS
                    for s in G.SEEDS]
            res = Parallel(n_jobs=a.jobs, backend="loky")(delayed(task)(*k, wa, wb, v, a.resamples) for k in todo)
            res = dict(zip(todo, res))
            rows = [replicate_row(world, r, res) for r in range(start, min(start + a.batch, nrep))]
            rep["rows"].extend(rows)
            out.write_text(json.dumps(rep) + "\n")
            print(f"{world} replicates {start}-{start + len(rows) - 1}: "
                  + "; ".join(f"{r['verdict']} ({'/'.join(f'{d:+.2f}' for d in r['deltas'])})" for r in rows)
                  + f" ({time.time() - t:.0f} s)", flush=True)
    rep["worlds"] = {w: summarize_world([r for r in rep["rows"] if r["world"] == w]) for w in reps}
    if "E" in rep["worlds"]:
        e = rep["worlds"]["E"]
        rate = e["words"].get("training adds links", 0.0)
        line = G.ADDS
        if rate > 0.05:
            line = max(G.ADDS, math.ceil(e["smallest_delta"]["q95"] / 0.25 - 1e-9) * 0.25)
        rep["change"] = {"E_adds_rate": rate, "changed": line != G.ADDS, "adds_line": line,
                         "words_at_line": {w: words_at([r for r in rep["rows"] if r["world"] == w], line)
                                           for w in reps}}
    rep["seconds"] = round(time.time() - t)
    out.write_text(json.dumps(rep) + "\n")
    for w, s in rep["worlds"].items():
        print(f"== world {w} ({s['replicates']} replicates): words {s['words']}; smallest delta over seeds mean "
              f"{s['smallest_delta']['mean']:+.2f} (5-95%: {s['smallest_delta']['q05']:+.2f} to "
              f"{s['smallest_delta']['q95']:+.2f}); per-seed delta sd {s['delta']['sd']:.2f}")
        for arm in G.ARMS:
            print(f"   {arm}: f " + ", ".join(f"{d} {x:.2f}" for d, x in s["f_mean"][arm].items())
                  + "; adjusted partial R2 at n 303: "
                  + ", ".join(f"{d} {x:.3f}" for d, x in s["r2_adjusted_mean"][arm].items()))
    if "change" in rep:
        c = rep["change"]
        print(f"== change rule: E reads 'training adds links' in {c['E_adds_rate']:.1%} of replicates; adds line "
              f"{c['adds_line']} ({'changed' if c['changed'] else 'unchanged'}); words at that line: {c['words_at_line']}")
    print(f"done in {rep['seconds']} s")


if __name__ == "__main__":
    main()
