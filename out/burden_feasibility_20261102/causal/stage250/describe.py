"""Stage 250, described checks (written 18 Dec, AFTER rule R was read; nothing here decides anything).

    python causal/stage250/describe.py > causal/stage250/describe.txt

1. Every new run's recorded settings equal its reference run's, except the bank and the output folder.
2. What each code is missing: stage 96's kernel readout again (same folds, same grid), kept per own part and per
   direction, where a.json keeps only the last direction. The last direction must repeat a.json.
3. Was the new arm trained too little? The trainer's own evaluations every 2,000 steps, both arms, and when each
   seed's code first reads burden.
4. Chance: the counts against each other and against a reliable width.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, cross_val_predict

S = Path(__file__).resolve().parent
D = S.parents[1]
sys.path.insert(0, str(D))
sys.path.insert(0, str(D / "causal" / "stage96"))
import own_directions as O  # noqa: E402
from nonlinear_complete import GRID, HOLD, spectrum  # noqa: E402

SEEDS = range(6, 16)
STEM = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos{}_abl_codebatch_predict1_c8_20k_a100_s{}"
ARMS = {"n20k": "_n20k", "n2k": ""}
VIEWS = (("T1", "emb_view1", "t1"), ("FLAIR", "emb_view2", "flair"))


def run(arm, seed):
    return STEM.format(ARMS[arm], seed)


def settings():
    print("== 1. Recorded settings, new run against its reference run (same seed)")
    different = set()
    for seed in SEEDS:
        new, old = (json.loads((D / "runs" / run(arm, seed) / "report.json").read_text())["args"] for arm in ARMS)
        different |= {k for k in set(new) | set(old) if new.get(k) != old.get(k)}
        assert new["seed"] == str(seed) and new["steps"] == "20000" and new["content_units"] == "8", new
    print(f"   settings that differ in any of the ten pairs: {sorted(different)}")
    print("   (expected: bank and out only)\n")


def missing(a_json):
    print("== 2. What each code keeps: kernel readout of the seven own parts, R2 per own part (T1 / FLAIR),")
    print("   then the directions below .40 of the own-parts spectrum in each view")
    names = None
    kept = {}
    for arm in ARMS:
        for seed in SEEDS:
            d = np.load(D / "causal" / f"{run(arm, seed)}.npz", allow_pickle=True)
            names = names or json.loads(str(d["meta"]))["content_factor_names"]
            own = O.standardized(np.asarray(d["z_own"], np.float64))
            row, below = {}, []
            for view, key, _ in VIEWS:
                code = O.standardized(np.asarray(d[key], np.float64))
                predicted = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3), code, own, cv=O.FOLDS)
                spec = spectrum(own, predicted)
                stored = a_json[f"{arm}_s{seed}"][view]["kernel"][0]
                assert abs(spec[-1] - stored) < 1e-6, (arm, seed, view, spec[-1], stored)
                row[view] = 1 - ((own - predicted) ** 2).mean(0) / own.var(0)
                below.append(int((spec < HOLD).sum()))
            complete = a_json[f"{arm}_s{seed}"]["holds_kernel"]
            kept[arm, seed] = (complete, row, below)
            cells = " ".join(f"{n[:5]} {row['T1'][i]:.2f}/{row['FLAIR'][i]:.2f}" for i, n in enumerate(names))
            print(f"   {arm:4s} s{seed:<2d} {'complete' if complete else '   -    '} {cells} | below .40: {below[0]}/{below[1]}")
        print()
    for arm in ARMS:
        for flag, label in ((True, "complete"), (False, "not complete")):
            rows = [v for (a, _), v in kept.items() if a == arm and v[0] == flag]
            if not rows:
                continue
            mean = np.mean([[r[1]["T1"], r[1]["FLAIR"]] for r in rows], axis=(0, 1))
            lowest = [names[int(np.argmin((r[1]["T1"] + r[1]["FLAIR"]) / 2))] for r in rows]
            print(f"   {arm:4s} {label:12s} n={len(rows)} mean R2 " + " ".join(f"{n[:5]} {m:.2f}" for n, m in zip(names, mean))
                  + (f" | weakest own part: {', '.join(lowest)}" if not flag else ""))
    print()


def curves(a_json):
    print("== 3. The trainer's own evaluations (test subjects), mean of ten seeds, n20k | n2k")
    print("   loss: training batches (not comparable: 20,000 subjects give closer neighbours and no pair seen 320 times)")
    hist = {arm: [json.loads((D / "runs" / run(arm, s) / "report.json").read_text())["history"] for s in SEEDS] for arm in ARMS}
    keys = [k for k in hist["n20k"][0][-1]["test"]["t1"] if k.startswith("code_")]
    print("   step   loss           " + "  ".join(f"{k[5:12]:>13s}" for k in keys))
    for i, entry in enumerate(hist["n20k"][0]):
        cells = []
        for k in keys:
            pair = [np.mean([h[i]["test"][v][k] for h in hist[arm] for v in ("t1", "flair") if k in h[i]["test"][v]]) for arm in ARMS]
            cells.append(f"{pair[0]:6.3f}|{pair[1]:6.3f}")
        loss = [np.mean([h[i]["loss"].get("global", np.nan) for h in hist[arm]]) if i else float("nan") for arm in ARMS]
        print(f"   {entry['step']:5d}  {loss[0]:6.3f}|{loss[1]:6.3f}  " + "  ".join(cells))
    print("   last two evaluations, change from step 18,000 to 20,000 (mean over seeds, views and the measures above):")
    for arm in ARMS:
        delta = np.mean([h[-1]["test"][v][k] - h[-2]["test"][v][k] for h in hist[arm] for v in ("t1", "flair") for k in keys
                         if k in h[-1]["test"][v]])
        print(f"      {arm}: {delta:+.4f}")
    print("   burden read from the code (code_volume_r2, mean of the two views) at each evaluation; * = complete at the end;")
    print("   last column: the first evaluation at .75 or more")
    print("            step " + " ".join(f"{e['step']:>5d}" for e in hist["n20k"][0]))
    for arm in ARMS:
        for seed, h in zip(SEEDS, hist[arm]):
            values = [np.mean([e["test"][v]["code_volume_r2"] for v in ("t1", "flair")]) for e in h]
            first = next((e["step"] for e, x in zip(h, values) if x >= 0.75), None)
            print(f"   {arm:4s} s{seed:<2d} {'*' if a_json[f'{arm}_s{seed}']['holds_kernel'] else ' '}    "
                  + " ".join(f"{x:5.2f}" for x in values) + f"   {first if first is not None else 'never'}")
    print("   neighbourhood spread (anatomy / lesion position / burden), mean of ten seeds")
    for arm in ARMS:
        for i in (1, 5, 10):
            spread = [np.mean([h[i]["spread"][k] for h in hist[arm]]) for k in ("anatomy", "lesion_position", "burden")]
            print(f"      {arm:4s} step {hist[arm][0][i]['step']:5d}: " + " / ".join(f"{x:.3f}" for x in spread))
    print()


def chance(a_json, linear):
    print("== 4. Chance")
    for name, flags in (("complete", {k: v["holds_kernel"] for k, v in a_json.items()}),
                        ("holds", {k: v["holds"] for k, v in linear.items()})):
        new = [flags[f"n20k_s{s}"] for s in SEEDS]
        old = [flags[f"n2k_s{s}"] for s in SEEDS]
        k, k0 = sum(new), sum(old)
        gained = sum(a and not b for a, b in zip(new, old))
        lost = sum(b and not a for a, b in zip(new, old))
        fisher = stats.fisher_exact([[k, 10 - k], [k0, 10 - k0]])[1]
        paired = stats.binomtest(gained, gained + lost, 0.5).pvalue if gained + lost else float("nan")
        low, high = stats.binomtest(k, 10).proportion_ci(0.95, method="exact")
        print(f"   {name}: {k} of 10 on 20,000 subjects, {k0} of 10 on 2,000; gained {gained}, lost {lost}, same {10 - gained - lost}")
        print(f"      the two counts against each other: Fisher two-sided p = {fisher:.2f}; paired sign test p = {paired:.2f}")
        print(f"      exact 95% interval for the rate on 20,000 subjects: {low:.2f} to {high:.2f}")
        print("      chance of this many or fewer if the true rate were .9: "
              f"{stats.binom.cdf(k, 10, 0.9):.5f}; .8: {stats.binom.cdf(k, 10, 0.8):.4f}; .7: {stats.binom.cdf(k, 10, 0.7):.3f}")


def main():
    a_json = json.loads((S / "a.json").read_text())
    linear = json.loads((S / "detect.json").read_text())["rows"]
    settings()
    missing(a_json)
    curves(a_json)
    chance(a_json, linear)


if __name__ == "__main__":
    main()
