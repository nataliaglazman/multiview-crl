"""Stage 259, described checks (written 20 Dec, AFTER rule R259 was read; nothing here decides anything).

    python causal/stage259/describe.py > causal/stage259/describe.txt

Stage 250's described checks (causal/stage250/describe.py) on this stage's codes, as its rules ask:
1. What each code keeps: stage 96's kernel readout again (same folds, same grid), kept per own part, at 20,000 steps
   (stage 250's codes), at 120,000 and at 200,000 steps. The last direction must repeat a.json.
2. The trainer's own evaluations (linear readouts on the test subjects) at every block end: mean of the ten seeds, of
   the codes complete at 200,000 steps and of the others.
3. Chance: the count at 200,000 steps against the reference's and against a reliable width.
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
P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100"
VIEWS = (("T1", "emb_view1", "t1"), ("FLAIR", "emb_view2", "flair"))
KEPT_ENDS = (20, 120, 200)
ALL_ENDS = range(20, 201, 20)
LAST = 200


def run(end, seed):
    return f"{P}_s{seed}" if end == 20 else f"{P}_to{end:03d}k_s{seed}"


def key(end, seed):
    return f"at{end:03d}k_s{seed}"


def kept(a_json):
    print("== 1. What each code keeps: kernel readout of the seven own parts, R2 per own part (T1 / FLAIR),")
    print("   then the directions below .40 of the own-parts spectrum in each view")
    names = None
    rows = {}
    for end in KEPT_ENDS:
        for seed in SEEDS:
            d = np.load(D / "causal" / f"{run(end, seed)}.npz", allow_pickle=True)
            names = names or json.loads(str(d["meta"]))["content_factor_names"]
            own = O.standardized(np.asarray(d["z_own"], np.float64))
            row, below = {}, []
            for view, name, _ in VIEWS:
                code = O.standardized(np.asarray(d[name], np.float64))
                predicted = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3), code, own, cv=O.FOLDS)
                spec = spectrum(own, predicted)
                stored = a_json[key(end, seed)][view]["kernel"][0]
                assert abs(spec[-1] - stored) < 1e-6, (end, seed, view, spec[-1], stored)
                row[view] = 1 - ((own - predicted) ** 2).mean(0) / own.var(0)
                below.append(int((spec < HOLD).sum()))
            complete = a_json[key(end, seed)]["holds_kernel"]
            rows[end, seed] = (complete, row, below)
            cells = " ".join(f"{n[:5]} {row['T1'][i]:.2f}/{row['FLAIR'][i]:.2f}" for i, n in enumerate(names))
            print(f"   {end:3d}k s{seed:<2d} {'complete' if complete else '   -    '} {cells} | below .40: {below[0]}/{below[1]}")
        print()
    print("   the last direction of every spectrum repeats a.json within 1e-6")
    for end in KEPT_ENDS:
        for flag, label in ((True, "complete"), (False, "not complete")):
            some = [v for (e, _), v in rows.items() if e == end and v[0] == flag]
            if not some:
                continue
            mean = np.mean([[r[1]["T1"], r[1]["FLAIR"]] for r in some], axis=(0, 1))
            lowest = [names[int(np.argmin((r[1]["T1"] + r[1]["FLAIR"]) / 2))] for r in some]
            print(f"   {end:3d}k {label:12s} n={len(some)} mean R2 " + " ".join(f"{n[:5]} {m:.2f}" for n, m in zip(names, mean))
                  + (f" | weakest own part: {', '.join(lowest)}" if not flag else ""))
    print("   the same seeds through training: the codes complete at 200,000 steps, then the others")
    at_end = {seed: rows[LAST, seed][0] for seed in SEEDS}
    for flag, label in ((True, "complete at 200k"), (False, "not complete at 200k")):
        for end in KEPT_ENDS:
            some = [rows[end, seed] for seed in SEEDS if at_end[seed] == flag]
            mean = np.mean([[r[1]["T1"], r[1]["FLAIR"]] for r in some], axis=(0, 1))
            print(f"   {label:20s} n={len(some)} at {end:3d}k: " + " ".join(f"{n[:5]} {m:.2f}" for n, m in zip(names, mean)))
    print()


def curves(a_json):
    print("== 2. The trainer's own evaluations at each block end (linear readouts from the 8-unit code, test subjects,")
    print("   mean of T1 and FLAIR). gap: burden read from the pooled features that feed the code. r: the two views' codes.")
    last = {}
    for end in ALL_ENDS:
        for seed in SEEDS:
            history = json.loads((D / "runs" / run(end, seed) / "report.json").read_text())["history"]
            assert history[-1]["step"] == 20000, (end, seed, history[-1]["step"])
            last[end, seed] = history[-1]["test"]
    keys = ["code_volume_r2", "code_brain", "code_ventricle", "code_thickness", "code_temporal", "code_lr", "code_sulcal",
            "gap_volume_r2"]
    labels = ["burden", "brain", "ventricle", "thickness", "temporal", "lr", "sulcal", "gap"]
    complete = [seed for seed in SEEDS if a_json[key(LAST, seed)]["holds_kernel"]]
    others = [seed for seed in SEEDS if seed not in complete]
    for label, seeds in (("all ten seeds", list(SEEDS)), (f"complete at 200k {complete}", complete),
                         (f"not complete at 200k {others}", others)):
        print(f"   {label}")
        print("      steps   " + " ".join(f"{name:>9s}" for name in labels) + "         r")
        for end in ALL_ENDS:
            cells = [np.mean([last[end, s][v][k] for s in seeds for v in ("t1", "flair")]) for k in keys]
            r = np.mean([last[end, s]["cross_view_code_r"] for s in seeds])
            print(f"      {end:3d}k    " + " ".join(f"{x:9.3f}" for x in cells) + f" {r:9.3f}")
    print()


def chance(a_json):
    print("== 3. Chance (n2k: the reference, 2,000 subjects at 20,000 steps; the same seeds)")
    for name, flag in (("complete", "holds_kernel"), ("holds", "holds_linear")):
        new = [bool(a_json[key(LAST, s)][flag]) for s in SEEDS]
        old = [bool(a_json[f"n2k_s{s}"][flag]) for s in SEEDS]
        k, k0 = sum(new), sum(old)
        gained = [s for s, a, b in zip(SEEDS, new, old) if a and not b]
        lost = [s for s, a, b in zip(SEEDS, new, old) if b and not a]
        fisher = stats.fisher_exact([[k, 10 - k], [k0, 10 - k0]])[1]
        paired = stats.binomtest(len(gained), len(gained) + len(lost), 0.5).pvalue if gained or lost else float("nan")
        low, high = stats.binomtest(k, 10).proportion_ci(0.95, method="exact")
        print(f"   {name}: {k} of 10 at 200,000 steps on 20,000 subjects, {k0} of 10 in the reference;"
              f" against the reference gained {gained}, lost {lost}")
        print(f"      the two counts against each other: Fisher two-sided p = {fisher:.2f}; paired sign test p = {paired:.2f}")
        print(f"      exact 95% interval for the rate at 200,000 steps: {low:.2f} to {high:.2f}")
        print("      chance of this many or fewer if the true rate were .9: "
              f"{stats.binom.cdf(k, 10, 0.9):.4f}; .8: {stats.binom.cdf(k, 10, 0.8):.3f}; .7: {stats.binom.cdf(k, 10, 0.7):.3f}")


def main():
    a_json = json.loads((S / "a.json").read_text())
    kept(a_json)
    curves(a_json)
    chance(a_json)


if __name__ == "__main__":
    main()
