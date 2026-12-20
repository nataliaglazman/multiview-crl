"""Stage 277, described checks (rules in causal/stage277/NOTES.md, written before the runs; nothing here decides).

    python causal/stage277/describe277.py > causal/stage277/describe.txt

1. What each code keeps: stage 96's kernel readout again (same folds, same grid), kept per own part (stage 250's
   describe.py item 2), E8 with R8 and E10 with R10. The last direction must repeat a8.json / a10.json.
2. Finding the other view: stage 250's top1 (imported unchanged) among the first 1,000 training subjects and among the
   1,000 test subjects; E's codes from causal/stage277/pool/, the recipe's from causal/pool/.
3. The trainer's own evaluations every 2,000 steps (test subjects; mean over seeds and views), and burden read from
   the code by each run.
4. Each E run's training InfoNCE at steps 50 and 20,000 and its wall time.
5. Chance: each count against its reference's (Fisher, two-sided) and its exact 95% interval.
"""

import importlib.util
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, cross_val_predict

S = Path(__file__).resolve().parent
D = S.parents[1]
sys.path.insert(0, str(D))
sys.path.insert(0, str(D / "causal" / "stage96"))
sys.path.insert(0, str(S))
import own_directions as O  # noqa: E402
import summary277 as R  # noqa: E402
from nonlinear_complete import GRID, HOLD, spectrum  # noqa: E402

RECIPE = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c{}_20k_a100_s{}"
VIEWS = (("T1", "emb_view1"), ("FLAIR", "emb_view2"))
GROUPS = (("e8", 8, R.E8_SEEDS, "r8", R.R8_SEEDS), ("e10", 10, R.E10_SEEDS, "r10", R.R10_SEEDS))


def stage250_top1():
    spec = importlib.util.spec_from_file_location("summary250", D / "causal" / "stage250" / "summary.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.top1


def run_of(label):
    prefix, seed = label.rsplit("_s", 1)
    units = int(prefix[1:])
    return R.run_name(units, int(seed)) if prefix.startswith("e") else RECIPE.format(units, int(seed))


def labels(prefix, seeds):
    return [f"{prefix}_s{s}" for s in seeds]


def keeps(a):
    print("== 1. What each code keeps: kernel readout of the seven own parts, R2 per own part (T1 / FLAIR), then the")
    print("   number of own-parts directions below .40 in each view")
    kept, names = {}, None
    for prefix, _, seeds, ref, ref_seeds in GROUPS:
        for label in labels(prefix, seeds) + labels(ref, ref_seeds):
            if label not in a:
                print(f"   {label:8s} not scored")
                continue
            d = np.load(D / "causal" / f"{run_of(label)}.npz", allow_pickle=True)
            names = names or json.loads(str(d["meta"]))["content_factor_names"]
            own = O.standardized(np.asarray(d["z_own"], np.float64))
            row, below = {}, []
            for view, key in VIEWS:
                code = O.standardized(np.asarray(d[key], np.float64))
                predicted = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3), code, own, cv=O.FOLDS)
                spec = spectrum(own, predicted)
                stored = a[label][view]["kernel"][0]
                assert abs(spec[-1] - stored) < 1e-6, (label, view, spec[-1], stored)
                row[view] = 1 - ((own - predicted) ** 2).mean(0) / own.var(0)
                below.append(int((spec < HOLD).sum()))
            complete = a[label]["holds_kernel"]
            kept[label] = (complete, row)
            cells = " ".join(f"{n[:5]} {row['T1'][i]:.2f}/{row['FLAIR'][i]:.2f}" for i, n in enumerate(names))
            print(f"   {label:8s} {'complete' if complete else '   -    '} {cells} | below .40: {below[0]}/{below[1]}")
        print()
    for prefix in ("e8", "r8", "e10", "r10"):
        for flag, title in ((True, "complete"), (False, "not complete")):
            rows = [v for k, v in kept.items() if k.split("_s")[0] == prefix and v[0] == flag]
            if not rows:
                continue
            mean = np.mean([[r[1]["T1"], r[1]["FLAIR"]] for r in rows], axis=(0, 1))
            weakest = [names[int(np.argmin((r[1]["T1"] + r[1]["FLAIR"]) / 2))] for r in rows]
            print(f"   {prefix:4s} {title:12s} n={len(rows):2d} mean R2 "
                  + " ".join(f"{n[:5]} {m:.2f}" for n, m in zip(names, mean))
                  + (f" | weakest own part: {', '.join(weakest)}" if not flag else ""))
    print()


def other_view():
    top1 = stage250_top1()
    print("== 2. Finding the other view (stage 250's top1: cosine among 1,000, each view standardized over them; mean of")
    print("   both directions): first 1,000 training subjects, the 1,000 test subjects, and training minus test")
    for prefix, _, seeds, ref, ref_seeds in GROUPS:
        for group, group_seeds, folder in ((prefix, seeds, S / "pool"), (ref, ref_seeds, D / "causal" / "pool")):
            gaps = []
            for label in labels(group, group_seeds):
                path = folder / f"{run_of(label)}.npz"
                if not path.exists():
                    print(f"   {label:8s} no export")
                    continue
                d = np.load(path)
                train, test = top1(d["code_train"]), top1(d["code_test"])
                gaps.append((train, test))
                print(f"   {label:8s} train {train:.3f} test {test:.3f} gap {train - test:+.3f}")
            if gaps:
                g = np.asarray(gaps)
                print(f"   {group:8s} mean train {g[:, 0].mean():.3f} test {g[:, 1].mean():.3f} gap "
                      f"{(g[:, 0] - g[:, 1]).mean():+.3f}\n")


def curves(a):
    print("== 3. The trainer's own evaluations (test subjects), mean of the seeds and both views: E | recipe")
    for prefix, units, seeds, ref, ref_seeds in GROUPS:
        hist = {}
        for group, group_seeds in ((prefix, seeds), (ref, ref_seeds)):
            hist[group] = []
            for label in labels(group, group_seeds):
                report = D / "runs" / run_of(label) / "report.json"
                if report.exists():
                    hist[group].append(json.loads(report.read_text())["history"])
        if not hist[prefix] or not hist[ref]:
            print(f"   {prefix}: no histories")
            continue
        keys = [k for k in hist[prefix][0][-1]["test"]["t1"] if k.startswith("code_")]
        print(f"   {units} units ({len(hist[prefix])} E runs, {len(hist[ref])} recipe runs)")
        print("   step  " + "  ".join(f"{k[5:12]:>13s}" for k in keys))
        steps = [e["step"] for e in hist[prefix][0]]
        for i, step in enumerate(steps):
            cells = []
            for k in keys:
                pair = [np.mean([h[i]["test"][v][k] for h in hist[g] if i < len(h) for v in ("t1", "flair")
                                 if k in h[i]["test"][v]]) for g in (prefix, ref)]
                cells.append(f"{pair[0]:6.3f}|{pair[1]:6.3f}")
            print(f"   {step:5d} " + "  ".join(cells))
        print("   burden read from the code (code_volume_r2, mean of the views) at each evaluation; * = complete")
        for group, group_seeds in ((prefix, seeds), (ref, ref_seeds)):
            for label in labels(group, group_seeds):
                report = D / "runs" / run_of(label) / "report.json"
                if not report.exists() or label not in a:
                    continue
                h = json.loads(report.read_text())["history"]
                values = [np.mean([e["test"][v]["code_volume_r2"] for v in ("t1", "flair")]) for e in h]
                first = next((e["step"] for e, x in zip(h, values) if x >= 0.75), None)
                print(f"   {label:8s} {'*' if a[label]['holds_kernel'] else ' '} " + " ".join(f"{x:5.2f}" for x in values)
                      + f"   first >= .75: {first if first is not None else 'never'}")
        print()


def runs():
    print("== 4. Each E run: training InfoNCE at steps 50 and 20,000 (the log's 50-step lines) and wall time")
    for prefix, units, seeds, _, _ in GROUPS:
        for s in seeds:
            log = D / "logs" / f"{R.run_name(units, s)}.log"
            if not log.exists():
                print(f"   {prefix}_s{s}: no log")
                continue
            text = log.read_text()
            _, learned, first, last = R.log_gates(text)
            start = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", text)
            hours = ((log.stat().st_mtime - datetime.strptime(start[1], "%Y-%m-%d %H:%M:%S").timestamp()) / 3600
                     if start else float("nan"))
            print(f"   {prefix}_s{s}: InfoNCE {first} -> {last} ({'learned' if learned else 'NOT halved'}), "
                  f"{hours:.2f} h")
    print()


def chance(a):
    print("== 5. Chance: each count against its reference's (Fisher two-sided), exact 95% interval for E's rate")
    for prefix, _, seeds, ref, ref_seeds in GROUPS:
        for kind in ("kernel", "linear"):
            e = [a[x][f"holds_{kind}"] for x in labels(prefix, seeds) if x in a]
            r = [a[x][f"holds_{kind}"] for x in labels(ref, ref_seeds) if x in a]
            if not e or not r:
                continue
            k, n, k0, n0 = sum(e), len(e), sum(r), len(r)
            p = stats.fisher_exact([[k, n - k], [k0, n0 - k0]])[1]
            low, high = stats.binomtest(k, n).proportion_ci(0.95, method="exact")
            print(f"   {prefix} {kind:6s}: {k} of {n} against {k0} of {n0}; Fisher p = {p:.3f}; E's rate {low:.2f} to "
                  f"{high:.2f}")
    print()


def main():
    a = {}
    for name in ("a8.json", "a10.json"):
        if (S / name).exists():
            a.update(json.loads((S / name).read_text()))
    keeps(a)
    other_view()
    curves(a)
    runs()
    chance(a)


if __name__ == "__main__":
    main()
