"""Compare anatomy readouts on unmodified single-seed E512 vectors. See NOTES.md."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import adni_anchors as A
import code_to_code as T
import core240 as C
import own_parts as O
import readers270 as R
import recross as RC
import score251 as P
import score268 as E
import shared_measures as SM
import width as W

WIDE = {"whole": {"10k": .2401, "20k": .2287}, "own": {"10k": .1940, "20k": .1912}}
ALTS = ("linear", "rbf", "joint")
CONTRASTS = {f"{m}_vs_{ref}": (m, ref) for ref in ("original", "wide") for m in ALTS}
CONTRASTS.update(wide_vs_original=("wide", "original"), wide_vs_linear=("wide", "linear"))


def targets(adni, reps, ids):
    anchors = adni / "stage105/anchors.csv"
    values, near, _ = A.load_anchors(anchors, manifest=adni / "bank_n4_64/manifest.csv")
    raw, cols, _ = SM.raw_measures(anchors, adni / "stage138/freesurfer.csv")
    _, rt, rh, xt, xh, _, _ = O.table(raw, cols, *ids, set(values).intersection(near))
    if (len(rt), len(rh)) != (710, 272):
        raise ValueError("Unexpected FreeSurfer sample sizes")
    folds = T.fold_list(len(rt) + len(rh))

    def features(rep, v):
        return np.concatenate((rep[3][v][rt], rep[4][v][rh])).astype(np.float64)

    y = np.hstack([np.vstack(O.own(xt, xh, k)[:2]) for _, k in C.TABLES])
    scores = []
    for v in range(2):
        _, p = RC.cross_predict(features(reps["image"], v), y, folds, standardize_y=False)
        scores.append(A.r2(y, p["kernel"]))
    mask = np.maximum(*scores) >= W.READABLE
    if [int(m.sum()) for m in np.split(mask, 2)] != list(E.COUNTS.values()):
        raise ValueError("Original readable measure counts changed")
    designs = {(label, view): features(rep, v) for label, rep in reps.items() if label != "image"
               for v, view in enumerate(P.VIEWS)}
    return designs, y[:, mask], folds


def summarize(fitted, y, ntrain, steps, counts):
    boot_counts = C.counts_of(A.boot_indices(len(y) - ntrain, seed=181), len(y) - ntrain)
    groups = {m: [f"{m}_{s}" for s in P.SEEDS] for m in R.METHODS}
    out = {}
    start = 0
    for table, size in counts.items():
        cols = slice(start, start + size)
        truth = y[ntrain:, cols]
        start += size
        out[table] = {}
        for step in steps:
            r2, boot, choices = {}, {}, {}
            for seed in P.SEEDS:
                for view in P.VIEWS:
                    pred, settings = fitted[f"{step}_s{seed}", view]
                    for method in R.METHODS:
                        label = f"{method}_{seed}"
                        p = pred[method][ntrain:, cols]
                        r2.setdefault(label, {})[view] = {"kernel": A.r2(truth, p)}
                        boot[label, view] = C.boot_r2(truth, p, boot_counts)
                    for key, vals in settings.items():
                        freq = np.bincount(vals[:, cols].ravel(), minlength=len(R.GRIDS[key]))
                        choices[key] = choices.get(key, 0) + freq
            stats, _ = C.statistics({"heldout": r2}, {"heldout": boot}, np.ones(size, dtype=bool),
                                    groups, CONTRASTS)
            out[table][step] = {
                "scores": {m: d["heldout"] for m, d in stats["M"].items()},
                "diff": {m: d["heldout"] for m, d in stats["delta"].items()},
                "choices": {k: {f"bin{i}": int(n) for i, n in enumerate(c)} for k, c in choices.items()},
                "views": {m: {v: float(np.median([r2[lab][v]["kernel"] for lab in labs], axis=0).mean())
                              for v in P.VIEWS} for m, labs in groups.items()},
            }
    if start != y.shape[1]:
        raise ValueError("Unexpected number of targets")
    return out


def score(adni):
    reps, ids = E.inputs(adni)
    print("Verified six E512 exports", flush=True)
    designs, y, folds = targets(adni, reps, ids)
    print("Scoring four readouts on fixed features and folds", flush=True)
    fitted = {}
    with ProcessPoolExecutor(max_workers=12, mp_context=multiprocessing.get_context("spawn")) as executor:
        jobs = {executor.submit(R.cross_fit, x, y, folds): key for key, x in designs.items()}
        for job in as_completed(jobs):
            fitted[jobs[job]] = job.result()
            print("Finished", *jobs[job], flush=True)
    return summarize(fitted, y, 710, E.STEPS, E.COUNTS)


def check(result):
    for table, size in E.COUNTS.items():
        for step in E.STEPS:
            row = result[table][step]
            for m, ref in (("original", E.BASE), ("wide", WIDE)):
                point = row["scores"][m]["point"]
                if not np.isfinite(point) or abs(point - ref[table][step]) > .0005:
                    raise ValueError(f"{table} {step} {m} failed baseline check: {point:.6f}")
            for name, (a, b) in CONTRASTS.items():
                change = row["scores"][a]["point"] - row["scores"][b]["point"]
                if not np.isclose(change, row["diff"][name]["point"], atol=1e-10, rtol=0):
                    raise ValueError("Inconsistent contrast")
            for key, grid in R.GRIDS.items():
                freq = row["choices"][key]
                if len(freq) != len(grid) or sum(freq.values()) != 5 * 2 * 3 * size:
                    raise ValueError("Unexpected tuning counts")


def report(result):
    check(result)
    lines = ["Stage 270. E512 anatomy prediction on 272 people unseen by the encoders.",
             "All eight reference scores reproduced. Paired 95% intervals from 1,000 resamples.",
             "Wide repeats the original two-stage method with a wider tuning grid.",
             "Individual views are descriptive. The main score averages views before taking the median."]
    for table, size in E.COUNTS.items():
        for step in E.STEPS:
            row = result[table][step]
            lines.append(f"\n{step} {table}, {size} measures. Mean R² and change from original")
            for method in R.METHODS:
                v = row["views"][method]
                score = row["scores"][method]["point"]
                text = f"{method:9} {score:.5f} (T1 {v['T1']:.5f} / FLAIR {v['FLAIR']:.5f})"
                if method != "original":
                    delta = row["diff"][method + "_vs_original"]
                    text += "  " + E.interval(delta) + "  " + E.verdict(delta)
                lines.append(text)
            for method in ALTS:
                delta = row["diff"][method + "_vs_wide"]
                lines.append(f"{method} minus wide {E.interval(delta)}  {E.verdict(delta)}")
            lines.append("Wide minus linear " + E.interval(row["diff"]["wide_vs_linear"]))
            for key in ("linear_alpha", "wide_gamma", "wide_alpha", "rbf_gamma", "rbf_alpha",
                        "joint_gamma", "joint_alpha", "joint_mix"):
                freq = row["choices"][key]
                total = sum(freq.values())
                lines.append(f"{key} low {freq['bin0']/total:.1%}, high {freq['bin'+str(len(freq)-1)]/total:.1%}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--adni", type=Path)
    source.add_argument("--read", type=Path)
    args = parser.parse_args()
    if args.read:
        print(report(json.loads(args.read.read_text())), end="")
    else:
        output = args.adni / "stage270"
        result = score(args.adni)
        text = report(result)
        with (output / "score.json").open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
        with (output / "rules.txt").open("x") as f:
            f.write(text)
        print("SCORE 270 complete")
