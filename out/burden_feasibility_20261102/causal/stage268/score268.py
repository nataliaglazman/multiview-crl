"""Join E512 seeds separately at 10k and 20k. Only aggregate anatomy scores leave the job."""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import core240 as C
import memorisation as M
import own_parts as O
import score251 as P
import shared_measures as SM

STEPS = {"10k": "E512_10k", "20k": "E512"}
BASE = {"whole": {"10k": 0.2363, "20k": 0.2276}, "own": {"10k": 0.1893, "20k": 0.1874}}
COUNTS = {"whole": 192, "own": 37}
SIZES = {"train": 1121, "val": 275, "test": 156}
WIDTH = 512


def inputs(adni):
    bank = adni / "bank_n4_96"
    paths = {}
    for step, side in STEPS.items():
        for seed in P.SEEDS:
            label = f"{step}_s{seed}"
            path = adni / P.RUNS[side].format(seed)
            with np.load(path) as z:
                meta = json.loads(str(z["meta"]))
                if meta["run"] != path.stem or int(meta["step"]) != int(step[:-1]) * 1000:
                    raise ValueError(f"{label} checkpoint mismatch")
                for split, n in SIZES.items():
                    x = z[f"code_{split}"]
                    if x.shape != (2, n, WIDTH) or not np.isfinite(x).all():
                        raise ValueError(f"{label} invalid {split} codes")
                    ids = np.load(bank / f"{split}_ids.npy", allow_pickle=True).astype(str)
                    if not np.array_equal(ids, z[f"ids_{split}"].astype(str)):
                        raise ValueError(f"{label} {split} row mismatch")
            paths[label] = str(path)
    reps, ids = A.representations(paths, {}, [], bank)
    if len(np.unique(np.concatenate(ids))) != sum(SIZES.values()):
        raise ValueError("Duplicate IDs within or across splits")
    return reps, ids


def combine(reps, width=WIDTH):
    """Build the design for core240.anatomy, including the training-only width check."""
    groups, contrasts = {}, {}
    for step in STEPS:
        single = f"{step}_single"
        labels = [f"{step}_s{s}" for s in P.SEEDS]
        groups[single] = labels
        parts = {}
        for label in labels:
            groups[label] = [label]
            tr, he = (np.asarray(x, dtype=np.float64) for x in reps[label][3:])
            scaled = [M.standardized(t, h) for t, h in zip(tr, he)]
            parts[label] = {"whole": tuple(np.stack(x) for x in zip(*scaled))}
        joined = C.joined(parts)
        for kind, data in (("joined", joined), ("reduced", C.top_components(*joined, k=width))):
            key = f"{step}_{kind}"
            reps[key] = (kind, data[0].shape[2], None, *data)
            groups[key] = [key]
            contrasts[key] = (key, single)
    contrasts["earlier"] = ("10k_joined", "20k_joined")
    return groups, contrasts


def score(adni):
    reps, ids = inputs(adni)
    print("Verified six E512 exports against bank", flush=True)
    anchors = adni / "stage105/anchors.csv"
    values, near, _ = A.load_anchors(anchors, manifest=adni / "bank_n4_64/manifest.csv")
    raw, cols, _ = SM.raw_measures(anchors, adni / "stage138/freesurfer.csv")
    _, rt, rh, xt, xh, _, _ = O.table(raw, cols, *ids, set(values).intersection(near))
    if (len(rt), len(rh)) != (710, 272):
        raise ValueError("Unexpected FreeSurfer sample sizes")
    groups, contrasts = combine(reps)
    print("Scoring both checkpoints and both tables", flush=True)
    return C.anatomy(reps, rt, rh, xt, xh, groups, contrasts, sets=("heldout",), log=lambda _: None)


def check(result):
    if result["subjects"] != {"train": 710, "heldout": 272}:
        raise ValueError("Unexpected sample")
    for table, scores in BASE.items():
        if result[table]["readable"] != COUNTS[table]:
            raise ValueError(f"{table} measure count changed")
        for step, expected in scores.items():
            point = result[table]["M"][step + "_single"]["heldout"]["point"]
            if not np.isfinite(point) or abs(point - expected) > 0.0005:
                raise ValueError(f"{step} {table} baseline {point} does not reproduce {expected}")


def verdict(d):
    if d["point"] >= 0.01 and d["lo"] > 0:
        return "gain"
    if d["point"] <= -0.01 and d["hi"] < 0:
        return "loss"
    if d["lo"] >= -0.01 and d["hi"] <= 0.01:
        return "small change"
    return "unresolved"


def interval(d):
    return f"{d['point']:+.5f} [{d['lo']:+.5f}, {d['hi']:+.5f}]"


def report(result):
    check(result)
    lines = ["Stage 268. Three E512 seeds per view, held-out anatomy R²",
             "All checks passed. 710 / 272 people. Paired 95% intervals over 1,000 resamples."]
    calls = []
    for table, n in COUNTS.items():
        row = result[table]
        lines.append(f"\n{table} ({n} measures)")
        for step in STEPS:
            def mean(name):
                return row["M"][f"{step}_{name}"]["heldout"]["point"]

            d = row["delta"][step + "_joined"]["heldout"]
            reduced = row["delta"][step + "_reduced"]["heldout"]
            seeds = ", ".join(f"s{s} {mean('s' + str(s)):.5f}" for s in P.SEEDS)
            calls.append(verdict(d))
            lines.extend([f"{step} single {mean('single'):.5f} ({seeds})",
                          f"    joined {mean('joined'):.5f}, change {interval(d)}  {verdict(d)}",
                          f"    reduced to 512 {mean('reduced'):.5f}, change {interval(reduced)}"])
        lines.append("Joined 10k minus joined 20k " + interval(row["delta"]["earlier"]["heldout"]))
    lines.append("\nConsistent gain across both checkpoints and tables: " +
                 ("yes" if all(c == "gain" for c in calls) else "not demonstrated"))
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
        dest = args.adni / "stage268"
        result = score(args.adni)
        text = report(result)
        with (dest / "score.json").open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
        with (dest / "rules.txt").open("x") as f:
            f.write(text)
        print("SCORE 268 complete")
