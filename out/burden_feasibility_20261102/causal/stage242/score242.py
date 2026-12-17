"""Stage 242's scorer, run inside one CPU-only Run:ai job (rules in causal/stage242/NOTES.md, with correction 1).

Per code, on stage 107's route (adni_purepy, imported unchanged): the kept same-visit subjects, each view standardized
on the training split, m the views' mean and e half their difference, one distance matrix. Then TwoNN, Levina-Bickel
and the noise ratio (trace of e's covariance over m's) on four subject sets:
  pool        all kept subjects (stage 150's numbers; gate G);
  held        the validation and test subjects;
  train_sub   20 random training subsets of the held-out size (seed 242), averaged;
  train_all   all training subjects.
The held-out set also gets stage 107's subset check (TwoNN on halves and quarters, 8 draws each). Standard library
only. Writes aggregates only; nothing per subject is written or printed.

    python3 score242.py score OUT.json --manifest MANIFEST --anchors ANCHORS --codes LABEL=EXPORT.npz ... [--jobs N]
"""

import argparse
import json
import os
import random
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage107"))
import adni_purepy as AP  # noqa: E402

SUBSETS, SUBSET_SEED = 20, 242
FRACTIONS = (0.5, 0.25)


def load(path, keep):
    """AP.code's reading, unchanged in effect, stopped at m and e: kept subjects, training split first."""
    keys = [f"{a}_{s}" for a in ("code", "ids") for s in ("train", "val", "test")]
    d = AP.read_npz(path, keys)
    fit, read = [[], []], [[], []]
    counts = {"export": 0, "fit": 0, "read": 0}
    units = None
    for split in ("train", "val", "test"):
        if f"code_{split}" not in d:
            continue
        values, shape = d[f"code_{split}"]
        ids, _ = d[f"ids_{split}"]
        if shape[1] != len(ids):
            raise SystemExit(f"{Path(path).name}: {shape[1]} codes for {len(ids)} IDs")
        units = shape[2]
        rows = AP.rows_of(values, shape)
        counts["export"] += len(ids)
        for i, sid in enumerate(ids):
            if sid in keep:
                target = fit if split == "train" else read
                for v in range(2):
                    target[v].append(rows[v][i])
                counts["fit" if split == "train" else "read"] += 1
    m, e = AP.standardized_m_e(fit, read)
    return units, counts, m, e


def noise_ratio(m, e, rows):
    return AP.trace_cov([e[i] for i in rows]) / AP.trace_cov([m[i] for i in rows])


def read_set(dist, n, m, e, rows):
    return {
        "twonn": AP.twonn(dist, n, rows),
        "levina_bickel": AP.levina_bickel(dist, n, rows),
        "noise_ratio": noise_ratio(m, e, rows),
        "subjects": len(rows),
    }


def code(task):
    label, path, keep = task
    units, counts, m, e = load(path, keep)
    n, n_fit = len(m), counts["fit"]
    n_read = n - n_fit
    dist = AP.distances(m)
    everyone, held, train = list(range(n)), list(range(n_fit, n)), list(range(n_fit))
    out = {"units": units, "counts": counts}
    out["pool"] = read_set(dist, n, m, e, everyone)  # the same values, in the same order, as AP.estimate reads
    out["held"] = read_set(dist, n, m, e, held)
    rng = random.Random(SUBSET_SEED + 1)
    for f in FRACTIONS:
        size = int(round(f * n_read))
        out["held"][f"twonn_{f}"] = statistics.fmean(
            AP.twonn(dist, n, rng.sample(held, size)) for _ in range(AP.REPEATS)
        )
    out["train_all"] = read_set(dist, n, m, e, train)
    rng = random.Random(SUBSET_SEED)
    draws = [read_set(dist, n, m, e, rng.sample(train, n_read)) for _ in range(SUBSETS)]
    out["train_sub"] = {
        key: statistics.fmean(d[key] for d in draws) for key in ("twonn", "levina_bickel", "noise_ratio")
    }
    out["train_sub"]["twonn_sd"] = statistics.stdev(d["twonn"] for d in draws)
    out["train_sub"].update(subjects=n_read, draws=SUBSETS)
    return label, out


def score(out, manifest, anchors, pairs, jobs=1):
    keep = AP.same_visit_subjects(manifest, anchors)
    print(f"same-visit subjects with the same two scans: {len(keep)}", flush=True)
    path = Path(out)
    report = json.loads(path.read_text()) if path.exists() else {"meta": {}, "codes": {}}
    report["meta"] = {"subsets": SUBSETS, "subset_seed": SUBSET_SEED, "fractions": list(FRACTIONS),
                      "repeats": AP.REPEATS}
    tasks = []
    for pair in pairs:
        label, export = pair.split("=", 1)
        if label not in report["codes"]:
            tasks.append((label, export, keep))
    with Pool(max(1, min(jobs, len(tasks) or 1))) as pool:
        for label, row in pool.imap_unordered(code, tasks):
            report["codes"][label] = row
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(report, indent=1) + "\n")
            os.replace(tmp, path)
            print(f"{label}: {row['units']} units, fit / read {row['counts']['fit']} / {row['counts']['read']}; TwoNN "
                  f"pool {row['pool']['twonn']:.2f}, held {row['held']['twonn']:.2f}, training subsets "
                  f"{row['train_sub']['twonn']:.2f}; noise held {row['held']['noise_ratio']:.3f}, training "
                  f"{row['train_sub']['noise_ratio']:.3f}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--anchors", type=Path, required=True)
    s.add_argument("--codes", nargs="+", required=True)
    s.add_argument("--jobs", type=int, default=1)
    a = parser.parse_args()
    score(a.out, a.manifest, a.anchors, a.codes, a.jobs)


if __name__ == "__main__":
    main()
