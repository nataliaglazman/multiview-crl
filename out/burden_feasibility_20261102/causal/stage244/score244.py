"""Stage 244's scorer, run inside one CPU-only Run:ai job (rules in causal/stage244/NOTES.md, with correction 1).

Per width, the three seeds' codes on stage 107's route (adni_purepy, imported unchanged): the kept same-visit
subjects, each view standardized on the training split, m the views' mean and e half their difference (view 1 T1,
view 2 FLAIR, so x1 = m + e is the T1 code and x2 = m - e the FLAIR code). On the held-out subjects, per code:
  TwoNN of m (gate G, with the noise ratio), of each view and of e; dv = the larger view's TwoNN minus m's;
  the participation ratio of e and of m; e's principal components for 90% of its variance;
  the neighbour agreement R_N of e in m (5, 10, 20 neighbours), and with each unit's slope on m removed (10);
  the gain share (e's variance explained by each unit's slope on m).
The same on five random sets of 396 training subjects (seed 244; described). Per width, the Spearman correlation of
the held-out subjects' disagreement lengths between seed pairs, subjects matched by ID in memory (never written).
The statistics are noise244's and noise242's, copied (test_score244.py checks they agree). numpy plus the standard
library. Writes aggregates only; nothing per subject is written or printed.

    python score244.py score OUT.json --manifest MANIFEST --anchors ANCHORS --codes LABEL=EXPORT.npz ... [--jobs N]
"""

import argparse
import json
import os
import random
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage107"))
import adni_purepy as AP  # noqa: E402

TRAIN_SETS, TRAIN_SEED = 5, 244
NEIGHBOURS = (5, 10, 20)
LABEL = re.compile(r"^(?P<group>.+_c(?P<units>\d+))_s(?P<seed>\d+)$")


# --- copied from noise242 / noise244 (test_score244.py checks they give the same values) ---
def distance_matrix(m):
    sq = (m * m).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * m @ m.T, 0.0)
    return np.sqrt(d2)


def twonn_rows(dist, rows):
    sub = dist[np.ix_(rows, rows)].copy()
    np.fill_diagonal(sub, np.inf)
    near = np.maximum(np.partition(sub, 1, axis=1)[:, :2], 1e-12)
    near.sort(1)
    return float((len(rows) - 1) / np.log(near[:, 1] / near[:, 0]).sum())


def ratio(m, e):
    return float(e.var(0, ddof=1).sum() / m.var(0, ddof=1).sum())


def participation(x):
    xc = x - x.mean(0)
    g = xc @ xc.T
    return float(np.trace(g) ** 2 / (g * g).sum())


def neighbour_r2(dist, e, k):
    d = dist.copy()
    np.fill_diagonal(d, np.inf)
    near = np.argpartition(d, k, axis=1)[:, :k]
    pred = e[near].mean(1)
    return float(1 - ((e - pred) ** 2).sum() / ((e - e.mean(0)) ** 2).sum())


def components_90(x):
    xc = x - x.mean(0)
    lam = np.clip(np.linalg.eigvalsh(xc @ xc.T)[::-1], 0, None)
    return int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.90) + 1)


def gain_share(m, e):
    mc, ec = m - m.mean(0), e - e.mean(0)
    b = (mc * ec).sum(0) / np.maximum((mc * mc).sum(0), 1e-300)
    return float(((b * b) * (mc * mc).sum(0)).sum() / (ec * ec).sum())


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])
# --- end of the copies ---


def gain_removed(m, e):
    mc, ec = m - m.mean(0), e - e.mean(0)
    b = (mc * ec).sum(0) / np.maximum((mc * mc).sum(0), 1e-300)
    return ec - b * mc


def load(path, keep):
    """Stage 242's load (AP.code's reading, unchanged in effect, stopped at m and e), also keeping the held-out
    subjects' IDs in row order, in memory only."""
    keys = [f"{a}_{s}" for a in ("code", "ids") for s in ("train", "val", "test")]
    d = AP.read_npz(path, keys)
    fit, read = [[], []], [[], []]
    held_ids = []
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
                if split == "train":
                    counts["fit"] += 1
                else:
                    counts["read"] += 1
                    held_ids.append(sid)
    m, e = AP.standardized_m_e(fit, read)
    return units, counts, np.array(m, dtype=np.float64), np.array(e, dtype=np.float64), held_ids


def set_stats(m, e):
    """The rules' statistics and the described ones on one set of subjects (rows of m and e)."""
    rows = np.arange(len(m))
    dist_m = distance_matrix(m)
    t_m = twonn_rows(dist_m, rows)
    t_1 = twonn_rows(distance_matrix(m + e), rows)
    t_2 = twonn_rows(distance_matrix(m - e), rows)
    out = {"t_m": t_m, "t_1": t_1, "t_2": t_2, "dv": max(t_1, t_2) - t_m, "dv_mean": (t_1 + t_2) / 2 - t_m,
           "t_e": twonn_rows(distance_matrix(e), rows), "pr_e": participation(e), "pr_m": participation(m),
           "k90_e": components_90(e), "gain": gain_share(m, e), "nu": ratio(m, e), "subjects": len(m)}
    for k in NEIGHBOURS:
        out[f"rn{k}"] = neighbour_r2(dist_m, e, k)
    out["rn10_gain_removed"] = neighbour_r2(dist_m, gain_removed(m, e), 10)
    return out


def code_stats(m, e, n_fit):
    held = slice(n_fit, len(m))
    out = {"held": set_stats(m[held], e[held])}
    rng = random.Random(TRAIN_SEED)
    n_read = len(m) - n_fit
    draws = [set_stats(m[rows], e[rows]) for rows in (sorted(rng.sample(range(n_fit), n_read))
                                                      for _ in range(TRAIN_SETS))]
    out["train_sets"] = {key: float(np.mean([d[key] for d in draws])) for key in draws[0] if key != "subjects"}
    out["train_sets"].update(subjects=n_read, draws=TRAIN_SETS)
    return out


def width(task):
    group, members, keep = task
    codes, lengths = {}, {}
    for label, seed, path in members:
        units, counts, m, e, held_ids = load(path, keep)
        row = {"units": units, "counts": counts, "seed": seed}
        row.update(code_stats(m, e, counts["fit"]))
        codes[label] = row
        held_e = e[counts["fit"]:]
        lengths[seed] = dict(zip(held_ids, np.sqrt((held_e * held_e).sum(1)).tolist()))
    order_of = [member[1] for member in members]
    seeds = sorted(lengths, key=order_of.index)
    pairs = {}
    common = set.intersection(*(set(v) for v in lengths.values())) if lengths else set()
    order = sorted(common)
    for i, a in enumerate(seeds):
        for b in seeds[i + 1:]:
            pairs[f"{a}-{b}"] = spearman(np.array([lengths[a][s] for s in order]),
                                         np.array([lengths[b][s] for s in order]))
    return group, codes, {"size_spearman": pairs, "subjects": len(order)}


def score(out, manifest, anchors, pairs, jobs=1):
    keep = AP.same_visit_subjects(manifest, anchors)
    print(f"same-visit subjects with the same two scans: {len(keep)}", flush=True)
    path = Path(out)
    report = json.loads(path.read_text()) if path.exists() else {"meta": {}, "codes": {}, "widths": {}}
    report["meta"] = {"train_sets": TRAIN_SETS, "train_seed": TRAIN_SEED, "neighbours": list(NEIGHBOURS)}
    groups = {}
    for pair in pairs:
        label, export = pair.split("=", 1)
        hit = LABEL.match(label)
        if not hit:
            raise SystemExit(f"label {label!r} is not GROUP_c<units>_s<seed>")
        groups.setdefault(hit["group"], []).append((label, hit["seed"], export))
    tasks = [(g, members, keep) for g, members in groups.items()
             if g not in report["widths"] or any(label not in report["codes"] for label, _, _ in members)]
    with Pool(max(1, min(jobs, len(tasks) or 1))) as pool:
        for group, codes, summary in pool.imap_unordered(width, tasks):
            report["codes"].update(codes)
            report["widths"][group] = summary
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(report, indent=1) + "\n")
            os.replace(tmp, path)
            for label, row in codes.items():
                h = row["held"]
                print(f"{label}: {row['units']} units, fit / read {row['counts']['fit']} / {row['counts']['read']}; "
                      f"held-out TwoNN m {h['t_m']:.2f}, T1 {h['t_1']:.2f}, FLAIR {h['t_2']:.2f}; PR(e) "
                      f"{h['pr_e']:.1f}; R_N {h['rn10']:+.3f}", flush=True)
            print(f"{group}: size Spearman {summary['size_spearman']} over {summary['subjects']} subjects", flush=True)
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
