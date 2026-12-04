"""Stage 118 (rules in HANDOFF section 6, written 4 Dec about 00:30, before this code ran): stages 117 and 117b's
analysis on the wide ADNI codes (64 and 256 units, seeds 42, 1, 2) and on the 16- and 20-unit references.

Each code and its untrained twin go through one construction: each view standardized on the fitting subjects (stage
115's twin rows and seed), reduced to 32 principal components fitted on them, then CCA (stage 90's) and the top 14
shared variates. Codes of 32 units or fewer skip the reduction, so the references' twins are stage 115's. The keep
test's statistics (held-out agreement and its permutation null) are described, not applied.

Then, unchanged from stages 117 and 117b (their modules, imported): the subjects, tabular nodes and normal scores; the
marker tests (kernel and linear; marginal and given age as a spline and sex); PC and FCI with the linear test (age as a
spline) and the kernel test (age as one column); alpha .01, background knowledge on, 50 subsamples of 80%; every edge.

    python wide_graph.py score OUT.json --scans CSV --manifest CSV --demographics CSV --apoe CSV --plasma CSV \
        --mmse CSV --codes LABEL=NPZ ... --floors LABEL=NPZ ... [--width 14] [--components 32] [--jobs 30]
    python wide_graph.py read OUT.json [--summary TXT]
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import age_check as S
import full_graph as FG

G, B = S.G, S.B
WIDTH, COMPONENTS = 14, 32
RUNS = (("pc", "linear", "spline"), ("pc", "kernel", "single"), ("fci", "linear", "spline"),
        ("fci", "kernel", "single"))
TESTS = ("kernel", "linear")


def shared_directions(path, width=WIDTH, components=COMPONENTS):
    """biomarker_graph.shared_directions (stage 115's twins: its rows, seed, standardization and CCA) with each view
    reduced to `components` principal components of the fitting subjects before the CCA, when it is wider. Returns
    (2, n_train, width), (2, n_heldout, width) and the directions' statistics."""
    import adni_width as W
    import chart_check as C

    d = np.load(path)
    train, heldout = d["code_train"].astype(np.float64), W.heldout_of(d).astype(np.float64)
    W.set_held(train.shape[1])
    order = np.random.default_rng(0).permutation(train.shape[1])
    fit, held = order[: -C.HELD], order[-C.HELD:]
    mean, sd = train[:, fit].mean(1, keepdims=True), train[:, fit].std(1, keepdims=True)
    z_train, z_test = (train - mean) / sd, (heldout - mean) / sd
    kept = []
    if train.shape[2] > components:
        bases = []
        for v in range(2):
            _, s, vt = np.linalg.svd(z_train[v, fit] - z_train[v, fit].mean(0), full_matrices=False)
            bases.append(vt[:components].T)
            kept.append(round(float((s[:components] ** 2).sum() / (s ** 2).sum()), 4))
        z_train = np.stack([z_train[v] @ bases[v] for v in range(2)])
        z_test = np.stack([z_test[v] @ bases[v] for v in range(2)])
    wa, wb, rho = C.cca(z_train[0, fit], z_train[1, fit])
    w = [wa[:, :width], wb[:, :width]]
    u_train = np.stack([z_train[v] @ w[v] for v in range(2)])
    u_test = np.stack([z_test[v] @ w[v] for v in range(2)])
    agree, null = [], []
    for j in range(width):
        x, y = u_train[0, held, j], u_train[1, held, j]
        rng = np.random.default_rng([118, j])
        agree.append(round(float(np.corrcoef(x, y)[0, 1]), 4))
        null.append(round(float(np.percentile([abs(np.corrcoef(x, y[rng.permutation(len(y))])[0, 1])
                                               for _ in range(C.NULL_DRAWS)], 95)), 4))
    m, s = u_train[:, fit].mean(1, keepdims=True), u_train[:, fit].std(1, keepdims=True)
    stats = {"units": int(train.shape[2]), "variance kept": kept, "train rho": [round(float(r), 4) for r in rho[:width]],
             "held agreement": agree, "null95": null,
             "would keep": int(sum(a > max(C.AGREE, n) for a, n in zip(agree, null)))}
    return (u_train - m) / s, (u_test - m) / s, stats


def prepare(scans, manifest, demographics, apoe, plasma, mmse, codes, floors, width=WIDTH, components=COMPONENTS):
    """Stage 115's subjects and tabular nodes (biomarker_graph.tabular, unchanged); each code's and twin's shared
    directions in the shared graph state, keyed subset/label/kind/view."""
    rows, counts = G.tabular(scans, manifest, demographics, apoe, plasma, mmse)
    print("subjects: " + ", ".join(f"{k} {v}" for k, v in counts.items()), flush=True)
    if set(floors) != set(codes):
        raise SystemExit("every code needs its twin, and every twin its code")
    _, (ids_train, ids_held) = G.A.representations(codes, floors, [], None)  # one shared subject order, checked
    blocks, directions = {}, {}
    for label in codes:
        c_train, c_held, c_stats = shared_directions(codes[label], width, components)
        t_train, t_held, t_stats = shared_directions(floors[label], width, components)
        blocks[label] = {"code": (c_train, c_held), "twin": (t_train, t_held)}
        directions[label] = {"code": c_stats, "twin": t_stats}
        print(f"{label}: code keeps {c_stats['would keep']} of {width}, twin {t_stats['would keep']}", flush=True)
    G.prepare_state(rows, counts, (ids_train, ids_held), blocks)
    return counts, directions


def job(task):
    start = time.time()
    if task[0] == "B":
        _, key, kind, b = task
        z = G.STATE[key]
        out = S.marker_tests(z if b < 0 else z[B.subsample(len(z), b)], kind)
    else:
        _, key, algorithm, kind, mode, b = task
        z = G.STATE[key]
        out = FG.discover(z if b < 0 else z[B.subsample(len(z), b)], algorithm, kind, mode)
    return task, out, time.time() - start


def tasks(keys, subsamples, runs=None):
    runs = RUNS if runs is None else runs
    out = [("B", k, kind, b) for k in keys for kind in TESTS for b in range(-1, subsamples)]
    out += [("G", k, *run, b) for k in keys for run in runs for b in range(-1, subsamples)]
    slow = {("G", "kernel"): 0, ("B", "kernel"): 1}
    return sorted(out, key=lambda t: (slow.get((t[0], t[3] if t[0] == "G" else t[2]), 2), -G.STATE[t[1]].shape[0]))


def score(out, scans, manifest, demographics, apoe, plasma, mmse, codes, floors, width=WIDTH, components=COMPONENTS,
          jobs=30, subsamples=S.SUBSAMPLES, runs=None):
    counts, directions = prepare(scans, manifest, demographics, apoe, plasma, mmse, codes, floors, width, components)
    return score_prepared(out, counts, directions, list(codes), width, components, jobs, subsamples, runs)


def score_prepared(out, counts, directions, labels, width=WIDTH, components=COMPONENTS, jobs=30,
                   subsamples=S.SUBSAMPLES, runs=None):
    runs = RUNS if runs is None else runs
    todo = tasks(list(G.STATE), subsamples, runs)
    results, seconds = {}, Counter()
    with mp.get_context("fork").Pool(jobs) as pool:
        for i, (task, value, sec) in enumerate(pool.imap_unordered(job, todo)):
            results[task] = value
            seconds["markers/" + task[2] if task[0] == "B" else "/".join(task[2:5])] += sec
            if (i + 1) % 500 == 0:
                print(f"{i + 1} of {len(todo)} tasks", flush=True)
    report = {"settings": {"nodes": FG.NODES, "labels": labels, "width": width, "components": components,
                           "runs": ["/".join(r) for r in runs], "alpha": S.ALPHA, "subsamples": subsamples,
                           "fraction": B.FRACTION, "knots": S.KNOTS, "markers": list(S.MARKERS)},
              "counts": counts, "directions": directions, "cpu seconds": {k: round(v) for k, v in seconds.items()},
              "B": {}, "graphs": {}}
    for key in G.STATE:
        for kind in TESTS:
            full = results[("B", key, kind, -1)]
            report["B"][f"{key}/{kind}"] = {
                m: {c: {"p": full[m][c], "rejected": float(np.mean([results[("B", key, kind, b)][m][c] < S.ALPHA
                                                                    for b in range(subsamples)]))}
                    for c in S.CONDITIONS} for m in S.MARKERS}
        for run in runs:
            report["graphs"][f"{key}/{'/'.join(run)}"] = {
                "n": int(G.STATE[key].shape[0]),
                "pairs": FG.summarize([results[("G", key, *run, b)] for b in range(subsamples)]),
                "full sample": FG.edges(results[("G", key, *run, -1)])}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def read(path, summary=None):
    r = json.loads(Path(path).read_text())
    s = r["settings"]
    lines = [f"== Stage 118: {', '.join(s['labels'])}: top {s['width']} shared directions (views reduced to "
             f"{s['components']} components first), {s['subsamples']} subsamples of 80%",
             "   subjects: " + ", ".join(f"{k} {v}" for k, v in r["counts"].items()),
             "   cpu seconds: " + ", ".join(f"{k} {v}" for k, v in r["cpu seconds"].items()),
             "\n-- the directions: held-out agreement of the 14 (and how many the stage 90 keep test would keep), "
             "variance the reduction keeps"]
    for label, kinds in r["directions"].items():
        for kind, d in kinds.items():
            lines.append(f"   {label:8s} {kind}: units {d['units']}, keeps {d['would keep']:2d}, kept variance "
                         f"{d['variance kept'] or '-'}, held agreement " + " ".join(f"{a:.2f}" for a in d["held agreement"]))
    for subset in G.SUBSETS:
        lines.append(f"\n-- {subset}: the image against each marker, kernel test; p on all rows, marginal | given age "
                     f"(spline) and sex")
        for label in s["labels"]:
            for view in ("T1", "FLAIR"):
                for kind in ("code", "twin"):
                    e = r["B"][f"{subset}/{label}/{kind}/{view}/kernel"]
                    lines.append(f"   {label:8s} {kind}/{view:5s} " + " ".join(
                        f"{m} {e[m]['marginal']['p']:.0e}|{e[m]['age_sex']['p']:.0e}" for m in S.MARKERS))
    for run in s["runs"]:
        lines.append(f"\n-- all subjects, {run}: full-sample edges at the image")
        for label in s["labels"]:
            for view in ("T1", "FLAIR"):
                for kind in ("code", "twin"):
                    e = r["graphs"][f"all/{label}/{kind}/{view}/{run}"]
                    lines.append(f"   {label:8s} {kind}/{view:5s} "
                                 + ("; ".join(x for x in e["full sample"] if "image" in x.split()) or "-"))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    for name in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        s.add_argument(f"--{name}", type=Path, required=True)
    for name in ("codes", "floors"):
        s.add_argument(f"--{name}", nargs="+", required=True)
    s.add_argument("--width", type=int, default=WIDTH)
    s.add_argument("--components", type=int, default=COMPONENTS)
    s.add_argument("--jobs", type=int, default=30)
    s.add_argument("--subsamples", type=int, default=S.SUBSAMPLES)
    r = sub.add_parser("read")
    r.add_argument("report", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse, G.named(a.codes), G.named(a.floors),
              a.width, a.components, a.jobs, a.subsamples)
        read(a.out)
    else:
        read(a.report, a.summary)


if __name__ == "__main__":
    sys.exit(main())
