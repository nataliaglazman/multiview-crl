"""Stage 132 (rules in HANDOFF section 6, written 5 Dec about 10:38, before any result): stage 112b's confounding
benchmark with the 64-, 256- and 512-unit codes' top 32 and top 14 shared directions, and their twins', added as
adjustment sets. The user asked "Have we tested the causal tasks on the 256 unit model?", then said "Sure".

adni_confounding.py (as committed in 9f8a919) and adni_anchors.py (as committed in 0965ed0) run unchanged: their copies
sit beside this file, pinned by checksum, and are imported read-only, as in stage 122. Only
adni_confounding.adjustment_sets is wrapped: beside stage 112b's sets, each wide code's directions enter per view as
LABEL_dW/code/VIEW and its twin's as LABEL_dW/twin/VIEW. The directions are stage 118's (wide_graph.shared_directions:
standardized on the fitting subjects, 32 principal components, CCA), computed here from the loaded arrays.

    python confounding_wide.py score OUT.json --anchors CSV --tables DEMOGRAPHICS APOE --manifest CSV \\
        --codes LABEL=EXPORT... --floors LABEL=EXPORT... --charts DIR... [--bank DIR] --wide LABEL... \\
        [--seeds 20] [--jobs 8]
    python confounding_wide.py rules SCORE.json --stage122 SCORE.json [--summary TXT]
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import adni_confounding as C

KINDS = ("code", "twin")
WIDTHS = (32, 14)
COMPONENTS = 32
NARROW = ("16/code", "20/code", "32/code")
MORE, SAME, GAIN = 0.10, 0.05, 0.10  # rules W and T


def shared_directions(train, held, width, components=COMPONENTS):
    """wide_graph.shared_directions (stage 118) on arrays: (2, n, d) and (2, m, d) -> (2, n, width), (2, m, width)."""
    import adni_width as W
    import chart_check as CC

    train, held = train.astype(np.float64), held.astype(np.float64)
    W.set_held(train.shape[1])
    order = np.random.default_rng(0).permutation(train.shape[1])
    fit = order[: -CC.HELD]
    mean, sd = train[:, fit].mean(1, keepdims=True), train[:, fit].std(1, keepdims=True)
    z_train, z_test = (train - mean) / sd, (held - mean) / sd
    if train.shape[2] > components:
        bases = []
        for v in range(2):
            _, _, vt = np.linalg.svd(z_train[v, fit] - z_train[v, fit].mean(0), full_matrices=False)
            bases.append(vt[:components].T)
        z_train = np.stack([z_train[v] @ bases[v] for v in range(2)])
        z_test = np.stack([z_test[v] @ bases[v] for v in range(2)])
    wa, wb, _ = CC.cca(z_train[0, fit], z_train[1, fit])
    w = [wa[:, :width], wb[:, :width]]
    u_train = np.stack([z_train[v] @ w[v] for v in range(2)])
    u_test = np.stack([z_test[v] @ w[v] for v in range(2)])
    m, s = u_train[:, fit].mean(1, keepdims=True), u_train[:, fit].std(1, keepdims=True)
    return (u_train - m) / s, (u_test - m) / s


def wrap(wide, original=None):
    """adni_confounding.adjustment_sets plus each wide code's (and twin's) shared directions, per width and view."""
    original = original or C.adjustment_sets
    cache = {}

    def directions(label, width, reps):
        if (label, width) not in cache:
            _, _, _, train, held = reps[label]
            cache[(label, width)] = shared_directions(train, held, width)
        return cache[(label, width)]

    def sets(reps, rows_train, rows_held, subset, z):
        out = original(reps, rows_train, rows_held, subset, z)

        def rows(train, held, v):  # a block exactly as adni_confounding.adjustment_sets builds one
            block = held[v][rows_held] if subset == "heldout" else np.concatenate([train[v][rows_train],
                                                                                   held[v][rows_held]])
            return block.astype(np.float64)

        for name in wide:
            if name not in reps:
                raise SystemExit(f"{name} was not loaded")
            for kind, label in zip(KINDS, (name, name + A.UNTRAINED)):
                if label not in reps:
                    continue
                for width in WIDTHS:
                    train, held = directions(label, width, reps)
                    for v, view in enumerate(A.VIEWS):
                        key = f"{name}_d{width}/{kind}/{view}"
                        if key in out:
                            raise SystemExit(f"{key} would replace one of stage 112b's sets")
                        out[key] = rows(train, held, v)
        return out

    return sets


def score(out, anchors, tables, manifest, codes, floors, charts, bank, wide, seeds=C.SEEDS, jobs=8, adnimerge=None):
    if set(wide) - set(codes):
        raise SystemExit("every wide label needs its code")
    original = C.adjustment_sets
    C.adjustment_sets = wrap(list(wide), original)
    try:
        C.score(out, anchors, adnimerge, codes, floors, charts, bank, manifest, seeds=seeds, jobs=jobs, tables=tables)
    finally:
        C.adjustment_sets = original


def removed(report, subset, task, keys, learner="rbf"):
    e = report["effects"][subset][learner][task]
    return [e[k]["removed"] for k in keys if k in e]


def rules(path, stage122, summary=None):
    r, old = json.loads(Path(path).read_text()), json.loads(Path(stage122).read_text())
    equal, differ = 0, []
    for subset, learners in old["effects"].items():
        for learner, tasks in learners.items():
            for task, sets in tasks.items():
                for key, e in sets.items():
                    if key.startswith("ae"):
                        continue
                    if r["effects"][subset][learner][task][key]["removed"] == e["removed"]:
                        equal += 1
                    else:
                        differ.append(f"{subset}/{learner}/{task}/{key}")
    calibrated = {t: removed(r, "all", t, ["anchors"])[0] >= C.ORACLE for t in C.TASKS}
    g = r["effects"]["all"]["rbf"]["G"]
    narrow = [g[f"{k}/{v}"]["removed"] for k in NARROW for v in A.VIEWS]
    labels = sorted({k.split("_d")[0] for k in g if "_d" in k})
    report = {"replica": {"equal": equal, "differ": differ}, "calibrated": calibrated,
              "narrow": round(float(np.median(narrow)), 3), "W": {}, "T": {}, "described": {}}
    lines = ["== Stage 132 rules (task G, all subjects, rbf)",
             f"   replica (stage 112b's sets against stage 122): {equal} equal, {len(differ)} differ"
             + (": " + ", ".join(differ[:8]) if differ else ""),
             "   calibrated tasks (anchors remove .80 or more, all subjects): "
             + ", ".join(t for t, ok in calibrated.items() if ok),
             f"   narrow codes (16, 20, 32 units x 2 views): median {report['narrow']:.3f} "
             f"(range {min(narrow):.2f}-{max(narrow):.2f})"]
    for units in sorted({int(lb[1:].split("s")[0]) for lb in labels}):
        mine = [lb for lb in labels if lb.startswith(f"c{units}s")]
        row = {}
        for width in WIDTHS:
            for kind in KINDS:
                v = [g[f"{lb}_d{width}/{kind}/{view}"]["removed"] for lb in mine for view in A.VIEWS
                     if f"{lb}_d{width}/{kind}/{view}" in g]
                if v:
                    row[f"d{width} {kind}"] = {"median": round(float(np.median(v)), 3), "min": round(min(v), 3),
                                               "max": round(max(v), 3), "n": len(v)}
        d = row["d32 code"]["median"] - report["narrow"]
        w = ("wider removes more" if d >= MORE else "the same" if abs(d) <= SAME else "wider removes less"
             if d <= -MORE else "unresolved")
        report["W"][units] = {"d": round(d, 3), "verdict": w}
        if "d32 twin" in row:
            t = row["d32 code"]["median"] - row["d32 twin"]["median"]
            report["T"][units] = {"gap": round(t, 3), "verdict": "training matters" if t >= GAIN else "not"}
        held = r["effects"]["heldout"]["rbf"]["G"]
        row["held-out d32 code"] = round(float(np.median([held[f"{lb}_d32/code/{view}"]["removed"]
                                                          for lb in mine for view in A.VIEWS])), 3)
        report["described"][units] = row
        lines.append(f"-- {units} units: " + "; ".join(f"{k} {v['median']:.2f} ({v['min']:.2f}-{v['max']:.2f})"
                                                     if isinstance(v, dict) else f"{k} {v:.2f}" for k, v in row.items()))
        lines.append(f"   W: d = {d:+.3f} => {w}" + (f"; T: code - twin = {report['T'][units]['gap']:+.3f} => "
                                                      f"{report['T'][units]['verdict']}" if units in report["T"] else
                                                      "; T: no twin"))
    img = removed(r, "all", "G", [f"image/{v}" for v in A.VIEWS])
    lines.append("   image PCA (64): " + " / ".join(f"{x:.2f}" for x in img))
    text = "\n".join(lines)
    print(text)
    Path(path).with_name("rules.json").write_text(json.dumps(report, indent=1) + "\n")
    if summary:
        Path(summary).write_text(text + "\n")
    return report


def named(items):
    return {label: Path(path) for label, path in (item.split("=", 1) for item in items)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--anchors", type=Path, required=True)
    s.add_argument("--tables", nargs=2, type=Path, metavar=("DEMOGRAPHICS", "APOE"), required=True)
    s.add_argument("--manifest", type=Path)
    s.add_argument("--codes", nargs="+", required=True)
    s.add_argument("--floors", nargs="+", required=True)
    s.add_argument("--charts", nargs="+", type=Path, default=[])
    s.add_argument("--bank", type=Path)
    s.add_argument("--wide", nargs="+", required=True)
    s.add_argument("--seeds", type=int, default=C.SEEDS)
    s.add_argument("--jobs", type=int, default=8)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--stage122", type=Path, required=True)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a.anchors, tuple(a.tables), a.manifest, named(a.codes), named(a.floors), a.charts, a.bank,
              a.wide, seeds=a.seeds, jobs=a.jobs)
    else:
        rules(a.score, a.stage122, a.summary)


if __name__ == "__main__":
    main()
