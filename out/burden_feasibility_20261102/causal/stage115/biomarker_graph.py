"""Stage 115 (rules in HANDOFF section 6, written 3 Dec about 11:05 and amended about 11:15, before any run): causal
discovery on ADNI's codes with blood biomarkers and MMSE, each code against its untrained twin in the same condition.
No FreeSurfer measure enters.

Nodes: age at the T1, sex, years of education and APOE4 alleles (stage 112b's covariates_tables, imported
unchanged); log p-tau217 and Abeta42/40 (Fujirebio), log NfL and log GFAP (Quanterix) from the UPenn plasma draw
nearest the T1 within 180 days; the MMSE total at the visit nearest the T1 within 180 days; and one chart's units in
one view: each ruled pick's method chart (11 units from the 16-unit code, 14 from the 20-unit code; the user's choice,
amended about 11:20) against its untrained twin at the same width, as its top shared T1-FLAIR directions (the chart
step's first stage without its keep test; the user's choice, amended about 11:30: the twins share too few directions
to be charted at these widths). Subjects: the bank's kept subjects with T1 and FLAIR within 30 days (the manifest's
dates) and every tabular node.

causal-learn's pc (stable, Fisher-z, uc_rule 0, uc_priority 2) on normal scores, in two versions: plain, and with
background knowledge forbidding every edge into age, sex and APOE4. 100 bootstrap resamples, the same for a code and
its twin. A tabular node's link frequency f is the share of resamples in which it is adjacent to at least one image
unit. Rule B1, in each version: for each pick and view, delta = the sum over p-tau217, Abeta42/40, NfL, GFAP and MMSE
of f(code) - f(twin); works if delta >= 1.0 in all 4 pairs, fails if delta < 0.5 in 2 or more, otherwise unresolved.
Only aggregates are written.

    python biomarker_graph.py score OUT.json --scans CSV --manifest CSV --demographics CSV --apoe CSV --plasma CSV \
        --mmse CSV \
        --codes NAME=NPZ ... --floors NAME=NPZ ... --charts NAME=NPZ ... [--jobs 16] [--resamples 100]
    python biomarker_graph.py read OUT.json [--summary TXT]
"""

import argparse
import csv
import json
import math
import multiprocessing as mp
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

import adni_anchors as A
import adni_confounding as K  # stage 112b's, for parse_date and covariates_tables

TABULAR = ("age", "male", "education", "apoe4", "ptau217", "ab42_40", "nfl", "gfap", "mmse")
NO_INCOMING = ("age", "male", "apoe4")  # the background knowledge: no edge into age, sex or APOE4
DISEASE = ("ptau217", "ab42_40", "nfl", "gfap", "mmse")
VERSIONS = ("plain", "knowledge")
SAME_VISIT, WINDOW = 30, 180
ALPHA, ALPHAS = 0.01, (0.01, 0.05)
RESAMPLES = 100
WORKS, FAILS = 1.0, 0.5
RULED = (16, 20)
SUBSETS = ("all", "heldout")
STATE = {}  # key -> normal scores (filled before the pool forks)


def main_subjects(scans, manifest):
    """subject -> (T1 date, split) for the bank's main subjects as stages 105, 109 and 112 define them: kept in the
    manifest, the scan table's row naming the same two scans, and T1 and FLAIR at most 30 days apart. The manifest's
    own date columns are mostly empty, so dates and the gap come from stage 105's scan table; only its scan columns
    are read, none of its FreeSurfer columns."""
    table = {}
    with open(scans, newline="") as f:
        for row in csv.DictReader(f):
            table[row["subject"]] = row
    out = {}
    with open(manifest, newline="") as f:
        for m in csv.DictReader(f):
            if str(m.get("excluded", "0")) not in ("0", ""):
                continue
            row = table.get(m["subject"])
            if row is None or (A.scan_name(row["t1_file"]), A.scan_name(row["flair_file"])) != (
                    A.scan_name(m["t1_file"]), A.scan_name(m["flair_file"])):
                continue
            if row["pair_gap_days"] == "" or int(float(row["pair_gap_days"])) > SAME_VISIT or not row["t1_date"]:
                continue
            out[m["subject"]] = (K.parse_date(row["t1_date"]), m["split"])
    return out


def nearest(path, t1, when, values, window=WINDOW):
    """subject -> the values of its row nearest the T1 within the window; rows whose values() is None are skipped."""
    best = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            s = row.get("PTID", "")
            if s not in t1:
                continue
            d = when(row)
            v = values(row) if d is not None else None
            if v is None:
                continue
            gap = abs((d - t1[s]).days)
            if gap <= window and (s not in best or gap < best[s][0]):
                best[s] = (gap, v)
    return {s: v for s, (_, v) in best.items()}


def _date(*cols):
    def when(row):
        for c in cols:
            text = (row.get(c) or "").strip()
            if text:
                try:
                    return K.parse_date(text)
                except ValueError:
                    return None
        return None

    return when


def _plasma_values(row):
    try:
        ptau, ratio, nfl, gfap = (float(row[c]) for c in ("pT217_F", "AB42_AB40_F", "NfL_Q", "GFAP_Q"))
    except (KeyError, ValueError):
        return None
    if min(ptau, ratio, nfl, gfap) <= 0:
        return None
    return [math.log(ptau), ratio, math.log(nfl), math.log(gfap)]


def _mmse_value(row):
    try:
        v = float(row["MMSCORE"])
    except (KeyError, ValueError):
        return None
    return [v] if 0 <= v <= 30 else None


def tabular(scans, manifest, demographics, apoe, plasma, mmse):
    """subject -> the nine tabular nodes for the main subjects that have all of them, with counts."""
    main = main_subjects(scans, manifest)
    t1 = {s: d for s, (d, _) in main.items()}
    cov = K.covariates_tables(demographics, apoe, scans)
    pl = nearest(plasma, t1, _date("EXAMDATE"), _plasma_values)
    mm = nearest(mmse, t1, _date("VISDATE", "USERDATE"), _mmse_value)
    rows = {s: np.concatenate([cov[s], pl[s], mm[s]]) for s in main if s in cov and s in pl and s in mm}
    counts = {"main": len(main), "with covariates": sum(s in cov for s in main), "with plasma": len(pl),
              "with mmse": len(mm), "with every node": len(rows)}
    return rows, counts


def normal_scores(x):
    n = len(x)
    return np.column_stack([norm.ppf((rankdata(c) - 0.5) / n) for c in x.T])


def knowledge(names):
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

    bk = BackgroundKnowledge()
    for a in NO_INCOMING:
        for v in names:
            if v != a:
                bk.add_forbidden_by_node(GraphNode(v), GraphNode(a))
    return bk


def discover(z, alpha, version):
    """causal-learn's PC; its endpoint matrix g, where g[i, j] = -1 and g[j, i] = 1 mean i -> j."""
    from causallearn.search.ConstraintBased.PC import pc

    names = list(TABULAR) + [f"u{k}" for k in range(z.shape[1] - len(TABULAR))]
    bk = knowledge(names) if version == "knowledge" else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cg = pc(z, alpha, "fisherz", True, 0, 2, background_knowledge=bk, show_progress=False, node_names=names)
    return np.asarray(cg.G.graph, dtype=np.int8)


def resample(n, b):
    return np.random.default_rng([115, b]).integers(0, n, n)


def job(task):
    key, version, alpha, b = task
    z = STATE[key]
    return task, discover(z if b < 0 else z[resample(len(z), b)], alpha, version)


def edges_of(g, names):
    out = []
    for i, j in zip(*np.nonzero(np.triu(g != 0))):
        a, b = g[i, j], g[j, i]
        mark = "->" if (a, b) == (-1, 1) else "<-" if (a, b) == (1, -1) else "--" if (a, b) == (-1, -1) else "<->"
        out.append(f"{names[i]} {mark} {names[j]}")
    return out


def summarize(graphs, t):
    """Over resamples: each tabular node's link frequency f, the mean image units it touches, the shares with an arrow
    from an image unit into it and from it into an image unit, and the tabular edges' frequencies."""
    g = np.stack(graphs)
    adj = g != 0
    image = adj[:, :t, t:]
    into = (g[:, :t, t:] == 1) & (np.transpose(g, (0, 2, 1))[:, :t, t:] == -1)  # unit -> tabular node
    out_of = (g[:, :t, t:] == -1) & (np.transpose(g, (0, 2, 1))[:, :t, t:] == 1)  # tabular node -> unit
    return {"f": dict(zip(TABULAR, image.any(2).mean(0).round(4).tolist())),
            "units touched": dict(zip(TABULAR, image.sum(2).mean(0).round(3).tolist())),
            "unit into node": dict(zip(TABULAR, into.any(2).mean(0).round(4).tolist())),
            "node into unit": dict(zip(TABULAR, out_of.any(2).mean(0).round(4).tolist())),
            "tabular edges": adj[:, :t, :t].mean(0).round(4).tolist()}


def load_chart(path, n_train, n_held, ids=None):
    c = np.load(path)
    train, held = c["code_train"], c["code_heldout"]
    if train.shape[:2] != (2, n_train) or held.shape[:2] != (2, n_held):
        raise SystemExit(f"{Path(path).name}: its rows differ from its parent's subjects")
    # charts written since the 3 Dec code audit carry their subjects' IDs; older ones only their row counts
    if ids is not None and "ids_train" in c.files:
        same = [np.array_equal(c[f"ids_{part}"].astype(str), i) for part, i in zip(("train", "heldout"), ids)]
        if not all(same):
            raise SystemExit(f"{Path(path).name}: its rows are not its parent's subjects in its parent's order")
    return train, held


def shared_directions(path, u):
    """An untrained twin's top-u shared T1-FLAIR directions: the chart step's first stage as stage 90 ran it
    (adni_width.unseen_variates: its split, standardization and CCA on the fitting rows, rng seed 0) without its keep
    test, so the twin has as many units as its pick's chart. Returns (2, n_train, u), (2, n_heldout, u) and the
    directions' training canonical correlations."""
    import adni_width as W
    import chart_check as C

    d = np.load(path)
    train, heldout = d["code_train"].astype(np.float64), W.heldout_of(d).astype(np.float64)
    W.set_held(train.shape[1])
    order = np.random.default_rng(0).permutation(train.shape[1])
    fit = order[: -C.HELD]
    mean, sd = train[:, fit].mean(1, keepdims=True), train[:, fit].std(1, keepdims=True)
    z_train, z_test = (train - mean) / sd, (heldout - mean) / sd
    wa, wb, rho = C.cca(z_train[0, fit], z_train[1, fit])
    w = [wa[:, :u], wb[:, :u]]
    u_train = np.stack([z_train[v] @ w[v] for v in range(2)])
    u_test = np.stack([z_test[v] @ w[v] for v in range(2)])
    m, s = u_train[:, fit].mean(1, keepdims=True), u_train[:, fit].std(1, keepdims=True)
    return (u_train - m) / s, (u_test - m) / s, [round(float(r), 4) for r in rho[:u]]


def prepare(scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts):
    """Fill STATE with each subset/pick/kind/view's normal scores; returns the counts, pick names, widths and the
    twins' canonical correlations."""
    rows, counts = tabular(scans, manifest, demographics, apoe, plasma, mmse)
    print("subjects: " + ", ".join(f"{k} {v}" for k, v in counts.items()), flush=True)
    _, (ids_train, ids_held) = A.representations(codes, floors, [], None)  # the shared subject order, checked
    names = {u: A.PICKS[u][0] for u in RULED}
    blocks, twin_rho = {}, {}
    for u, name in names.items():
        code = load_chart(charts[name], len(ids_train), len(ids_held), (ids_train, ids_held))
        train, held, twin_rho[u] = shared_directions(floors[name], code[0].shape[2])
        blocks[u] = {"code": code, "twin": (train, held)}
    widths = {u: {kind: int(b[0].shape[2]) for kind, b in kinds.items()} for u, kinds in blocks.items()}
    prepare_state(rows, counts, (ids_train, ids_held), blocks)
    return counts, names, widths, twin_rho


def prepare_state(rows, counts, ids, blocks):
    """Put subject-matched tabular and representation rows in the shared graph state."""
    ids_train, ids_held = ids
    STATE.clear()
    for subset in SUBSETS:
        pos = [(i, s, "train") for i, s in enumerate(ids_train)] + [(i, s, "heldout") for i, s in enumerate(ids_held)]
        pos = [p for p in pos if p[1] in rows and (subset == "all" or p[2] == "heldout")]
        tab = np.stack([rows[s] for _, s, _ in pos])
        counts[subset] = len(pos)
        for units in blocks:
            for kind in ("code", "twin"):
                train, held = blocks[units][kind]
                for v, view in enumerate(A.VIEWS):
                    img = np.stack([(train if part == "train" else held)[v, i] for i, _, part in pos])
                    STATE[f"{subset}/{units}/{kind}/{view}"] = normal_scores(np.column_stack([tab, img]))


def score(out, scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts, jobs=16, resamples=RESAMPLES):
    counts, names, widths, twin_rho = prepare(scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts)
    t = len(TABULAR)
    report = {"settings": {"tabular": list(TABULAR), "no incoming": list(NO_INCOMING), "disease": list(DISEASE),
                           "versions": list(VERSIONS), "window": WINDOW, "alpha": ALPHA, "alphas": list(ALPHAS),
                           "resamples": resamples, "picks": names, "widths": widths, "views": list(A.VIEWS),
                           "twin": "top shared directions (the chart step's first stage without its keep test)",
                           "twin training canonical correlations": twin_rho},
              "counts": counts, "graphs": {}}
    tasks = [(key, version, alpha, b) for key in STATE for version in VERSIONS for alpha in ALPHAS
             if key.startswith("all/") or alpha == ALPHA for b in range(-1, resamples)]
    results = {}
    with mp.get_context("fork").Pool(jobs) as pool:
        for i, (task, g) in enumerate(pool.imap_unordered(job, tasks, chunksize=4)):
            results[task] = g
            if (i + 1) % 500 == 0:
                print(f"{i + 1} of {len(tasks)} graphs", flush=True)
    for key, z in STATE.items():
        labels = list(TABULAR) + [f"u{k}" for k in range(z.shape[1] - t)]
        for version in VERSIONS:
            for alpha in ALPHAS:
                if (key, version, alpha, -1) not in results:
                    continue
                full = results[(key, version, alpha, -1)]
                entry = summarize([results[(key, version, alpha, b)] for b in range(resamples)], t)
                entry.update({"n": len(z), "units": z.shape[1] - t, "full sample": {
                    "edges": [e for e in edges_of(full, labels) if not (e[0] == "u" and e.split()[-1][0] == "u")],
                    "image edges": int(np.triu(full[t:, t:] != 0).sum())}})
                report["graphs"][f"{key}/{version}@{alpha}"] = entry
    report["rules"] = {version: rules(report, version) for version in VERSIONS}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def full(out, scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts, jobs=16):
    """Described (added 3 Dec about 12:00 for the figure, after the read): every edge of the full-sample graphs,
    the edges among image units included, which score() only counts. The same deterministic PC on the same data, so
    the edges touching a tabular node must equal score()'s."""
    counts, names, widths, _ = prepare(scans, manifest, demographics, apoe, plasma, mmse, codes, floors, charts)
    tasks = [(key, version, alpha, -1) for key in STATE for version in VERSIONS for alpha in ALPHAS
             if key.startswith("all/") or alpha == ALPHA]
    report = {"counts": counts, "widths": widths, "tabular": list(TABULAR), "graphs": {}}
    with mp.get_context("fork").Pool(jobs) as pool:
        for (key, version, alpha, _), g in pool.imap_unordered(job, tasks):
            labels = list(TABULAR) + [f"u{k}" for k in range(STATE[key].shape[1] - len(TABULAR))]
            report["graphs"][f"{key}/{version}@{alpha}"] = {"nodes": labels, "edges": edges_of(g, labels)}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def rules(report, version, subset="all", alpha=ALPHA):
    deltas = {}
    for units in RULED:
        for view in A.VIEWS:
            g = report["graphs"]
            code = g[f"{subset}/{units}/code/{view}/{version}@{alpha}"]["f"]
            twin = g[f"{subset}/{units}/twin/{view}/{version}@{alpha}"]["f"]
            deltas[f"{units}/{view}"] = round(sum(code[v] - twin[v] for v in DISEASE), 4)
    low = sum(d < FAILS for d in deltas.values())
    verdict = "works" if all(d >= WORKS for d in deltas.values()) else "fails" if low >= 2 else "unresolved"
    return {"B1": verdict, "delta": deltas}


def read(path, summary=None):
    r = json.loads(Path(path).read_text())
    lines = [f"== Stage 115: causal discovery with blood biomarkers and MMSE; each code against its untrained twin "
             f"(causal-learn PC, Fisher-z on normal scores; {r['settings']['resamples']} resamples)",
             "   subjects: " + ", ".join(f"{k} {v}" for k, v in r["counts"].items()),
             "   image block: each pick's method chart against its untrained twin's top shared directions at the same "
             "width: " + "; ".join(f"{u}-unit pick: chart {w['code']} units, twin {w['twin']} units"
                                  for u, w in r["settings"]["widths"].items())]
    cols = " ".join(f"{v:>9s}" for v in TABULAR)
    for version in VERSIONS:
        for subset in SUBSETS:
            for alpha in ALPHAS:
                if subset == "heldout" and alpha != ALPHA:
                    continue
                lines.append(f"\n-- {version}, {subset}, alpha {alpha}: link frequency f | units touched | arrow "
                             f"unit -> node | arrow node -> unit")
                lines.append("   " + " " * 22 + cols)
                for units in RULED:
                    for view in A.VIEWS:
                        for kind in ("code", "twin"):
                            e = r["graphs"][f"{subset}/{units}/{kind}/{view}/{version}@{alpha}"]
                            lines.append(f"   {units}/{kind}/{view:6s} (n {e['n']:4d}) "
                                         + " ".join(f"{e['f'][v]:9.2f}" for v in TABULAR))
                            for k, fmt in (("units touched", "9.1f"), ("unit into node", "9.2f"),
                                           ("node into unit", "9.2f")):
                                lines.append("   " + " " * 22 + " ".join(f"{e[k][v]:{fmt}}" for v in TABULAR))
    for version in VERSIONS:
        b1 = r["rules"][version]
        lines.append(f"\nB1 ({version}), the code links disease variables its twin does not (delta = sum over "
                     f"{', '.join(DISEASE)} of f(code) - f(twin); works if >= {WORKS} in all 4, fails if < {FAILS} in "
                     f"2 or more): {b1['B1']} | " + " ".join(f"{k} {v:+.2f}" for k, v in b1["delta"].items()))
    for version in VERSIONS:
        lines.append(f"\nfull-sample graphs ({version}; all subjects, alpha .01), edges touching a tabular node:")
        for units in RULED:
            for view in A.VIEWS:
                for kind in ("code", "twin"):
                    e = r["graphs"][f"all/{units}/{kind}/{view}/{version}@{ALPHA}"]
                    lines.append(f"   {units}/{kind}/{view}: {e['full sample']['image edges']} edges among units; "
                                 + "; ".join(e["full sample"]["edges"]))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return {v: r["rules"][v]["B1"] for v in VERSIONS}


def named(pairs):
    return dict(p.split("=", 1) for p in pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    for name in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        s.add_argument(f"--{name}", type=Path, required=True)
    s.add_argument("--codes", nargs="+", required=True)
    s.add_argument("--floors", nargs="+", required=True)
    s.add_argument("--charts", nargs="+", required=True)
    s.add_argument("--jobs", type=int, default=16)
    s.add_argument("--resamples", type=int, default=RESAMPLES)
    f = sub.add_parser("full")
    f.add_argument("out", type=Path)
    for name in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        f.add_argument(f"--{name}", type=Path, required=True)
    f.add_argument("--codes", nargs="+", required=True)
    f.add_argument("--floors", nargs="+", required=True)
    f.add_argument("--charts", nargs="+", required=True)
    f.add_argument("--jobs", type=int, default=16)
    r = sub.add_parser("read")
    r.add_argument("report", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse, named(a.codes), named(a.floors),
              named(a.charts), a.jobs, a.resamples)
        read(a.out)
    elif a.cmd == "full":
        full(a.out, a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse, named(a.codes), named(a.floors),
             named(a.charts), a.jobs)
    else:
        read(a.report, a.summary)


if __name__ == "__main__":
    sys.exit(main())
