"""Stage 124 (rules in HANDOFF section 6, written 4 Dec about 12:05, before this code ran): stage 120's 64^3
autoencoder through stages 117-121's analyses, and what separates p-tau217 from the image in every group. The user
asked "why is ptau not related to the image? also can we compare the autoencoder codes with this graph", then said
"yeah" to this plan.

Part A (command ae): stage 120's trained and untrained autoencoder, loaded as stage 120's compare.py loads them (label
ae64; kind code = trained, twin = untrained), through
    stage 117's marker tests (unchanged), full sample and subsamples;
    a replica of stage 120's linear-test link frequencies (PC, age as one column), to be checked against its graphs.csv;
    stage 121's graphs (spline_graph.score_prepared, unchanged) and stage 119's (sink_graph.score_prepared, unchanged);
    part S on its keys.
Part S (command separate, per contrastive group as stages 119 and 121 prepare it): p of p-tau217 against the image
given age (spline) and sex, then with each other node added in turn, NfL and MMSE together, and all six; kernel and
linear test, the added nodes as single columns, as in stage 117's marker tests.

    python ae_graph.py ae OUT_DIR --scans CSV --manifest CSV --demographics CSV --apoe CSV --plasma CSV --mmse CSV \
        --parent NPZ --trained NPZ --untrained NPZ [--reference-counts JSON] [--jobs 30] [--subsamples 50]
    python ae_graph.py separate OUT.json --group charts|refs|c64|c256 --scans CSV ... --codes LABEL=NPZ ... \
        --floors LABEL=NPZ ... [--charts LABEL=NPZ ...] [--jobs 30]
    python ae_graph.py read DIR [--summary TXT] [--stage120 GRAPHS_CSV]
    python ae_graph.py rules DIR --stage120 GRAPHS_CSV --part-b GROUP=JSON ... [--summary TXT]
"""

import argparse
import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

import age_check as S
import full_graph as FG
import sink_graph as SG
import spline_graph as SP

G, B = S.G, S.B
A = G.A
LABEL = "ae64"
PARENT = 20  # stage 120's compare.py: the 20-unit seed-42 export fixes the shared subject order
UNITS = 14
GROUPS = ("charts", "refs", "c64", "c256")
VIEWS = ("T1", "FLAIR")
ADDED = ("education", "apoe4", "ab42_40", "nfl", "gfap", "mmse")
SETS = {"age, sex": (), **{f"+ {x}": (x,) for x in ADDED}, "+ nfl, mmse": ("nfl", "mmse"), "+ all six": ADDED}
EXPLAINS = 0.75  # rule S
KEEP, DROP, NO_LINK = SP.KEEP, SP.DROP, 0.10  # rule F


def separation(z, kind):
    """p of p-tau217 against the image given age (spline), sex and each set's nodes (single columns)."""
    image, ptau = z[:, S.IMAGE:], z[:, [G.TABULAR.index("ptau217")]]
    base = [S.rcs(z[:, S.AGE]), z[:, [S.MALE]]]
    return {name: float(S.test_p(kind, image, ptau, np.column_stack(base + [z[:, [G.TABULAR.index(x)]] for x in add])))
            for name, add in SETS.items()}


def job(task):
    part, key, kind, b = task
    z = G.STATE[key]
    zb = z if b < 0 else z[B.subsample(len(z), b)]
    if part == "B":
        return task, S.marker_tests(zb, kind)
    if part == "R":
        g = FG.discover(zb, "pc", "linear", "single")
        return task, [bool(g[i, S.IMAGE] != 0) for i in range(S.IMAGE)]
    return task, separation(zb, kind)


def pool_run(tasks, jobs):
    tasks = sorted(tasks, key=lambda t: t[2] != "kernel")  # the slow kernel tasks first
    results = {}
    with mp.get_context("fork").Pool(max(1, min(jobs, len(tasks)))) as pool:
        for i, (task, value) in enumerate(pool.imap_unordered(job, tasks, chunksize=2)):
            results[task] = value
            if (i + 1) % 200 == 0 or i + 1 == len(tasks):
                print(f"{i + 1} of {len(tasks)} tasks", flush=True)
    return results


def prepare_ae(scans, manifest, demographics, apoe, plasma, mmse, parent, trained, untrained):
    """Stage 120's compare.py's loading: the autoencoder and its untrained network as one label's code and twin."""
    name = A.PICKS[PARENT][0]
    reps, ids = A.representations({name: parent, "autoencoder": trained}, {"autoencoder": untrained}, [], None)
    code, twin = (reps[k][3:] for k in ("autoencoder", "autoencoder" + A.UNTRAINED))
    if any(x.shape != (2, n, UNITS) or not np.isfinite(x).all()
           for rep in (code, twin) for x, n in zip(rep, map(len, ids))):
        raise SystemExit(f"expected finite {UNITS}-unit codes on the same two views and subject rows")
    rows, counts = G.tabular(scans, manifest, demographics, apoe, plasma, mmse)
    G.prepare_state(rows, counts, ids, {LABEL: {"code": code, "twin": twin}})
    return counts, [LABEL], {"autoencoder": {"trained": Path(trained).name, "untrained": Path(untrained).name,
                                             "units": UNITS}}


def score_ae(out_dir, counts, labels, extra, jobs=30, subsamples=S.SUBSAMPLES):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = list(G.STATE)
    tasks = [("B", k, kind, b) for kind in S.TESTS for k in keys for b in range(-1, subsamples)]
    tasks += [("R", k, "linear", b) for k in keys for b in range(-1, subsamples)]
    tasks += [("S", k, kind, -1) for kind in S.TESTS for k in keys if k.startswith("all/")]
    results = pool_run(tasks, jobs)
    report = {"settings": {"label": LABEL, "labels": labels, "markers": list(S.MARKERS), "alpha": S.ALPHA,
                           "subsamples": subsamples, "fraction": B.FRACTION,
                           "sets": {n: list(x) for n, x in SETS.items()}, **extra},
              "counts": counts, "B": {}, "replica": {}, "separation": {}}
    for k in keys:
        for kind in S.TESTS:
            full = results[("B", k, kind, -1)]
            report["B"][f"{k}/{kind}"] = {
                m: {c: {"p": float(full[m][c]),
                        "rejected": float(np.mean([results[("B", k, kind, b)][m][c] < S.ALPHA
                                                   for b in range(subsamples)]))}
                    for c in S.CONDITIONS} for m in S.MARKERS}
        adj = np.array([results[("R", k, "linear", b)] for b in range(subsamples)], dtype=float)
        report["replica"][k] = {"f": dict(zip(G.TABULAR, adj.mean(0).round(4).tolist())),
                                "full sample": dict(zip(G.TABULAR, results[("R", k, "linear", -1)]))}
        if k.startswith("all/"):
            for kind in S.TESTS:
                report["separation"][f"{k}/{kind}"] = results[("S", k, kind, -1)]
    (out_dir / "s124_ae.json").write_text(json.dumps(report, indent=1) + "\n")
    print("markers, replica and separation written", flush=True)
    SP.score_prepared(out_dir / "s124_ae_spline.json", LABEL, counts, labels, extra, jobs, subsamples)
    print("stage 121's graphs written", flush=True)
    SG.score_prepared(out_dir / "s124_ae_sink.json", LABEL, counts, labels, extra, SG.SINKS, jobs)
    print("stage 119's graphs written", flush=True)
    return report


def separate_prepared(out, group, counts, labels, jobs=30):
    tasks = [("S", k, kind, -1) for kind in S.TESTS for k in G.STATE if k.startswith("all/")]
    results = pool_run(tasks, jobs)
    report = {"settings": {"group": group, "labels": labels, "alpha": S.ALPHA,
                           "sets": {n: list(x) for n, x in SETS.items()}},
              "counts": counts,
              "separation": {f"{k}/{kind}": results[(part, k, kind, b)] for part, k, kind, b in sorted(tasks)}}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def replica(ae, stage120_csv):
    """Our PC (linear, age as one column) link frequencies against stage 120's graphs.csv (linear, knowledge)."""
    column = {"code": "autoencoder", "twin": "untrained_autoencoder"}
    equal, differ = 0, []
    with open(stage120_csv) as f:
        for row in csv.DictReader(f):
            if row["test"] != "linear" or row["graph"] != "knowledge":
                continue
            for kind, col in column.items():
                ours = ae["replica"][f"{row['subset']}/{LABEL}/{kind}/{row['view']}"]["f"][row["factor"]]
                if abs(ours - float(row[col])) < 1e-6:
                    equal += 1
                else:
                    differ.append(f"{row['subset']}/{kind}/{row['view']}/{row['factor']}: {ours} vs {row[col]}")
    return {"equal": equal, "differ": differ}


def sep_table(seps, kind):
    names = list(SETS)
    lines = ["      " + " ".join(f"{n:>12s}" for n in names)]
    for key, p in seps.items():
        if key.endswith(f"/{kind}"):
            lines.append(f"   {key[: -len(kind) - 1]:24s} " + " ".join(f"{p[n]:12.1e}" for n in names))
    return lines


def read(directory, summary=None, stage120=None):
    d = Path(directory)
    lines = []
    path = d / "s124_ae.json"
    if path.exists():
        ae = json.loads(path.read_text())
        lines += [f"== Stage 124 A: {LABEL} (stage 120's autoencoder: code = trained, twin = untrained)",
                  "   subjects: " + ", ".join(f"{k} {v}" for k, v in ae["counts"].items())]
        if stage120:
            c = replica(ae, stage120)
            lines.append(f"   replica (PC, linear, age as one column) against stage 120's graphs.csv: {c['equal']} equal, "
                         f"{len(c['differ'])} differ" + (": " + "; ".join(c["differ"][:12]) if c["differ"] else ""))
        for subset in G.SUBSETS:
            lines.append(f"\n-- {subset}: the image against each marker; p marginal | given age (spline) and sex")
            for kind in ("code", "twin"):
                for view in VIEWS:
                    for test in S.TESTS:
                        e = ae["B"][f"{subset}/{LABEL}/{kind}/{view}/{test}"]
                        lines.append(f"   {test:6s} {kind}/{view:5s} " + " ".join(
                            f"{m} {e[m]['marginal']['p']:.0e}|{e[m]['age_sex']['p']:.0e}" for m in S.MARKERS))
        for test in S.TESTS:
            lines.append(f"\n-- {LABEL}, p-tau217 against the image, {test} test, given age, sex and:")
            lines += sep_table(ae["separation"], test)
    for g in GROUPS:
        path = d / f"s124_sep_{g}.json"
        if path.exists():
            sep = json.loads(path.read_text())
            for test in S.TESTS:
                lines.append(f"\n-- {g}, p-tau217 against the image, {test} test, given age, sex and:")
                lines += sep_table(sep["separation"], test)
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    if (d / "s124_ae_spline.json").exists():
        SP.read(d / "s124_ae_spline.json", d / "s124_ae_spline.txt")
    if (d / "s124_ae_sink.json").exists():
        SG.read(d / "s124_ae_sink.json", d / "s124_ae_sink.txt", d / "s124_ae_consensus.json")


def rules(directory, stage120, part_b, out=None, summary=None):
    """Rules P, F and S, the replica and part S's age-and-sex check. part_b: group -> stage 117's age_check.json
    (charts) or stage 118's graphs.json (the others), whose part B holds p-tau217's age-and-sex p."""
    d = Path(directory)
    ae = json.loads((d / "s124_ae.json").read_text())
    sp = json.loads((d / "s124_ae_spline.json").read_text())
    rep = replica(ae, stage120)
    pv = {v: ae["B"][f"all/{LABEL}/code/{v}/kernel"]["ptau217"]["age_sex"]["p"] for v in VIEWS}
    hits = sum(p < S.ALPHA for p in pv.values())
    rule_p = {"p": pv, "verdict": "the autoencoder carries it too" if hits == 2 else
              "contrastive-specific" if hits == 0 else "mixed"}
    before = SP.share(sp, "pc", "spline", "all", "code", "nfl")
    after = SP.share(sp, "pc", "allspline", "all", "code", "nfl")
    rule_f = {"spline": before, "allspline": after,
              "verdict": "no link" if before < NO_LINK else "survives" if after >= KEEP * before
              else "artefact" if after <= DROP * before else "partly"}
    seps, check = {}, {"compared": 0, "largest relative gap": 0.0}
    for g in GROUPS:
        sep = json.loads((d / f"s124_sep_{g}.json").read_text())["separation"]
        seps[g] = sep
        ref = json.loads(Path(part_b[g]).read_text())["B"]
        for key, p in sep.items():
            old = ref[key]["ptau217"]["age_sex"]["p"]
            gap = abs(p["age, sex"] - old) / max(abs(old), 1e-300)
            check["compared"] += 1
            check["largest relative gap"] = max(check["largest relative gap"], gap)
    linked = {g: [k for k, p in sep.items() if "/code/" in k and k.endswith("/kernel") and p["age, sex"] < S.ALPHA]
              for g, sep in seps.items()}
    keys = [(g, k) for g in GROUPS for k in linked[g]]
    shares = {n: (round(float(np.mean([seps[g][k][n] >= S.ALPHA for g, k in keys])), 3) if keys else None)
              for n in SETS if n != "age, sex"}
    single = [f"+ {x}" for x in ADDED]
    explained = [n for n in single if shares[n] is not None and shares[n] >= EXPLAINS]
    verdict = ("no key to explain" if not keys else ("explained by " + ", ".join(n[2:] for n in explained)) if explained
               else "jointly" if shares["+ all six"] >= EXPLAINS else "not explained")
    by_group = {g: {n: (round(float(np.mean([seps[g][k][n] >= S.ALPHA for k in linked[g]])), 3) if linked[g] else None)
                    for n in SETS if n != "age, sex"} for g in GROUPS}
    report = {"replica": rep, "age-and-sex check": check, "P": rule_p, "F": rule_f,
              "S": {"keys": len(keys), "linked keys": linked, "shares": shares, "by group": by_group, "verdict": verdict}}
    out = Path(out) if out else d / "rules.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    lines = ["== Stage 124 rules",
             f"   replica against stage 120 (PC, linear, age as one column): {rep['equal']} equal, {len(rep['differ'])} differ"
             + (": " + "; ".join(rep["differ"][:8]) if rep["differ"] else ""),
             f"   part S's age-and-sex p against stages 117 and 118: {check['compared']} keys, largest relative gap "
             f"{check['largest relative gap']:.1e}",
             f"   P, p-tau217 beyond age and sex (kernel, all subjects, trained autoencoder): "
             + ", ".join(f"{v} p = {p:.1e}" for v, p in pv.items()) + f"  => {rule_p['verdict']}",
             f"   F, NfL-image share, PC, trained autoencoder, spline -> allspline: {before:.2f} -> {after:.2f}  => "
             f"{rule_f['verdict']}",
             f"   S, over {len(keys)} trained contrastive keys with p-tau217 linked given age and sex (kernel): the share "
             "where adding the node brings p to .01 or above:",
             "      " + "; ".join(f"{n[2:]} {v:.2f}" for n, v in shares.items() if v is not None) + f"  => {verdict}"]
    for g in GROUPS:
        if linked[g]:
            lines.append(f"      {g:6s} ({len(linked[g])} keys): " + "; ".join(
                f"{n[2:]} {v:.2f}" for n, v in by_group[g].items()))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return report


def tables(a):
    return a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("ae")
    e.add_argument("out", type=Path)
    s = sub.add_parser("separate")
    s.add_argument("out", type=Path)
    s.add_argument("--group", choices=GROUPS, required=True)
    for q in (e, s):
        for name in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
            q.add_argument(f"--{name}", type=Path, required=True)
        q.add_argument("--jobs", type=int, default=30)
    for name in ("parent", "trained", "untrained"):
        e.add_argument(f"--{name}", type=Path, required=True)
    e.add_argument("--reference-counts", type=Path, help="a stage 121 report: its cohort counts must match")
    e.add_argument("--subsamples", type=int, default=S.SUBSAMPLES)
    for name in ("codes", "floors"):
        s.add_argument(f"--{name}", nargs="+", required=True)
    s.add_argument("--charts", nargs="+")
    r = sub.add_parser("read")
    r.add_argument("directory", type=Path)
    r.add_argument("--summary", type=Path)
    r.add_argument("--stage120", type=Path, help="stage 120's graphs.csv")
    u = sub.add_parser("rules")
    u.add_argument("directory", type=Path)
    u.add_argument("--stage120", type=Path, required=True)
    u.add_argument("--part-b", nargs="+", required=True, help="GROUP=stage 117's age_check.json or 118's graphs.json")
    u.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "ae":
        counts, labels, extra = prepare_ae(*tables(a), a.parent, a.trained, a.untrained)
        if a.reference_counts:
            ref = json.loads(a.reference_counts.read_text())["counts"]
            if ref != counts:
                raise SystemExit(f"the cohort differs from the reference's: {counts} against {ref}")
        score_ae(a.out, counts, labels, extra, a.jobs, a.subsamples)
    elif a.cmd == "separate":
        if (a.group == "charts") != bool(a.charts):
            raise SystemExit("--charts goes with --group charts, and only with it")
        charts = G.named(a.charts) if a.charts else None
        counts, labels, _ = SG.prepare(a.group, *tables(a), G.named(a.codes), G.named(a.floors), charts)
        separate_prepared(a.out, a.group, counts, labels, a.jobs)
    elif a.cmd == "read":
        read(a.directory, a.summary, a.stage120)
    else:
        rules(a.directory, a.stage120, SP.named(a.part_b), summary=a.summary)


if __name__ == "__main__":
    sys.exit(main())
