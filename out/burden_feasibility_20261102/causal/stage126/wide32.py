"""Stage 126 (rules in HANDOFF section 6, written 4 Dec about 15:10, before this code ran): stages 118-124's biomarker
analyses on the 64- and 256-unit codes with 32 shared directions instead of 14 (stage 118's construction, views
reduced to 32 components, all 32 canonical directions kept), against stage 124's 14-unit autoencoder. The user asked
"can we run the contrastive model at more units", then chose "first use more directions, and then also train wider
than 256".

Per group (c64, c256), stage 124's analyses (ae_graph's task runner, unchanged): stage 117's marker tests (full sample
and subsamples), part S (p-tau217 against the image given age, sex and each other node), stage 121's graphs
(spline_graph.score_prepared) and stage 119's (sink_graph.score_prepared).

    python wide32.py score OUT_DIR --group c64|c256 --scans CSV --manifest CSV --demographics CSV --apoe CSV \
        --plasma CSV --mmse CSV --codes LABEL=NPZ ... --floors LABEL=NPZ ... [--jobs 30] [--subsamples 50]
    python wide32.py read DIR [--summary TXT] [--reference GROUP=STAGE118_GRAPHS_JSON ...]
    python wide32.py rules DIR --stage118 GROUP=JSON ... --stage119 GROUP=JSON ... --stage121 GROUP=JSON ... \
        --ae STAGE124_AE_JSON [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import ae_graph as AG

S, G, SP, SG = AG.S, AG.G, AG.SP, AG.SG
WG = SG.WG
WIDTH, COMPONENTS = 32, 32
GROUPS = ("c64", "c256")
VIEWS = AG.VIEWS
PLASMA = ("ptau217", "ab42_40", "nfl", "gfap")
ADDED, BEFORE, TWINS = 5, 3, 1  # rule M: at least 5 of 6 at 32 directions, at most 3 at 14, twins at most 1
BOTH = ("solid", "majority")  # rule D


def score(out_dir, group, counts, labels, directions, jobs=30, subsamples=S.SUBSAMPLES):
    d = Path(out_dir) / group
    d.mkdir(parents=True, exist_ok=True)
    keys = list(G.STATE)
    tasks = [("B", k, kind, b) for kind in S.TESTS for k in keys for b in range(-1, subsamples)]
    tasks += [("S", k, kind, -1) for kind in S.TESTS for k in keys if k.startswith("all/")]
    results = AG.pool_run(tasks, jobs)
    extra = {"width": WIDTH, "components": COMPONENTS}
    report = {"settings": {"group": group, "labels": labels, "markers": list(S.MARKERS), "alpha": S.ALPHA,
                           "subsamples": subsamples, "sets": {n: list(x) for n, x in AG.SETS.items()}, **extra},
              "counts": counts, "directions": directions, "B": {}, "separation": {}}
    for k in keys:
        for kind in S.TESTS:
            full = results[("B", k, kind, -1)]
            report["B"][f"{k}/{kind}"] = {
                m: {c: {"p": float(full[m][c]),
                        "rejected": float(np.mean([results[("B", k, kind, b)][m][c] < S.ALPHA
                                                   for b in range(subsamples)]))}
                    for c in S.CONDITIONS} for m in S.MARKERS}
            if k.startswith("all/"):
                report["separation"][f"{k}/{kind}"] = results[("S", k, kind, -1)]
    (d / "s126.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{group}: markers and separation written", flush=True)
    SP.score_prepared(d / "s126_spline.json", group, counts, labels, extra, jobs, subsamples)
    print(f"{group}: stage 121's graphs written", flush=True)
    SG.score_prepared(d / "s126_sink.json", group, counts, labels, extra, SG.SINKS, jobs)
    print(f"{group}: stage 119's graphs written", flush=True)
    return report


def replica(directions, reference):
    """The first 14 directions' training canonical correlations against stage 118's."""
    ref = json.loads(Path(reference).read_text())["directions"]
    equal, differ = 0, []
    for label, kinds in directions.items():
        for kind, e in kinds.items():
            old = ref[label][kind]["train rho"]
            if e["train rho"][: len(old)] == old:
                equal += 1
            else:
                differ.append(f"{label}/{kind}")
    return {"equal": equal, "differ": differ}


def count(b, labels, kind, marker, test="kernel"):
    """Seed-views (labels x views) with p < alpha given age and sex."""
    return sum(b[f"all/{label}/{kind}/{view}/{test}"][marker]["age_sex"]["p"] < S.ALPHA
               for label in labels for view in VIEWS)


def read(directory, summary=None, references=None):
    lines = []
    for g in GROUPS:
        d = Path(directory) / g
        if not (d / "s126.json").exists():
            continue
        r = json.loads((d / "s126.json").read_text())
        labels = r["settings"]["labels"]
        lines += [f"== Stage 126, {g}: {WIDTH} shared directions (views reduced to {COMPONENTS} components)",
                  "   subjects: " + ", ".join(f"{k} {v}" for k, v in r["counts"].items())]
        if references and g in references:
            c = replica(r["directions"], references[g])
            lines.append(f"   replica (first 14 directions' training rho against stage 118): {c['equal']} equal, "
                         f"{len(c['differ'])} differ" + (": " + ", ".join(c["differ"]) if c["differ"] else ""))
        for label in labels:
            for kind in ("code", "twin"):
                e = r["directions"][label][kind]
                lines.append(f"   {label:9s} {kind}: would keep {e['would keep']} of {WIDTH}; held agreement 15-32: "
                             + " ".join(f"{a:.2f}" for a in e["held agreement"][14:]))
        lines.append("   seed-views with p < .01 given age and sex (kernel | linear), code / twin:")
        for m in S.MARKERS:
            lines.append(f"     {m:8s} " + " / ".join(f"{count(r['B'], labels, kind, m)}|"
                                                     f"{count(r['B'], labels, kind, m, 'linear')}"
                                                     for kind in ("code", "twin")) + f" of {2 * len(labels)}")
        for test in S.TESTS:
            lines.append(f"   p-tau217 against the image, {test} test, given age, sex and:")
            lines += AG.sep_table(r["separation"], test)
        SP.read(d / "s126_spline.json", d / "s126_spline.txt")
        SG.read(d / "s126_sink.json", d / "s126_sink.txt", d / "s126_consensus.json")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def image_edges(cons, kind):
    """{marker: tier} for the plasma markers' edges with the image in one consensus (PC, all subjects, sink)."""
    out = {}
    for e in cons["sink"]["pc"]["all"][kind]:
        pair = {e["a"], e["b"]}
        if "image" in pair and (pair - {"image"}) & set(PLASMA):
            out[(pair - {"image"}).pop()] = e["tier"]
    return out


def rules(directory, stage118, stage119, stage121, ae, summary=None):
    ae_b = json.loads(Path(ae).read_text())["B"]
    lacks = {m: all(ae_b[f"all/ae64/code/{v}/kernel"][m]["age_sex"]["p"] >= S.ALPHA for v in VIEWS) for m in PLASMA}
    report = {"replica": {}, "M": {}, "D": {}, "described": {}}
    lines = ["== Stage 126 rules (32 directions against 14; the autoencoder at 14 units)"]
    for g in GROUPS:
        d = Path(directory) / g
        r = json.loads((d / "s126.json").read_text())
        labels = r["settings"]["labels"]
        old = json.loads(Path(stage118[g]).read_text())
        report["replica"][g] = replica(r["directions"], stage118[g])
        m_rows, added = {}, []
        for m in PLASMA:
            n32, n14 = count(r["B"], labels, "code", m), count(old["B"], labels, "code", m)
            t32 = count(r["B"], labels, "twin", m)
            is_added = n32 >= ADDED and n14 <= BEFORE and t32 <= TWINS
            m_rows[m] = {"code at 32": n32, "code at 14": n14, "twins at 32": t32, "of": 2 * len(labels),
                         "added": is_added, "autoencoder lacks it": lacks[m]}
            if is_added:
                added.append(m + (" (the autoencoder lacks it)" if lacks[m] else ""))
        report["M"][g] = {"markers": m_rows, "verdict": ", ".join(added) or "nothing new"}
        cons32 = json.loads((d / "s126_consensus.json").read_text())["consensus"]
        cons14 = json.loads(Path(stage119[g]).read_text())["consensus"]
        code32, twin32, code14 = image_edges(cons32, "code"), image_edges(cons32, "twin"), image_edges(cons14, "code")
        new = [m for m, t in code32.items() if t in BOTH and twin32.get(m) not in SG.TIERS]
        report["D"][g] = {"code at 32": code32, "twin at 32": twin32, "code at 14": code14,
                          "verdict": ", ".join(new) or "none"}
        sp32 = json.loads((d / "s126_spline.json").read_text())
        sp14 = json.loads(Path(stage121[g]).read_text())
        shares = {f"{node} {mode}": {"32": SP.share(sp32, "pc", mode, "all", "code", node),
                                     "14": SP.share(sp14, "pc", mode, "all", "code", node)}
                  for node in ("nfl", "mmse") for mode in SP.MODES}
        linked = [k for k, p in r["separation"].items() if "/code/" in k and k.endswith("/kernel") and p["age, sex"] < S.ALPHA]
        sep = {n: (round(float(np.mean([r["separation"][k][n] >= S.ALPHA for k in linked])), 3) if linked else None)
               for n in ("+ nfl", "+ mmse", "+ nfl, mmse", "+ all six")}
        report["described"][g] = {"shares": shares, "separation keys": len(linked), "separation": sep}
        rep = report["replica"][g]
        lines += [f"-- {g}: replica {rep['equal']} equal, {len(rep['differ'])} differ",
                  "   M, trained seed-views with kernel p < .01 given age and sex, 32 directions (14), twins at 32: "
                  + "; ".join(f"{m} {v['code at 32']} ({v['code at 14']}), twins {v['twins at 32']}"
                              for m, v in m_rows.items()) + f" of {2 * len(labels)}  => {report['M'][g]['verdict']}",
                  "   D, plasma markers at the image (PC, all subjects, MMSE as a sink), trained at 32 | twin at 32 | "
                  f"trained at 14: {code32 or '-'} | {twin32 or '-'} | {code14 or '-'}  => {report['D'][g]['verdict']}",
                  "   shares of subsamples at the image, 32 (14): " + "; ".join(
                      f"{k} {v['32']:.2f} ({v['14']:.2f})" for k, v in shares.items()),
                  f"   part S over {len(linked)} trained keys linked to p-tau217: " + "; ".join(
                      f"{n[2:]} {v:.2f}" for n, v in sep.items() if v is not None)]
    out = Path(directory) / "rules.json"
    out.write_text(json.dumps(report, indent=1, default=str) + "\n")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--group", choices=GROUPS, required=True)
    for name in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        s.add_argument(f"--{name}", type=Path, required=True)
    for name in ("codes", "floors"):
        s.add_argument(f"--{name}", nargs="+", required=True)
    s.add_argument("--jobs", type=int, default=30)
    s.add_argument("--subsamples", type=int, default=S.SUBSAMPLES)
    r = sub.add_parser("read")
    r.add_argument("directory", type=Path)
    r.add_argument("--summary", type=Path)
    r.add_argument("--reference", nargs="+", help="GROUP=stage 118's graphs.json")
    u = sub.add_parser("rules")
    u.add_argument("directory", type=Path)
    for name in ("stage118", "stage119", "stage121"):
        u.add_argument(f"--{name}", nargs="+", required=True)
    u.add_argument("--ae", type=Path, required=True, help="stage 124's s124_ae.json")
    u.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "score":
        codes, floors = G.named(a.codes), G.named(a.floors)
        counts, directions = WG.prepare(a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse, codes, floors,
                                        WIDTH, COMPONENTS)
        score(a.out, a.group, counts, list(codes), directions, a.jobs, a.subsamples)
    elif a.cmd == "read":
        read(a.directory, a.summary, SP.named(a.reference) if a.reference else None)
    else:
        rules(a.directory, SP.named(a.stage118), SP.named(a.stage119), SP.named(a.stage121), a.ae, a.summary)


if __name__ == "__main__":
    sys.exit(main())
