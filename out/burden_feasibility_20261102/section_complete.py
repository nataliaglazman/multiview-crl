"""Stage 92 A (rules in HANDOFF section 6, written 30 Nov before any of its runs): complete codes on the quarter bank,
the section included. No GPU.

A code is complete when it holds (pool_check.py detect's verdict, as every verdict) and reads the section at N >= .948
(stage 91's rule: section_readout's RBF SVM, 5-fold on the 1,000 test subjects, the mean of T1 and FLAIR) from its
stored-gauge pool export. Its rule width is the smallest charted width whose worst-direction 95% bound is at most .10,
else the widest (stage 84 B); its chart at that width + 1 is complete when that chart holds (chart_check's verdict)
and reads the section at N >= .948 from the codes chart_check --save kept.

  Rule A1: at least 8 of the cell's codes complete -> works; 5 or fewer -> fails; otherwise unresolved.
  Rule A2: every complete code's chart at its rule width + 1 complete -> works; half or fewer -> fails; otherwise
           unresolved (not testable without a complete code).

    python section_complete.py OUT.json --detect DETECT.json --charts CHART.json... [--cell c11_scb]
        [--compare DETECT87 SCORES91 --compare-cell c10_scb] > OUT.txt

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = 0.948  # stage 91's section threshold
CHARTS_DIR = HERE / "causal" / "stage82" / "charts"  # where chart_check.py --save keeps chart codes


def complete(holds, n_mean, t=T):
    return bool(holds) and n_mean >= t


def rule_a1(completes, total):
    n = sum(completes)
    return n, "works" if n >= 8 else "fails" if n <= 5 else "unresolved"


def rule_a2(chart_completes):
    if not chart_completes:
        return "not testable (no complete code)"
    n, k = sum(chart_completes), len(chart_completes)
    return "works" if n == k else "fails" if n <= k / 2 else "unresolved"


def chart_rows(paths):
    """label -> {units: (holds, worst bound, run)} from chart_check.py JSONs keyed 'u{U}_{label}'."""
    out = {}
    for path in paths:
        for key, row in json.loads(Path(path).read_text()).items():
            m = re.fullmatch(r"u(\d+)_(.+)", key)
            if not m:
                raise SystemExit(f"{path}: unexpected chart label {key}")
            out.setdefault(m[2], {})[int(m[1])] = {
                "holds": bool(row["chart"]["holds"]),
                "last": row["chart"]["last"],
                "bound": row["certificate"]["worst_upper95"],
                "key": key,
            }
    return out


def section_reads(code, labels):
    import section_readout as SR

    return [SR.svm(code[v], labels) for v in range(2)], [SR.logistic(code[v], labels) for v in range(2)]


def labels_of(run):
    import section_check

    args = json.loads((HERE / "runs" / run / "report.json").read_text())["args"]
    return section_check.sections_of(np.load(section_check.REPO / args["bank"] / "test_cells.npy", mmap_mode="r"))


def score(out, detect_path, chart_paths, cell, compare=None, compare_cell="c10_scb"):
    import adni_width as AW
    import pool_check

    rows = {k: r for k, r in json.loads(Path(detect_path).read_text())["rows"].items() if r["cell"] == cell}
    charts = chart_rows(chart_paths)
    report = {"cell": cell, "codes": {}}
    print(f"== {cell}: complete = holds and section N >= {T} (test subjects; N an RBF SVM, L logistic)")
    for label, r in sorted(rows.items(), key=lambda x: int(x[0].rsplit("_s", 1)[1])):
        labels = labels_of(r["run"])
        code = np.load(pool_check.POOL / f"{r['run']}.npz")["code_test"].astype(np.float64)
        n, lin = section_reads(code, labels)
        row = {
            "run": r["run"],
            "holds": r["holds"],
            "last": r["last"],
            "N": n,
            "L": lin,
            "complete": complete(r["holds"], float(np.mean(n))),
        }
        c = charts.get(label, {})
        if c:
            bounds = {u: x["bound"] for u, x in c.items()}
            width, band = AW.band(bounds)
            row.update(rule_width=width, band=band, bounds=bounds)
            plus = c.get(width + 1)
            if plus is not None:
                saved = CHARTS_DIR / f"{plus['key']}_u{width + 1}.npz"
                row["chart_plus_one"] = {"units": width + 1, "holds": plus["holds"], "last": plus["last"]}
                if saved.exists():
                    cn, cl = section_reads(np.load(saved)["code_test"].astype(np.float64), labels)
                    row["chart_plus_one"].update(N=cn, L=cl, complete=complete(plus["holds"], float(np.mean(cn))))
                else:
                    print(f"  {label}: no saved codes for its {width + 1}-unit chart ({saved.name}); section unread")
        report["codes"][label] = row
        p = row.get("chart_plus_one")
        print(
            f"  {label:12s} {'holds' if r['holds'] else 'fails'} (last {min(r['last']):+.2f})  N {n[0]:.3f}/{n[1]:.3f}  "
            f"L {lin[0]:.3f}/{lin[1]:.3f}: {'COMPLETE' if row['complete'] else 'not complete'}"
            + (f" | rule width {row['rule_width']} (band {AW.fmt_band(row['band'])})" if "rule_width" in row else "")
            + (
                f" | chart at {p['units']}: {'holds' if p['holds'] else 'fails'}"
                + (f", N {np.mean(p['N']):.3f}: {'complete' if p['complete'] else 'not complete'}" if "N" in p else "")
                if p
                else ""
            ),
            flush=True,
        )
    codes = report["codes"]
    n1, v1 = rule_a1([c["complete"] for c in codes.values()], len(codes))
    plus = [
        c["chart_plus_one"]["complete"]
        for c in codes.values()
        if c["complete"] and "complete" in c.get("chart_plus_one", {})
    ]
    v2 = rule_a2(plus)
    report.update(
        rule_a1={"complete": n1, "of": len(codes), "verdict": v1},
        rule_a2={"complete": sum(plus), "of": len(plus), "verdict": v2},
    )
    print(f"\nrule A1: {n1} of {len(codes)} codes complete: {v1}")
    print(f"rule A2: the chart at the rule's width + 1 complete in {sum(plus)} of {len(plus)} complete codes: {v2}")
    print(
        f"described: {sum(c['holds'] for c in codes.values())} of {len(codes)} hold by the old rule; section N mean "
        f"{np.mean([np.mean(c['N']) for c in codes.values()]):.3f}, L mean {np.mean([np.mean(c['L']) for c in codes.values()]):.3f}"
    )
    if compare:
        old = {k: r for k, r in json.loads(Path(compare[0]).read_text())["rows"].items() if r["cell"] == compare_cell}
        old_n = json.loads(Path(compare[1]).read_text())
        print(f"\n== {cell} against {compare_cell}, seed by seed (complete / holds; N)")
        for label, c in sorted(codes.items(), key=lambda x: int(x[0].rsplit("_s", 1)[1])):
            seed = label.rsplit("_s", 1)[1]
            o = next((k for k in old if k.endswith(f"_s{seed}")), None)
            if o is None:
                continue
            on = float(np.mean([old_n[o]["views"][v]["accuracy"]["N"] for v in (0, 1)]))
            oc = complete(old[o]["holds"], on)
            print(
                f"  s{seed}: {compare_cell} {'complete' if oc else 'holds' if old[o]['holds'] else 'fails'} (N {on:.3f})"
                f" -> {cell} {'complete' if c['complete'] else 'holds' if c['holds'] else 'fails'} (N {np.mean(c['N']):.3f})"
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--detect", type=Path, required=True)
    p.add_argument("--charts", nargs="*", default=[])
    p.add_argument("--cell", default="c11_scb")
    p.add_argument("--compare", nargs=2, default=None, metavar=("DETECT87", "SCORES91"))
    p.add_argument("--compare-cell", default="c10_scb")
    a = p.parse_args()
    score(a.out, a.detect, a.charts, a.cell, a.compare, a.compare_cell)


if __name__ == "__main__":
    sys.exit(main())
