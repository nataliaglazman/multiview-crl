"""Stage 125's reading (rules in HANDOFF section 6, written 4 Dec about 15:05, before any result): rule N (the scanner:
margins over label shuffles) and rule S (each view's own scan statistics, own minus other), the 64³ autoencoder
against the method's 14-unit chart, then every representation described, and whether the contrastive codes replicate
stage 106's audit.

    python summary.py AUDIT_JSON [--reference causal/stage106/audit.json]
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "stage106" / "audit.json"
VIEWS = ("T1", "FLAIR")
RULED = ("site", "t1_protocol", "adni4_protocol")  # stage 106's B1 labels
AUDITED = ("site", "t1_protocol", "flair_protocol", "adni4_protocol", "phase", "field_strength", "diagnosis")
STATS = ("noise", "spread", "skewness")
CHART, AUTOENCODER = "chart14", "ae64"
ORDER = ("c20_s42", "chart14", "twin20", "c16_s2", "chart11", "twin16", "ae64", "ae64_untrained", "ae16",
         "ae16_untrained")


def margin(row, name, view):
    cell = row["B"][view].get(name, {})
    return cell["balanced_accuracy"] - cell["null95"] if "balanced_accuracy" in cell else None


def rule_n(diffs):
    """diffs: label -> (T1, FLAIR) margin differences, autoencoder - chart."""
    if sum(all(d is not None and d >= 0.10 for d in pair) for pair in diffs.values()) >= 2:
        return "the reconstruction code reads the scanner more"
    if all(d is not None and abs(d) < 0.05 for pair in diffs.values() for d in pair):
        return "no difference"
    return "unresolved"


def rule_s(diffs):
    if all(d >= 0.10 for d in diffs):
        return "the reconstruction code keeps more of each view's own style"
    if all(abs(d) <= 0.03 for d in diffs):
        return "no difference"
    return "unresolved"


def largest_excess(row, view):
    return max(row["S"][view]["excess"].values())


def f(x):
    return "  –  " if x is None else f"{x:+.2f}"


def read(path, reference=REFERENCE):
    report = json.loads(Path(path).read_text())
    codes = report["codes"]
    lines = ["== Stage 125: acquisition nuisance in ADNI's codes, the 64³ autoencoder against the method's 14-unit chart",
             f"   same-visit subjects; margins are balanced accuracy minus the 95th percentile of 100 label shuffles; "
             f"T1 / FLAIR"]
    result = {}
    a, c = codes[AUTOENCODER], codes[CHART]
    lines.append("\n-- Rule N, the scanner: margin(autoencoder) − margin(chart)")
    diffs = {}
    for name in RULED:
        diffs[name] = tuple(None if margin(a, name, v) is None or margin(c, name, v) is None
                            else margin(a, name, v) - margin(c, name, v) for v in VIEWS)
        lines.append(f"  {name:15s} autoencoder {f(margin(a, name, 'T1'))} / {f(margin(a, name, 'FLAIR'))}, chart "
                     f"{f(margin(c, name, 'T1'))} / {f(margin(c, name, 'FLAIR'))}: difference "
                     f"{' / '.join(f(d) for d in diffs[name])}")
    result["N"] = rule_n(diffs)
    lines.append(f"rule N: {result['N']}")

    lines.append("\n-- Rule S, each view's own style: the largest excess (own − other R²) over noise, spread and skewness")
    s_diffs = [largest_excess(a, v) - largest_excess(c, v) for v in VIEWS]
    lines.append(f"  autoencoder {' / '.join(f(largest_excess(a, v)) for v in VIEWS)}, chart "
                 f"{' / '.join(f(largest_excess(c, v)) for v in VIEWS)}: difference {' / '.join(map(f, s_diffs))}")
    result["S"] = rule_s(s_diffs)
    lines.append(f"rule S: {result['S']}")

    lines.append("\n-- Described: scanner margins, T1 / FLAIR")
    lines.append("  " + f"{'':16s}" + "".join(f"{n:>16s}" for n in AUDITED))
    for label in ORDER:
        if label in codes:
            lines.append("  " + f"{label:16s}" + "".join(
                f"{f(margin(codes[label], n, 'T1')) + ' / ' + f(margin(codes[label], n, 'FLAIR')):>16s}" for n in AUDITED))
    lines.append("\n-- Described: own-view statistics read from the code, R² own (other), T1 / FLAIR")
    lines.append("  " + f"{'':16s}" + "".join(f"{s:>26s}" for s in STATS))
    for label in ORDER:
        if label in codes:
            s = codes[label]["S"]
            cells = [" / ".join(f"{s[v]['own'][st]:+.2f} ({s[v]['other'][st]:+.2f})" for v in VIEWS) for st in STATS]
            lines.append("  " + f"{label:16s}" + "".join(f"{x:>26s}" for x in cells))

    if reference and Path(reference).exists():
        old = json.loads(Path(reference).read_text())["codes"]
        diffs_b = [abs(codes[k]["B"][v][n]["balanced_accuracy"] - old[k]["B"][v][n]["balanced_accuracy"])
                   for k in ("c20_s42", "c16_s2") if k in codes and k in old for v in VIEWS for n in AUDITED
                   if "balanced_accuracy" in codes[k]["B"][v].get(n, {}) and "balanced_accuracy" in old[k]["B"][v].get(n, {})]
        worst = max(diffs_b) if diffs_b else None
        lines.append(f"\n-- The contrastive codes against stage 106's audit ({len(diffs_b)} accuracies): largest "
                     "difference " + ("none compared" if worst is None else f"{worst:.4f}"))
        result["replica"] = worst
    return result, "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    print(read(args.audit, args.reference)[1], end="")
