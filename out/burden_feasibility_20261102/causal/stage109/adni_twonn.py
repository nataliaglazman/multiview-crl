"""Stage 109 (rule W in HANDOFF.md section 6, written 2 Dec 2026 about 11:15, before it was submitted or any of its
results existed): does ADNI's TwoNN level off in wider codes (48 and 64 units)?

    python3 adni_twonn.py score OUT.json --manifest MANIFEST --anchors ANCHORS --codes LABEL=EXPORT.npz ...
    python3 adni_twonn.py read SCORE.json ... --reference R3.json [--summary SUMMARY.txt]

score runs inside the Run:ai job: stage 107's adni_purepy (imported unchanged) picks the same same-visit subjects and
gives each export's TwoNN, Levina-Bickel, noise ratio and subset readings. It writes aggregates only; nothing per
subject is written or printed. read applies rule W to those aggregates, against stage 107's 32-unit median.
Standard library only.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage107"))
import adni_purepy as AP  # noqa: E402

REFERENCE = "32"  # stage 107 R3's median at 32 units is the reference
NEAR, GROWS, MIN_CODES = 1.2, 3.0, 2
WIDTHS = (48, 64)


def score(out, manifest, anchors, pairs):
    keep = AP.same_visit_subjects(manifest, anchors)
    print(f"same-visit subjects with the same two scans: {len(keep)}", flush=True)
    path = Path(out)
    report = json.loads(path.read_text()) if path.exists() else {}
    for pair in pairs:
        label, export = pair.split("=", 1)
        if label in report:
            continue
        report[label] = AP.code(Path(export), keep)
        r = report[label]
        print(
            f"{label}: {r['units']} units, TwoNN {r['twonn']:.2f}, Levina-Bickel {r['levina_bickel']:.2f}, noise "
            f"{r['noise_ratio']:.3f}, subsets "
            + " / ".join(f"{r[f'twonn_{f}']:.2f}" for f in AP.FRACTIONS[1:])
            + f", fit / read {r['counts']['fit']} / {r['counts']['read']}",
            flush=True,
        )
        path.write_text(json.dumps(report, indent=1) + "\n")
    return report


def by_width(codes):
    out = {}
    for row in codes.values():
        out.setdefault(int(row["units"]), []).append(row["twonn"])
    return out


def rule_w(widths, reference):
    counts = {w: len(widths.get(w, [])) for w in WIDTHS}
    if any(c < MIN_CODES for c in counts.values()):
        return {"verdict": "incomplete", "counts": counts, "reference": reference}
    med = {w: statistics.median(widths[w]) for w in WIDTHS}
    if all(abs(med[w] - reference) <= NEAR for w in WIDTHS):
        verdict = "levels off"
    elif med[64] - reference >= GROWS and med[48] > reference:
        verdict = "keeps growing"
    else:
        verdict = "unresolved"
    return {"verdict": verdict, "medians": med, "reference": reference, "counts": counts}


def read(scores, reference_path, summary=None):
    codes = {}
    for s in scores:
        codes.update(json.loads(Path(s).read_text()))
    earlier = json.loads(Path(reference_path).read_text())
    reference = earlier["R3"]["medians"][REFERENCE]
    widths = by_width(codes)
    rule = rule_w(widths, reference)
    series = {int(w): m for w, m in earlier["R3"]["medians"].items()}
    series.update({w: statistics.median(v) for w, v in widths.items()})
    lines = ["Stage 109: does ADNI's TwoNN level off in wider codes?", ""]
    if rule["verdict"] == "incomplete":
        lines.append(f"Rule W incomplete: codes per width {rule['counts']} (at least {MIN_CODES} needed)")
    else:
        lines.append(
            f"Rule W {rule['verdict']}: median TwoNN {rule['medians'][48]:.2f} at 48 units and "
            f"{rule['medians'][64]:.2f} at 64, against {reference:.2f} at 32 (levels off: both within "
            f"{NEAR}; keeps growing: 64 at least {GROWS} above, 48 above)"
        )
    lines += [
        "Series (medians, stage 107 then 109): " + " / ".join(f"{w}: {series[w]:.2f}" for w in sorted(series)),
        "",
        "per code: TwoNN (a half / a quarter / an eighth of the subjects, mean of 8 draws) | Levina-Bickel | "
        "noise ratio | fit / read subjects",
    ]
    for label, row in sorted(codes.items(), key=lambda kv: (kv[1]["units"], kv[0])):
        lines.append(
            f"  {label:8s} {row['units']:2d} units: TwoNN {row['twonn']:.2f} ("
            + " / ".join(f"{row[f'twonn_{f}']:.2f}" for f in AP.FRACTIONS[1:])
            + f") | LB {row['levina_bickel']:.2f} | noise {row['noise_ratio']:.3f} | "
            f"{row['counts']['fit']} / {row['counts']['read']}"
        )
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary:
        Path(summary).write_text(text)
    return rule, text


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--anchors", type=Path, required=True)
    s.add_argument("--codes", nargs="+", required=True)
    r = sub.add_parser("read")
    r.add_argument("scores", nargs="+", type=Path)
    r.add_argument("--reference", type=Path, required=True)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.command == "score":
        score(a.out, a.manifest, a.anchors, a.codes)
    else:
        read(a.scores, a.reference, a.summary)


if __name__ == "__main__":
    main()
