"""Stage 134's rules (HANDOFF section 6, written 5 Dec about 15:13, before any result): the 64^3 autoencoder against the
matched-width 14-unit chart in stage 105's anatomy readout (adni_anchors.py score, the committed copy, unchanged), and
the replica against stage 105's score.json.

    python rules134.py SCORE.json --stage105 SCORE.json [--summary TXT] [--ae ae64] [--chart LABEL]
"""

import argparse
import json
from pathlib import Path

import numpy as np

VIEWS = ("T1", "FLAIR")
LARGE = ("icv", "brain", "ventricle")
DESCRIBED = ("hippocampus", "thickness", "asymmetry")
KEEPS, LOSES = 0.05, -0.10  # rule L
W_LOSES, W_KEEPS = -0.05, 0.0  # rule W
REPLICA = 0.005
CHART = "adni_codebatch_predict1_c20_20k_s42_u14"


def kernel(r2, label, view, anchor, subset="same_visit"):
    return r2[subset][label][view]["kernel"][anchor]["r2"]


def replica(score, stage105):
    mine, old = score["r2"]["same_visit"], stage105["r2"]["same_visit"]
    equal, differ, largest = 0, [], 0.0
    for label in mine:
        if label not in old:
            continue
        for view in VIEWS:
            for anchor, e in mine[label][view]["kernel"].items():
                gap = abs(e["r2"] - old[label][view]["kernel"][anchor]["r2"])
                largest = max(largest, gap)
                if gap <= REPLICA:
                    equal += 1
                else:
                    differ.append(f"{label}/{view}/{anchor} {gap:.3f}")
    return {"within": equal, "differ": differ, "largest gap": round(largest, 4)}


def rules(path, stage105, summary=None, ae="ae64", chart=CHART):
    score = json.loads(Path(path).read_text())
    r2 = score["r2"]
    rep = replica(score, json.loads(Path(stage105).read_text()))
    delta = {a: {v: round(kernel(r2, ae, v, a) - kernel(r2, chart, v, a), 3) for v in VIEWS}
             for a in LARGE + ("wmh",) + DESCRIBED}
    large = [d for a in LARGE for d in delta[a].values()]
    rule_l = ("keeps it as well" if all(abs(d) <= KEEPS for d in large) else "loses it" if any(d <= LOSES for d in large)
              else "partly")
    w = float(np.mean(list(delta["wmh"].values())))
    rule_w = "loses them" if w <= W_LOSES else "keeps them as well" if w >= W_KEEPS else "unresolved"
    supported = rule_l == "keeps it as well" and rule_w == "loses them"
    table = {}
    for label in r2["same_visit"]:
        if score["representations"][label]["kind"] == "chart" and not label.endswith(("_u11", "_u14", "_u24")):
            continue
        table[label] = {a: [round(kernel(r2, label, v, a), 3) for v in VIEWS] for a in LARGE + ("wmh",) + DESCRIBED}
    report = {"replica": rep, "delta": delta, "L": rule_l, "W": {"mean": round(w, 3), "verdict": rule_w},
              "stage 133 reading supported": supported, "kernel R2 (T1, FLAIR)": table}
    Path(path).with_name("rules.json").write_text(json.dumps(report, indent=1) + "\n")
    lines = ["== Stage 134 rules (kernel readout, same-visit subjects)",
             f"   replica against stage 105: {rep['within']} within {REPLICA}, {len(rep['differ'])} differ "
             f"(largest gap {rep['largest gap']})" + (": " + "; ".join(rep["differ"][:6]) if rep["differ"] else ""),
             f"   {ae} - {chart}, per anchor (T1 / FLAIR): " + "; ".join(
                 f"{a} {d['T1']:+.2f} / {d['FLAIR']:+.2f}" for a, d in delta.items()),
             f"   L (icv, brain, ventricle): {rule_l}; W (wmh, mean {w:+.3f}): {rule_w}; the stage 133 reading "
             + ("supported" if supported else "not supported"),
             "   kernel R2 (T1 / FLAIR):  " + "  ".join(f"{a:>11s}" for a in LARGE + ("wmh",) + DESCRIBED)]
    for label, row in table.items():
        lines.append(f"   {label[:46]:46s} " + "  ".join(f"{x[0]:+.2f}/{x[1]:+.2f}" for x in row.values()))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("score", type=Path)
    p.add_argument("--stage105", type=Path, required=True)
    p.add_argument("--summary", type=Path)
    p.add_argument("--ae", default="ae64")
    p.add_argument("--chart", default=CHART)
    a = p.parse_args()
    rules(a.score, a.stage105, a.summary, a.ae, a.chart)


if __name__ == "__main__":
    main()
