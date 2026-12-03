"""Score 14-, 17-, and 20-unit charts through the Stage 105 anchor readout."""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as anchors
import adni_width as width
from biomarker_graph import shared_directions

WIDTHS = (14, 17, 20)
WITHIN = anchors.WITHIN


def score(out, parent, twin, table, manifest):
    with np.load(twin) as floor:
        floors = {}
        for units in WIDTHS:
            train, held, _ = shared_directions(twin, units)
            if not all(np.isfinite(code).all() and code.shape[-1] == units for code in (train, held)):
                raise ValueError(f"{units}-unit twin control could not be constructed")
            target = out / f"control_{units}.npz"
            n_val = len(floor["ids_val"])
            np.savez_compressed(
                target,
                code_train=train,
                code_val=held[:, :n_val],
                code_test=held[:, n_val:],
                **{f"ids_{split}": floor[f"ids_{split}"] for split in anchors.SPLITS},
            )
            floors[f"control_{units}"] = target

    # The shared scorer checks row identity for all exports and uses the same
    # training-only target adjustment and nonlinear probe for every anchor.
    result = out / "anchors.json"
    anchors.score(result, table, {parent.stem: parent, **floors}, {}, [out / "charts"], None, manifest)
    report = json.loads(result.read_text())
    scores = report["r2"]["same_visit"]
    comparisons = report["versus"]["same_visit"]
    lines = ["Held-out kernel R² on the Stage 105 same-visit cohort",
             "units view anchor chart parent twin chart-parent [95% interval] chart-twin"]
    for units in WIDTHS:
        label = f"{parent.stem}_u{units}"
        if label not in scores:
            lines.append(f"{units} unavailable: the parent had too few shared directions for this chart")
            continue
        drops = []
        for view in anchors.VIEWS:
            for anchor in anchors.MAIN:
                chart = scores[label][view]["kernel"][anchor]["r2"]
                full = scores[parent.stem][view]["kernel"][anchor]["r2"]
                twin = scores[f"control_{units}"][view]["kernel"][anchor]["r2"]
                paired = comparisons[label][view]["kernel"][anchor]
                drops.append(-paired["diff"])
                lines.append(
                    f"{units} {view} {anchor} {chart:.3f} {full:.3f} {twin:.3f} "
                    f"{paired['diff']:+.3f} [{paired['lo']:+.3f}, {paired['hi']:+.3f}] {chart - twin:+.3f}"
                )
        kept = sum(drop <= WITHIN for drop in drops)
        lines.append(f"{units} units: {kept}/{len(drops)} anchor-view pairs within {WITHIN:.2f} of the parent")
    text = "\n".join(lines) + "\n"
    (out / "retention.txt").write_text(text)
    print(text, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("twin", type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    width.chart(args.out / "chart_fit.json", args.parent, WIDTHS, 5, WIDTHS)
    score(args.out, args.parent, args.twin, args.anchors, args.manifest)


if __name__ == "__main__":
    main()
