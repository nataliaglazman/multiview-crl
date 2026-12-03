"""Compare a 14-unit autoencoder to the 14-unit Stage 115b chart."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import adni_anchors as anchors
import biomarker_graph as graph
import block_graph as block

UNITS = 14
PARENT = 20


def compare(out, trained, untrained, reference, parent, chart, tables, jobs):
    name = anchors.PICKS[PARENT][0]
    reps, ids = anchors.representations(
        {name: parent, "autoencoder": trained}, {"autoencoder": untrained}, [], None
    )
    auto, twin = (reps[k][3:] for k in ("autoencoder", "autoencoder" + anchors.UNTRAINED))
    if any(x.shape != (2, n, UNITS) or not np.isfinite(x).all()
           for rep in (auto, twin) for x, n in zip(rep, map(len, ids))):
        raise ValueError("Expected finite 14-unit codes on the same two views and subject rows")
    rows, counts = graph.tabular(*tables)
    # Confirm the reference chart also uses the same row count and width.
    train, held = graph.load_chart(chart, *map(len, ids))
    if train.shape[-1] != UNITS or held.shape[-1] != UNITS:
        raise ValueError("The reference chart must have 14 units")
    graph.prepare_state(rows, counts, ids, {PARENT: {"code": auto, "twin": twin}})
    previous = json.loads(reference.read_text())
    if counts != previous["counts"]:
        raise ValueError("The tabular cohort counts differ from Stage 115b")
    report = block.score_prepared(out, counts, {PARENT: "autoencoder"}, {PARENT: {"code": UNITS, "twin": UNITS}},
                                  jobs, apply_rule=False)
    path = out.with_suffix(".csv")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subset", "view", "test", "graph", "factor", "autoencoder", "untrained_autoencoder",
                         "contrastive_chart", "untrained_contrastive_control"])
        for subset in graph.SUBSETS:
            for view in anchors.VIEWS:
                for test in block.TESTS:
                    for version in graph.VERSIONS:
                        keys = [f"{subset}/{PARENT}/{kind}/{view}/{test}/{version}@{block.ALPHA}"
                                for kind in ("code", "twin")]
                        cells = [source["graphs"][key]["f"] for source in (report, previous) for key in keys]
                        for factor in graph.TABULAR:
                            writer.writerow([subset, view, test, version, factor, *(cell[factor] for cell in cells)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "trained", "untrained", "reference", "parent", "chart"):
        parser.add_argument(name, type=Path)
    for name in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=30)
    args = parser.parse_args()
    compare(args.out, args.trained, args.untrained, args.reference, args.parent, args.chart,
            (args.scans, args.manifest, args.demographics, args.apoe, args.plasma, args.mmse), args.jobs)


if __name__ == "__main__":
    main()
