"""Summarise the ten overlapping trios as a panel, with no independence assumption."""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VIEWS = ("T1", "FLAIR", "both")
PANELS = ("main8", "main10", "cube")


def summaries(rows, region):
    if len(rows) != 10:
        raise ValueError("incomplete panel")
    r2 = np.array([[r[v]["r2"] for v in VIEWS] for r in rows])
    last = np.array([[r[v]["last"] for v in VIEWS] for r in rows])
    pair = np.array([[r[v]["pair"] for v in VIEWS] for r in rows])
    worst = np.minimum(last[:, :2], pair[:, :2]).min(1)
    if region:
        worst = r2[:, :2, 3].min(1)
    return np.array([(worst >= 0.40).sum(), r2[:, :2].mean(), r2[:, 2].mean()]), worst, r2.mean(0), last.mean(0)


def report(panel):
    result = json.loads((HERE / f"{panel}.json").read_text())
    names = result["names"]
    s = result["scores"]
    region = panel == "cube"
    if region and "spot" not in names[3].lower():
        raise ValueError(names)
    print(panel, "spot" if region else "complete", "count of ten, mean one scan, mean both scans")
    details = []
    for arm in s["contrastive"]:
        values = []
        for method in ("contrastive", "autoencoder"):
            group, worst, factors, last = summaries(s[method][arm], region)
            values.append(group)
            details.append(f"{arm} {method}, worst across T1 and FLAIR by run or trio")
            details.append(" ".join(f"{x:+.4f}" for x in worst))
            for view, row, low in zip(VIEWS, factors, last):
                details.append(f"{view:<6} {low:+.4f} " + " ".join(f"{x:+.4f}" for x in row))
        c, a = values
        gap = c - a
        if arm == "single":
            start_c, start_a, start_gap = c, a, gap
        print(
            f"{arm:<9} C {c[0]:2.0f} {c[1]:.4f} {c[2]:.4f}   AE {a[0]:2.0f} {a[1]:.4f} {a[2]:.4f}   lead {gap[0]:+3.0f} {gap[1]:+.4f} {gap[2]:+.4f}"
        )
        if arm != "single":
            print(
                "  Changes",
                "  ".join(
                    f"{name} {x[0]:+3.0f} {x[1]:+.4f} {x[2]:+.4f}"
                    for name, x in (("C", c - start_c), ("AE", a - start_a), ("lead", gap - start_gap))
                ),
            )
            if not region:
                wider = (c[1:] - start_c[1:] >= 0.01) & (gap[1:] - start_gap[1:] >= 0.01)
                if panel == "main8":
                    print("  Widens on completeness", bool(c[0] >= 9 and gap[0] - start_gap[0] >= 2))
                print("  Widens on average one scan / both scans", *wider)
    print("Mean scores by view, weakest direction then", *names)
    print(*details, sep="\n")
    print()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panels", nargs="*")
    for panel in p.parse_args().panels or PANELS:
        if panel not in PANELS:
            raise ValueError(panel)
        report(panel)
