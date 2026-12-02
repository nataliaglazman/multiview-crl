"""Stage 99's reading against its rules (HANDOFF.md section 6, written before the runs): V1-V3 on the rbf learner's
effect bias, and the descriptions (completeness at each width, the rebuild bound, every group's bias against width,
the linear learner, discovery with the rbf decoder).

    python causal/stage99/summary.py STAGE_DIR   # detect.json, a.json, chart_u{7,8}.json, tabular_*.json; stage97's
"""

import json
import sys
from pathlib import Path

import numpy as np

WIDTHS = (16, 24, 32)
SEEDS = (76, 77, 78, 79, 80)
REF10 = tuple(range(66, 76))
VIEWS = ("T1", "FLAIR")
M8_HOLD = (2, 3, 5, 6, 10, 11, 12, 13)  # stage 95's verdicts on the 8-unit codes
M8_FAIL = (42, 4, 7, 8, 9, 14, 15)
OLD_HOLD = {12: (42, 3, 4), 16: (3, 4)}  # stage 82b's verdicts on stage 74's codes (the 16-unit s42 fails)


def load(path):
    return json.loads(Path(path).read_text())


def per_view(table, label, key="bias"):
    return [table[f"{label} / {v}"][key] for v in VIEWS]


def group(table, labels, key="bias"):
    rows = [per_view(table, label, key) for label in labels]
    return [float(np.mean([r[i] for r in rows])) for i in range(2)] if rows else [float("nan")] * 2


def pair(x, digits=3):
    return " / ".join(f"{v:+.{digits}f}" if v < 0 else f"{v:.{digits}f}" for v in x)


def main(stage):
    stage = Path(stage)
    detect = load(stage / "detect.json")["rows"]
    ref = load(stage.parent / "stage97" / "detect.json")["rows"]
    a = load(stage / "a.json")
    charts = {u: load(stage / f"chart_u{u}.json") for u in (7, 8)}
    rbf = load(stage / "tabular_rbf.json")["summary"]
    lin = load(stage / "tabular_linear.json")["summary"]
    dec = load(stage / "tabular_rbfdecoder.json")["summary"]

    complete = {(w, s): bool(detect[f"c{w}_f99_s{s}"]["holds"]) for w in WIDTHS for s in SEEDS}
    ref10 = [s for s in REF10 if ref[f"c10_f97_s{s}"]["holds"]]
    print("Complete codes, read linearly (the hold rule) and non-linearly (stage 96's kernel readout):")
    for w in WIDTHS:
        kernel = sum(bool(a[f"w{w}_s{s}"]["holds_kernel"]) for s in SEEDS)
        print(f"  {w} units: {sum(complete[(w, s)] for s in SEEDS)} of 5 linearly, {kernel} of 5 non-linearly | "
              + " ".join(f"s{s} {'holds' if complete[(w, s)] else 'fails'} {min(detect[f'c{w}_f99_s{s}']['last']):+.2f}"
                         for s in SEEDS))
    print(f"  reference: {len(ref10)} of 10 stage 97 10-unit codes complete")

    wide = [(w, s) for w in (24, 32) for s in SEEDS if complete[(w, s)]]
    pool = wide if len(wide) >= 4 else [(w, s) for w in (24, 32) for s in SEEDS]
    note = "" if len(wide) >= 4 else " (fewer than four complete: all ten, described)"
    w10 = group(rbf, [f"w10_s{s}" for s in ref10])
    c8w10 = group(rbf, [f"c8w10_s{s}" for s in ref10])
    parents = group(rbf, [f"w{w}_s{s}" for w, s in pool])
    charts8 = group(rbf, [f"c8w{w}_s{s}" for w, s in pool])

    gap1 = [parents[i] - w10[i] for i in range(2)]
    if len(wide) < 4:
        v1 = "unresolved"
    elif all(g >= 0.02 for g in gap1):
        v1 = "works"
    elif all(g < 0.01 for g in gap1):
        v1 = "fails"
    else:
        v1 = "unresolved"
    print(f"\nV1: complete 24- and 32-unit codes ({len(pool)}){note}: bias {pair(parents)} against the 10-unit codes' "
          f"{pair(w10)}, {pair(gap1)} above: {v1}")
    gap2 = [parents[i] - charts8[i] for i in range(2)]
    v2 = "works" if all(g >= 0.02 for g in gap2) else "fails" if all(g < 0.01 for g in gap2) else "unresolved"
    print(f"V2: their 8-unit charts: bias {pair(charts8)}, {pair(gap2)} below the parents: {v2}")
    gap3 = [charts8[i] - c8w10[i] for i in range(2)]
    v3 = ("works" if all(abs(g) <= 0.02 for g in gap3) else "fails" if any(g >= 0.04 for g in gap3) else "unresolved")
    print(f"V3: against the 10-unit codes' 8-unit charts {pair(c8w10)}: {pair(gap3)}: {v3}")

    def holders(w):
        if w == 10:
            return [f"w10_s{s}" for s in ref10]
        if w in OLD_HOLD and w not in WIDTHS:
            return [f"o{w}_s{s}" for s in OLD_HOLD[w]]
        return [f"w{w}_s{s}" for s in SEEDS if complete[(w, s)]]

    rows = [("oracle factors (the ideal)", ["oracle factors"], True), ("tabular only", ["tabular"], True),
            ("8 units, trained, holders", [f"m8_s{s}" for s in M8_HOLD], False),
            ("8 units, trained, failures", [f"m8_s{s}" for s in M8_FAIL], False),
            ("10 units (stage 97)", holders(10), False), ("12 units (stage 74)", holders(12), False),
            ("16 units (stage 74)", [f"o16_s{s}" for s in OLD_HOLD[16]], False)]
    rows += [(f"{w} units", holders(w), False) for w in WIDTHS]
    for u in (7, 8):
        rows.append((f"{u}-unit charts of 10-unit codes", [f"c{u}w10_s{s}" for s in ref10], False))
        for w in WIDTHS:
            rows.append((f"{u}-unit charts of {w}-unit codes", [f"c{u}w{w}_s{s}" for s in SEEDS if complete[(w, s)]],
                         False))
    print("\nDescribed, complete codes only, T1 / FLAIR: rbf bias | linear bias | image-tabular F1, skeleton F1 (rbf "
          "decoder)")
    for title, labels, single in rows:
        if not labels:
            print(f"  {title:34s} none")
            continue
        if single:
            b = [rbf[labels[0]]["bias"]] * 2
            lb = [lin[labels[0]]["bias"]] * 2
            print(f"  {title:34s} {b[0]:.3f} | {lb[0]:.3f}")
            continue
        f1 = group(dec, labels, "image_tabular_f1")
        sk = group(dec, labels, "skeleton_f1")
        print(f"  {title:34s} n {len(labels):2d}  {pair(group(rbf, labels))} | {pair(group(lin, labels))} | "
              f"{pair(f1)}, {pair(sk)}")

    print("\nDescribed: the charts (worst-direction rebuild bound, 95%; holds linearly / non-linearly)")
    for w in WIDTHS:
        for s in SEEDS:
            cells = []
            for u in (7, 8):
                bound = charts[u][f"s99_c{w}_f99_s{s}"]["certificate"]["worst_upper95"]
                r = a[f"c{u}w{w}_s{s}"]
                cells.append(f"{u}: {bound:.3f} {'L' if r['holds_linear'] else '-'}{'K' if r['holds_kernel'] else '-'}")
            print(f"  c{w} s{s} ({'complete' if complete[(w, s)] else 'incomplete'}): " + "   ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1])
