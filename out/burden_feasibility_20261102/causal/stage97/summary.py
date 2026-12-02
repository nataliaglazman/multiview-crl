"""Stage 97's reading against its rules (HANDOFF.md section 6, written before the runs): F1-F7, and the threshold
sweep of F1, F4 and F5 from .30 to .50 (added before any result).

    python causal/stage97/summary.py STAGE_DIR   # reads detect.json, panel.json, chart_u{6,7,8}.json, a.json, tabular*.json
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

SEEDS = (66, 67, 68, 69, 70, 71, 72, 73, 74, 75)
VIEWS = ("T1", "FLAIR")
WIDTH_BOUND = 0.10


def load(path):
    return json.loads(Path(path).read_text())


def verdict(value, works, fails, higher_better=True):
    if higher_better:
        return "works" if value >= works else "fails" if value <= fails else "unresolved"
    return "works" if value <= works else "fails" if value >= fails else "unresolved"


def margin(row, kind):
    return min(min(row[v][kind]) for v in VIEWS)


def main(stage):
    stage = Path(stage)
    detect = load(stage / "detect.json")["rows"]
    q = load(stage / "panel.json")["q"]
    charts = {u: load(stage / f"chart_u{u}.json") for u in (6, 7, 8)}
    a = load(stage / "a.json")
    rbf = load(stage / "tabular_rbf.json")["summary"]
    dec = load(stage / "tabular_rbfdecoder.json")["summary"]

    complete = {s: bool(detect[f"c10_f97_s{s}"]["holds"]) for s in SEEDS}
    done = sorted(s for s in SEEDS if complete[s])
    n_complete = len(done)
    print(f"F1: {n_complete} of 10 wide codes complete (linear hold rule): {verdict(n_complete, 8, 6)}")
    print("    " + " ".join(f"s{s} {'holds' if complete[s] else 'fails'} "
                            f"{min(detect[f'c10_f97_s{s}']['last']):+.2f}" for s in SEEDS))

    def score(s, others):
        return min(q[f"c10_f97_s{s}|c10_f97_s{o}"] for o in others)

    triples = [t for t in itertools.combinations(SEEDS, 3) if any(complete[s] for s in t)]
    picks = [max(t, key=lambda s: score(s, [o for o in t if o != s])) for t in triples]
    right = sum(complete[p] for p in picks)
    share = right / len(triples) if triples else float("nan")
    print(f"F2: the top cross-seed score is complete in {right} of {len(triples)} triples with a complete code "
          f"({share:.0%}): {'works' if share >= 0.95 else 'fails' if share < 0.85 else 'unresolved'}")

    def chart_row(u, s):
        return charts[u][f"s97_c10_f97_s{s}"]

    reads = {}
    for s in done:
        bounds = {u: chart_row(u, s)["certificate"]["worst_upper95"] for u in (6, 7, 8)}
        reads[s] = next((u for u in (6, 7, 8) if bounds[u] <= WIDTH_BOUND), 8)
    off = sum(r != 7 for r in reads.values())
    print(f"F3: the width rule reads 7 in {n_complete - off} of {n_complete} complete codes "
          f"({', '.join(f's{s} {r}' for s, r in reads.items())}): {verdict(off, 1, 3, higher_better=False)}")

    f4_fail = [s for s in done if not a[f"c7_s{s}"]["holds_kernel"]]
    print(f"F4: 7-unit charts of complete codes complete read non-linearly: {n_complete - len(f4_fail)} of "
          f"{n_complete} (failing: {f4_fail or 'none'}): {verdict(len(f4_fail), 1, 3, higher_better=False)}")
    print(f"    described: read linearly, {sum(bool(chart_row(7, s)['chart']['holds']) for s in done)} of {n_complete}")
    f5_fail = [s for s in done if not chart_row(8, s)["chart"]["holds"]]
    print(f"F5: 8-unit charts of complete codes linearly readable: {n_complete - len(f5_fail)} of {n_complete} "
          f"(failing: {f5_fail or 'none'}): {verdict(len(f5_fail), 1, 3, higher_better=False)}")

    ok8 = [bool(chart_row(8, p)["chart"]["holds"]) for p in picks]
    ok7 = [bool(a[f"c7_s{p}"]["holds_kernel"]) for p in picks]
    share8 = float(np.mean(ok8)) if picks else float("nan")
    print(f"F6: the pick's 8-unit chart passes the linear rule in {sum(ok8)} of {len(picks)} triples ({share8:.0%}): "
          f"{'works' if share8 >= 0.90 else 'fails' if share8 < 0.75 else 'unresolved'}")
    print(f"    described: the pick's 7-unit chart complete read non-linearly in {sum(ok7)} of {len(picks)}")

    kept = []
    for s in done:
        db = [rbf[f"c8_s{s} / {v}"]["bias"] - rbf[f"p10_s{s} / {v}"]["bias"] for v in VIEWS]
        df = [dec[f"c8_s{s} / {v}"]["image_tabular_f1"] - dec[f"p10_s{s} / {v}"]["image_tabular_f1"] for v in VIEWS]
        ok = all(abs(x) <= 0.02 for x in db) and all(abs(x) <= 0.05 for x in df)
        kept.append(ok)
        print(f"    s{s}: bias {db[0]:+.3f} / {db[1]:+.3f}, F1 {df[0]:+.3f} / {df[1]:+.3f}: {'keeps' if ok else 'moves'}")
    share7 = float(np.mean(kept)) if kept else float("nan")
    print(f"F7: {sum(kept)} of {len(kept)} 8-unit charts keep their parent's causal estimates ({share7:.0%}): "
          f"{'works' if share7 >= 0.80 else 'fails' if share7 <= 0.60 else 'unresolved'}")

    def mean(table, prefix, view, key):
        return float(np.mean([table[f"{prefix}_s{s} / {view}"][key] for s in done]))

    print("    described, complete codes, T1 / FLAIR: rbf bias, image-tabular F1 (rbf decoder), PC F1 (rbf decoder)")
    for prefix, title in (("p10", "10-unit codes"), ("c8", "8-unit charts"), ("c7", "7-unit charts")):
        cells = [" / ".join(f"{mean(t, prefix, v, k):.3f}" for v in VIEWS)
                 for t, k in ((rbf, "bias"), (dec, "image_tabular_f1"), (dec, "skeleton_f1"))]
        print(f"    {title:14s} {cells[0]}   {cells[1]}   {cells[2]}")

    print("\nThreshold sweep (added before any result): counts at .30 .35 .40 .45 .50")
    for title, rows, kind in (("F1, wide codes, linear", [a[f"w10_s{s}"] for s in SEEDS], "linear"),
                              ("F4, 7-unit charts of complete codes, kernel", [a[f"c7_s{s}"] for s in done], "kernel"),
                              ("F5, 8-unit charts of complete codes, linear", [a[f"c8_s{s}"] for s in done], "linear")):
        counts = [sum(margin(r, kind) >= t for r in rows) for t in (0.30, 0.35, 0.40, 0.45, 0.50)]
        print(f"  {title:46s} " + " ".join(f"{c:3d}" for c in counts) + f"   of {len(rows)}")


if __name__ == "__main__":
    main(sys.argv[1])
