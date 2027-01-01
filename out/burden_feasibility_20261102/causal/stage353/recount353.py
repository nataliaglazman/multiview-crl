"""Stage 353: every gap counted again from the part files, without fair353.py's join, by stage 344's second program (recount344.py's functions). Prints the largest distances to
result.json, checks the words and the generous check, and names the rows whose word changes with another random draw of the runs. Group results only.

  python recount353.py RESULT.json --rule RULE.txt --adni DIR --parts DIR --gentle "a tenth"
"""
import argparse
import json
from pathlib import Path

import numpy as np

import recount344 as R

ROWS = [("contrastive's lead over the tuned autoencoder", "Se", "T40"), ("what the tuning added", "T40", "Qe"), ("contrastive's lead, autoencoder at 30,000", "Se", "T30"),
        ("contrastive's lead, autoencoder at 20,000", "Se", "T20"), ("contrastive's lead over stage 344's autoencoder", "Se", "Qe")]
TEXT = {"real": ("REAL, better", "REAL, worse"), "none": ("NO DIFFERENCE THAT COUNTS",) * 2, "unknown": ("CANNOT TELL",) * 2}
spell = lambda v, width: TEXT[R.called(v, width)][v[0] < 0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result")
    for flag in ("--rule", "--adni", "--parts", "--gentle"):
        p.add_argument(flag, required=True)
    a = p.parse_args()
    R.GENTLE = a.gentle
    d, text = json.loads(Path(a.result).read_text()), Path(a.rule).read_text()
    at = {k: Path(a.parts) if k[0] == "T" else Path(a.adni) / "stage344/parts" for k in ("T40", "T30", "T20", "Se", "Qe")}
    bias, graph = {}, {}
    for k, folder in at.items():
        one = {h: R.one_code(folder, k, h) for h in ("T1", "FLAIR", "side")}
        bias[k] = {"one scan": [one["T1"], one["FLAIR"]], "both scans": [one["side"]]}
        z = {h: np.load(folder / f"graph_{k}_{h}_0of1.npz")["score"] for h in ("T1", "FLAIR", "both")}
        graph[k] = {"one scan": (z["T1"] + z["FLAIR"]) / 2, "both scans": z["both"]}
    far, ends, seen, close, mine = 0.0, 0.0, 0, [], {}
    for scans in ("one scan", "both scans"):
        for what, first, second in ROWS:
            for y, column, sign in (("reading", 0, 1), ("bias", 1, -1), ("bias, usual adjustment", 2, -1), ("graph", None, 1)):
                if y == "graph":
                    v = again = R.graph_ends(graph[first][scans] - graph[second][scans])
                else:
                    gaps = [(sign, R.mean_over(bias[first][scans], column)), (-sign, R.mean_over(bias[second][scans], column))]
                    v, again = R.middle_and_ends(gaps, 344), R.middle_and_ends(gaps, 7)
                saved, width = d["answers"][f"{scans}; {y}; {what}"], R.WIDTH[y.split(",")[0]]
                far, ends, seen = max(far, abs(v[0] - saved[0])), max(ends, *(abs(s - t) for s, t in zip(v[1:], saved[1:]))), seen + 1
                mine[scans, y, first, second] = v
                if "usual" not in y and R.called(v, width) != R.called(again, width):
                    close.append(f"{scans}; {y}; {what}: {R.called(v, width)} -> {R.called(again, width)}")
    words = 0  # the six main lines of the rule file, spelled out again
    for scans in ("one scan", "both scans"):
        for y in ("reading", "bias", "graph"):
            main_row, tries = mine[scans, y, "Se", "T40"], [(mine[scans, y, "Se", f"T{t}"], t) for t in (40, 30, 20)]
            low = min(tries, key=lambda x: x[0][0])
            w, u = spell(main_row, R.WIDTH[y]), spell(low[0], R.WIDTH[y])
            line = next(x for x in text.splitlines() if x.startswith(f"  {y:8s} {scans:10s} ") and "kindest step" in x)
            end = {True: "; ROBUST", False: "; NOT ROBUST"}[u == "REAL, better"] if w == "REAL, better" else ""
            words += f"]  {w}; kindest step {low[1]}000: " in line and line.endswith(f"]  {u}{end}")
    print(f"RECOUNT {seen} of {len(d['answers'])} gaps; largest distance {far:.1e}, of an interval's end {ends:.1e}; {words} of 6 main lines spelled alike")
    print("CLOSE CALLS (the word changes when the runs are drawn with another random seed): " + ("; ".join(close) or "none"))
    ok = seen == len(d["answers"]) and far < 1e-9 and ends < 1e-9 and words == 6
    print("RECOUNT AGREES" if ok else "RECOUNT DISAGREES")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
