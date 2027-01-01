"""Stage 344: every gap counted again from the part files, without fair344.py's join. Reads parts and result.json; prints the largest distances.

  python recount344.py RESULT.json --adni DIR --parts DIR

A second program: plain loops over measures and runs, its own weights, its own reading of the words. It also redraws the runs with another random
seed and names the rows whose word changes (close calls). Group results only.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import t as student

WHERE = {"S": "new", "Se": "new", "Q": "new", "Qt": "new", "Qe": "new", "R1e": "new", "P1e": "new", "R1": "old", "P1": "old", "P1t": "old"}
WIDTH = {"reading": 0.01, "bias": 0.02, "graph": 0.05}


def one_code(folder, kind, how):
    """{measure: (r2 of shape runs x draws, bias gentler, bias usual)}"""
    out = {}
    found = sorted(Path(folder).glob(f"bias_{kind}_{how}_*of6.npz"))
    assert len(found) == 6, (folder, kind, how, len(found))
    for f in found:
        with np.load(f) as z:
            ways = z["ways"].astype(str).tolist()
            gentle = [i for i, w in enumerate(ways) if w == GENTLE][0]
            for m, name in enumerate(z["names"].astype(str)):
                assert name not in out
                out[name] = 1 - z["unread"][:, :, m], z["bias"][:, gentle, :, m], z["bias"][:, ways.index("as now"), :, m]
    return out


def mean_over(codes, column):
    names = sorted(codes[0])
    assert all(sorted(c) == names for c in codes)
    total = 0
    for name in names:
        for c in codes:
            total = total + c[name][column]
    return total / (len(names) * len(codes))


def middle_and_ends(gaps, seed, draws=1000):
    """gaps: list of (sign, runs x draws). The middle of three runs per model, then the weighted sum."""
    point = sum(w * sorted(x[:, 0])[1] for w, x in gaps)
    pick = np.random.default_rng(seed).integers(0, 3, (draws, 3))
    rest = [sum(w * sorted((x[a, d + 1], x[b, d + 1], x[c, d + 1]))[1] for w, x in gaps) for d, (a, b, c) in enumerate(pick)]
    return float(point), float(np.percentile(rest, 2.5)), float(np.percentile(rest, 97.5))


def graph_ends(gap):
    """gap: runs x (1 + subsets)"""
    runs = [float(r[0]) for r in gap]
    m = sum(runs) / 3
    v_runs = sum((r - m) ** 2 for r in runs) / 2 / 3
    v_people = 4 * float(np.var(np.mean(gap[:, 1:], axis=0)))
    if v_runs == 0:
        half = 1.959963984540054 * v_people**0.5
    else:
        half = float(student.ppf(0.975, (v_runs + v_people) ** 2 / (v_runs**2 / 2))) * (v_runs + v_people) ** 0.5
    return m, m - half, m + half


def called(v, width):
    d, lo, hi = v
    if (d >= width and lo > 0) or (d <= -width and hi < 0):
        return "real"
    return "none" if lo > -width and hi < width else "unknown"


def main():
    global GENTLE
    p = argparse.ArgumentParser()
    p.add_argument("result")
    p.add_argument("--adni", required=True)
    p.add_argument("--parts", required=True)
    p.add_argument("--gentle", required=True, help="the name of the gentler adjustment in the part files")
    a = p.parse_args()
    GENTLE = a.gentle
    d, adni = json.loads(Path(a.result).read_text()), Path(a.adni)
    bias, graph = {}, {}
    for k, at in WHERE.items():
        one = {h: one_code(a.parts if at == "new" else adni / "stage328/parts", k, h) for h in ("T1", "FLAIR", "side")}
        bias[k] = {"one scan": [one["T1"], one["FLAIR"]], "both scans": [one["side"]]}
        z = {h: np.load(Path(a.parts if at == "new" else adni / "stage339/parts") / f"graph_{k}_{h}_0of1.npz")["score"] for h in ("T1", "FLAIR", "both")}
        graph[k] = {"one scan": (z["T1"] + z["FLAIR"]) / 2, "both scans": z["both"]}
    points = {"end of training": dict(c2="Se", a2="Qe", c1="R1e", a1="P1e"), "contrastive's best step": dict(c2="S", a2="Qt", c1="R1", a1="P1t")}
    asks = {"contrastive's lead at 2 mm": "+c2 -a2", "contrastive's lead at 1 mm": "+c1 -a1", "how much larger its lead is at 1 mm": "+c1 -a1 -c2 +a2",
            "what 1 mm adds to contrastive": "+c1 -c2", "what 1 mm adds to the autoencoder": "+a1 -a2"}
    far, ends_far, seen, close = 0.0, 0.0, 0, []
    for point, who in points.items():
        for scans in ("one scan", "both scans"):
            for what, text in asks.items():
                terms = [(1 if s == "+" else -1, who[x]) for s, x in re.findall(r"([+-])(\w+)", text)]
                for y, column, sign in (("reading", 0, 1), ("bias", 1, -1), ("bias, usual adjustment", 2, -1)):
                    gaps = [(sign * w, mean_over(bias[k][scans], column)) for w, k in terms]
                    mine, saved = middle_and_ends(gaps, 344), d["answers"][f"{point}; {scans}; {y}; {what}"]
                    again = middle_and_ends(gaps, 7)
                    width = WIDTH[y.split(",")[0]]
                    if called(mine, width) != called(again, width) and "usual" not in y:
                        close.append(f"{point}; {scans}; {y}; {what}: {called(mine, width)} -> {called(again, width)}")
                    far, ends_far, seen = max(far, abs(mine[0] - saved[0])), max(ends_far, *(abs(p - q) for p, q in zip(mine[1:], saved[1:]))), seen + 1
                mine, saved = graph_ends(sum(w * graph[k][scans] for w, k in terms)), d["answers"][f"{point}; {scans}; graph; {what}"]
                far, ends_far, seen = max(far, abs(mine[0] - saved[0])), max(ends_far, *(abs(p - q) for p, q in zip(mine[1:], saved[1:]))), seen + 1
    print(f"RECOUNT {seen} of {len(d['answers'])} gaps; largest distance {far:.1e}, of an interval's end {ends_far:.1e}")
    print("CLOSE CALLS (the word changes when the runs are drawn with another random seed): " + ("; ".join(close) or "none"))
    ok = seen == len(d["answers"]) and far < 1e-9 and ends_far < 1e-9
    print("RECOUNT AGREES" if ok else "RECOUNT DISAGREES")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
