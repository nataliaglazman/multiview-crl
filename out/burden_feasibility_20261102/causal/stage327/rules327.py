"""Stage 327's verdict (rules: causal/stage327/NOTES.md) from score327.py's totals. PC; no person's data is read.

  python rules327.py READS.npz GATES.json RATES.csv OUT.json OUT.txt
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

import codes327 as C
import curves327 as Q

FOUR = ("brain", "ventricle", "hippocampus", "wmh")
GROUPS = ("everyone", "stage 319's people", "new people", "same scanner")
CODES, ANATOMY, TWINS, SLOPES = 0.01, 0.005, 0.90, 0.02  # gates 1 to 4
LEAD = 0.168  # stage 319's fall in the change slope over its four measures (.657 to .546), as a share of S's slope
MARGIN = 0.02  # rule B: half of what the changing measures would lose if the whole lead came from dropping what changes


def gate_lines(g):
    """(all pass, a line each)"""
    codes = g["1 codes: largest relative difference from stage 319's at the stops"]
    m = g["2 anatomy M at the stops, here and in stage 319"]
    s = g["3 change slopes at the stops, here and in stage 319"]
    twin = g["4 new people's first visit prepared again, lowest correlation of its codes at a trained checkpoint"]
    off_m, off_s = max(abs(x - y) for x, y in m.values()), max(abs(x - y) for x, y in s.values())
    checks = ((codes <= CODES, f"1 codes as stage 319's: largest difference {codes:.1e} (at most {CODES})"),
              (off_m <= ANATOMY, f"2 anatomy as stage 319's: largest difference {off_m:.4f} (at most {ANATOMY})"),
              (off_s <= SLOPES, f"3 change slopes as stage 319's: largest difference {off_s:.4f} (at most {SLOPES})"),
              (twin >= TWINS, f"4 new people's first visits prepared again: lowest correlation {twin:.3f} (at least {TWINS})"))
    return all(ok for ok, _ in checks), [f"gate {t}: {'passes' if ok else 'FAILS'}" for ok, t in checks]


def curves(reads, jobs, quantities):
    """quantity -> arm (S, F) x seed x checkpoint x draws; the untrained networks -> seed x draws."""
    at, q = {str(j): i for i, j in enumerate(jobs)}, {str(k): i for i, k in enumerate(quantities)}
    pick = np.array([[[at[f"{arm}_{s}_{k}"] for k in C.STEPS] for s in C.SEEDS] for arm in C.ARMS])
    floor = np.array([at[f"S_{s}_0"] for s in C.SEEDS])
    r = reads.astype(np.float64)
    out, low = {}, {}
    for name, i in q.items():
        out[name], low[name] = r[pick, i], r[floor, i]
    for g in GROUPS:
        name = f"C, {g}"
        out[name] = np.mean([out[f"C {m}, {g}"] for m in FOUR], 0)
        low[name] = np.mean([low[f"C {m}, {g}"] for m in FOUR], 0)
    return out, low


def words(d):
    return f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}], seeds " + ", ".join(f"{x:+.3f}" for x in d["seeds"])


def verdicts(a, b, slope):
    """Rule A: is the fall there in people never looked at (slope: S's in the same people)? Rule B: is it particular to what
    changes? A size that could not explain half of stage 319's fall is said first."""
    real = ("the fall in the new people is less than half of stage 319's" if a["lo"] > -LEAD / 2 * slope
            else "the fall is there in the new people too" if a["hi"] < 0 else "unresolved")
    small, extra = b["lo"] > -MARGIN, b["hi"] < 0
    kind = ("F loses a little more of what changes, too little to be the main reason" if small and extra
            else "F loses no more of what changes than of the rest" if small else "F loses what changes in particular" if extra else "unresolved")
    return real, kind


def reaches(level, stops):
    """Per seed: the first step at which S reads the lasting anatomy as well as F does near its stop; None if it never does."""
    out = []
    for s in range(level.shape[1]):
        f, way = Q.near(level[1, s, :, 0], stops[1][s]), level[0, s, : stops[0][s] + Q.AROUND + 1, 0]
        up = np.flatnonzero(way >= f)
        out.append(None if not len(up) or way.min() > f else int(C.STEPS[up[0]]))
    return out


def by_strength(r2, group):
    """Described: F minus S near the stops, for lasting and changing measures read equally well (three bands)."""
    s, f = (np.mean([r2[arm][i][0] for i in range(len(C.SEEDS))], 0) for arm in range(2))
    out = {}
    for lo, hi in ((-1, 0.2), (0.2, 0.35), (0.35, 1)):
        band = ((s + f) / 2 >= lo) & ((s + f) / 2 < hi)
        out[f"{lo} to {hi}"] = {k: {"measures": int(w.sum()), "S": float(s[w].mean()), "F minus S": float((f - s)[w].mean())}
                                for k in ("lasting", "middle", "changing") for w in [band & (group == k)] if w.any()}
    return out


def main():
    reads, gates, rates, out_json, out_txt = sys.argv[1:]
    z, g = np.load(reads), json.loads(Path(gates).read_text())
    ok, lines = gate_lines(g)
    lines = ["Stage 327 rules"] + lines
    if not ok:
        lines.append("A gate FAILS: nothing is read.")
    else:
        x, floor = curves(z["reads"], z["jobs"], z["quantities"])
        n, stops = len(C.SEEDS), [[C.STEPS.index(g["stops"][f"{arm}_s{s}"]) for s in C.SEEDS] for arm in C.ARMS]
        with open(rates, newline="") as f:
            table = {r["measure"]: r for r in csv.DictReader(f)}
        names = [str(m) for m in z["measures"]]
        group, kinds = (np.array([table[m][k] for m in names]) for k in ("group", "family"))
        lost = np.array([float(table[m]["does_not_last"]) for m in names])
        span = float(lost[group == "changing"].mean() - lost[group == "lasting"].mean())
        at = {str(j): i for i, j in enumerate(z["jobs"])}
        r2 = [[Q.near(z["r2"][[at[f"{arm}_{s}_{k}"] for k in C.STEPS]].astype(np.float64), stops[a][i]) for i, s in enumerate(C.SEEDS)]
              for a, arm in enumerate(C.ARMS)]  # arm, seed: draws x measures, near the stop
        stop = lambda v: lambda a, i, b, j: Q.near(v[b, j], stops[b][j]) - Q.near(v[a, i], stops[a][i])
        same = lambda v: lambda a, i, b, j: Q.same_level(x["L"][a, i], v[a, i], stops[a][i], x["L"][b, j], v[b, j], stops[b][j])
        extra = lambda who, kind: lambda a, i, b, j: Q.matched(r2[b][j][:, who], r2[a][i][:, who], lost[who], kind[who], span)
        everything = np.ones(len(names), bool)
        found = {
            "A: change slope at the stops, new people": Q.compare(stop(x["C, new people"]), n, stops),
            "B: extra loss of what changes, at equal strength": Q.compare(extra(everything, kinds), n, stops),
            "B without the kinds": Q.compare(extra(everything, np.zeros(len(names))), n, stops),
            **{f"B, {k} alone": Q.compare(extra(kinds == k, kinds), n, stops) for k in sorted(set(kinds)) if (kinds == k).sum() > 12},
            **{f"at the stops, {k}": Q.compare(stop(v), n, stops) for k, v in x.items() if k in ("L", "middle", "K", "M") or k.startswith("C, ")},
            **{f"at the stops, C {m}": Q.compare(stop(x[f"C {m}, everyone"]), n, stops) for m in FOUR},
            **{f"where S reads L as well, {k}": Q.compare(same(v), n, stops) for k, v in x.items() if k in ("middle", "K") or k.startswith("C, ")},
        }
        a, b = found["A: change slope at the stops, new people"], found["B: extra loss of what changes, at equal strength"]
        mean = lambda k, arm: float(np.mean([Q.near(x[k][arm, i, :, 0], stops[arm][i]) for i in range(n)]))
        real, kind = verdicts(a, b, mean("C, new people", 0))
        level = lambda k: f"{mean(k, 0):.3f} {mean(k, 1):.3f} ({floor[k][:, 0].mean():.3f})"
        reach = reaches(x["L"], stops)
        lines += [
            f"near the stops, S F (untrained): L {level('L')}; K {level('K')}; C {level('C, everyone')}; C, new people {level('C, new people')}",
            f"A, change slope, F minus S: new people {words(a)}",
            f"   stage 319's people {words(found[f'at the stops, C, {GROUPS[1]}'])}; same scanner {words(found['at the stops, C, same scanner'])}",
            f"B, extra loss of what changes at equal strength: {words(b)}",
            f"   what lasts, F minus S {words(found['at the stops, L'])}; what changes {words(found['at the stops, K'])}",
            f"less training? S reads what lasts as well as F from step {', '.join(map(str, reach))}; there, F minus S: "
            f"C {words(found['where S reads L as well, C, everyone'])}; K {words(found['where S reads L as well, K'])}",
            f"VERDICT A: {real}",
            f"VERDICT B: {kind}",
        ]
        Path(out_json).write_text(json.dumps({"verdict A": real, "verdict B": kind, "readings": found, "S reaches F's level at": reach, "span": span,
                                              "untrained": {k: float(v[:, 0].mean()) for k, v in floor.items()},
                                              "near the stops, S and F": {k: [mean(k, arm) for arm in range(2)] for k in x},
                                              "by strength": by_strength(r2, group),
                                              "at equal steps, S and F": {k: {str(C.STEPS[t]): [float(x[k][arm, :, t, 0].mean()) for arm in range(2)] for t in range(3, len(C.STEPS), 4)}
                                                                          for k in ("L", "K", "C, everyone")}}, indent=1))
    Path(out_txt).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
