"""Stage 360, a second count of the main numbers straight from result.json, written before the result was in and sharing no code with adni360.rule. Also: is the clearest region a right one (stage 320's answer key)?

  python recount360.py out/result.json
"""
import json
import sys
from pathlib import Path

import numpy as np

d = json.loads(Path(sys.argv[1]).read_text())
things, runs = d["things"], {"P": ["0"], "L": ["0"]}
get = lambda subset, n, table, code, scan, col: np.array([[row[col] for row in d["made up"][f"{subset}|{n}"][table][f"{code}|{scan}|{r}"]] for r in runs.get(code, ["42", "1", "2"])])  # noqa: E731  (runs, things)
named = lambda code, scan="T1", subset=0, n=400: get(subset, n, "single" if code[0] in "UV" else "count", code, scan, 1)  # noqa: E731


def lead(a, b, scan):
    subsets = max(int(k.split("|")[0]) for k in d["made up"] if int(k.split("|")[0]) < 100)
    x = named(a, scan).mean(1) - (named(b, scan).mean(1) if b else 0)
    people = np.std([named(a, scan, s).mean() - (named(b, scan, s).mean() if b else 0) for s in range(1, subsets + 1)]) * 2
    return x.mean(), people, np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


print("1. Found and named right, mean over the things; the lead of contrastive with its two errors (people, runs)")
for scan in ("T1", "FLAIR", "both"):
    print(f"  {scan:5s} " + "; ".join(f"{c} {named(c, scan).mean():.3f}" for c in ("C2", "A2", "C1", "A1", "P", "U2", "V2")))
    for b in ("A2", "P", "U2", "V2"):
        m, p, r = lead("C2", b, scan)
        print(f"        C2 - {b}: {m:+.3f}, people {p:.3f}, runs {r:.3f}; about [{m - 2 * np.hypot(p, r):+.3f}, {m + 2 * np.hypot(p, r):+.3f}]")
print("\n2. Each thing (T1), sorted by contrastive")
c, a, p, u = (named(k).mean(0) for k in ("C2", "A2", "P", "U2"))
v, both, both_a = named("V2").mean(0), named("C2", "both").mean(0), named("A2", "both").mean(0)
for i in np.argsort(-c):
    print(f"  {things[i]:28s} contrastive {c[i]:.2f}  autoencoder {a[i]:.2f}  plain {p[i]:.2f}  one unit {u[i]:.2f}  one component {v[i]:.2f}  | both scans {both[i]:.2f} {both_a[i]:.2f}")
print(f"  contrastive ahead of the autoencoder in {(c > a).sum()} of {len(c)}, ahead of one unit in {(c > np.maximum(u, v)).sum()}")

print("\n3. What the wrong names are (T1, contrastive): the most common wrong name")
said = np.mean([d["made up"]["0|400"]["said"][f"C2|T1|{r}"] for r in ("42", "1", "2")], 0)
for i, t in enumerate(things):
    w = said[i].copy()
    w[i] = 0
    j = int(w[:-1].argmax())
    print(f"  {t:28s} right {said[i, i]:.2f}, nothing found {said[i, -1]:.2f}, most common wrong name {things[j]} {w[j]:.2f}")

print("\n4. Is the clearest region a right one? (a right region holds at least a fifth of a structure)")
HERE = Path(__file__).resolve().parent
homes = json.loads((HERE.parent / "stage320/homes.json").read_text())["structures"]
PARTS = {"ventricles": ["LateralVentricle"], "hippocampus": ["Hippocampus"], "amygdala": ["Amygdala"], "entorhinal thickness": ["Entorhinal"], "deep grey matter": ["Thalamus", "Putamen", "Caudate", "Pallidum"],
         "temporal thickness": ["InferiorTemporal", "MiddleTemporal", "SuperiorTemporal", "Fusiform"], "left minus right ventricle": ["LateralVentricle"]}
import adni360  # noqa: E402  (only its list of measures)

names = json.loads((HERE.parent / "stage138/measure_names.json").read_text())
where = d["made up"]["0|400"]["where"]
for i, t in enumerate(things):
    got = []
    for m in adni360.THINGS[t]:
        words = names.get(m.lstrip("-"))
        words = (words if isinstance(words, str) else " ".join(map(str, words.values() if isinstance(words, dict) else words or []))).replace(" ", "").lower()
        got += [s for s in homes if s.lower() in words]
    right = np.max([np.array(homes[s]["share"]) >= 0.2 for s in set(got)], 0) if got else np.zeros(16, bool)
    line = f"  {t:28s} right regions {np.flatnonzero(right).tolist()}"
    for scan in ("T1", "FLAIR", "both"):
        w = np.mean([where[f"{scan}|{r}"][i] for r in ("42", "1", "2")], 0)
        clear = w[1]
        line += f" | {scan}: clearest is right {w[0][right].sum():.2f} (chance {right.mean():.2f}), clearest g{int(w[0].argmax()):02d} {w[0].max():.2f}, above the line: right {clear[right].mean() if right.any() else 0:.2f} other {clear[~right].mean():.2f}"
    print(line)
print("  nothing differs, share of trials' regions above the line, added over 16:", {k: round(float(np.sum(v[1])), 3) for k, v in d["nothing"]["where"].items()})
