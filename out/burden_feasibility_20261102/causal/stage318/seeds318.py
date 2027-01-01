"""Stage 318, on the PC: are stage 305's 16 regions stable from one training seed to the next? Two saved results side by side, nothing new
is fitted: how well one seed's code predicts another's (stage 305's seed check), and how well each seed reads a measure from that region alone
(stage 317's reads: held-out R2, one scan at a time, T1 and FLAIR averaged). Group results only.

  python seeds318.py OUT.json READS_DIR       # READS_DIR: stage 317's G??_s*.pkl, R512_s*.pkl and C512_s*.pkl; also writes OUT.csv
"""
import csv
import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

CAUSAL = Path(__file__).resolve().parent.parent
SEEDS, LESION, VENT = (42, 1, 2), "ST128SV", "ST96SV"
SIDES = {**{f"g{i:02d}": f"G{i:02d}" for i in range(16)}, "16 regions together": "R512", "whole-brain code": "C512"}


def places():
    """Each region's place in words, as stage 317's figure names it (there the lateral regions' reads showed that low numbers are the left)."""
    import cuts318 as X

    sys.path.insert(0, str(CAUSAL / "stage317"))
    import plot317

    geo = np.load(X.STORED)["GEO16"]
    voxels = np.argwhere(geo >= 0)
    return {f"g{i:02d}": plot317.place(np.argwhere(geo == i).mean(0), (voxels.min(0), voxels.max(0)), True) for i in range(16)}


def main(out, folder):
    score = json.loads((CAUSAL / "stage317" / "score.json").read_text())
    agree = json.loads((CAUSAL / "stage305" / "agree.json").read_text())
    names, whole = score["names"], score["tables"]["whole"]
    keep, m = np.array(whole["readable"]), len(names)
    rep, gap = {}, 0.0
    for name, code in SIDES.items():
        each = []
        for s in SEEDS:
            r = pickle.loads((Path(folder) / f"{code}_s{s}.pkl").read_bytes())["result"]["r2h"]
            each.append(np.mean([r[v]["kernel"][:m] for v in ("T1", "FLAIR")], axis=0))
        each = np.array(each)
        want = whole["regions"][code] if code in whole["regions"] else whole["per_measure"][code]
        gap = max(gap, float(np.abs(np.median(each, 0) - want).max()))  # stage 317's own medians
        pairs = [np.abs(each[i] - each[j])[keep] for i, j in combinations(range(3), 2)]
        rep[name] = {"lesion": each[:, names.index(LESION)].tolist(), "ventricle": each[:, names.index(VENT)].tolist(), "mean": each[:, keep].mean(1).tolist(),
                     "typical difference": float(np.median(pairs)), "95th percentile": float(np.percentile(pairs, 95)),
                     "same order": float(np.median([np.corrcoef(each[i, keep], each[j, keep])[0, 1] for i, j in combinations(range(3), 2)]))}
        if name in agree["blocks"]:
            rep[name]["code"] = agree["blocks"][name]["a_new"]["a_all"]
    Path(out).write_text(json.dumps({"seeds": SEEDS, "measures": int(len(keep)), "gap to stage 317": gap, "sides": rep}, indent=1))
    where, order = places(), sorted((n for n in rep if n[0] == "g"), key=lambda n: -np.median(rep[n]["lesion"]))
    with open(Path(out).with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region", *(f"seed {s}" for s in SEEDS)])
        for n in (*(x for x in rep if x[0] != "g"), *order):
            w.writerow([where.get(n, n), *(round(x, 3) for x in rep[n]["lesion"])])
    ranks = np.array([np.argsort(np.argsort([rep[n]["lesion"][i] for n in order])) for i in range(3)])
    print("lesion load, order of the 16 regions from seed to seed (rank correlations):", [round(float(np.corrcoef(ranks[i], ranks[j])[0, 1]), 3) for i, j in combinations(range(3), 2)])
    print("top four per seed:", [[f"{n} {where[n]}" for n in sorted(order, key=lambda n: -rep[n]["lesion"][i])[:4]] for i in range(3)])
    print("typical gap, range over the 16 regions:", min(rep[n]["typical difference"] for n in order), max(rep[n]["typical difference"] for n in order))
    print(f"stage 317's medians come back within {gap:.1e}; {len(keep)} measures")
    print("region: one seed's code predicts another's | lesion load read by seed 42, 1, 2 (largest gap) | right ventricle | typical gap between two seeds over all measures")
    for n, v in rep.items():
        t = lambda x: " ".join(f"{q:.3f}" for q in x) + f" ({max(x) - min(x):.3f})"
        c = v.get("code")
        c = f"{c['median'] if isinstance(c, dict) else c:.3f}" if c is not None else "  -  "
        print(f"  {n:20s} {c} | {t(v['lesion'])} | {t(v['ventricle'])} | {v['typical difference']:.3f}, 95% below {v['95th percentile']:.3f}; same order {v['same order']:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
