"""Stage 323: gate, control and both rules once more from the saved parts, in plain NumPy and without ways323.py or bias304.py. Group results only.

  python check323.py RESULT.json PARTS PARTS318 PARTS304
"""
import json
import sys
from glob import glob

import numpy as np

from check318 import LESION, ends, middle, read

NOW, GENTLE = 0, 2  # "as now" and "a tenth" among the ways


def load(folder, stem):
    out = {}
    for f in sorted(glob(f"{folder}/{stem}_*of*.npz")):
        with np.load(f) as d:
            assert list(d["ways"]) == ["as now", "same settings", "a tenth", "a hundredth"]
            for j, m in enumerate(d["names"].astype(str)):
                assert m not in out
                out[m] = d["bias"][..., j], d["unread"][:, :, j], d["price"][:, j]
    assert out, stem
    return out


def main(result, parts, new, old):
    said, gap, gate = json.load(open(result)), 0.0, [0.0, 0.0, 0.0]
    show = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"

    def same(mine, theirs):
        nonlocal gap
        gap = max(gap, float(np.abs(np.array(mine) - np.array(theirs)).max()))

    G = {s: load(parts, s) for s in ("best_both_E_0", "best_both_R_0", "best_both_E_64", "best_both_X_0", "two_T1_E_0", "two_T1_R_0", "two_FLAIR_E_0", "two_FLAIR_R_0")}
    for s, folder in (("best_both_E", new), ("best_both_R", old), ("two_T1_E", new), ("two_T1_R", old), ("two_FLAIR_E", new), ("two_FLAIR_R", old)):
        saved = read(folder, s)
        assert sorted(saved) == sorted(G[s + "_0"])
        for m, (bias, unread, price) in G[s + "_0"].items():
            gate = [max(g, float(np.abs(a - b).max())) for g, a, b in zip(gate, (unread, bias[:, NOW], price), (saved[m][1], saved[m][0], saved[m][2]))]
    ok = gate[0] <= 0.002 and gate[1] <= 0.002 and gate[2] <= 1e-9
    print(f"gate: reads within {gate[0]:.1e}, bias as now within {gate[1]:.1e}, nothing adjusted within {gate[2]:.1e}:", "PASSES" if ok else "FAILS")
    names = sorted(G["best_both_E_0"])
    mean = lambda s, way: sum(G[s][m][0][:, way] for m in names) / len(names)
    price, blind = sum(G["best_both_E_0"][m][2][0] for m in names) / len(names), middle(mean("best_both_X_0", GENTLE))[0]
    same([price, blind], [said["control"]["nothing adjusted"], said["control"]["a tenth"]])
    print(f"control: {blind:.4f} against {price:.4f} with nothing adjusted:", "PASSES" if abs(blind - price) <= 0.02 else "FAILS")
    now = mean("best_both_E_0", NOW)
    for label, new_way, key in (("gentler adjustment", mean("best_both_E_0", GENTLE), "E 0 a tenth"), ("64 numbers", mean("best_both_E_64", NOW), "E 64 as now")):
        d, seeds = ends(middle(new_way) - middle(now)), (new_way - now)[:, 0]
        same(d, said["average"][key]["delta"]), same(seeds, said["average"][key]["seeds"])
        word = "IT HELPS" if d[0] <= -0.01 and d[2] < 0 and seeds.max() < 0 else "IT HURTS" if d[0] >= 0.01 and d[1] > 0 and seeds.min() > 0 else "UNCLEAR"
        print(f"{label}, {len(names)} measures: {middle(new_way)[0]:.4f} against {middle(now)[0]:.4f} as now, change {show(d)}, seeds {np.round(seeds, 4)}: {word}")
    for how in ("both scans", "one scan"):
        pick = lambda c: G[f"best_both_{c}_0"][LESION][0][:, GENTLE] if how == "both scans" else (G[f"two_T1_{c}_0"][LESION][0] + G[f"two_FLAIR_{c}_0"][LESION][0])[:, GENTLE] / 2
        e, r = pick("E"), pick("R")
        d, pairs = ends(middle(e) - middle(r)), (e[:, None, 0] - r[None, :, 0]).ravel()
        same(d, said["one"][f"lesion load, {how}, a tenth"]["delta"]), same(pairs, said["one"][f"lesion load, {how}, a tenth"]["pairs"])
        word = "LESS BIAS" if d[0] <= -0.06 and d[2] < 0 and pairs.max() < 0 else "MORE BIAS" if d[0] >= 0.06 and d[1] > 0 and pairs.min() > 0 else "NO CLEAR DIFFERENCE"
        print(f"lesion load, {how}, gentler: regional {middle(e)[0]:.4f}, whole-brain {middle(r)[0]:.4f}, difference {show(d)}, pairs {pairs.min():+.4f} to {pairs.max():+.4f}: {word}")
    print(f"largest gap to the scorer's own numbers: {gap:.1e}:", "THE SAME" if gap < 1e-9 else "NOT THE SAME")
    return gap


if __name__ == "__main__":
    main(*sys.argv[1:5])
