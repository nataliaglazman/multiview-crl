"""Stage 168, E6 (added 9 Dec 11:39, after E1's numbers and before computing this; HANDOFF section 6): do code batches
built on the whole code hold the global factors nearly constant within a batch? On each stage 166 run's trained test
export: each factor's spread (SD within the 31 nearest neighbours / SD in the population; both views' codes,
data.cluster_batches.nearest_neighbours as training uses it) under whole-code neighbourhoods and under each block's own
neighbourhoods (median over the 16 blocks); medians over the five seeds. Supports the hypothesis if lr's and brain's
whole-code spread is <= .5 of their block-neighbourhood spread while sulcal, ventricle and burden keep a ratio >= .7.

    python neighbourhoods.py OUT_JSON
"""

import json
import sys
from pathlib import Path

import numpy as np

import evaluate as V

import data.cluster_batches as cb

SUPPORT_GLOBAL, SUPPORT_LOCAL = 0.5, 0.7
GLOBAL, LOCAL = ("lr", "brain"), ("sulcal", "ventricle", "burden")


def spread(values, neighbours):
    return float((values[neighbours].std(1) / values.std(0)).mean())


def run(out):
    import factor_map as F

    z = F.factors("test")
    res = {"whole": {}, "block": {}, "ratio": {}}
    per_seed = []
    for s in V.SEEDS:
        meta, code = V.S6.load_blocks(V.export(s, "trained"), z)
        both = np.concatenate([code[v] for v in V.VIEWS], 1)
        whole = cb.nearest_neighbours(both, 31)
        row = {"whole": {}, "block": {}}
        for j, f in enumerate(V.G.NAMES):
            row["whole"][f] = spread(z[:, j : j + 1], whole)
        blocks = {}
        for c, (lo, hi) in meta["blocks"].items():
            nb = cb.nearest_neighbours(np.concatenate([code[v][:, lo:hi] for v in V.VIEWS], 1), 31)
            blocks[c] = {f: spread(z[:, j : j + 1], nb) for j, f in enumerate(V.G.NAMES)}
        for f in V.G.NAMES:
            row["block"][f] = float(np.median([blocks[c][f] for c in blocks]))
        per_seed.append(row)
    for f in V.G.NAMES:
        res["whole"][f] = float(np.median([r["whole"][f] for r in per_seed]))
        res["block"][f] = float(np.median([r["block"][f] for r in per_seed]))
        res["ratio"][f] = res["whole"][f] / res["block"][f]
    ok_global = all(res["ratio"][f] <= SUPPORT_GLOBAL for f in GLOBAL)
    ok_local = all(res["ratio"][f] >= SUPPORT_LOCAL for f in LOCAL)
    res["verdict"] = ("supports" if ok_global and ok_local else
                      "does not support" if not ok_global and not ok_local else "partly")
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print("factor     whole-code spread  block spread  ratio")
    for f in V.G.NAMES:
        print(f"{f:10s} {res['whole'][f]:17.2f} {res['block'][f]:13.2f} {res['ratio'][f]:6.2f}")
    print(f"E6: {res['verdict']} (lr and brain ratio <= {SUPPORT_GLOBAL}: {ok_global}; sulcal, ventricle, burden "
          f">= {SUPPORT_LOCAL}: {ok_local})")
    return res


if __name__ == "__main__":
    sys.exit(run(sys.argv[1]) and 0)
