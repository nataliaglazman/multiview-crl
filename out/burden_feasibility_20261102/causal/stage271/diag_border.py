"""Stage 271, post hoc and described (not a rule): are the code arm's leaks factors held borderline in a parcel?

A borderline factor (unique part read .07-.13 in a view) is neither required nor forbidden, but the rule's exclusion
target r_k conditions only on S. When a code carries a borderline factor that is a cause or an effect of k, it reads
r_k through the causal link. Per pair with a one-parcel factor, side A's T1 code (the only code saved) is read
against r_k given S (the rule's) and given S plus every factor borderline in either parcel.

    python diag_border.py OUT_JSON [--seeds 166 ...] [--methods H I] [--jobs 2]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core271 as K  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--seeds", type=int, nargs="+", default=[166])
    p.add_argument("--methods", nargs="+", default=["H", "I"])
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    reads_all = json.loads((HERE / "known" / "code_reads.json").read_text())["reads"]
    res = K.Residualizer(K.factors("train"), K.factors("test"))
    cache = np.load(HERE / "run" / "residuals.npz")
    res.cache = {tuple(int(x) for x in k.split("_") if x != ""): cache[k] for k in cache.files}
    report = {}
    for seed in a.seeds:
        st = {c: K.status_from_reads(reads_all[str(seed)][c]) for c in K.PARCELS}
        todo = []
        for p_i, (i, j) in enumerate(K.pairs()):
            shared, unique = K.pair_truth(st[i], st[j])
            if not shared or not unique:
                continue
            border = tuple(f for f in range(len(K.NAMES)) if "border" in (st[i][f], st[j][f]))
            todo.append((p_i, i, j, shared, unique, border))
        res.fill([tuple(sorted(set(s) | set(b))) for _, _, _, s, _, b in todo] + [s for _, _, _, s, _, _ in todo],
                 a.jobs)
        for method in a.methods:
            path = HERE / "run" / f"C{seed}_{method}_s0_sideA_T1.npz"
            rec = json.loads((HERE / "run" / f"C{seed}_{method}_s0.json").read_text())
            codes = np.load(path)
            rows = []
            for p_i, i, j, shared, unique, border in todo:
                both = tuple(sorted(set(shared) | set(border)))
                tg = np.column_stack([res.r(k, shared) for k in unique] + [res.r(k, both) for k in unique])
                r2 = K.kernel_r2_multi(codes[f"p{p_i}"].astype(np.float64), tg)
                n = len(unique)
                rows.append({"pair": [i, j], "unique": [K.NAMES[k] for k in unique],
                             "border": [K.NAMES[k] for k in border],
                             "given_S": [round(float(x), 4) for x in r2[:n]],
                             "given_S_and_border": [round(float(x), 4) for x in r2[n:]],
                             "rule_leaking": [K.NAMES[int(k)] for k in rec["rows"][p_i]["leaking"]]})
            lead = sum(any(x >= K.LINE for x in r["given_S"]) for r in rows)
            lead_b = sum(any(x >= K.LINE for x in r["given_S_and_border"]) for r in rows)
            report[f"C{seed}_{method}"] = {"pairs_with_U": len(rows), "side_A_T1_leaks_given_S": lead,
                                           "side_A_T1_leaks_given_S_and_border": lead_b, "rows": rows}
            print(f"C{seed} {method}: side A T1 code leaks (>= .10) in {lead} of {len(rows)} pairs given S, "
                  f"{lead_b} given S and the borderline factors", flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
