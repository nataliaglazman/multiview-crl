"""Stage 237's noise check on simulated stand-ins (no ADNI data), run before the rules.

Stage 232's stand-in worlds (noise232.world_data with the tau weights calibrated in noise232.json): 303 subjects, tier
0, the six biomarkers with ADNI's own correlations among them, 32 boxes on A1's skeleton, ten scores from one shared
factor. F, F2 (weaker) and FR (more redundant scores): the shared factor is caused by the sum of the two tau PET
measures. D: tau PET causes ADAS-13's and MoCA's own parts. N: nothing links a biomarker to a score.

Per world and replicate, with score237's own code (merge_rows, variants, read_graph, summarize), on the full sample and
on 80% subsamples, the same draws for every graph:
- b: the merged node and the composite (R237b's f: the merged node adjacent to the composite);
- a: the merged node and the ten scores (R237a's f: the merged node adjacent to a score);
- b0: the unmerged composite graph (stage 232's R237b graph), for the change.

    python noise237.py OUT.json [--jobs 6] [--resamples 30] [--reps 2]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage232"), str(HERE.parent / "stage229"), str(HERE.parent / "stage226"),
                str(HERE.parent / "stage225")]
import noise232 as NZ  # noqa: E402
import score232 as S  # noqa: E402
import score237 as T  # noqa: E402

WORLDS = {"F": 1, "F2": 2, "FR": 5, "D": 3, "N": 4}
WEIGHTS = json.loads((HERE.parent / "stage232" / "noise232.json").read_text())["weights"]


def check_world(world, rep, jobs, resamples):
    from joblib import Parallel, delayed

    data, names = NZ.world_data(world, WEIGHTS[world], rep)
    bio = [c for c in names if c in NZ.S225_BIO]
    bio_m = [T.TAU if c == T.PAIR[0] else c for c in bio if c != T.PAIR[1]]
    scores = [c for c in names if S.tier_of(c) == 2]
    comp, _, _ = S.composite(data[:, [names.index(c) for c in scores]], names=scores)
    var = T.variants(data, names, comp)
    todo = [(v, r) for v in var for r in [None] + list(range(resamples))]
    res = Parallel(n_jobs=jobs, backend="loky")(
        delayed(T.read_graph)(var[v][0], var[v][1], bio if v == "b0" else bio_m, var[v][2],
                              None if r is None else S.draw(len(data), [237, 9, WORLDS[world], rep, r]))
        for v, r in todo)
    out = {"world": world, "rep": rep}
    for v in var:
        got = [x for (vv, r), x in zip(todo, res) if vv == v]
        out[v] = T.summarize(got[0], got[1:], bio if v == "b0" else bio_m, var[v][2])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--resamples", type=int, default=30)
    p.add_argument("--reps", type=int, default=2)
    a = p.parse_args(argv)
    t = time.time()
    rows = []
    for world in WORLDS:
        for r in range(a.reps):
            row = check_world(world, r, a.jobs, a.resamples)
            rows.append(row)
            b, a0, b0 = row["b"], row["a"], row["b0"]
            print(f"{world} rep {r}: b merged node - composite {b['f']:.2f} (full {b['full_biomarkers']}; other "
                  f"biomarkers " + ", ".join(f"{x} {f:.2f}" for x, f in b["per_biomarker"].items()
                                             if f > 0 and x != T.TAU) + f") | unmerged b0 any biomarker "
                  f"{b0['any_biomarker']:.2f} | a merged node - a score {a0['f']:.2f} (full {a0['full_tau_to']}; "
                  + ", ".join(f"{x} {f:.2f}" for x, f in a0["per_target"].items() if f > 0) + "; other biomarkers "
                  + ", ".join(f"{x} {f:.2f}" for x, f in a0["per_biomarker"].items() if f > 0 and x != T.TAU) + ")",
                  flush=True)
    for row in rows:
        for v in ("a", "b", "b0"):
            row[v].pop("full_edges", None)
    Path(a.out).write_text(json.dumps({"rows": rows, "seconds": round(time.time() - t)}, indent=1) + "\n")
    print(f"done in {round(time.time() - t)} s")


if __name__ == "__main__":
    main()
