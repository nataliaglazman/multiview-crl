"""Stage 225 amendment A3's scorer on stand-ins (no ADNI data).

1. rank_normal keeps each column's order and makes it normal.
2. Power on a planted 45-node graph (44 monotone tanh edges, 42 U-shaped square edges) at n = 730 and 303: recall
   of each edge type and precision, for Fisher z, rank Fisher z and RCIT (PC, alpha .01, no tiers). Reported, not
   ruled on.
3. End to end on stage 213's stand-in world with --test rcit and --test rankz (5 permutations).

    python test_score225_a3.py OUT_DIR
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_score225 as T  # noqa: E402
import score225_a3 as SC  # noqa: E402


def planted(n, seed=0, p=45):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, p))
    mono, ushape = set(), set()
    for j in range(1, p):
        x[:, j] += 0.5 * np.tanh(x[:, j - 1])
        mono.add(frozenset((j - 1, j)))
        if j >= 3:
            x[:, j] += 0.3 * (x[:, j - 3] ** 2 - 1)
            ushape.add(frozenset((j - 3, j)))
        x[:, j] = (x[:, j] - x[:, j].mean()) / x[:, j].std()
    return x, mono, ushape


def power(n):
    from causallearn.search.ConstraintBased.PC import pc

    x, mono, ushape = planted(n)
    out = {}
    for test in ("fisherz", "rankz", "rcit"):
        t0 = time.time()
        data = SC.rank_normal(x) if test == "rankz" else x
        cg = pc(data, SC.ALPHA, "fisherz" if test == "rankz" else test, stable=True, show_progress=False)
        g = cg.G.graph
        found = {frozenset((i, j)) for i in range(len(g)) for j in range(i + 1, len(g)) if g[i, j] != 0 or g[j, i] != 0}
        out[test] = {"recall_monotone": len(found & mono) / len(mono), "recall_ushape": len(found & ushape) / len(ushape),
                     "precision": len(found & (mono | ushape)) / max(len(found), 1), "found": len(found),
                     "seconds": round(time.time() - t0, 1)}
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng(1)
    x = np.column_stack([rng.exponential(size=500), rng.integers(0, 2, 500), rng.standard_normal(500) ** 3])
    r = SC.rank_normal(x)
    for j in range(3):
        assert np.all(np.diff(r[np.argsort(x[:, j], kind="stable"), j]) >= -1e-12)
    assert abs(r[:, 0].mean()) < 0.01 and abs(r[:, 2].std() - 1) < 0.05
    print("rank_normal: order kept, normal scores")
    pw = {n: power(n) for n in (730, 303)}
    for n, rows in pw.items():
        for test, v in rows.items():
            print(f"power n={n} {test}: recall monotone {v['recall_monotone']:.2f}, U-shaped {v['recall_ushape']:.2f}; "
                  f"precision {v['precision']:.2f}; {v['found']} adjacencies; {v['seconds']} s")
    (out / "power.json").write_text(json.dumps({str(k): v for k, v in pw.items()}, indent=1))
    bank, work = T.build(out)
    for test in ("rcit", "rankz"):
        argv = T.args(out, work, f"score_{test}.json") + ["--coverage", "0.40", "--test", test]
        SC.main(argv)
        SC.main(["rules", str(out / f"score_{test}.json"), "--summary", str(out / f"rules_{test}.txt")])
        rep = json.loads((out / f"score_{test}.json").read_text())
        assert "stopped" not in rep and rep["test"] == test and rep["amendment"] == "A3"
        assert "_S_" not in json.dumps(rep) and f"test {test}" in (out / f"rules_{test}.txt").read_text()
        print(f"end to end ({test}): passes; {rep['r225']['verdict']} (stand-in, n = 112)")
    print("TEST SCORE225 A3 PASSES")
