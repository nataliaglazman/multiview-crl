"""Stage 495, follow-up: the FLAIR-alone numbers behind its two words once more, by stage 481's second reader (253 measures) and stages 433 and 488's second reader and PC (graphs), intervals by stage 489's second way.
  python reflair495.py [jobs]"""
import json
import sys
from pathlib import Path

import numpy as np

import flair495 as Q
import recount489 as R9

O, F1, N = Q.O, Q.F1, Q.N
OLDER = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
MAIN = [("t0", 42), ("t1.25", 42)] + [(v, s) for v in "nc" for s in N.SEEDS]


def one(version, seed):
    p = F1.people()  # first: it adds the older stages' folders
    sys.path += [str(OLDER / "stage481"), str(OLDER / "stage433"), str(N.HERE.parent / "stage488")]
    import pc331 as P
    import read420 as A
    import recount481 as twice
    from again433 import reader
    from recount488 import CRIT, links_kept

    big, seven = F1.measures(p)
    train, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    with np.load(O / f"local/{F1.VERSIONS[version][0]}_{seed}.npz") as d:
        x = twice.S.alike(d["clean"][1].astype(float), train)
    y, guess, read = (big - big.mean(0)) / big.std(0), np.zeros(big.shape), np.empty((len(big), 7))
    for fit, out in p.folds:
        w = twice.S.alike(x, fit)
        guess[out] = twice.S.reader(w, w[out], y, fit)
        for j, q in enumerate(seven):
            read[out, j] = reader(x[fit], big[fit, q], x[out])
    groups, gw = A.P.groups_of()
    measures = float((twice.S.explained(y[new], guess[new], [np.arange(len(new))]) @ gw[:253, groups.index(A.MAIN)])[0])
    scores = []
    for t, true in zip(*P.draw(big[:, seven], p.held, range(F1.sizes()[0]))):
        on = links_kept(np.column_stack([read[new], t]), CRIT)
        real, got = {(i, j) for i in range(7) for j in range(7, 12) if true[i, j] or true[j, i]}, {(i, j) for i in range(7) for j in on[i] if j >= 7}
        scores.append(2 * len(real & got) / max(len(real) + len(got), 1))
    print("AGAIN", version, seed, flush=True)
    return version, seed, measures, float(np.mean(scores))


def main(jobs):
    from joblib import Parallel, delayed

    import reflair495 as me

    first = json.loads((O / "flair.json").read_text())
    far, m = {}, {}
    for v, s, measures, score in Parallel(n_jobs=jobs)(delayed(me.one)(*k) for k in MAIN):
        far[f"F1 {v}_{s}"] = abs(score - float(np.load(O / f"parts/{v}_{s}_FLAIR.npz")["score"][0]))
        far[f"253 {v}_{s}"] = abs(measures - float(np.load(O / f"parts/read_{v}_{s}_FLAIR.npz")["measures"][0]))
        m[v, s] = measures, score
    get = lambda v, name, what: np.stack([np.load(O / f"parts/{name}{v}_{s}_FLAIR.npz")[what] for s in N.SEEDS])
    a, b = (np.load(O / f"parts/{v}_42_FLAIR.npz")["score"] for v in ("t0", "t1.25"))
    half = 1.96 * 2 * np.sqrt(np.mean((a[1:] - b[1:] - np.mean(a[1:] - b[1:])) ** 2))
    gap = a[0] - b[0]
    reading = R9.draw_ends(get("n", "read_", "measures") - get("c", "read_", "measures"))
    words = {"1": "SHARED INFORMATION IS LOST" if gap >= .05 and gap - half > 0 else "NOT FLAIR'S" if gap + half < .05 else "CAN'T TELL",
             "3": "SHARED INFORMATION IS LEFT OUT" if reading[0] >= .015 and reading[1] > 0 else "NOT SHOWN" if reading[2] < .015 else "CAN'T TELL"}
    own = {"1": m["t0", 42][1] - m["t1.25", 42][1], "3": float(np.mean([m["n", s][0] - m["c", s][0] for s in N.SEEDS])), "graph, n - c": float(np.mean([m["n", s][1] - m["c", s][1] for s in N.SEEDS]))}
    ok = max(v for k, v in far.items() if k.startswith("F1")) <= .003 and max(v for k, v in far.items() if k.startswith("253")) <= .003 and words == first["words"]
    (O / "reflair.json").write_text(json.dumps({"ok": bool(ok), "distances": far, "words": words, "the second program's own gaps": own}, indent=1))
    print("SECOND PROGRAM", "AGREES" if ok else "DIFFERS", json.dumps({k: float(f"{v:.2g}") for k, v in far.items()}), words, json.dumps({k: round(v, 4) for k, v in own.items()}), flush=True)


if __name__ == "__main__":
    import reflair495 as me

    me.main(int((sys.argv[1:] or [4])[0]))
