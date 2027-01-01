"""Stage 482, part D counted again: which of the seven brain measures is each marker linked to, in 400 subsets? Markers from the raw tables and the reader of stage 433's second program (again433.py), PC written in recount482.py.
Shared with the first program: people with FreeSurfer, their folds and measures, and which 80% are drawn. Group numbers only.   python recount_nodes482.py O --adni A [--jobs J]"""
import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import norm, rankdata

import again433 as R
import recount482 as mine


def shares(x, w, crit):
    """Share of the subsets in which the last column keeps a link to each of the others."""
    return np.mean([[j in mine.links_kept(x[v > 0], crit)[len(x.T) - 1] for j in range(len(x.T) - 1)] for v in w], 0)


if __name__ == "__main__":
    import graph331 as G
    import pc331 as P
    import read384 as Q

    q = argparse.ArgumentParser()
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    names = [m["name"] for m in json.loads((Path(P.__file__).parent.parent / "stage371/measures371.json").read_text())["measures"]]
    p, crit = Q.people_of(a.o, "all"), NormalDist().inv_cdf(.975)
    m = p.y[:, [names.index(x) for x in mine.SEVEN]]
    m = (m - m.mean(0)) / m.std(0)
    markers, _, _ = R.cohort(a.adni)
    place, out = {r: i for i, r in enumerate(p.rows.tolist())}, {}

    def read(name):
        x, got = mine.R.code_of(a.adni, name)[p.rows], np.zeros(m.shape)
        for fit, new in p.folds:
            for j in range(7):
                got[new, j] = mine.R.reader(x[fit], m[fit, j], x[new])
        return got

    seven = {**dict(zip(("g42", "c42", "e42"), Parallel(n_jobs=3)(delayed(read)(n) for n in ("g42", "c42", "e42")))), "true": m}
    jobs = []
    for mk, (rows, v) in markers.items():
        on = [i for i, r in enumerate(rows.tolist()) if r in place and p.held[place[r]]]
        at, y = np.array([place[rows[i]] for i in on]), v[on]
        order = np.argsort(at)
        at, y = at[order], norm.ppf((rankdata(y[order]) - .5) / len(at))
        w = P.subsets(len(at), round(G.KEEP * len(at)), G.SUBSETS)
        jobs += [(n, mk, np.column_stack([s[at], y]), w) for n, s in seven.items()]
    got = Parallel(n_jobs=a.jobs)(delayed(shares)(x, w, crit) for _, _, x, w in jobs)
    for (n, mk, x, _), s in zip(jobs, got):
        with np.load(a.o / f"seven/node_{n}_{mk}.npz") as d:
            first, people = d["new|as in the paper|share"], int(d["new|as in the paper|n"])
        out[f"{n} {mk}"] = {"people, second and first": [len(x), people], "second": np.round(s, 4).tolist(), "first": np.round(first, 4).tolist(), "largest difference": float(np.abs(s - first).max())}
    far = max(v["largest difference"] for v in out.values())
    (a.o / "again_nodes.json").write_text(json.dumps({"largest difference of a share": far, "same people": all(len(set(v["people, second and first"])) == 1 for v in out.values()), "pieces": out}, indent=1))
    print("MARKER GRAPHS COUNTED AGAIN:", len(out), "graphs, largest difference of a share", round(far, 4))
    for k in ("g42", "c42", "e42", "true"):
        print(k, "hippocampus, second | first:", " ".join(f"{out[f'{k} {x}']['second'][3]:.2f}|{out[f'{k} {x}']['first'][3]:.2f}" for x in markers))
