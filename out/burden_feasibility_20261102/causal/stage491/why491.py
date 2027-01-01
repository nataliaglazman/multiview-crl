"""Stage 491, added after the answer was read: does a reading still follow its own measure once the other six readings are known? Described only.
  python why491.py -> why.json (group numbers only; needs the codes in memory)"""
import json
import os

import numpy as np

import new491 as N

F1, O = N.F1, N.O


def one(version, seed):
    import align474 as M
    import read420 as A

    os.sched_setaffinity(0, range(os.cpu_count()))
    p = F1.people()
    big, seven = F1.measures(p)
    m, new = big[:, seven], np.flatnonzero(p.held)
    k = np.stack([sum(M.gram(c[v], fit) for v in (0, 1)) for (fit, _), c in zip(p.folds, F1.made(version, seed, p))])
    x = A.predicted(p, k, np.full(5, N.WIDTH.get(version, 512.0) * 2), m)[new]
    t, own = m[new], F1.follows(m[new], x)
    with np.load(O / f"parts/{version}_{seed}_side.npz") as d:  # the same readings as in the answer
        assert np.abs(1 - ((t - x) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0) - d["whole"][0]).max() < .002
        found = d["found"][0]
    j = 3  # hippocampus: which other readings its reading resembles, against the measures themselves
    return version, seed, {"follows its measure": own.tolist(), "links found": found.tolist(), "hippocampus reading with the others": np.corrcoef(x.T)[j].tolist(), "hippocampus itself with the others": np.corrcoef(t.T)[j].tolist(),
                           "other measures' share in the reading": float(1 / np.linalg.inv(np.corrcoef(x.T))[j, j]), "the same for the measure": float(1 / np.linalg.inv(np.corrcoef(t.T))[j, j])}


def main():
    from joblib import Parallel, delayed

    import why491 as me

    F1.people()
    got = Parallel(n_jobs=14)(delayed(me.one)(v, s) for v in F1.VERSIONS for s in N.SEEDS if v != "g" or s == 42)
    out = {}
    for v in F1.VERSIONS:
        r = [x for a, _, x in got if a == v]
        out[v] = {k: np.mean([x[k] for x in r], 0).tolist() for k in r[0]}
    (O / "why.json").write_text(json.dumps(out, indent=1))
    names = ("grey", "ventricle", "lesion", "HIPPO", "entorhinal", "thalamus", "frontal")
    print("                " + " ".join(f"{x:>10}" for x in names))
    for k in ("follows its measure", "links found"):
        for v in out:
            print(f"{k[:12]:12} {v}  " + " ".join(f"{x:10.2f}" for x in out[v][k]))
    a = np.array([out[v]["follows its measure"] for v in "sncqfe"]); b = np.array([out[v]["links found"] for v in "sncqfe"])
    print("correlation over 6 networks, a measure at a time:", np.round([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(7)], 2))
    print("hippocampus: what its reading has by itself (1 = all, given the other six readings) | correlation of its reading with the others")
    for v in out:
        print(f"  {v}: {out[v][chr(111) + 'ther measures' + chr(39) + ' share in the reading']:.2f} | " + " ".join(f"{x:5.2f}" for x in out[v]["hippocampus reading with the others"]))
    print(f"  measured: {out['s']['the same for the measure']:.2f} | " + " ".join(f"{x:5.2f}" for x in out["s"]["hippocampus itself with the others"]))


if __name__ == "__main__":
    import why491 as me

    me.main()
