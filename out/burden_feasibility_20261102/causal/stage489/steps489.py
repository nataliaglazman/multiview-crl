"""Stage 489 (RULES.md): the graphs of the draft's own network before and after NP and the alignment. Saved networks, lab PC, no training.
  python steps489.py codes | look [jobs]
Codes: stage 478's program as it is, for the usual network and LD. Reader, studies and PC: stages 331, 418 and 420's, as they are.
Codes (a row a person) stay in this PC's memory (S489_PRIVATE); parts/ holds numbers of groups and draws of them."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")  # the older stages, only read
sys.path[:0] = [str(HERE), str(C / "stage478")]
import agree478 as S

O, SEEDS, HOWS = Path(os.environ.get("S489_PRIVATE", "/dev/shm/stage489_private")), (42, 1, 2), ("side", "T1", "FLAIR")
S.O = S.HERE = O  # nothing is written into stage 478's folders
S.KINDS, S.NETS = ("one", "detail"), [(k, s) for k in ("one", "detail") for s in SEEDS]
# version: (network, NP, trips there and back)
VERSIONS = {"c": ("one", 0, 0), "cx1": ("one", 1, 1), "q": ("detail", 0, 0), "qx": ("detail", 1, 0), "qxa": ("detail", 1, .25), "qxb": ("detail", 1, .5), "qx1": ("detail", 1, 1), "qx2": ("detail", 1, 2), "q1": ("detail", 0, 1)}


def people():
    """The 982 people of stage 474 on this PC; in a rehearsal made-up ones."""
    import look471 as L  # also adds the older stages' folders

    if not os.environ.get("S489_TRIAL"):
        return L.people()
    import code_to_code as T

    with np.load(O / "trial_people.npz") as d:
        y, held = d["y"], d["held"]
    n = len(y)
    return SimpleNamespace(rows=np.arange(n), y=y, held=held, seed=3, folds=[(np.setdiff1d(np.arange(n), h), h) for h in T.fold_list(n)])


def measures(p):
    """All 253 scaled over everyone, and where the graph's seven are among them."""
    import all371 as X
    import graph331 as G

    return (p.y - p.y.mean(0)) / p.y.std(0), [list(X.NAMES).index(x) for x in G.NODES.values()]


def own_parts(m, train):
    """Each measure less its best guess from the others; the lines are fitted on the training people."""
    out = np.empty_like(m)
    for j in range(m.shape[1]):
        rest = np.column_stack([np.ones(len(m)), np.delete(m, j, 1)])
        out[:, j] = m[:, j] - rest @ np.linalg.lstsq(rest[train], m[train, j], rcond=None)[0]
    return out


def made(version, seed, p):
    """Five times (one a fold): [T1's code, FLAIR's] of everyone, as stage 478's folds_of makes them."""
    import align474 as M

    kind, look, much = VERSIONS[version]
    train, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    with np.load(O / f"local/{kind}{'x' if look else ''}_{seed}.npz") as d:
        z = [M.scaled(c, train) for c in d["clean"]]
    if not much:
        return [z] * 5
    return [S.trip(M.Step(z, train, np.intersect1d(new, fit)), z, much) for fit, _ in p.folds]


def follows(m, x):
    """How well each reading follows its measure once the other readings are accounted for."""
    out = []
    for j in range(x.shape[1]):
        rest = np.column_stack([np.ones(len(x)), np.delete(x, j, 1)])
        a, b = (v - rest @ np.linalg.lstsq(rest, v, rcond=None)[0] for v in (m[:, j], x[:, j]))
        out.append(float(np.corrcoef(a, b)[0, 1]))
    return np.array(out)


def sizes():
    """Made-up studies and subsets of people: stage 331's 400 and 400; fewer in a rehearsal."""
    import graph331 as G

    return (100, 40) if os.environ.get("S489_TRIAL") else (G.STUDIES, G.SUBSETS)


def graphs(m, x, held, studies=None, every=10):
    """graph418.one's graphs of the readings x (scored people, 7), and the true links found by the measure that causes them, for everyone and for each of the 400 subsets."""
    import graph331 as G
    import pc331 as P

    n, (z, truth) = len(x), P.draw(m, held, range(studies or sizes()[0]))
    who, w = P.parents(truth), P.subsets(n, round(G.KEEP * n), sizes()[1])
    at = [np.nonzero(who == q) for q in range(P.SEVEN)]

    def count(rows):
        links = P.links_of(rows, x, z, batch=4)  # small blocks: the same links, five times faster with 14 side by side
        f, hit, extra = P.f1(links, truth)["brain-table"]
        found = np.stack([links[:, s, q, P.SEVEN + 3 + r].mean(1) if len(s) else np.full(len(rows), np.nan) for q, (s, r) in enumerate(at)], 1)
        return f.mean(1), hit.mean(1), extra.mean(1), found

    got = [count(np.ones((1, n))), *(count(w[i:i + every]) for i in range(0, len(w), every))]
    return dict(zip(("score", "hits", "false", "found"), (np.concatenate([g[j] for g in got]) for j in range(4))))


def one(version, seed, how, p):
    """One version, copy and choice of scans: its graphs, its readings and, for both scans, the agreement."""
    import align474 as M
    import read420 as A

    import bias304 as F

    path = O / f"parts/{version}_{seed}_{how}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    big, seven = measures(p)
    train, new, w = np.flatnonzero(~p.held), np.flatnonzero(p.held), F.weights(int(p.held.sum()), p.seed)
    m, both = big[:, seven], how == "side"
    own, out = own_parts(m, train), {}
    if version == "true":
        x = m[new]
    else:
        views = {"side": (0, 1), "T1": (0,), "FLAIR": (1,)}[how]
        codes = made("c" if version == "mixed" else version, seed, p)
        k = np.stack([sum(M.gram(c[v], fit) for v in views) for (fit, _), c in zip(p.folds, codes)])
        if version == "mixed":  # as graph418: every code goes to another person
            order = np.random.default_rng(323).permutation(len(m))
            k = k[:, order][:, :, order]
        read = A.predicted(p, k, np.full(5, 512.0 * len(views)), np.column_stack([m, own, big] if both else [m, own]))[new]
        x = read[:, :7]
        out |= {"whole": 1 - F.unread(w, m[new], x), "own": 1 - F.unread(w, own[new], read[:, 7:14]), "follows": follows(m[new], x)}
        if both:
            groups, gw = A.P.groups_of()
            out["measures"] = 1 - F.unread(w, big[new], read[:, 14:]) @ gw[:253, groups.index(A.MAIN)]
            far, at = np.empty((2, 2, 2, len(new))), np.full(len(p.held), -1)
            at[new] = np.arange(len(new))
            for (fit, o), c in zip(p.folds, codes):
                t = np.intersect1d(new, o)
                far[..., at[t]] = M.agreement(c, np.intersect1d(new, fit), t)
            out["agreement"] = np.mean([1 - (w @ far[0, v, 0]) / (w @ far[0, v, 1]) for v in range(2)], 0)
    out |= graphs(m, x, p.held)
    assert all(np.isfinite(v).all() for k, v in out.items() if k != "found" or not os.environ.get("S489_TRIAL"))
    new_path = path.with_name(f".{path.name}")
    np.savez(new_path, **out)
    os.replace(new_path, path)
    print("LOOKED", version, seed, how, flush=True)


def look(jobs):
    from joblib import Parallel, delayed

    import steps489 as me

    p = people()
    (O / "parts").mkdir(exist_ok=True)
    order = [("true", 0, "side"), ("mixed", 42, "side"), *((v, s, h) for h in HOWS for v in VERSIONS for s in SEEDS)]
    Parallel(n_jobs=jobs)(delayed(me.one)(*n, p) for n in order)
    print("LOOK DONE", len(order), flush=True)


def codes():
    for d in ("local", "results", "parts"):
        (O / d).mkdir(mode=0o700, exist_ok=True)
    S.codes()


if __name__ == "__main__":
    import steps489 as me

    a = sys.argv[1]
    {"codes": me.codes, "look": lambda: me.look(int((sys.argv[2:] or [14])[0]))}[a]()
