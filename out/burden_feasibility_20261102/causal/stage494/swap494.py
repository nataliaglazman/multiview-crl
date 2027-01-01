"""Stage 494 (RULES.md): why does alignment cost graph score? Saved networks, lab PC, no training.
  python swap494.py codes | read [jobs] | graph [jobs] | words | show
A measure's reading W is cut into O, the reading of its own part, and C = W - O, the reading of its general pattern. A mixture takes C from one version of the code and O from another.
Codes, reader, studies, PC: the programs of stages 491 and 489 as they are."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
O = Path(os.environ.get("S494_PRIVATE", "/dev/shm/stage494_private"))
os.environ["S491_PRIVATE"] = str(O)  # the older programs read and write there
sys.path[:0] = [str(HERE), str(HERE.parent / "stage491")]
import new491 as N  # noqa: E402
import answer489 as A9  # noqa: E402

F1, SEEDS, VIEWS = N.F1, N.SEEDS, {"side": (0, 1), "T1": (0,), "FLAIR": (1,)}
F1.VERSIONS = {"x0": ("detail", 1, 0), "x1": ("detail", 1, 1), "x2": ("detail", 1, 2), "n": ("aligned", 0, 0), "s": ("answers", 0, 0), "c": ("one", 0, 0)}
NAMES = {"x0": "LD projected, before the alignment", "x1": "after one trip (the draft's)", "x2": "after two trips", "n": "new network, its code", "s": "new network, its answers", "c": "usual network"}
PAIRS = {"align": ("x0", "x2"), "new": ("n", "c"), "once": ("x0", "x1"), "out": ("n", "s")}  # the better version first
FULL, ALONE = ("align", "new"), ("x0", "n", "c")
READ = [(v, s, "side") for v in F1.VERSIONS for s in SEEDS] + [(v, s, h) for v in ALONE for s in SEEDS for h in ("T1", "FLAIR")]
ways = lambda pair: [(a, b) for a in PAIRS[pair] for b in PAIRS[pair]]  # (general pattern from, own parts from)
WITH = list(dict.fromkeys((a, b, s) for k in FULL for a, b in ways(k) for s in SEEDS))
POINT = [t for t in dict.fromkeys([(a, b, s) for k in PAIRS if k not in FULL for a, b in ways(k) for s in SEEDS] + [(v, w, s) for v in ("x0", "n") for w in ("none", "others") for s in SEEDS]) if t not in WITH]


def truth(p):
    big, seven = F1.measures(p)
    m = big[:, seven]
    return m, F1.own_parts(m, np.flatnonzero(~p.held)), np.flatnonzero(p.held)


def read_one(v, s, h, p):
    import align474 as M
    import read420 as A

    path = O / f"read/{v}_{s}_{h}.npy"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    m, own, new = truth(p)
    k = np.stack([sum(M.gram(c[i], fit) for i in VIEWS[h]) for (fit, _), c in zip(p.folds, F1.made(v, s, p))])
    got = A.predicted(p, k, np.full(5, N.WIDTH.get(v, 512.0) * len(VIEWS[h])), np.column_stack([m, own]))[new]
    assert np.isfinite(got).all()
    np.save(path.with_suffix(".tmp.npy"), got)
    os.replace(path.with_suffix(".tmp.npy"), path)
    print("READ", v, s, h, flush=True)


def parts(v, s, h="side"):
    """The reading's general pattern and own part, (272, 7) each."""
    x = np.load(O / f"read/{v}_{s}_{h}.npy")
    return x[:, :7] - x[:, 7:], x[:, 7:]


def mixture(general, own, s):
    c = parts(general, s)[0]
    if own == "none":
        return c
    if own == "others":
        return c + parts(general, s)[1][np.random.default_rng(494).permutation(len(c))]
    return c + parts(own, s)[1]


def points(m, x, held):
    """The full group's row of steps489.graphs, without the draws of people."""
    import pc331 as P

    z, true = P.draw(m, held, range(F1.sizes()[0]))
    f, hit, extra = P.f1(P.links_of(np.ones((1, len(x))), x, z, batch=4), true)["brain-table"]
    return {"score": f.mean(1), "hits": hit.mean(1), "false": extra.mean(1)}


def graph_one(a, b, s, p):
    path = O / f"graph/{a}_{b}_{s}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    got = (F1.graphs if (a, b, s) in WITH else points)(truth(p)[0], mixture(a, b, s), p.held)
    np.savez(path.with_name(f".{path.name}"), **{k: got[k] for k in ("score", "hits", "false")})
    os.replace(path.with_name(f".{path.name}"), path)
    print("GRAPH", a, b, s, flush=True)


def every(what, jobs):
    from joblib import Parallel, delayed

    import swap494 as me

    p = F1.people()
    (O / what).mkdir(exist_ok=True)
    todo = {"read": READ, "graph": WITH + POINT}[what]
    Parallel(n_jobs=jobs)(delayed({"read": me.read_one, "graph": me.graph_one}[what])(*t, p) for t in todo)
    print(what.upper(), "DONE", len(todo), flush=True)


# ---- the words
def match(w, a, b):
    """Weighted correlation of each column of a and b, (draws, columns)."""
    n = w.sum(1)[:, None]
    x, y = w @ a / n, w @ b / n
    return (w @ (a * b) / n - x * y) / np.sqrt((w @ a**2 / n - x**2) * (w @ b**2 / n - y**2))


def cut(get, pair):
    """get(general from, own from) -> (copies, 1 + draws). The loss, the own parts' share and the general pattern's."""
    a, b = PAIRS[pair]
    aa, ab, ba, bb = get(a, a), get(a, b), get(b, a), get(b, b)
    return aa - bb, ((aa - ab) + (ba - bb)) / 2, ((aa - ba) + (ab - bb)) / 2


def cost_word(own, general, more):
    """[mean, low, high] each; more: own - general."""
    if own[1] > 0 and more[1] > 0:
        return "OWN PARTS"
    if general[1] > 0 and more[2] < 0:
        return "GENERAL PATTERN"
    return "BOTH" if own[1] > 0 and general[1] > 0 else "CAN'T TELL"


def match_word(less, copies):
    """less: own parts' match minus the general pattern's."""
    return "MATCH LESS" if less[0] <= -.10 and less[2] < 0 and max(copies) < 0 else "NOT LESS" if less[1] > -.10 else "CAN'T TELL"


def line_of(first, second):
    if second == "OWN PARTS":
        return "explained: T1 and FLAIR match less on what a region has of its own, alignment turns that down, and the graph lives on it" if first == "MATCH LESS" else "the graph loses with the regions' own parts; why alignment takes them is open"
    return "the explanation is wrong or only half of it" if second in ("GENERAL PATTERN", "BOTH") else "not explained"


def answer():
    import look471  # noqa: F401
    import read420 as A

    import bias304 as F

    p = F1.people()
    m, own, new = truth(p)
    w, known, bad, far = F.weights(int(p.held.sum()), p.seed), json.loads((HERE / "known.json").read_text()), [], {}
    full = lambda x, e: [float(v) for v in e(x)] + [x[:, 0].tolist()]
    score = lambda a, b: np.stack([np.load(O / f"graph/{a}_{b}_{s}.npz")["score"] for s in SEEDS])
    out = {"words": {}, "match": {}, "cut": {}, "mixtures": {}, "R2": {}, "own parts from one scan": {}}
    for v in ALONE:
        both = {k: np.stack([match(w, *(parts(v, s, h)[i] for h in ("T1", "FLAIR"))) for s in SEEDS]) for i, k in enumerate(("general", "own"))}
        np.savez(O / f"match_{v}.npz", **both)
        out["match"][v] = {k: full(x.mean(-1), A.over) for k, x in both.items()} | {"own minus general": full((both["own"] - both["general"]).mean(-1), A.over), "by measure": {k: dict(zip(A9.NODES, x[:, 0].mean(0).tolist())) for k, x in both.items()}}
        out["own parts from one scan"][v] = {h: float(np.mean([(1 - F.unread(w[:1], own[new], parts(v, s, h)[1])).mean() for s in SEEDS])) for h in ("T1", "FLAIR")}
    out["words"]["1"] = match_word(*(lambda x: (x[:3], x[3]))(out["match"]["x0"]["own minus general"]))
    for k in PAIRS:
        loss, o, g = cut(score, k)
        e = A9.ends if k in FULL else lambda x: [x[:, 0].mean()] * 3
        out["cut"][k] = {"loss": full(loss, e), "own parts": full(o, e), "general pattern": full(g, e), "own minus general": full(o - g, e), "own parts' share of the loss": float(o[:, 0].mean() / loss[:, 0].mean())}
    for k, name in (("align", "2"), ("new", "3")):
        out["words"][name] = cost_word(*(out["cut"][k][x][:3] for x in ("own parts", "general pattern", "own minus general")))
    out["words"]["in one line"] = line_of(out["words"]["1"], out["words"]["2"])
    for a, b, s in WITH + POINT:
        out["mixtures"].setdefault(f"{a} + {b}", []).append(float(np.load(O / f"graph/{a}_{b}_{s}.npz")["score"][0]))
    for v in F1.VERSIONS:
        r = [[1 - F.unread(w[:1], t[new], x)[0] for t, x in ((m, sum(parts(v, s))), (m - own, parts(v, s)[0]), (own, parts(v, s)[1]))] for s in SEEDS]
        out["R2"][v] = dict(zip(("whole", "general", "own"), np.mean(r, (0, 2)).tolist()))
        for name, got, want in (("F1", out["mixtures"][f"{v} + {v}"], known[v]["F1"]), ("whole", np.mean([x[0] for x in r], 0), known[v]["whole"]), ("own", np.mean([x[2] for x in r], 0), known[v]["own"])):
            far[f"{name} {v}"] = float(np.abs(np.array(got) - want).max())
            if not far[f"{name} {v}"] <= .002:
                bad.append(f"{name} {v}")
    return out | {"gate 1": {"fail": bad, "largest distance": max(far.values())}}


def tables(a):
    w, f, g, L = a["words"], A9.f, A9.g, []
    L += [f"IN ONE LINE: {w['in one line']}", "", f"1. match of T1 and FLAIR, LD projected before the alignment: {w['1']}"]
    L += [f"   {NAMES[v]}: general pattern {f(x['general'])}, own parts {f(x['own'])}; difference {g(x['own minus general'])}" for v, x in a["match"].items()]
    for k, name in (("align", f"2. loss of two trips: {w['2']}"), ("new", f"3. gain of the new network's code over the usual one: {w['3']}"), ("once", "one trip (no word, no interval)"), ("out", "answers against the code (no word, no interval)")):
        x = a["cut"][k]
        L += ["", name] + [f"   {y}: {g(x[y])}" for y in ("loss", "own parts", "general pattern", "own minus general")] + [f"   own parts' share of it: {x[chr(111) + 'wn parts' + chr(39) + ' share of the loss']:.2f}"]
    L += ["", "F1 of the mixtures: general pattern from + own parts from (copies)"] + [f"   {k}: {np.mean(x):.3f} ({', '.join(f'{y:.3f}' for y in x)})" for k, x in a["mixtures"].items()]
    L += ["", "R2 read, mean of seven: whole, general pattern, own part"] + [f"   {NAMES[v]}: " + ", ".join(f"{y:.3f}" for y in x.values()) for v, x in a["R2"].items()]
    L += ["", "own parts' R2 from T1 alone, FLAIR alone"] + [f"   {NAMES[v]}: {x['T1']:.3f}, {x['FLAIR']:.3f}" for v, x in a["own parts from one scan"].items()]
    L += ["", "match by measure (general, own), LD projected"] + [f"   {k}: {a['match']['x0']['by measure']['general'][k]:.2f}, {a['match']['x0']['by measure']['own'][k]:.2f}" for k in A9.NODES]
    return L


def main(what):
    a = answer()
    (O / "answer.json").write_text(json.dumps(a, indent=1))
    bad = list(a["gate 1"]["fail"])
    if what == "words":
        print("WORDS WRITTEN; gate 1", "FAIL: " + "; ".join(bad) if bad else "PASS", flush=True)
        return
    second = json.loads((O / "again.json").read_text())
    bad += [] if second["ok"] else ["the second program differs"]
    L = ["GATES " + ("FAIL: " + "; ".join(bad) if bad else "PASS"), f"  1, largest distance {a['gate 1']['largest distance']:.5f}; 2, second program {json.dumps(second['largest distances'])}, same words: {second['same words']}", ""]
    L += tables(a) if not bad or os.environ.get("S489_TRIAL") else ["nothing is read until this is explained"]
    (O / "answer.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L[:2]), flush=True)


if __name__ == "__main__":
    import swap494 as me

    a = sys.argv[1:]
    {"codes": N.codes, "read": lambda: me.every("read", int((a[1:] or [6])[0])), "graph": lambda: me.every("graph", int((a[1:] or [6])[0]))}.get(a[0], lambda: me.main(a[0]))()
