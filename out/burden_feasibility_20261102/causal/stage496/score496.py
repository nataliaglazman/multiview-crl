"""Stage 496 (RULES.md), part 2: agreement, reading and graphs with known links of every version, from the codes on the cluster. Processors only.
  python score496.py look O --adni A [--jobs J] | words O --adni A | show O --adni A
Reader, studies and PC: stages 331, 371 and 420's, called as stages 489 and 491 call them (their functions are copied here; test496.py compares them). parts/ holds numbers of groups and draws of them."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

SEEDS, HERE = (42, 1, 2), Path(__file__).resolve().parent
LABEL = {"P": "the model's own features, 512 numbers, no head", "C": "contrastive head", "R": "contrastive head with the new recipe, its code", "A": "contrastive head with the new recipe, its answers", "F": "the numbers that head is asked for (formula, no head)",
         "u": "our usual contrastive network, 1 mm", "D": "formula on the 1 mm scan", "B": "formula on the scan averaged to 2 mm",
         "n": "new network at 2 mm, its code", "N": "exact formula at 2 mm, T1 and FLAIR agreeing as well as in that code", "s": "new network at 2 mm, its answers", "E": "exact formula at 2 mm, as the network was asked to say it", "c": "our usual contrastive network, 2 mm"}
COPIES = {v: SEEDS if v in "CRAunsc" else (42,) for v in LABEL}
TASKS = [("true", 0, "side"), ("mixed", 42, "side")] + [(v, s, h) for h in ("side", "T1", "FLAIR") for v in LABEL for s in COPIES[v]]
NODES = ("grey matter", "ventricle", "lesion load", "hippocampus", "entorhinal thickness", "thalamus", "frontal area")
GAPS = (("A", "C"), ("R", "C"), ("C", "P"), ("D", "u"), ("D", "B"), ("C", "u"), ("A", "P"), ("R", "P"), ("A", "F"), ("A", "D"), ("P", "u"), ("B", "u"), ("n", "N"), ("s", "E"), ("N", "c"), ("E", "c"), ("n", "c"), ("s", "c"))
READ, GRAPH, NEAR = .015, .05, .03
KNOWN = json.loads((HERE / "known.json").read_text()) if (HERE / "known.json").exists() else {}
trial = lambda: bool(os.environ.get("S496_TRIAL"))


# ---- one version (stages 489 and 491, word for word but for where the code comes from)
def measures(p):
    import all371 as X
    import graph331 as G

    return (p.y - p.y.mean(0)) / p.y.std(0), [list(X.NAMES).index(x) for x in G.NODES.values()]


def own_parts(m, train):
    out = np.empty_like(m)
    for j in range(m.shape[1]):
        rest = np.column_stack([np.ones(len(m)), np.delete(m, j, 1)])
        out[:, j] = m[:, j] - rest @ np.linalg.lstsq(rest[train], m[train, j], rcond=None)[0]
    return out


def graphs(m, x, held, every=10):
    import graph331 as G
    import pc331 as P

    studies, subsets = (100, 40) if trial() else (G.STUDIES, G.SUBSETS)
    n, (z, truth) = len(x), P.draw(m, held, range(studies))
    who, w = P.parents(truth), P.subsets(n, round(G.KEEP * n), subsets)
    at = [np.nonzero(who == q) for q in range(P.SEVEN)]

    def count(rows):
        links = P.links_of(rows, x, z, batch=4)
        f, hit, extra = P.f1(links, truth)["brain-table"]
        found = np.stack([links[:, s, q, P.SEVEN + 3 + r].mean(1) if len(s) else np.full(len(rows), np.nan) for q, (s, r) in enumerate(at)], 1)
        return f.mean(1), hit.mean(1), extra.mean(1), found

    got = [count(np.ones((1, n))), *(count(w[i:i + every]) for i in range(0, len(w), every))]
    return dict(zip(("score", "hits", "false", "found"), (np.concatenate([g[j] for g in got]) for j in range(4))))


def agree(code, p):
    """How well one scan type's numbers are guessed from the other's in the 272 people, as in stage 474: (1 + draws)."""
    import align474 as M

    import bias304 as F

    train, new, w = np.flatnonzero(~p.held), np.flatnonzero(p.held), F.weights(int(p.held.sum()), p.seed)
    made = [M.scaled(c[p.rows], train) for c in code]
    far, at = np.empty((2, 2, 2, len(new))), np.full(len(p.held), -1)
    at[new] = np.arange(len(new))
    for fit, o in p.folds:
        t = np.intersect1d(new, o)
        far[..., at[t]] = M.agreement(made, np.intersect1d(new, fit), t)
    return np.mean([1 - (w @ far[0, v, 0]) / (w @ far[0, v, 1]) for v in range(2)], 0)


def one(O, version, seed, how):
    import align474 as M
    import read384 as Q
    import read420 as A

    import bias304 as F

    path = O / f"parts/{version}_{seed}_{how}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p = Q.people_of(O, "all")
    big, seven = measures(p)
    train, new, w = np.flatnonzero(~p.held), np.flatnonzero(p.held), F.weights(int(p.held.sum()), p.seed)
    m, both, out = big[:, seven], how == "side", {}
    own = own_parts(m, train)
    if version == "true":
        x = m[new]
    else:
        views = {"side": (0, 1), "T1": (0,), "FLAIR": (1,)}[how]
        with np.load(O / f"local/code_{'P' if version == 'mixed' else version}_{seed}.npz") as d:
            code = d["clean"]
        made = [M.scaled(c[p.rows], train) for c in code]
        k = np.stack([sum(M.gram(made[v], fit) for v in views) for fit, _ in p.folds])
        if version == "mixed":  # every code goes to another person
            order = np.random.default_rng(323).permutation(len(m))
            k = k[:, order][:, :, order]
        read = A.predicted(p, k, np.full(5, float(made[0].shape[1]) * len(views)), np.column_stack([m, own, big]))[new]
        x = read[:, :7]
        out |= {"whole": 1 - F.unread(w, m[new], x), "own": 1 - F.unread(w, own[new], read[:, 7:14])}
        groups, gw = A.P.groups_of()
        out["measures"] = 1 - F.unread(w, big[new], read[:, 14:]) @ gw[:253, groups.index(A.MAIN)]
        if both:
            out["agreement"] = agree(code, p)
    out |= graphs(m, x, p.held)
    tmp = path.with_name(f".{path.name}")
    np.savez(tmp, **out)
    os.replace(tmp, path)
    print("LOOKED", version, seed, how, flush=True)


def look(a):
    from joblib import Parallel, delayed

    import score496 as me

    (a.o / "parts").mkdir(exist_ok=True)
    Parallel(n_jobs=a.jobs)(delayed(me.one)(a.o, *t) for t in TASKS)
    print("LOOK DONE", len(TASKS), flush=True)


# ---- words
def graph_ends(x):
    """Stage 344's: (copies, 1 + subsets) -> [mean, low, high, copies]; a single copy has no spread of copies."""
    from scipy.stats import t

    many = len(x) > 1
    people, runs = (2 * x[:, 1:].mean(0).std()) ** 2, x[:, 0].var(ddof=1) / len(x) if many else 0.0
    df = (people + runs) ** 2 / (runs**2 / (len(x) - 1)) if runs > 0 else np.inf
    d, half = float(x[:, 0].mean()), float(t.ppf(.975, df) * np.sqrt(people + runs))
    return [d, d - half, d + half, x[:, 0].tolist()]


def draw_ends(x):
    """Stage 406's: people as drawn, the copies drawn again with them."""
    n, draws = len(x), x.shape[1] - 1
    pick = np.random.default_rng([406, n]).integers(0, n, (draws, n))
    d = x[:, 1:][pick, np.arange(draws)[:, None]].mean(1)
    return [float(x[:, 0].mean()), *(float(v) for v in np.percentile(d, [2.5, 97.5])), x[:, 0].tolist()]


def shared_word(both, flair):
    """Two gaps in reading, from both scans and from FLAIR alone. FreeSurfer's measures are made from T1, so whatever FLAIR alone tells about them is in both scans (Natalia's point)."""
    if both[2] < READ:
        return "NOT SHOWN"
    return "LEAVES OUT SHARED CONTENT" if both[0] >= READ and both[1] > 0 and flair[1] > 0 else "CAN'T TELL"


def cost_word(v):
    return "COSTS" if v[0] <= -READ and v[2] < 0 else "KEEPS" if v[1] > -READ else "CAN'T TELL"


def graph_word(v):
    return "BETTER GRAPH" if v[0] >= GRAPH and v[1] > 0 else "WORSE GRAPH" if v[0] <= -GRAPH and v[2] < 0 else "NO CLEAR DIFFERENCE"


def network_word(v):
    return "NEEDS THE NETWORK" if v[0] >= GRAPH and v[1] > 0 else "FORMULA DOES AS WELL" if v[2] < GRAPH else "CAN'T TELL"


def words_of(read, graph, agree):
    """read(a, b, scans), graph(a, b): [mean, low, high, copies] of a minus b; agree(a): mean agreement of T1 and FLAIR."""
    fair = agree("A") >= agree("C") - NEAR
    w = {"1": shared_word(read("A", "C", "side"), read("A", "C", "FLAIR")) if fair else "NOT COMPARABLE", "2": cost_word(read("C", "P", "side")), "3, answers": graph_word(graph("A", "C")), "3, code": graph_word(graph("R", "C")),
         "4, 1 mm": graph_word(graph("D", "u")), "4, 1 mm against 2 mm": graph_word(graph("D", "B")), "5, code": network_word(graph("n", "N")), "5, answers": network_word(graph("s", "E"))}
    if w["1"] == "LEAVES OUT SHARED CONTENT":
        line = "on the large model too, the contrastive head leaves out content that both scans share, and the recipe brings it back" + (", in the graphs too" if "BETTER GRAPH" in (w["3, answers"], w["3, code"]) else "; not shown for graphs")
    else:
        line = "on the large model, it is not shown that the contrastive head leaves out shared content" if w["1"] == "NOT SHOWN" else "can't tell"
    return w | {"in one line": line}


class Numbers:
    def __init__(self, O):
        self.z = {}
        for t in TASKS:
            with np.load(O / "parts/{}_{}_{}.npz".format(*t)) as d:
                self.z[t] = {k: d[k] for k in d.files}

    def get(self, version, what, how="side"):
        """(copies, 1 + draws[, 7])"""
        if how == "one":
            return (self.get(version, what, "T1") + self.get(version, what, "FLAIR")) / 2
        return np.stack([self.z[version, s, how][what] for s in COPIES[version]])


def answer(n):
    read = {(a, b): {h: draw_ends(n.get(a, "measures", h) - n.get(b, "measures", h)) for h in ("side", "one", "T1", "FLAIR")} for a, b in GAPS}
    graph = {(a, b): {h: graph_ends(n.get(a, "score", h) - n.get(b, "score", h)) for h in ("side", "one")} for a, b in GAPS}
    mean = lambda v, what, h="side": n.get(v, what, h)[:, 0].tolist()
    rows = {}
    for v in LABEL:
        r = {"name": LABEL[v], "agreement": mean(v, "agreement"), "253 measures": mean(v, "measures"), "253 measures, one scan": mean(v, "measures", "one"), "253 measures, T1 alone": mean(v, "measures", "T1"), "253 measures, FLAIR alone": mean(v, "measures", "FLAIR"), "F1": graph_ends(n.get(v, "score")), "F1, one scan": graph_ends(n.get(v, "score", "one")),
             "found of 2": float(n.get(v, "hits")[:, 0].mean()), "false": float(n.get(v, "false")[:, 0].mean())}
        for what, k in (("found", "true links found"), ("whole", "seven measures read"), ("own", "their own parts read")):
            r[k] = dict(zip(NODES, n.get(v, what)[:, 0].mean(0).tolist()))
        rows[v] = r
    agree = lambda v: float(np.mean(rows[v]["agreement"]))
    return {"words": words_of(lambda a, b, h: read[a, b][h], lambda a, b: graph[a, b]["side"], agree), "reading gaps": {f"{a} - {b}": g for (a, b), g in read.items()}, "graph gaps": {f"{a} - {b}": g for (a, b), g in graph.items()}, "versions": rows}


def gates(n):
    """Known scores come back: the model's features and our usual network at 1 mm, the two formulas, measured values; shuffled people read nothing."""
    bad, far = [], {}

    def near(name, got, want, most):
        far[name] = float(np.abs(np.array(got) - want).max())
        if not far[name] <= most:
            bad.append(name)

    for v, k in KNOWN.get("253 measures", {}).items():
        near(f"253 measures {v}", n.get(v, "measures")[:len(k), 0], k, .005)
    for v, k in KNOWN.get("agreement", {}).items():
        near(f"agreement {v}", n.get(v, "agreement")[:len(k), 0], k, .005)
    for v, k in KNOWN.get("F1", {}).items():
        near(f"F1 {v}", n.get(v, "score")[:, 0], k, .01)
    true, mixed = float(n.z["true", 0, "side"]["score"][0]), float(n.z["mixed", 42, "side"]["score"][0])
    near("measured values", [true], [KNOWN.get("measured values", np.nan)], .001)
    if not mixed <= .10:
        bad.append("shuffled people")
    return bad, far, {"measured values": true, "shuffled people": mixed}


def tables(a, note):
    w, f3 = a["words"], lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" + (f" ({', '.join(f'{x:+.3f}' for x in v[3])})" if len(v[3]) > 1 else "")
    r = lambda k, h="side": f3(a["reading gaps"][k][h])
    g = lambda k, h="side": f3(a["graph gaps"][k][h])
    agree = {v: float(np.mean(q["agreement"])) for v, q in a["versions"].items()}
    L = [f"IN ONE LINE: {w['in one line']}", "", f"1. the recipe's answers minus the contrastive head, reading: {w['1']}: {r('A - C')}; from FLAIR alone {r('A - C', 'FLAIR')}; from T1 alone (no word) {r('A - C', 'T1')}; agreement {agree['A']:.3f} against {agree['C']:.3f}",
         f"2. the contrastive head minus the model's own features, reading: {w['2']}: {r('C - P')}; one scan (no word) {r('C - P', 'one')}",
         f"3. graphs, the recipe's answers minus the contrastive head: {w['3, answers']}: {g('A - C')}", f"   the recipe's code minus the contrastive head: {w['3, code']}: {g('R - C')}; reading (no word) {r('R - C')}",
         f"4. graphs at 1 mm, the formula minus our usual network: {w['4, 1 mm']}: {g('D - u')}; reading (no word) {r('D - u')}", f"   the formula from 1 mm minus from 2 mm: {w['4, 1 mm against 2 mm']}: {g('D - B')}; reading (no word) {r('D - B')}",
         f"5. graphs at 2 mm, the new network's code minus the exact formula at the same agreement: {w['5, code']}: {g('n - N')}; reading (no word) {r('n - N')}; agreement {agree['n']:.3f} against {agree['N']:.3f}",
         f"   the network's answers minus the exact formula: {w['5, answers']}: {g('s - E')}; reading (no word) {r('s - E')}; agreement {agree['s']:.3f} against {agree['E']:.3f}", "", "beside, no words: reading | graphs"]
    L += [f"   {k}: {r(k)} | {g(k)}" for k in a["reading gaps"] if k not in ("A - C", "C - P", "R - C", "D - u", "D - B", "n - N", "s - E")]
    three = lambda x: f"{np.mean(x):.3f}" + (f" ({', '.join(f'{y:.3f}' for y in x)})" if len(x) > 1 else "")
    L += ["", f"version | numbers a scan | agreement | 253 measures | T1 alone | FLAIR alone | F1 | one scan | found of 2, false; measured values {a['checks']['measured values']:.3f}, shuffled people {a['checks']['shuffled people']:.3f}"]
    L += [f"  {q['name']} | {note['numbers a scan'].get(f'{v} 42')} | {three(q['agreement'])} | {three(q['253 measures'])} | {three(q['253 measures, T1 alone'])} | {three(q['253 measures, FLAIR alone'])} | {three(q['F1'][3])} | {three(q['F1, one scan'][3])} | {q['found of 2']:.2f}, {q['false']:.2f}" for v, q in a["versions"].items()]
    for k in ("true links found", "seven measures read", "their own parts read"):
        L += ["", f"{k}: " + ", ".join(NODES)] + [f"  {q['name']}: " + " ".join(f"{x:.2f}" for x in q[k].values()) for q in a["versions"].values()]
    s = note["numbers to say"]
    L += ["", "settings tried: " + "; ".join(f"batch {q['batch']}, step size {q['lr']}, shrinking {q['decay']:g}: {q['held-back loss']:.3f}" for q in note["settings tried"])]
    L += [f"{k}: " + "; ".join(f"copy {q['seed']}: held-back loss {q['held-back loss']:.3f} at step {q['step']}, right picks {q['right picks']:.2f} (chance {q['chance']:.3f}), said {q['said']:.3f}" for q in v) for k, v in note["heads"].items()]
    return L + [f"numbers to say: {s['kept']} of {s['before turning down']}, t {s['t']}, held back {s['held back']:.3g}, shared in people left out {s['shared in people left out']:.1f}; the plain head's agreement among the others {s["plain head's agreement among the others"]:.3f}"]


def main(a):
    n = Numbers(a.o)
    bad, far, checks = gates(n)
    said = answer(n) | {"checks": checks, "gates 1 and 2": {"fail": bad, "distances": far}}
    (a.o / "answer.json").write_text(json.dumps(said, indent=1))
    if a.what == "words":
        print("WORDS WRITTEN; gates 1 and 2", "FAIL: " + "; ".join(bad) if bad else "PASS", flush=True)
        return
    second = json.loads((a.o / "again.json").read_text())
    if not second["ok"]:
        bad = [*bad, "the second program differs"]
    big = max(far, key=far.get)
    L = ["GATES " + ("FAIL: " + "; ".join(bad) if bad else "PASS"), f"  1 and 2, largest distance: {far[big]:.5f} ({big}); measured values {checks['measured values']:.4f}; shuffled people {checks['shuffled people']:.3f}",
         f"  3, second program: {json.dumps(second['largest distances'])}, same words: {second['same words']}", ""]
    if not bad or trial():
        L += tables(said, json.loads((a.o / "heads.json").read_text()))
    else:
        L += ["nothing is read until this is explained"] + [f"  {k}: {v:.5f}" for k, v in far.items()]
    (a.o / "answer.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L[:3]), flush=True)


if __name__ == "__main__":
    import score496 as me

    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("look", "words", "show"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    (me.look if a.what == "look" else me.main)(a)
