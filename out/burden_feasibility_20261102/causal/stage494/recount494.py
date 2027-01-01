"""Stage 494, gate 2: copy 42 made and counted again. Own projection, trips and own parts (stage 489's second program), second reader and PC (stages 433, 488); own formulas for the match, the cut and the words.
Shared with the first program: the codes as they left the networks, the people and their folds, the made-up studies, the draws of people.
  python recount494.py all [jobs] | compare"""
import json
import sys

import numpy as np

import swap494 as S
import recount489 as R9

O, F1 = S.O, S.F1
MADE = {"x0": ("detail", True, 0), "x2": ("detail", True, 2), "n": ("aligned", False, 0), "c": ("one", False, 0)}
MIXED = [(a, b) for pair in (("x0", "x2"), ("n", "c")) for a in pair for b in pair]


def there_and_back(z, train, new, many):
    """The two straight lines are fitted once; the codes go there and back `many` times."""
    go, back = R9.there(z[0], z[1], train, new), R9.there(z[1], z[0], train, new)
    a, b = z
    for _ in range(many):
        a, b = a @ go @ back, b @ back @ go
    return [a, b]


def reading(version, scans, p):
    from again433 import reader

    kind, look, many = MADE[version]
    big, seven = F1.measures(p)
    m, train, new = big[:, seven], np.flatnonzero(~p.held), np.flatnonzero(p.held)
    target = np.column_stack([m, R9.specific(m, train)])
    with np.load(O / f"local/{kind}_42.npz") as d:
        z = [x.astype(float) for x in d["clean"]]
    if look:
        for v, view in enumerate(("t1", "flair")):
            with np.load(O / f"local/raw_{kind}_42_{view}.npz") as d:
                clean, _ = R9.without_look(d["base"].astype(float), d["copies"].astype(float))
            z[v] = clean(z[v])
    z = [(x - x[train].mean(0)) / (x[train].std(0) + 1e-12) for x in z]
    read = np.empty(target.shape)
    for fit, out in p.folds:
        code = there_and_back(z, train, np.intersect1d(new, fit), many) if many else z
        x = np.hstack([code[v] for v in scans])
        for j in range(target.shape[1]):
            read[out, j] = reader(x[fit], target[fit, j], x[out])
    np.save(O / f"again/{version}_{''.join(map(str, scans))}.npy", read[new])


def score(a, b, p):
    import pc331 as P
    from recount488 import CRIT, links_kept

    big, seven = F1.measures(p)
    general, own = (np.load(O / f"again/{v}_01.npy") for v in (a, b))
    x = np.column_stack([general[:, j] - general[:, 7 + j] + own[:, 7 + j] for j in range(7)])
    got = []
    for t, true in zip(*P.draw(big[:, seven], p.held, range(F1.sizes()[0]))):
        on = links_kept(np.column_stack([x, t]), CRIT)
        real, found = {(i, j) for i in range(7) for j in range(7, 12) if true[i, j] or true[j, i]}, {(i, j) for i in range(7) for j in on[i] if j >= 7}
        got.append(2 * len(real & found) / max(len(real) + len(found), 1))
    return f"{a} {b}", float(np.mean(got))


def every(jobs):
    from joblib import Parallel, delayed

    import recount494 as me

    p = F1.people()
    (O / "again").mkdir(exist_ok=True)
    Parallel(n_jobs=jobs)(delayed(me.reading)(v, s, p) for v, s in [*((v, (0, 1)) for v in MADE), ("x0", (0,)), ("x0", (1,))])
    got = dict(Parallel(n_jobs=jobs)(delayed(me.score)(a, b, p) for a, b in MIXED))
    one, two = (np.load(O / f"again/x0_{v}.npy") for v in "01")
    r = lambda f: float(np.mean([np.corrcoef(f(one, j), f(two, j))[0, 1] for j in range(7)]))
    (O / "again_numbers.json").write_text(json.dumps({"F1": got, "match": {"general": r(lambda x, j: x[:, j] - x[:, 7 + j]), "own": r(lambda x, j: x[:, 7 + j])}}, indent=1))
    print("AGAIN DONE", len(got), flush=True)


def words(f, general, own):
    """f(general from, own from) -> (3 copies, 1 + subsets); general, own: the match in LD projected, (3 copies, 1 + draws, 7 measures)."""
    d = own.mean(2) - general.mean(2)
    mean, low, high = R9.draw_ends(d)
    out = {"1": "NOT LESS" if low > -.1 else "MATCH LESS" if mean <= -.1 and high < 0 and (d[:, 0] < 0).all() else "CAN'T TELL"}
    for name, a, b in (("2", "x0", "x2"), ("3", "n", "c")):
        t = np.array([[f(a, a), f(a, b)], [f(b, a), f(b, b)]])  # general pattern's side, own parts' side
        o, g = (t[:, 0] - t[:, 1]).mean(0), (t[0] - t[1]).mean(0)
        (_, ol, _), (_, gl, _), (_, dl, dh) = (R9.graph_ends(x) for x in (o, g, o - g))
        if ol > 0 and gl > 0:
            out[name] = "OWN PARTS" if dl > 0 else "GENERAL PATTERN" if dh < 0 else "BOTH"
        else:
            out[name] = "OWN PARTS" if ol > 0 and dl > 0 else "GENERAL PATTERN" if gl > 0 and dh < 0 else "CAN'T TELL"
    if out["2"] == "OWN PARTS":
        out["in one line"] = "explained: T1 and FLAIR match less on what a region has of its own, alignment turns that down, and the graph lives on it" if out["1"] == "MATCH LESS" else "the graph loses with the regions' own parts; why alignment takes them is open"
    else:
        out["in one line"] = "not explained" if out["2"] == "CAN'T TELL" else "the explanation is wrong or only half of it"
    return out


def compare():
    again, first = json.loads((O / "again_numbers.json").read_text()), json.loads((O / "answer.json").read_text())
    top = {"F1": max(abs(again["F1"][f"{a} {b}"] - first["mixtures"][f"{a} + {b}"][0]) for a, b in MIXED), "match": max(abs(again["match"][k] - first["match"]["x0"][k][3][0]) for k in ("general", "own"))}
    with np.load(O / "match_x0.npz") as d:
        mine = words(lambda a, b: np.stack([np.load(O / f"graph/{a}_{b}_{s}.npz")["score"] for s in S.SEEDS]), d["general"], d["own"])
    out = {"largest distances": top, "words, second program": mine, "same words": mine == first["words"]}
    out["ok"] = bool(top["F1"] <= .002 and top["match"] <= .005 and out["same words"])
    (O / "again.json").write_text(json.dumps(out, indent=1))
    print("SECOND PROGRAM", "AGREES" if out["ok"] else "DIFFERS", json.dumps(top), "same words:", out["same words"], flush=True)


if __name__ == "__main__":
    import recount494 as me

    a = sys.argv[1:]
    {"all": lambda: me.every(int((a[1:] or [6])[0])), "compare": me.compare}[a[0]]()
