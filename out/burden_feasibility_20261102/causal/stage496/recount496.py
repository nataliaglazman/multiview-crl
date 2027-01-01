"""Stage 496, gate 3: the main numbers made and counted again. Copy 42's heads from the features themselves and their saved lines; the numbers to say by Cholesky, scipy's SVD and sklearn's falling line; agreement and
the 253 measures by stage 481's second program; the seven measures and graphs by stage 433's second reader and the second PC of stage 488; own intervals and words.
Shared with the first program: the trained lines, who the people are, their folds and measures, the made-up studies, the draws of people.
  python recount496.py codes | count | graphs | compare O --adni A [--jobs J]"""
import argparse
import json
import math
import os
from itertools import combinations
from pathlib import Path

import numpy as np

import score496 as S1

SEEDS, CRIT = (42, 1, 2), None
MAIN = [(v, s) for v in "CARuPDBnNsEc" for s in S1.COPIES[v]]
ALONE = [(v, s) for v in "AC" for s in SEEDS]   # FLAIR alone, for the main word


# ---- the codes again
def spread_out(A, v, n):
    """The model's features of one scan type, scaled once more, box by box."""
    with np.load(A / "stage384/features_S.npz") as d:
        x = d["features"][v].astype(np.float64)   # boxes, people, channels
    for b in range(len(x)):
        x[b] = (x[b] - x[b][:n].mean(axis=0)) / (x[b][:n].std(axis=0) + 1e-6)
    return np.concatenate(list(x), axis=1)


def coordinates(x, n):
    from scipy.linalg import eigh

    x = x - x[:n].mean(axis=0)
    gram = np.dot(x, x[:n].T)
    lam, u = eigh(gram[:n])
    good = lam > lam.max() * 1e-9
    return x, np.dot(gram, u[:, good]) / np.sqrt(lam[good]), lam[good].mean() / n


def pairs(a, b, ua, ub, alpha):
    """Directions of a and b that agree best, held back by alpha."""
    from scipy.linalg import cholesky, solve_triangular, svd

    a, b = a - a.mean(0), b - b.mean(0)
    la, lb = (cholesky(x.T @ x / len(x) + alpha * u * np.eye(x.shape[1]), lower=True) for x, u in ((a, ua), (b, ub)))
    middle = solve_triangular(lb, solve_triangular(la, a.T @ b / len(a), lower=True).T, lower=True).T
    left, r, right = svd(middle, full_matrices=False, lapack_driver="gesvd")
    on = r > 1e-6 * r[0]
    return solve_triangular(la.T, left[:, on]), solve_triangular(lb.T, right[on].T)


def left_out(a, b, ua, ub, alpha, out):
    inside = np.setdiff1d(np.arange(len(a)), out)
    wa, wb = pairs(a[inside], b[inside], ua, ub, alpha)
    x, y = a[out] @ wa, b[out] @ wb
    x, y = x - x.mean(0), y - y.mean(0)
    return (x * y).sum(0) / np.sqrt((x**2).sum(0) * (y**2).sum(0) + 1e-300)


def products(c):
    return sum(x @ x.T for x in c)


def codes(a):
    from joblib import Parallel, delayed
    from sklearn.isotonic import IsotonicRegression

    import recount496 as me

    O, note = a.o, json.loads((a.o / "heads.json").read_text())
    n, far, z, unit = note["people"]["training"] + note["people"]["held back"], {}, [], []
    lines, code = np.load(O / "local/lines_42.npz"), {"C": [], "R": []}
    for v in range(2):
        x, places, u = coordinates(spread_out(a.adni, v, n), n)
        z.append(places), unit.append(u)
        for name in code:
            code[name].append(x @ lines[f"{name}_{v}"].astype(np.float64))
    for name, mine in code.items():
        with np.load(O / f"local/code_{name}_42.npz") as d:
            first = d["clean"].astype(np.float64)
        far[f"code {name}"] = float(max(np.abs(x - y).max() / y.std() for x, y in zip(mine, first)))
    said = [((x - x[:n].mean(0)) / (x[:n].std(0) * math.sqrt(n / (n - 1)) + 1e-6)) @ lines["say"] + lines["start"] for x in code["R"]]
    asked = note["numbers to say"]
    parts, alphas = np.array_split(np.random.default_rng(476).permutation(n), 5), np.logspace(-3, 2, 21)
    r = Parallel(n_jobs=a.jobs)(delayed(me.left_out)(z[0][:n], z[1][:n], *unit, alpha, o) for alpha in alphas for o in parts)
    curves = []
    for i in range(len(alphas)):
        five = r[5 * i:5 * i + 5]
        curves.append(np.mean([q[:min(map(len, five))] for q in five], axis=0))
    best = int(np.argmax([(np.clip(q, 0, None) ** 2).sum() for q in curves]))
    s = np.clip(IsotonicRegression(increasing=False).fit_transform(np.arange(len(curves[best])), curves[best]), 0, None)
    k = min(int((np.cumsum(s**2) / (s**2).sum() < .99).sum()) + 1, 512, int((s > 0).sum()))
    loud = (s[:k] / s[0]) ** (1 + 2 * asked["t"])
    q = int((np.cumsum(loud**2) / (loud**2).sum() < .99).sum()) + 1
    mine = [x @ w[:, :q] / (x[:n] @ w[:, :q]).std(0) * loud[:q] / np.sqrt((loud[:q] ** 2).mean()) for x, w in zip(z, pairs(z[0][:n], z[1][:n], *unit, alphas[best]))]
    far |= {"numbers to say, held back": abs(float(alphas[best]) - asked["held back"]), "numbers to say, how many": abs(q - asked["kept"])}
    # question 5: the new network's answers from its saved code, and the exact formula turned down again
    with np.load(O / "local/code_n_42.npz") as d, np.load(Path(__file__).resolve().parent / "say2mm.npz") as e:
        saying = [((x - x[:n].mean(0)) / (x[:n].std(0) * math.sqrt(n / (n - 1)) + 1e-6)) @ e["w42"] + e["b42"] for x in d["clean"].astype(np.float64)]
    with np.load(a.adni / "stage476/local/set_F.npz") as d:
        x = [d[v].astype(np.float64) for v in ("t1", "flair")]
    q, _ = np.linalg.qr(np.random.default_rng(398).standard_normal((x[0].shape[1],) * 2))
    x = [np.linalg.solve(q.T, y.T).T for y in x]   # told q -> told
    size = x[0][:n].std(0)
    loud = (size / size.max()) ** (1 + 2 * note["formula at 2 mm"]["t"])
    k = int((np.cumsum(loud**2) / (loud**2).sum() < .99).sum()) + 1
    down = [y[:, :k] / size[:k] * loud[:k] / math.sqrt((loud[:k] ** 2).mean()) for y in x]
    for name, x in (("F", mine), ("A", said), ("s", saying), ("N", down)):
        with np.load(O / f"local/code_{name}_42.npz") as d:
            first = products(d["clean"])
        far[f"code {name}, products between people"] = float(np.abs(first - products(x)).max() / np.abs(np.diag(first)).mean())
    (O / "again_codes.json").write_text(json.dumps(far, indent=1))
    print("CODES AGAIN", {k: float(f"{v:.2g}") for k, v in far.items()}, flush=True)


# ---- agreement and the 253 measures
def alone(O, v, s, rows, held, y, folds, gw, draws):
    """The 253 measures from FLAIR's code alone, by stage 481's second reader."""
    import recount481 as twice

    with np.load(O / f"local/code_{v}_{s}.npz") as d:
        c = d["clean"][1][rows].astype(np.float64)
    y, z, guess = (y - y.mean(0)) / y.std(0), twice.S.alike(c, np.flatnonzero(~held)), np.zeros(y.shape)
    for fit, out in folds:
        w = twice.S.alike(z, fit)
        guess[out] = twice.S.reader(w, w[out], y, fit)
    np.savez(O / f"local/recount/{v}_{s}_flair.npz", read=twice.S.explained(y[held], guess[held], draws) @ gw)
    print("COUNTED FROM FLAIR", v, s, flush=True)


def count(a):
    from joblib import Parallel, delayed

    import recount481 as twice

    import recount496 as me

    (a.o / "local/recount").mkdir(exist_ok=True)
    people = twice.shared(a.o)
    for v, s in MAIN:
        with np.load(a.o / f"local/code_{v}_{s}.npz") as d:
            c = d["clean"]
        np.savez(a.o / f"local/recount/code_{v}_{s}.npz", code_train=c, code_val=c[:, :0], code_test=c[:, :0])
    todo = [delayed(twice.one)(a.o, f"{v}_{s}", a.o / f"local/recount/code_{v}_{s}.npz", 0, *people) for v, s in MAIN] + [delayed(me.alone)(a.o, v, s, *people) for v, s in ALONE]
    Parallel(n_jobs=a.jobs)(todo)
    print("COUNTED", len(MAIN) + len(ALONE), flush=True)


# ---- graphs
def links_kept(x, crit):
    """Stage 488's second program: stable PC on the columns of x."""
    n, p = x.shape
    c, on = np.corrcoef(x.T), {i: set(range(p)) - {i} for i in range(p)}
    for d in range(p - 1):
        if max(len(v) for v in on.values()) <= d:
            break
        then = {i: sorted(v) for i, v in on.items()}
        for i, j in combinations(range(p), 2):
            if j not in on[i]:
                continue
            for side, other in ((i, j), (j, i)):
                gone = False
                for s in combinations([k for k in then[side] if k != other], d):
                    at = [i, j, *s]
                    inv = np.linalg.inv(c[np.ix_(at, at)])
                    r = -inv[0, 1] / math.sqrt(inv[0, 0] * inv[1, 1])
                    if math.sqrt(n - d - 3) * abs(math.atanh(max(-.999999999, min(.999999999, r)))) < crit:
                        gone = True
                        break
                if gone:
                    on[i].discard(j), on[j].discard(i)
                    break
    return on


def graph(O, version, seed):
    import pc331 as P
    import read384 as Q
    from again433 import reader
    from scipy.stats import norm

    p = Q.people_of(O, "all")
    big, seven = S1.measures(p)
    m, train, new = big[:, seven], np.flatnonzero(~p.held), np.flatnonzero(p.held)
    with np.load(O / f"local/code_{version}_{seed}.npz") as d:
        x = np.hstack([(c - c[train].mean(0)) / (c[train].std(0) + 1e-12) for c in d["clean"][:, p.rows].astype(float)])
    read = np.empty(m.shape)
    for fit, out in p.folds:
        for j in range(7):
            read[out, j] = reader(x[fit], m[fit, j], x[out])
    table, truth = P.draw(m, p.held, range(100 if S1.trial() else 400))
    scores, crit = [], norm.ppf(1 - .05 / 2)
    for t, true in zip(table, truth):
        on = links_kept(np.column_stack([read[new], t]), crit)
        real, got = {(i, j) for i in range(7) for j in range(7, 12) if true[i, j] or true[j, i]}, {(i, j) for i in range(7) for j in on[i] if j >= 7}
        scores.append(2 * len(real & got) / max(len(real) + len(got), 1))
    whole = 1 - ((m[new] - read[new]) ** 2).sum(0) / ((m[new] - m[new].mean(0)) ** 2).sum(0)
    (O / "again").mkdir(exist_ok=True)
    (O / f"again/{version}_{seed}.json").write_text(json.dumps({"F1": float(np.mean(scores)), "whole": whole.tolist()}))
    print("AGAIN", version, seed, flush=True)


def graphs(a):
    from joblib import Parallel, delayed

    import recount496 as me

    Parallel(n_jobs=a.jobs)(delayed(me.graph)(a.o, v, s) for v, s in MAIN)
    print("GRAPHS AGAIN", len(MAIN), flush=True)


# ---- the words, once more
def by_subsets(x):
    """People from the 80% subsets (their spread doubled), copies from the spread of the pairs, Student's t with Welch's count."""
    from scipy.stats import t

    n, mean = len(x), x[:, 0].mean()
    a, b = 4 * np.var(x[:, 1:].mean(0)), np.var(x[:, 0], ddof=1) / n if n > 1 else 0.0
    half = t.ppf(.975, (a + b) ** 2 / (b**2 / (n - 1)) if b > 0 else np.inf) * (a + b) ** .5
    return mean, mean - half, mean + half


def by_draws(x):
    pick = np.random.default_rng([406, len(x)]).integers(0, len(x), (x.shape[1] - 1, len(x)))
    return x[:, 0].mean(), *np.percentile([np.mean([x[i, j + 1] for i in row]) for j, row in enumerate(pick)], [2.5, 97.5])


def words(get):
    """get(version, what, scans) -> (copies, 1 + draws). Every word of RULES.md."""
    out = {}
    v, lo, hi = by_draws(get("A", "measures") - get("C", "measures"))
    if get("A", "agreement")[:, 0].mean() < get("C", "agreement")[:, 0].mean() - .03:
        out["1"] = "NOT COMPARABLE"
    else:
        flair = by_draws(get("A", "measures", "FLAIR") - get("C", "measures", "FLAIR"))
        out["1"] = "NOT SHOWN" if hi < .015 else "CAN'T TELL" if v < .015 or lo <= 0 or flair[1] <= 0 else "LEAVES OUT SHARED CONTENT"
    v, lo, hi = by_draws(get("C", "measures") - get("P", "measures"))
    out["2"] = "COSTS" if v <= -.015 and hi < 0 else "KEEPS" if lo > -.015 else "CAN'T TELL"
    for name, a, b in (("3, answers", "A", "C"), ("3, code", "R", "C"), ("4, 1 mm", "D", "u"), ("4, 1 mm against 2 mm", "D", "B")):
        v, lo, hi = by_subsets(get(a, "score") - get(b, "score"))
        out[name] = "BETTER GRAPH" if v >= .05 and lo > 0 else "WORSE GRAPH" if v <= -.05 and hi < 0 else "NO CLEAR DIFFERENCE"
    for name, a, b in (("5, code", "n", "N"), ("5, answers", "s", "E")):
        v, lo, hi = by_subsets(get(a, "score") - get(b, "score"))
        out[name] = "FORMULA DOES AS WELL" if hi < .05 else "CAN'T TELL"
        if v >= .05 and lo > 0:
            out[name] = "NEEDS THE NETWORK"
    if out["1"] == "LEAVES OUT SHARED CONTENT":
        too = out["3, answers"] == "BETTER GRAPH" or out["3, code"] == "BETTER GRAPH"
        out["in one line"] = "on the large model too, the contrastive head leaves out content that both scans share, and the recipe brings it back" + (", in the graphs too" if too else "; not shown for graphs")
    else:
        out["in one line"] = {"NOT SHOWN": "on the large model, it is not shown that the contrastive head leaves out shared content"}.get(out["1"], "can't tell")
    return out


def compare(a):
    O, far = a.o, {}
    first = {(v, s): dict(np.load(O / f"parts/{v}_{s}_side.npz")) for v, s in MAIN}
    for (v, s), d in first.items():
        with np.load(O / f"local/recount/{v}_{s}_0.npz") as e:
            far[f"agreement {v}{s}"], far[f"253 measures {v}{s}"] = float(np.abs(e["agree"][0] - d["agreement"][0])), float(np.abs(e["read"][0] - d["measures"][0]))
        e = json.loads((O / f"again/{v}_{s}.json").read_text())
        far[f"F1 {v}{s}"], far[f"seven {v}{s}"] = abs(e["F1"] - float(d["score"][0])), float(np.abs(np.array(e["whole"]) - d["whole"][0]).max())
    alone = {(v, s): np.load(O / f"parts/{v}_{s}_FLAIR.npz")["measures"] for v, s in ALONE}
    for (v, s), x in alone.items():
        with np.load(O / f"local/recount/{v}_{s}_flair.npz") as e:
            far[f"253 measures from FLAIR {v}{s}"] = float(np.abs(e["read"][0] - x[0]))
    far |= {f"codes: {k}": v for k, v in json.loads((O / "again_codes.json").read_text()).items()}
    top = {w: max(x for k, x in far.items() if k.startswith(w)) for w in ("agreement", "253", "F1", "seven", "codes")}
    mine, theirs = words(lambda v, what, h="side": np.stack([first[v, s][what] if h == "side" else alone[v, s] for s in S1.COPIES[v]])), json.loads((O / "answer.json").read_text())["words"]
    out = {"largest distances": top, "words, second program": mine, "same words": mine == theirs, "all": far}
    out["ok"] = bool(max(top["agreement"], top["253"], top["F1"], top["seven"]) <= .003 and top["codes"] <= .01 and mine == theirs)
    (O / "again.json").write_text(json.dumps(out, indent=1))
    print("SECOND PROGRAM", "AGREES" if out["ok"] else "DIFFERS", json.dumps(top), "same words:", mine == theirs, flush=True)


if __name__ == "__main__":
    import recount496 as me

    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("codes", "count", "graphs", "compare"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path)
    q.add_argument("--jobs", type=int, default=6)
    a = q.parse_args()
    getattr(me, a.what)(a)
