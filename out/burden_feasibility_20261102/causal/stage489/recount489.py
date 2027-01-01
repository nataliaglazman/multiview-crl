"""Stage 489, gate 3: the main versions made and counted again. Own code for NP, the trip, the own parts, the graphs' count, the intervals and the words; the reader and PC are the second programs of stages 433 and 488.
Shared with the first program: the codes as they left the networks, who the people are, their folds and measures, the made-up studies, the draws of people.
  python recount489.py one VERSION SEED | all [jobs] | compare"""
import json
import os
import sys
from pathlib import Path

import numpy as np

import steps489 as F1

sys.path[:0] = [str(F1.HERE.parent / "stage488"), str(F1.C / "stage433")]
O, SEEDS, MAIN = F1.O, F1.SEEDS, {"c": ("one", False, 0), "q": ("detail", False, 0), "qx": ("detail", True, 0), "qx1": ("detail", True, 1)}


def without_look(base, copies):
    """The code with the directions out that respond more to made-up changes than people differ; and how many they are. base (people, numbers), copies (people, 3, numbers)."""
    from scipy.linalg import eigh

    mean, sd = base.mean(0), base.std(0) + 1e-12
    b, c = (base - mean) / sd, (copies - mean) / sd
    d = (c - c.mean(1, keepdims=True)).reshape(-1, c.shape[2])
    within, between = d.T @ d / (2 * len(c)), np.cov(b.T)
    between = between + np.eye(len(between)) * .001 * np.trace(between) / len(between)
    lam, v = eigh(within, between)  # v.T between v = 1
    v = v[:, lam > 1]
    take = v @ (v.T @ between)
    return lambda x: (x - mean) / sd - (x - mean) / sd @ take, v.shape[1]


def there(a, b, train, new):
    """The line that guesses b from a: fitted on the training people, its penalty the one that guesses the new people best."""
    x, y = a[train] - a[train].mean(0), b[train] - b[train].mean(0)
    s, c, best = x.T @ x / len(x), x.T @ y / len(x), None
    for lam in np.logspace(-4, 2, 25):
        line = np.linalg.solve(s + lam * np.eye(len(s)), c)
        miss = (((b[new] - b[new].mean(0)) - (a[new] - a[new].mean(0)) @ line) ** 2).sum()
        if best is None or miss < best[0]:
            best = miss, line
    return best[1]


def round_trip(z, train, new):
    go, back = there(z[0], z[1], train, new), there(z[1], z[0], train, new)
    return [z[0] @ go @ back, z[1] @ back @ go]


def specific(m, train):
    """What the other six leave of each measure, by the normal equations."""
    a, out = np.column_stack([np.ones(len(m)), m]), []
    for j in range(1, m.shape[1] + 1):
        x = np.delete(a, j, 1)
        out.append(a[:, j] - x @ np.linalg.solve(x[train].T @ x[train], x[train].T @ a[train, j]))
    return np.stack(out, 1)


def r2(true, guess):
    return 1 - ((true - guess) ** 2).sum(0) / ((true - true.mean(0)) ** 2).sum(0)


def one(version, seed):
    p = F1.people()  # first: it adds the older stages' folders
    import pc331 as P
    from again433 import reader
    from recount488 import CRIT, links_kept

    big, seven = F1.measures(p)
    kind, look, trips = MAIN[version]
    m, train, new, taken = big[:, seven], np.flatnonzero(~p.held), np.flatnonzero(p.held), []
    target = np.column_stack([m, specific(m, train)])
    with np.load(O / f"local/{kind}_{seed}.npz") as d:
        z = [x.astype(float) for x in d["clean"]]
    if look:
        for v, view in enumerate(("t1", "flair")):
            with np.load(O / f"local/raw_{kind}_{seed}_{view}.npz") as d:
                clean, n = without_look(d["base"].astype(float), d["copies"].astype(float))
            z[v] = clean(z[v])
            taken.append(n)
    z = [(x - x[train].mean(0)) / (x[train].std(0) + 1e-12) for x in z]
    read = np.empty(target.shape)
    for fit, out in p.folds:
        code = z
        for _ in range(trips):
            code = round_trip(code, train, np.intersect1d(new, fit))
        x = np.hstack(code)
        for j in range(target.shape[1]):
            read[out, j] = reader(x[fit], target[fit, j], x[out])
    table, truth = P.draw(m, p.held, range(F1.sizes()[0]))
    scores, found = [], [[] for _ in range(7)]
    for t, true in zip(table, truth):
        on = links_kept(np.column_stack([read[new, :7], t]), CRIT)
        real, got = {(i, j) for i in range(7) for j in range(7, 12) if true[i, j] or true[j, i]}, {(i, j) for i in range(7) for j in on[i] if j >= 7}
        scores.append(2 * len(real & got) / max(len(real) + len(got), 1))
        for i, j in real:
            found[i].append((i, j) in got)
    out = {"F1": float(np.mean(scores)), "found": [float(np.mean(f)) for f in found], "whole": r2(m[new], read[new, :7]).tolist(), "own": r2(target[new, 7:], read[new, 7:]).tolist(), "directions taken out": taken}
    (O / "again").mkdir(exist_ok=True)
    (O / f"again/{version}_{seed}.json").write_text(json.dumps(out))
    print("AGAIN", version, seed, round(out["F1"], 4), flush=True)


def every(jobs):
    from joblib import Parallel, delayed

    import recount489 as me

    Parallel(n_jobs=jobs)(delayed(me.one)(v, s) for v in MAIN for s in SEEDS)
    print("AGAIN DONE", flush=True)


# ---- the words, once more
def graph_ends(x):
    """People from the 80% subsets (their spread doubled), copies from the spread of the pairs, Student's t with Welch's count."""
    from scipy.stats import t

    n, mean = len(x), x[:, 0].mean()
    a, b = 4 * np.var(x[:, 1:].mean(0)), np.var(x[:, 0], ddof=1) / n
    half = t.ppf(.975, (a + b) ** 2 / (b**2 / (n - 1)) if b > 0 else np.inf) * (a + b) ** .5
    return mean, mean - half, mean + half


def draw_ends(x):
    """People as drawn, and the copies drawn again with them (stage 406's random numbers)."""
    n, draws = x.shape[0], x.shape[1] - 1
    pick = np.random.default_rng([406, n]).integers(0, n, (draws, n))
    d = [np.mean([x[i, j + 1] for i in pick[j]]) for j in range(draws)]
    return x[:, 0].mean(), *np.percentile(d, [2.5, 97.5])


def words(get):
    """get(version, what) -> (3 copies, 1 + draws[, 7]). Every word of RULES.md."""
    better = graph_ends(get("qx1", "score") - get("c", "score"))
    out = {"1": "BETTER GRAPH" if better[0] >= .05 and better[1] > 0 else "WORSE GRAPH" if better[0] <= -.05 and better[2] < 0 else "NO CLEAR DIFFERENCE"}
    for name, a, b in (("2", "qx1", "q"), ("2, NP", "qx", "q"), ("2, trip", "qx1", "qx")):
        mean, low, high = graph_ends(get(a, "score") - get(b, "score"))
        if high < 0:
            out[name] = "LOSES A LITTLE" if mean > -.05 else "LOSES SOME"
        elif low > 0:
            out[name] = "GAINS"
        else:
            out[name] = "NO LOSS THAT COUNTS" if low > -.05 else "CAN'T TELL"
    lost = lambda what, j: 1 - get("qx1", what)[..., j].mean(-1) / get("qx", what)[..., j].mean(-1)
    d = lost("own", slice(None)) - lost("whole", slice(None))
    mean, low, high = draw_ends(d)
    out["3"] = "HIT HARDER" if mean >= .05 and low > 0 and (d[:, 0] > 0).all() else "NOT HIT HARDER" if high < .05 else "CAN'T TELL"
    links, own = get("qx1", "found")[..., 3] - get("qx", "found")[..., 3], get("qx1", "own")[..., 3] - get("qx", "own")[..., 3]
    a, b, c = graph_ends(links), draw_ends(own), draw_ends(lost("own", slice(3, 4)) - lost("whole", slice(3, 4)))
    if a[2] < 0 and (links[:, 0] < 0).all() and b[2] < 0 and (own[:, 0] < 0).all() and c[1] > 0:
        out["4"] = "AS GUESSED"
    else:
        out["4"] = "NOT AS GUESSED" if a[0] >= 0 or b[1] > -.02 else "CAN'T TELL"
    return out


def compare():
    far, parts = {}, {}
    for v in MAIN:
        for s in SEEDS:
            again = json.loads((O / f"again/{v}_{s}.json").read_text())
            with np.load(O / f"parts/{v}_{s}_side.npz") as d:
                parts[v, s] = {k: d[k] for k in d.files}
            first = parts[v, s]
            far[f"F1 {v} {s}"] = abs(again["F1"] - float(first["score"][0]))
            for w in ("whole", "own", "found"):
                far[f"{w} {v} {s}"] = float(np.abs(np.array(again[w]) - first[w][0]).max())
    mine, theirs = words(lambda v, w: np.stack([parts[v, s][w] for s in SEEDS])), json.loads((O / "answer.json").read_text())["words"]
    top = {w: max(x for k, x in far.items() if k.startswith(w)) for w in ("F1", "whole", "own", "found")}
    out = {"largest distances": top, "words, second program": mine, "same words": mine == theirs, "versions and copies": len(parts)}
    out["ok"] = bool(max(top[w] for w in ("F1", "whole", "own")) <= .002 and mine == theirs and len(parts) == 12)
    (O / "again.json").write_text(json.dumps(out, indent=1))
    print("SECOND PROGRAM", "AGREES" if out["ok"] else "DIFFERS", json.dumps(top), "same words:", mine == theirs, flush=True)


if __name__ == "__main__":
    import recount489 as me

    a = sys.argv[1:]
    {"one": lambda: me.one(a[1], int(a[2])), "all": lambda: me.every(int((a[1:] or [12])[0])), "compare": me.compare}[a[0]]()
