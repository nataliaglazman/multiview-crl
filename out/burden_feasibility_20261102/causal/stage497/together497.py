"""Stage 497, second part (RULES_together.md): seven FreeSurfer measures and the lesion volume from FLAIR in one graph. Rows of people stay in this PC's memory.
  python together497.py look [jobs] | again [jobs] | show"""
import json
import os
import sys

import numpy as np

import nodes497 as N

O, F1, T1L, FL = N.O, N.F1, N.LESION, 7
TASKS = [("true", 0, "side"), ("mixed", 42, "side")] + [(v, s, "side") for v in N.KIND for s in N.SEEDS] + [(v, s, h) for h in ("T1", "FLAIR") for v in "nc" for s in N.SEEDS]
MAIN = [(v, s) for v in "nc" for s in N.SEEDS]


def readings(version, seed, how):
    """The people, their eight measures and what the code tells about them."""
    F1.people()
    import align474 as M
    import read420 as A

    p, m, flair, rows = N.group(False)
    every, train = np.column_stack([m, flair]), np.flatnonzero(~p.held)
    if version == "true":
        return p, every, every[p.held]
    views = {"side": (0, 1), "T1": (0,), "FLAIR": (1,)}[how]
    with np.load(O / f"local/{N.KIND['c' if version == 'mixed' else version]}_{seed}.npz") as d:
        z = [M.scaled(c[rows], train) for c in d["clean"]]
    k = np.stack([sum(M.gram(z[v], fit) for v in views) for fit, _ in p.folds])
    if version == "mixed":
        order = np.random.default_rng(323).permutation(len(m))
        k = k[:, order][:, :, order]
    beyond = flair - np.polyval(np.polyfit(m[train, T1L], flair[train], 1), m[:, T1L])  # what the FLAIR measure says beyond the T1 one
    width = np.full(5, float(z[0].shape[1]) * len(views))
    return p, every, A.predicted(p, k, width, every)[p.held], beyond[p.held], A.predicted(p, k, width, beyond[:, None])[p.held]


def graphs(m, x, held, studies, subsets, every=10):
    """Per row (everyone, then each subset of people): F1; of the true links of the two lesion measures: only the right one linked, both, only the other, none."""
    import graph331 as G
    import pc331 as P

    P.SEVEN = brain = m.shape[1]
    n, (z, truth) = len(x), P.draw(m, held, range(studies))
    who, w = P.parents(truth), P.subsets(n, round(G.KEEP * n), subsets) if subsets else np.empty((0, n))

    def count(rows):
        links = P.links_of(rows, x, z, batch=4)
        four = []
        for r in range(2):
            s = np.flatnonzero(np.isin(who[:, r], (T1L, FL))) if brain == 8 else np.zeros(0, int)
            right, other = (links[:, s, q, brain + 3 + r] for q in (who[s, r], T1L + FL - who[s, r]))
            four.append(np.stack([right & ~other, right & other, ~right & other, ~right & ~other], -1))
        return P.f1(links, truth, brain)["brain-table"][0].mean(1), np.concatenate(four, 1).mean(1) if brain == 8 else np.zeros((len(rows), 4))

    got = [count(np.ones((1, n)))] + [count(w[i:i + every]) for i in range(0, len(w), every)]
    return {k: np.concatenate([g[j] for g in got]) for j, k in enumerate(("score", "lesions"))}


def one(version, seed, how):
    path = O / f"parts/both_{version}_{seed}_{how}.npz"
    if path.exists():
        return
    F1.people()
    import bias304 as F

    os.sched_setaffinity(0, range(os.cpu_count()))
    p, every, x, *rest = readings(version, seed, how)
    out = {"alike": np.corrcoef(x[:, T1L], x[:, FL])[0, 1]}
    if rest:
        w = F.weights(int(p.held.sum()), p.seed)
        out["beyond"] = 1 - F.unread(w, rest[0][:, None], rest[1])[:, 0]
    if (seed, how) == (42, "side") and version in "nc":
        out["seven"] = graphs(every[:, :7], x[:, :7], p.held, 40 if N.TRIAL else 400, 0)["score"]
    out |= graphs(every, x, p.held, *((40, 40) if N.TRIAL else (400, 400)))
    np.savez(path.with_name(f".{path.name}"), **out)
    os.replace(path.with_name(f".{path.name}"), path)
    print("LOOKED", version, seed, how, flush=True)


def look(jobs):
    from joblib import Parallel, delayed

    import together497 as me

    (O / "parts").mkdir(exist_ok=True)
    Parallel(n_jobs=jobs)(delayed(me.one)(*t) for t in TASKS)
    print("LOOK DONE", len(TASKS), flush=True)


def once_more(version, seed):
    """The second program: stage 433's second reader, stage 488's second PC."""
    F1.people()
    sys.path += [str(N.C / "stage433"), str(N.HERE.parent / "stage488")]
    import pc331 as P
    from again433 import reader
    from recount488 import CRIT, links_kept

    p, m, flair, rows = N.group(False)
    m, train, new = np.column_stack([m, flair]), np.flatnonzero(~p.held), np.flatnonzero(p.held)
    with np.load(O / f"local/{N.KIND[version]}_{seed}.npz") as d:
        x = np.hstack([(c[rows] - c[rows][train].mean(0)) / (c[rows][train].std(0) + 1e-12) for c in d["clean"].astype(float)])
    read = np.empty(m.shape)
    for fit, out in p.folds:
        for j in range(8):
            read[out, j] = reader(x[fit], m[fit, j], x[out])
    scores, told = [], []
    for t, true in zip(*P.draw(m, p.held, range(40 if N.TRIAL else 400))):
        on = links_kept(np.column_stack([read[new], t]), CRIT)
        real, got = {(i, j) for i in range(8) for j in range(8, 13) if true[i, j] or true[j, i]}, {(i, j) for i in range(8) for j in on[i] if j >= 8}
        scores.append(2 * len(real & got) / max(len(real) + len(got), 1))
        for i, j in real:
            if i in (T1L, FL) and j >= 11:
                told.append(((i, j) in got) - float((T1L + FL - i, j) in got))
    return version, seed, float(np.mean(scores)), float(np.mean(told))


def again(jobs):
    from joblib import Parallel, delayed

    import together497 as me

    F1.people()
    from scipy.stats import t

    first = {k: dict(np.load(O / f"parts/both_{k[0]}_{k[1]}_side.npz")) for k in MAIN}
    far = {}
    for v, s, f, told in Parallel(n_jobs=jobs)(delayed(me.once_more)(*k) for k in MAIN):
        q = first[v, s]
        far |= {f"F1 {v}{s}": abs(f - float(q["score"][0])), f"right minus other {v}{s}": abs(told - float(q["lesions"][0, 0] - q["lesions"][0, 2]))}
    x = np.stack([first["n", s]["score"] - first["c", s]["score"] for s in N.SEEDS])
    a, b = 4 * np.var(x[:, 1:].mean(0)), np.var(x[:, 0], ddof=1) / 3
    half, mean = t.ppf(.975, (a + b) ** 2 / (b**2 / 2)) * (a + b) ** .5, x[:, 0].mean()
    word = "BETTER GRAPH" if mean >= .05 and mean - half > 0 else "WORSE GRAPH" if mean <= -.05 and mean + half < 0 else "NO CLEAR DIFFERENCE"
    ok = max(v for k, v in far.items() if k.startswith("F1")) <= .003 and word == json.loads((O / "together.json").read_text())["words"]["1"]
    (O / "together_again.json").write_text(json.dumps({"ok": bool(ok), "distances": far, "word 1": word}, indent=1))
    print("SECOND PROGRAM", "AGREES" if ok else "DIFFERS", json.dumps({k: float(f"{v:.2g}") for k, v in far.items()}), word, flush=True)


def show():
    F1.people()
    import answer489 as A9

    part = lambda v, s, h, k: np.load(O / f"parts/both_{v}_{s}_{h}.npz")[k]
    get = lambda v, h, k: np.stack([part(v, s, h, k) for s in N.SEEDS])
    ends = lambda x: [float(q) for q in A9.ends(x)[:3]] + [x[:, 0].tolist()]
    told = lambda x: x[..., 0] - x[..., 2]
    far = {v: abs(float(part(v, 42, "side", "seven")[0]) - float(np.load(O / f"parts/{v}_42_side.npz")["T1 lesions, score"][0])) for v in "nc"}
    ok = max(far.values()) <= .001
    gaps = {f"{a} - {b}, {h}": ends(get(a, h, "score") - get(b, h, "score")) for a, b, h in [("n", "c", "side"), ("s", "c", "side"), ("n", "e", "side"), ("c", "e", "side"), ("n", "c", "T1"), ("n", "c", "FLAIR")]}
    right = {f"{v}, {h}": ends(told(get(v, h, "lesions"))) for v, h in [(v, "side") for v in N.KIND] + [(v, h) for v in "nc" for h in ("T1", "FLAIR")]}
    g, r = gaps["n - c, side"], right["n, side"]
    words = {"1": N.word1(g), "2": "TOLD APART" if r[0] >= .25 and r[1] > 0 else "NOT TOLD APART" if r[2] < .25 else "CAN'T TELL"}
    true = {"score": float(part("true", 0, "side", "score")[0]), "lesions": part("true", 0, "side", "lesions")[0].tolist(), "alike": float(part("true", 0, "side", "alike")), "shuffled people": float(part("mixed", 42, "side", "score")[0])}
    rows = {f"{v}, {h}": {"F1": ends(get(v, h, "score")), "lesions": get(v, h, "lesions")[:, 0].mean(0).tolist(), "alike": float(get(v, h, "alike").mean()), "beyond": N.draws(get(v, h, "beyond"))} for v, h in [(v, "side") for v in N.KIND] + [(v, h) for v in "nc" for h in ("T1", "FLAIR")]}
    (O / "together.json").write_text(json.dumps({"gate a": {"ok": ok, "distances": far}, "words": words, "graph gaps": gaps, "right minus other": right, "versions": rows, "measured values": true}, indent=1))
    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    L = [f"GATE A {'PASS' if ok else 'FAIL'}: {json.dumps({k: round(v, 4) for k, v in far.items()})}"]
    if ok:
        L += ["", f"1: {words['1']}: {f(g)} ({', '.join(f'{x:+.3f}' for x in g[3])})", f"2: {words['2']}: {f(r)}; measured values {true['lesions'][0] - true['lesions'][2]:+.3f}", "", "graph gaps"] + [f"  {k}: {f(v)}" for k, v in gaps.items()]
        L += ["", f"measured values: F1 {true['score']:.3f}, lesion links right only, both, other only, none: {', '.join(f'{x:.2f}' for x in true['lesions'])}; the two lesion measures alike {true['alike']:.3f}; shuffled people {true['shuffled people']:.3f}"]
        L += ["version | F1 | lesion links: right only, both, other only, none | the two readings alike | beyond the T1 measure"] + [f"  {k} | {q['F1'][0]:.3f} | {', '.join(f'{x:.2f}' for x in q['lesions'])} | {q['alike']:.3f} | {f(q['beyond'])}" for k, q in rows.items()]
    (O / "together.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import together497 as me

    a = sys.argv[1:]
    jobs = int((a[1:] or [8])[0])
    {"look": lambda: me.look(jobs), "again": lambda: me.again(jobs), "show": me.show}[a[0]]()
