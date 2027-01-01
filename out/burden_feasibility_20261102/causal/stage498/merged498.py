"""Stage 498 (RULES.md): graphs with known links on stage 496's codes, the lesion node from FLAIR (UC Davis), from T1 (FreeSurfer), or both. Processors only; rows of people stay on the cluster.
  python merged498.py people | look | show O --adni A [--jobs J]"""
import argparse
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import score496 as S

HERE, LESION, FL = Path(__file__).resolve().parent, 2, 7
KINDS = {"merged": [0, 1, FL, 3, 4, 5, 6], "T1 lesions": list(range(7)), "all eight": list(range(8))}
TASKS = [("true", 0, "side"), ("mixed", 42, "side")] + [(v, s, "side") for v in S.LABEL for s in S.COPIES[v]] + [(v, s, h) for h in ("T1", "FLAIR") for v in "CRAnc" for s in S.COPIES[v]]
GAPS = (("R", "C"), ("A", "C"), ("n", "N"), ("s", "E"), ("n", "c"), ("s", "c"), ("N", "c"), ("E", "c"), ("C", "P"), ("D", "u"), ("D", "B"), ("C", "u"))


def people(a):
    """Stage 173's matching: the row of a person's own FLAIR scan; log(ml + .1) less a line on log head size (training people)."""
    import read384 as Q

    p = Q.people_of(a.adni / "stage384", "all")
    who = np.load(a.adni / "stage384/ids.npy").astype(str)[p.rows]
    with open(a.adni / "stage105/anchors.csv", newline="") as f:
        scan = {r["subject"]: (r["flair_image_id"].strip().lstrip("I"), r["icv"]) for r in csv.DictReader(f)}
    volume = {}
    with open(a.adni / "stage173/tables/UCD_WMH_07Dec2026.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            s = r["PTID"].strip()
            if s in scan and scan[s][0] and r["IMAGEUID"].strip().lstrip("I") == scan[s][0] and r["STATUS"].strip() != "BAD FLAIR" and r["TOTAL_WMH"].strip():
                volume[s] = float(r["TOTAL_WMH"])
    y = np.array([np.log(volume[s] + .1) if s in volume and scan[s][1] else np.nan for s in who])
    size = np.array([np.log(float(scan[s][1])) if s in scan and scan[s][1] else np.nan for s in who])
    fit = ~p.held & np.isfinite(y)
    y -= np.polyval(np.polyfit(size[fit], y[fit], 1), size)
    keep, (big, seven) = np.flatnonzero(np.isfinite(y)), S.measures(p)
    np.savez(a.o / "local/lesions.npz", y=y, keep=keep)
    note = {"people": len(keep), "the readers are fitted on": int((~p.held[keep]).sum()), "scored": int(p.held[keep].sum()), "correlation of the two lesion measures": float(np.corrcoef(y[keep], big[keep, seven[LESION]])[0, 1])}
    (a.o / "people.json").write_text(json.dumps(note))
    print("PEOPLE", json.dumps(note), flush=True)


def group(O, A):
    """The people with a lesion volume, their folds and rows among the codes; the seven FreeSurfer measures and the lesion volume from FLAIR, scaled over them."""
    import read384 as Q

    p = Q.people_of(A / "stage384", "all")
    big, seven = S.measures(p)
    with np.load(O / "local/lesions.npz") as d:
        y, keep = d["y"], d["keep"]
    at = np.full(len(big), -1)
    at[keep] = np.arange(len(keep))
    small = SimpleNamespace(y=p.y[keep], held=p.held[keep], rows=p.rows[keep], seed=p.seed, folds=[(at[np.intersect1d(fit, keep)], at[np.intersect1d(out, keep)]) for fit, out in p.folds])
    m = np.column_stack([big[keep][:, seven], y[keep]])
    return small, (m - m.mean(0)) / m.std(0)


def graphs(m, x, held, every=10):
    """Per row (everyone, then each subset of people): F1, and how often each brain measure's true link is found."""
    import graph331 as G
    import pc331 as P

    P.SEVEN = brain = m.shape[1]
    studies, subsets = (100, 40) if S.trial() else (G.STUDIES, G.SUBSETS)
    n, (z, truth) = len(x), P.draw(m, held, range(studies))
    who, w = P.parents(truth), P.subsets(n, round(G.KEEP * n), subsets)

    def count(rows):
        links = P.links_of(rows, x, z, batch=4)
        found = [np.concatenate([links[:, np.flatnonzero(who[:, r] == q), q, brain + 3 + r] for r in range(2)], 1).mean(1) for q in range(brain)]
        return P.f1(links, truth, brain)["brain-table"][0].mean(1), np.stack(found, 1)

    got = [count(np.ones((1, n)))] + [count(w[i:i + every]) for i in range(0, len(w), every)]
    return {k: np.concatenate([g[j] for g in got]) for j, k in enumerate(("score", "found"))}


def one(O, A, version, seed, how):
    import align474 as M
    import read420 as R

    import bias304 as F

    path = O / f"parts/{version}_{seed}_{how}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p, m = group(O, A)
    train, new, w, out = np.flatnonzero(~p.held), np.flatnonzero(p.held), F.weights(int(p.held.sum()), p.seed), {}
    if version == "true":
        x = m[new]
    else:
        views = {"side": (0, 1), "T1": (0,), "FLAIR": (1,)}[how]
        with np.load(A / f"stage496/local/code_{'P' if version == 'mixed' else version}_{seed}.npz") as d:
            made = [M.scaled(c[p.rows], train) for c in d["clean"]]
        k = np.stack([sum(M.gram(made[v], fit) for v in views) for fit, _ in p.folds])
        if version == "mixed":  # every code goes to another person
            order = np.random.default_rng(323).permutation(len(m))
            k = k[:, order][:, :, order]
        x = R.predicted(p, k, np.full(5, float(made[0].shape[1]) * len(views)), m)[new]
        out["read"] = 1 - F.unread(w, m[new], x)
    for kind in KINDS if how == "side" else ("merged",):
        out |= {f"{kind}, {k}": v for k, v in graphs(m[:, KINDS[kind]], x[:, KINDS[kind]], p.held).items()}
    np.savez(path.with_name(f".{path.name}"), **out)
    os.replace(path.with_name(f".{path.name}"), path)
    print("LOOKED", version, seed, how, flush=True)


def look(a):
    from joblib import Parallel, delayed

    import merged498 as me

    (a.o / "parts").mkdir(exist_ok=True)
    Parallel(n_jobs=a.jobs)(delayed(me.one)(a.o, a.adni, *t) for t in TASKS)
    print("LOOK DONE", len(TASKS), flush=True)


def show(a):
    known, note = json.loads((HERE / "known.json").read_text()), json.loads((a.o / "people.json").read_text())
    part = lambda v, s, h, k: np.load(a.o / f"parts/{v}_{s}_{h}.npz")[k]
    get = lambda v, h, k: np.stack([part(v, s, h, k) for s in S.COPIES[v]])
    gap = lambda x, y, h, kind: S.graph_ends(get(x, h, f"{kind}, score") - get(y, h, f"{kind}, score"))
    r = "correlation of the two lesion measures"
    far = {f"{kind}, {v}": float(np.abs(get(v, "side", f"{kind}, score")[:, 0] - known["F1"][kind][v]).max()) for kind in KINDS for v in "nsc"}
    mixed = max(float(part("mixed", 42, "side", f"{kind}, score")[0]) for kind in KINDS)
    bad = [k for k in known["people"] if k != r and note[k] != known["people"][k]] + ([r] if abs(note[r] - known["people"][r]) > 1e-6 else []) + [k for k, v in far.items() if v > .01] + (["shuffled people"] if mixed > .1 else [])
    gaps = {f"{x} - {y}, {h}, {kind}": gap(x, y, h, kind) for x, y in GAPS for h, kind in [("side", k) for k in KINDS] + [(h, "merged") for h in ("T1", "FLAIR") if x in "CRAnc" and y in "CRAnc"]}
    main = lambda q: gaps[f"{q}, side, merged"]
    words = {"1, code": S.graph_word(main("R - C")), "1, answers": S.graph_word(main("A - C")), "2, code": S.network_word(main("n - N")), "2, answers": S.network_word(main("s - E"))}
    rows = {v: {"name": S.LABEL[v], "F1": {kind: S.graph_ends(get(v, "side", f"{kind}, score")) for kind in KINDS}, "links found, merged": get(v, "side", "merged, found")[:, 0].mean(0).tolist(),
                "lesions read, T1 and FLAIR measure": get(v, "side", "read")[:, 0].mean(0)[[LESION, FL]].tolist()} for v in S.LABEL}
    for v in "CRAnc":
        rows[v]["F1 of the merged graph, T1 alone and FLAIR alone"] = [float(get(v, h, "merged, score")[:, 0].mean()) for h in ("T1", "FLAIR")]
    true = {kind: float(part("true", 0, "side", f"{kind}, score")[0]) for kind in KINDS}
    (a.o / "answer.json").write_text(json.dumps({"gates 1 to 3": {"failed": bad, "distances": far, "shuffled people": mixed}, "people": note, "words": words, "graph gaps": gaps, "versions": rows, "measured values": true}, indent=1))
    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] ({', '.join(f'{x:+.3f}' for x in v[3])})"
    L = [f"GATES 1 TO 3 {'FAIL: ' + '; '.join(bad) if bad else 'PASS'}; largest distance from stage 497 {max(far.values()):.4f}; {json.dumps(note)}"]
    if not bad or S.trial():
        L += ["", "the merged graph: six FreeSurfer measures (T1) and the lesion volume from FLAIR"] + [f"{k}: {w}: {f(main(q))}; with FreeSurfer's lesion measure {f(gaps[f'{q}, side, T1 lesions'])}; all eight {f(gaps[f'{q}, side, all eight'])}" for (k, w), q in zip(words.items(), ("R - C", "A - C", "n - N", "s - E"))]
        L += ["", "measured values: " + json.dumps(true) + f"; codes given to other people {mixed:.3f}", "", "version | F1 merged | with FreeSurfer's lesions | all eight | merged, T1 alone, FLAIR alone | lesions read, T1 measure, FLAIR measure | links found, merged: " + ", ".join(S.NODES)]
        L += [f"  {q['name']} | " + " | ".join(f"{q['F1'][k][0]:.3f}" for k in KINDS) + " | " + ", ".join(f"{x:.3f}" for x in q.get("F1 of the merged graph, T1 alone and FLAIR alone", [])) + " | " + ", ".join(f"{x:.3f}" for x in q["lesions read, T1 and FLAIR measure"]) + " | " + " ".join(f"{x:.2f}" for x in q["links found, merged"]) for q in rows.values()]
        L += ["", "graph gaps"] + [f"  {k}: {f(v)}" for k, v in gaps.items()]
    (a.o / "answer.txt").write_text("\n".join(L) + "\n")
    print(L[0][:200], flush=True)


if __name__ == "__main__":
    import merged498 as me

    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("people", "look", "show"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    (a.o / "local").mkdir(parents=True, exist_ok=True)
    getattr(me, a.what)(a)
