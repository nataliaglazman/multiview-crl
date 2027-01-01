"""Stage 495, after the answer, described only (no words): the formula at exactly the agreement of the network's code and of its answers, and its whole line of agreement against graphs.
  python extra495.py codes | look [jobs] | show"""
import json
import sys

import numpy as np

import new495 as N

O, F1, N1 = N.O, N.F1, N.N1
LINE = (0.0, .25, .5, 1.0, 2.0, 3.0)   # .75 and 1.25 are the versions m and k


def codes():
    N.older()
    import pairs476 as P

    p, (both, n, at) = F1.people(), N.scans()
    held_back = json.loads((O / "formula.json").read_text())["held back"]
    places = [P.places(N.scaled(np.load(O / f"local/raw_{v}.npy"), n), n) for v in N.VIEWS]
    P.ALPHAS = np.array([held_back])
    told, _ = P.ask(places, n, P.choose(places, n))
    s = told[0][:n].std(0)
    make = lambda t: N.turn_down([x[at] for x in told], s, t)
    saved = np.load(O / "local/formulam_42.npz")["clean"]   # which way round a mixture counts is free: as in the versions m and k
    k = saved.shape[2]
    turn = np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0]
    way = np.ones(len(s))
    way[:k] = np.sign(sum(((x[at][:, :k]) * (y @ turn.T)).sum(0) for x, y in zip(told, saved)))
    told = [x * way for x in told]
    for name, t in (("formula", 1.25), ("formulam", .75)):
        gap = np.abs(make(t) - np.load(O / f"local/{name}_42.npz")["clean"]).max()
        print(name, "comes back within", gap, "; mixtures the other way round:", int((way < 0).sum()), flush=True)
        assert gap < 1e-5
    note = {}
    for name, files in (("as the code", "aligned"), ("as the answers", "answers")):
        aim = float(np.mean([N.agree(np.load(O / f"local/{files}_{q}.npz")["clean"], p) for q in N.SEEDS]))
        low, high = 0.0, 2.0
        for _ in range(9):
            t = (low + high) / 2
            low, high = (t, high) if N.agree(make(t), p) < aim else (low, t)
        note[name] = {"t": (low + high) / 2, "agreement wanted": aim}
    note |= {f"t {t}": {"t": t} for t in LINE}
    for i, q in enumerate(note.values()):
        z = make(q["t"])
        q |= {"file": i, "numbers": z.shape[2], "agreement": N.agree(z, p)}
        np.savez(O / f"local/line{i}_42.npz", clean=z)
    (O / "extra.json").write_text(json.dumps(note, indent=1))
    print("EXTRA CODES DONE", len(note), flush=True)


def one(i, width, p):
    F1.VERSIONS[f"x{i}"] = (f"line{i}", 0, 0)
    N1.WIDTH[f"x{i}"] = float(width)
    N1.one(f"x{i}", 42, "side", p)


def look(jobs):
    from joblib import Parallel, delayed

    import extra495 as me

    p, note = F1.people(), json.loads((O / "extra.json").read_text())
    Parallel(n_jobs=jobs)(delayed(me.one)(q["file"], q["numbers"], p) for q in note.values())
    print("EXTRA LOOK DONE", len(note), flush=True)


def show():
    import answer489 as A9

    note = json.loads((O / "extra.json").read_text())
    get = lambda v, s=42, what="score": np.load(O / f"parts/{v}_{s}_side.npz")[what]
    for q in note.values():
        q |= {"F1": float(get(f"x{q['file']}")[0]), "253 measures": float(get(f"x{q['file']}", what="measures")[0]), "found": get(f"x{q['file']}", what="found")[0].tolist()}
    for v, name in (("n", "as the code"), ("s", "as the answers")):
        d = np.stack([get(v, s) - get(f"x{note[name]['file']}") for s in N.SEEDS])
        note[name]["the network minus the formula, F1"] = [float(x) if np.ndim(x) == 0 else x for x in A9.ends(d)]
        r = np.stack([get(v, s, "measures") - get(f"x{note[name]['file']}", what="measures") for s in N.SEEDS])[:, 0]
        note[name]["the network minus the formula, 253 measures"] = r.tolist()
    line = {k: get(f"x{q['file']}") for k, q in note.items()} | {"t 0.75": get("m"), "t 1.25": get("k")}
    usual = np.stack([get("c", s) for s in N.SEEDS])
    gaps = {f"formula, {k}, minus the usual network": np.stack([line[k] - u for u in usual]) for k in ("t 0.0", "t 0.25", "as the code", "as the answers")}
    gaps |= {"formula, t 0.0 minus t 1.25": (line["t 0.0"] - line["t 1.25"])[None], "formula, t 0.0 minus t 3.0": (line["t 0.0"] - line["t 3.0"])[None]}
    gaps |= {"the network's code minus the formula, t 0.0": np.stack([get("n", s) - line["t 0.0"] for s in N.SEEDS])}
    note["gaps, F1"] = {k: (A9.ends(x) if len(x) > 1 else [float(x[0, 0]), *(float(x[0, 0] + z * 2 * x[0, 1:].std() * 1.96) for z in (-1, 1))]) for k, x in gaps.items()}
    (O / "extra.json").write_text(json.dumps(note, indent=1))
    for k, q in note.items():
        if k != "gaps, F1":
            print(k, {a: np.round(b, 3).tolist() for a, b in q.items()})
    for k, q in note["gaps, F1"].items():
        print(f"{k}: {q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]")


if __name__ == "__main__":
    import extra495 as me

    a = sys.argv[1:]
    {"codes": me.codes, "look": lambda: me.look(int((a[1:] or [8])[0])), "show": me.show}[a[0]]()
