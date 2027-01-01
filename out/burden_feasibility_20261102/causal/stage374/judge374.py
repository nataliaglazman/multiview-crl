"""Stage 374's verdict from the files of score374.py and areas374.py.  python judge374.py FOLDER FORM OUT.json
Level 1 = form "off"; level 2 = FORM (d3 or d3w). Every rule for the T1 code and the FLAIR code separately; both must pass."""
import itertools, json, sys
from pathlib import Path
import numpy as np
import patch374 as P
import sets374 as S
from areas374 import near

DRAWS, THIRD = 100, 1 / 3


def pick(rng, everything):
    everything = list(everything)
    return everything if len(everything) <= DRAWS else [everything[i] for i in np.sort(rng.choice(len(everything), DRAWS, replace=False))]


def draws(kind, nx, ny, rng):
    """Pairs of three runs against three."""
    c = lambda n: list(itertools.combinations(range(n), 3))
    if kind == "loss":
        return pick(rng, itertools.product(c(nx), c(ny)))
    return pick(rng, [(a, b) for a in c(nx) for b in c(nx) if not set(a) & set(b)])  # ordered: complete against other complete


def spread(flags, pairs, nx, ny, same, rng, boots=500):
    """95% interval of the share flagged when the runs are drawn again (a draw counts as often as its runs come up)."""
    out = []
    for _ in range(boots):
        a = np.bincount(rng.integers(0, nx, nx), minlength=nx); b = a if same else np.bincount(rng.integers(0, ny, ny), minlength=ny)
        w = np.array([a[list(x)].prod() * b[list(y)].prod() for x, y in pairs], float)
        if w.sum():
            out.append((w * flags).sum() / w.sum())
    return [float(q) for q in np.percentile(out, [2.5, 97.5])]


def group(pairs, X, Y, ref, form, margin=P.MARGIN):
    return [P.judge(X[list(a)], Y[list(b)], "off" if form == "off" else form, margin=margin, bent=None if form == "off" else ref[list(a)]) for a, b in pairs]


def one_set(name, n, folder, form, areas, margin=P.MARGIN):
    spec, d, res = S.spec(name), np.load(Path(folder) / f"{name}_{n}.npz"), {}
    names, X, Y = list(spec["names"]), list(d["X"]), list(d["Y"])
    for v in S.SOURCES:
        rng = np.random.default_rng([374, 77]); to = S.TARGET[v]; kept = areas[f"{to}_kept"]; r = res[v] = {}
        own_tr, own_te = areas[f"{to}_train_own"], areas[f"{to}_test_own"]
        def place(fs):
            m = np.zeros(4096, bool)
            for f in fs:
                o = own_tr[names.index(f)]; m |= near(kept[o >= 0.25 * o.max()])
            return m[kept]
        x, y, ref = d[f"{v}_x"], d[f"{v}_y"], d[f"{v}_xref"]
        loss = draws("loss", len(X), len(Y), rng); same = draws("same", len(X), 0, rng) if len(X) >= 6 else []
        lost = [[f for f in names if all(f in spec["lost"][v][Y[i]] for i in b)] for _, b in loss]
        r["visible"] = {f: float(own_te[names.index(f)].max()) for f in sorted({f for q in lost for f in q})}
        r["area"] = max(float(place(q).mean()) for q in lost)
        for level, fm in (("1", "off"), ("2", form)):
            q = r[level] = {}
            j = group(loss, x, y, ref, fm, margin); fl = np.array([c.any() for c, _ in j], float); top = [int(np.where(c, g, -9).argmax()) for c, g in j]
            ok = [bool(place(l)[t]) for l, t, f in zip(lost, top, fl) if f]
            q["found"], q["found_ci"], q["draws"] = float(fl.mean()), spread(fl, loss, len(X), len(Y), False, rng), len(loss)
            q["placed"] = float(np.mean(ok)) if ok else None; q["cubes"] = float(np.median([c.sum() for c, _ in j])); q["largest"] = float(np.median([g.max() for _, g in j]))
            q["counted"] = np.mean([c for c, _ in j], 0).tolist(); q["gap"] = np.mean([g for _, g in j], 0).tolist()
            back = group([(b, a) for a, b in loss], y, x, d[f"{v}_yref"] if f"{v}_yref" in d else None, fm, margin) if fm == "off" or f"{v}_yref" in d else None
            if back is not None:
                fine = d[f"{v}_gain"] < 0.03 if f"{v}_gain" in d else np.ones(len(kept), bool); b = np.array([(c & fine).any() for c, _ in back], float)
                q["reversed"], q["reversed_ci"], q["reversed_anywhere"], q["guarded"] = float(b.mean()), spread(b, loss, len(X), len(Y), False, rng), float(np.mean([c.any() for c, _ in back])), float(fine.mean())
            if same:
                f = np.array([c.any() for c, _ in group(same, x, x, ref, fm, margin)], float); q["false"], q["false_ci"] = float(f.mean()), spread(f, same, len(X), len(X), True, rng)
                if f"{v}_bent" in d:
                    f = np.array([c.any() for c, _ in group(same, x, d[f"{v}_bent"], ref, fm, margin)], float); q["bent"], q["bent_ci"] = float(f.mean()), spread(f, same, len(X), len(X), True, rng)
                    q["bent_reversed"] = float(np.mean([c.any() for c, _ in group(same, d[f"{v}_bent"], x, None, "off", margin)]))  # without the price of a bend: the harder test of the two
        if f"{v}_shuffled" in d:
            r["shuffled"] = float(d[f"{v}_shuffled"].max())
            r["mean"] = {k: float(a.mean()) for k, a in (("X", x[:, 0]), ("Y", y[:, 0]), ("X own scan", d[f"{v}_xown"]), ("Y own scan", d[f"{v}_yown"]), ("bent X", d[f"{v}_bent"][:, 0]), ("true factors", d[f"{v}_true"]), ("64 plain patterns", d[f"{v}_plain"]))}
    return res


def verdict(sets):
    """The rules of NOTES.md on the 1,000 people."""
    out = {}
    for level in "12":
        g = lambda s, v: sets[s][v][level]
        p1 = {s: all(g(s, v)["found"] >= 0.8 for v in S.SOURCES) for s in ("A", "C1", "C2")}
        p2 = {s: "not tested" if max(sets[s][v]["area"] for v in S.SOURCES) > THIRD else all((g(s, v)["placed"] or 0) >= 0.8 for v in S.SOURCES) for s in p1}
        p3 = {f"{s} {v} {k}": g(s, v)[k] for s in p1 for v in S.SOURCES for k in ("false",) + (("bent", "bent_reversed") if level == "2" else ())}
        p3 |= {f"A {v} wrong way": g("A", v)["reversed"] for v in S.SOURCES}; bad = {k: q for k, q in p3.items() if q > 0.10}
        word = "dropped" if bad or not p1["A"] else "passes" if all(p1.values()) and all(q is True for q in p2.values()) else "limited"
        out[f"level {level}"] = dict(word=word, P1=p1, P2=p2, P3_over=bad)
    a, b = out["level 1"]["word"], out["level 2"]["word"]
    out["outcome"] = "dropped" if a == "dropped" else ("less can be read, and missing" if b != "dropped" else "less can be read only")
    return out


def main(folder, form, out):
    areas = {k: dict(np.load(f)) for k, f in (("main", "areas_main.npz"), ("C2", "areas_c2.npz"), ("C3", "areas_c3.npz")) if Path(f).exists()}
    al = {}
    for f in sorted(Path(folder).glob("*_*.npz")):
        name, n = f.stem.split("_"); al[f.stem] = one_set(name, int(n), folder, form, areas.get(name, areas["main"]))
        for m in (0.02, 0.05):
            q = one_set(name, int(n), folder, form, areas.get(name, areas["main"]), m)
            al[f.stem + f" at {m}"] = {v: {l: {k: q[v][l].get(k) for k in ("found", "placed", "reversed", "false", "bent")} for l in "12"} for v in S.SOURCES}
    if all(f"{s}_1000" in al for s in ("A", "C1", "C2")):
        al["verdict"] = verdict({s: al[f"{s}_1000"] for s in ("A", "C1", "C2")})
    Path(out).write_text(json.dumps(al, indent=1))
    for k, r in al.items():
        if k == "verdict":
            print(json.dumps(r, indent=1)); continue
        for v in S.SOURCES:
            print(k, v, "" if " at " in k else json.dumps({q: r[v].get(q) for q in ("visible", "area", "shuffled", "mean")}))
            for l in "12":
                print("   level", l, json.dumps({q: a for q, a in r[v][l].items() if q not in ("counted", "gap")}))


if __name__ == "__main__":
    main(*sys.argv[1:])
