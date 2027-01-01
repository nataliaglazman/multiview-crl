"""Stage 474, looked at AFTER the results, described only: the whole trips path for the other trained networks (which network reads most at the
same agreement?), the control path for the fine-detail network, and how alike the two codes themselves are after the step.
  python more474.py read [jobs] | alike | answer"""
import json
import sys

import numpy as np

import align474 as M

O = M.O
TRIPS, LOUD = (.25, .5, 2, 4), (.25, .5, 1, 2, 4)
KINDS = ("one", "detail", "shareddetail", "small", "auto", "plain", "tunedcon")
NETS = [(k, s) for k in KINDS for s in M.KINDS[k]]
ORDER = (0, .25, .5, 1, 2, 4)


def read(jobs):
    from joblib import Parallel, delayed

    import align474 as me
    import look471 as L

    p = L.people()
    (O / "more").mkdir(exist_ok=True)
    first = sorted(NETS, key=lambda n: KINDS.index(n[0]))
    Parallel(n_jobs=jobs)([delayed(me.one)(*n, p, None, O / "more", [("trip", t) for t in TRIPS] + [("loud", t) for t in LOUD if n[0] == "detail"]) for n in first])
    print("MORE DONE", flush=True)


def alike():
    """New people, step learned without the fifth of them that is looked at: the two codes in the same numbers (T1's)."""
    import look471 as L

    p, out = L.people(), {}
    train, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    for k in ("one", "big", "cross", "detail", "shareddetail", "tunedcon"):
        for s in M.KINDS[k]:
            z = [M.scaled(c, train) for c in np.load(O / f"local/{k}_{s}.npz")["clean"]]
            for t in (0, .25, 1):
                far, near, r, right, size = [], [], [], [], []
                for fit, o in p.folds:
                    a, b = np.intersect1d(new, fit), np.intersect1d(new, o)
                    c = z if t == 0 else M.Step(z, train, a).change("trip", t / 2, shared=True)
                    q = [M.scaled(x, a) for x in c]
                    d = unit(q[0][b]) @ unit(q[1][b]).T
                    near.append(np.diag(d).mean()), far.append(d[~np.eye(len(b), dtype=bool)].mean()), right.append((d.argmax(1) == np.arange(len(b))).mean())
                    r.append([np.corrcoef(x, y)[0, 1] for x, y in zip(q[0][b].T, q[1][b].T)])
                    e = [np.linalg.eigvalsh(np.cov(x[a].T)) for x in q]
                    size.append(np.mean([i.sum() ** 2 / (i**2).sum() for i in e]))
                out.setdefault(f"{k}|{t}", []).append([float(np.mean(x)) for x in (near, far, right, size)] + [float(np.median(np.mean(r, 0)))])
    print("network|trips (codes in the same numbers): cosine with the own other scan | with another person's | own one is closest, about 54 people | effective size | number by number (median correlation)")
    for k, v in out.items():
        print(f"  {k:18s} " + " | ".join(f"{x:.2f}" for x in np.mean(v, 0)))
    (M.HERE / "results/alike.json").write_text(json.dumps(out, indent=1))


def answer():
    import answer474 as W
    import look471 as L

    n, lines, out = W.Numbers(O, L.people()), [], {}
    for x in NETS:
        n.z[x] |= {k: v for k, v in np.load(O / f"more/{x[0]}_{x[1]}.npz").items() if k.startswith(("trip|", "loud|"))}
    name = lambda t: "untouched|0" if t == 0 else f"trip|{t}"
    single = lambda x: x if len(x) > 1 else np.repeat(x, 3, 0)
    paths = {k: (np.stack([n.agree(k, name(t)) for t in ORDER]), np.stack([n.read(k, name(t)) for t in ORDER]), np.stack([n.agree(k, name(t), 1) for t in ORDER])) for k in ("big", "cross", *KINDS)}
    lines.append("network: trips | agreement | 64 directions | reading")
    for k, (a, r, d) in paths.items():
        for i, t in enumerate(ORDER):
            out[f"{k}|{t}"] = dict(agreement=n.over(single(a[i])), directions=n.over(single(d[i])), reading=n.over(single(r[i])))
            lines.append(f"  {W.LABEL[k]:34s} {t:4} | {W.f(out[f'{k}|{t}']['agreement'])} | {W.f(out[f'{k}|{t}']['directions'])} | {W.f(out[f'{k}|{t}']['reading'])}")
    lines.append("\nreading at the same agreement (all numbers), by trips")
    for level in (.605, .65, .70, .75):
        target, row = np.full(1001, level), []
        for k, (a, r, d) in paths.items():
            x = W.at(target, a, r)
            if np.isfinite(x).mean() > .99:
                out[f"{k} at {level}"] = n.over(single(np.nan_to_num(x, nan=np.nanmin(x))))
                row.append(f"{k} {out[f'{k} at {level}'][0]:.3f}")
        lines.append(f"  {level}: " + ", ".join(row))
        for a, b in (("big", "small"), ("big", "detail"), ("big", "auto"), ("detail", "one"), ("small", "one"), ("big", "one")):
            x, y = (np.nan_to_num(v, nan=np.nanmin(v)) for v in (W.at(target, *paths[a][:2]), W.at(target, *paths[b][:2])))
            out[f"{a} - {b} at {level}"] = n.over(x - y)
            lines.append(f"      {a} minus {b}: {W.g(n.over(x - y))}  copies {' '.join(f'{v:+.3f}' for v in (x - y)[:, 0])}")
    u = [n.agree("one", name(0)), n.agree("one", name(0), 1), n.read("one", name(0))]
    lines.append("\nagainst the usual network as it is: agreement | 64 directions | reading (copies)")
    for k, t in (("big", .25), ("big", .5), ("big", 1), ("cross", 1), ("small", 1), ("detail", .5), ("detail", 1), ("detail", 2), ("shareddetail", 1), ("one", 1)):
        i = 0 if k == "shareddetail" else slice(None)  # its one copy against the usual one of the same start
        d = [(x[ORDER.index(t)] - y[[i] if i == 0 else i]) for x, y in zip((paths[k][0], paths[k][2], paths[k][1]), u)]
        out[f"{k}|{t} - usual"] = [n.over(single(x)) for x in d]
        lines.append(f"  {W.LABEL[k]:34s} {t:4} trips: " + " | ".join(f"{W.g(n.over(single(x)))} ({' '.join(f'{v:+.3f}' for v in x[:, 0])})" for x in d))
    lines.append("\nsame start (seed 42): agreement, 64 directions, reading; untouched and one trip")
    for k in ("one", "big", "cross", "detail", "shareddetail"):
        a, r, d = paths[k]
        lines.append(f"  {W.LABEL[k]:34s} " + " | ".join(f"{a[j, 0, 0]:.3f} {d[j, 0, 0]:.3f} {r[j, 0, 0]:.3f}" for j in (0, 3)))
    lines.append("\nfine-detail network, trips against the control at the usual network's agreement")
    target = n.agree("one", name(0)).mean(0)
    names = ["untouched|0", *(f"loud|{t}" for t in LOUD)]
    a, r = np.stack([n.agree("detail", x) for x in names]), np.stack([n.read("detail", x) for x in names])
    for x, i, j, q in zip(names, a, r, (n.agree("detail", x, 1) for x in names)):
        lines.append(f"  {x:12s} {i[:, 0].mean():.3f}  {q[:, 0].mean():.3f}  {j[:, 0].mean():.3f}")
    x, y = W.at(target, *paths["detail"][:2]), W.at(target, a, r)
    ok = np.isfinite(x).mean() > .99 and np.isfinite(y).mean() > .99
    lines.append(f"  trips {np.nanmean(x[:, 0]):.3f}" + (f", control {y[:, 0].mean():.3f}, difference {W.g(n.over(np.nan_to_num(x - y, nan=np.nanmin(x - y))))}; trips minus untouched {W.g(n.over(np.nan_to_num(x - paths['detail'][1][0], nan=0)))}" if ok else f"; reached in {np.isfinite(x).mean():.0%} and {np.isfinite(y).mean():.0%}"))
    lines.append("\nby kind of measure: usual | big untouched, a quarter trip, one trip | fine detail untouched, one trip")
    for g in n.groups[2:13]:
        lines.append(f"  {g:36s} " + " | ".join(f"{n.read(k, name(t), group=g)[:, 0].mean():.3f}" for k, t in (("one", 0), ("big", 0), ("big", .25), ("big", 1), ("detail", 0), ("detail", 1))))
    (M.HERE / "results/more.json").write_text(json.dumps(out, indent=1, default=float))
    (M.HERE / "results/more.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import more474 as me

    a = sys.argv[1]
    {"read": lambda: me.read(int((sys.argv[2:] or [6])[0])), "alike": me.alike, "answer": me.answer}[a]()
