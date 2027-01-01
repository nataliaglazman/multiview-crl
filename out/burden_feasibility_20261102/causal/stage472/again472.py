"""Stage 472, the second program: every both-scan reading of rules A and B, and each scan alone, without score472.py's reader.   python again472.py O ADNI JOBS
The fit, the volumes' treatment and R2 are stage 466's second program's (again466.py, written apart from read466.py); files, joins, intervals and words are its own here. Writes again.json, group numbers only."""
import json

import numpy as np
from joblib import Parallel, delayed

import again466 as G  # reads O, ADNI and JOBS from the same command line
import score425 as S

O, A = G.O, G.A
AT = {"n": A / "stage425/codes", "r": A / "stage425/codes", "b": A / "stage460/codes", "d": O / "codes"}
SETS = {**{f"Ours{s}": (f"n{s}", f"r{s}") for s in (42, 1, 2)}, **{f"AE{s}": (f"b{s}", "d42") for s in (42, 1, 2)}, "TwoAW42": ("b42", "b1"), "TwoAW1": ("b1", "b2"), "TwoAW2": ("b2", "b42"), "d42": ("d42",), **{f"r{s}": (f"r{s}",) for s in (42, 1, 2)}}


def fold(name, f):
    p = S.People(A / "stage425")
    fit, out = p.folds[f]
    code, _, one = name.partition("_")
    where, codes = p.where, []
    for net in SETS[code]:
        with np.load(AT[net[0]] / f"{net}.npz") as d:
            place = {r: i for i, r in enumerate(d["rows"])}
            at = np.array([place[r] for r in p.rows])
            if str(d["who_file"]) != p.who_file or (d["study"][at] != p.study).any():
                raise RuntimeError(f"{net} is of other people")
            codes.append(d["code"][{"T1": [0], "FLAIR": [1]}.get(one, [0, 1])][:, at].astype(np.float64))

    def centred(x, a):
        return x - where @ ((where[a] / where[a].sum(0)).T @ x[a])

    t, h = centred(p.y, fit), centred(p.head[:, None], fit)
    t = t - h @ (h[fit].T @ t[fit] / (h[fit] ** 2).sum())
    t = t / t[fit].std(0)
    total, wide = 0, 0
    for v in (v for x in codes for v in x):
        z = centred(v, fit)
        z = z / z[fit].std(0)
        total, wide = total + z @ z.T, wide + z.shape[1]
    inner, across, near, far = G.level(total / wide, fit, out, where)
    return out, t[out], G.guess(inner * wide, across * wide, near, far, t[fit], where[fit] @ (1 / where[fit].sum(0)))


def main():
    names = [*SETS, *(f"{k}{s}_{v}" for k in ("Ours", "AE") for s in (42, 1, 2) for v in ("T1", "FLAIR"))]
    todo = [(k, f) for k in names for f in range(5)]
    got = Parallel(n_jobs=G.JOBS, batch_size=1)(delayed(fold)(*t) for t in todo)
    r = {k: G.amigo_r2([g for t, g in zip(todo, got) if t[0] == k], 2) for k in names}
    three = lambda k: np.stack([r[f"{k}{s}"] for s in (42, 1, 2)])
    a, b = three("AE") - three("TwoAW"), three("Ours") - three("AE")
    rules = {k: G.three(x, True) + [x[:, 0].tolist()] for k, x in (("A", a), ("B", b))}
    first = json.loads((O / "numbers.json").read_text())
    (m, lo, hi, each), way = rules["B"], ""
    if hi < 0 and max(each) < 0:
        (m, lo, hi), each, way = (-m, -hi, -lo), [-x for x in each], "THE AUTOENCODER IS AHEAD: "
    if lo > 0 and min(each) > 0:
        word = way + ("LEAD" if m >= .015 else "SMALL LEAD")
    else:
        word = "LEVEL" if max(-lo, hi) <= .015 and lo <= 0 <= hi else "CAN'T TELL"
    m, lo, _, each = rules["A"]
    words = {"A": "NOT SHOWN" if m < .010 or lo <= 0 or min(each) <= 0 else "THE AUTOENCODER'S JOIN HOLDS IN NEW PEOPLE", "B": word}
    away = {k: abs(float(r[k][0]) - first["readings"][k]) for k in names}
    away |= {f"rule {k}": max(abs(x - y) for x, y in zip([*rules[k][:3], *rules[k][3]], [*first["rules"][k][:3], *first["rules"][k][3]])) for k in rules}
    worst = max(away, key=away.get)
    if not np.isfinite(list(away.values())).all():
        raise SystemExit("not finite")
    out = {"largest distance": float(away[worst]), "where": worst, "words": words, "words that differ": sum(words[k] != first["plain words"][k] for k in words), "rules": rules}
    (O / "again.json").write_text(json.dumps(out, indent=1))
    print(f"AGAIN largest distance {out['largest distance']:.1e} ({worst}), words that differ {out['words that differ']}", flush=True)


if __name__ == "__main__":
    main()
