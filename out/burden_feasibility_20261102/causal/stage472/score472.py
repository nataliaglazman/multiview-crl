"""Stage 472, the scoring (rules: RULES.md): stage 466's rule 4 reader on the autoencoder's version of the best code. Group results only.
  python score472.py read O ADNI --jobs J    readings, both scans and each alone
  python score472.py numbers O ADNI          checks 1 and 2, rules A and B: numbers.json
  python score472.py answers O ADNI          after again472.py: check 3, answers.txt
  python score472.py bias O ADNI --jobs J
  python score472.py result O ADNI           check 4, result.json, rule.txt
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS, NEXT = (42, 1, 2), {42: 1, 1: 2, 2: 42}
HOME = {"n": "stage425", "r": "stage425", "b": "stage460", "d": "stage472", "h": "stage472"}  # W, P', AW, AP, AP at step 20,000
JOIN = {**{f"Ours{s}": [f"n{s}", f"r{s}"] for s in SEEDS}, **{f"AE{s}": [f"b{s}", "d42"] for s in SEEDS}, **{f"TwoAW{s}": [f"b{s}", f"b{NEXT[s]}"] for s in SEEDS}}
JOIN |= {**{f"TwoW{s}": [f"n{s}", f"n{NEXT[s]}"] for s in SEEDS}, **{f"TwoP{s}": [f"r{s}", f"r{NEXT[s]}"] for s in SEEDS}}
JOIN |= {**{f"Late{s}": [f"b{s}", "h42"] for s in SEEDS}, **{f"One{s}": [f"n{s}", "r42"] for s in SEEDS}}
JOIN |= {f"{k}{s}": [f"{k}{s}"] for k in "nrb" for s in SEEDS} | {"d42": ["d42"], "h42": ["h42"], "XOurs42": ["n42", "r42"], "XAE42": ["b42", "d42"]}
VIEWS = {"T1": (0,), "FLAIR": (1,)}
SINGLE = [f"{k}{s}" for k in ("Ours", "AE", "n", "r", "b") for s in SEEDS] + ["d42"]
SETS = [*JOIN, *(f"{k}_{v}" for k in SINGLE for v in VIEWS)]
KNOWN = {**{f"{a}{s}": f"stage466/amigo/parts/{b}{s}.npz" for a, b in (("Ours", "Best"), ("TwoW", "Two"), ("TwoP", "Par"), ("n", "n"), ("r", "r")) for s in SEEDS}, **{f"b{s}": f"stage460/parts/b{s}.npz" for s in SEEDS}}
NEWBIAS = ["Ours42", "n42", *(f"AE{s}" for s in SEEDS), *(f"r{s}" for s in SEEDS), "d42"]
OLDBIAS = {**{f"Ours{s}": f"stage466/amigo/bias/Best{s}.npz" for s in SEEDS}, **{f"{k}{s}": f"stage460/bias/{k}{s}.npz" for k in "nb" for s in SEEDS}}
LINE_A, LINE_B, NEAR, SAME, SAY = .010, .015, 1e-3, 5e-4, {"Ours": "ours", "AE": "the autoencoder's", "n": "W", "r": "16 parcels", "b": "AW", "d": "AP"}


def blocks(o, adni, name):
    """People and the code's blocks, matched to the volumes by row, study and list."""
    import score425 as S

    p = S.People(adni / "stage425")
    where = {k: o if v == "stage472" else adni / v for k, v in HOME.items()}
    out = [S.load(where[b[0]], b) for b in JOIN[name]]
    for b, x in zip(JOIN[name], out):
        if x.shape != (2, len(p.study), 512) or not np.isfinite(x).all() or np.array_equal(x[0], x[1]):
            raise SystemExit(f"C0 FAILS: {b} is {x.shape}, not finite, or the same for both scans")
    for b in {x for x in JOIN[name] if x[0] in "dh"}:
        with np.load(o / f"codes/{b}.npz") as new, np.load(adni / "stage425/codes/r42.npz") as old:
            if any(not np.array_equal(new[k], old[k]) for k in ("rows", "study", "who_file")):
                raise SystemExit(f"C0 FAILS: {b} holds other people than stage 425's parcels, or another order")
    if len(out) == 2 and np.allclose(out[0], out[1]):
        raise SystemExit(f"C0 FAILS: {name} holds the same code twice")
    if name[0] == "X":
        r, order = np.random.default_rng([425, 2]), np.arange(len(p.study))  # the people stage 425 exchanged
        for k in np.unique(p.study):
            i = np.flatnonzero(p.study == k)
            order[i] = r.permutation(i)
        out = [x[:, order] for x in out]
    return p, out


def kernel(p, codes, views, fit, out):
    """Stage 466's for both scans; for one scan the same with 512 numbers a block."""
    import read384 as Q
    import read466 as P
    import score260
    import score431 as M
    import score460 as V

    if len(views) == 2:
        return P.amigo_kernel(p, codes, None, fit, out)
    x = [V.product(p, c[views[0]].astype(np.float64), fit, False) for c in codes]
    return M.ready(Q.kernel_of(sum(b[0] for b in x), 512 * len(codes), fit, out, score260.GRIDS["wide"]), p, fit, float(np.max([b[1] for b in x])), "left out")


def read(o, adni, name):
    import score260
    import score425 as S
    import score431 as M

    path = o / f"parts/{name}.npz"
    if path.exists():
        return
    code, _, one = name.partition("_")
    p, codes = blocks(o, adni, code)
    y, pred, checks = np.zeros(p.y.shape), {w: np.zeros(p.y.shape) for w in M.WAYS}, [np.inf, 0.0]
    for fit, out in p.folds:
        kern, t = kernel(p, codes, VIEWS.get(one, (0, 1)), fit, out), M.targets(p, fit)
        y[out] = t[out]
        for w in M.WAYS:
            kern.way = w
            pred[w][out] = M.two_steps(kern, t[fit], score260.GRIDS["wide"]["ridge"])[0]
        checks = [float(np.minimum(checks[0], kern.low)), float(np.maximum(checks[1], kern.left))]
    S.put(path, checks=np.array(checks), **{f"{c}all": 1 - S.share(p, y, pred[w]) for w, c in M.WAYS.items()}, **{f"study{k}": 1 - S.share(p, y, pred["left out"], k) for k in np.unique(p.study)})


def bias(o, adni, name):
    """Stage 425's bias with this reader, as stages 460 and 466."""
    import score260
    import score425 as S
    import score431 as M

    _, codes = blocks(o, adni, name)

    def kernels(p, x, parts=None):
        for fit, out in p.folds:
            yield fit, out, kernel(p, x, (0, 1), fit, out)

    kept = score260.kprime_columns, S.kernels, S.load
    score260.kprime_columns, S.kernels, S.load = M.two_steps, kernels, lambda _o, _n: codes
    try:
        S.bias(o, name)
    finally:
        score260.kprime_columns, S.kernels, S.load = kept


def run(o, adni, jobs, what, names):
    from joblib import Parallel, delayed

    import score472 as me

    if not (o / "people.npz").exists():
        (o / "people.npz").symlink_to((adni / "stage425/people.npz").resolve())
    (o / what).mkdir(exist_ok=True)
    Parallel(n_jobs=jobs, batch_size=1)(delayed(me.read if what == "parts" else me.bias)(o, adni, k) for k in names)
    print(what.upper(), len(names), flush=True)


class Numbers:
    def __init__(self, o, adni):
        import score425 as S

        self.o, self.adni, self.S = o, adni, S
        self.p = S.People(adni / "stage425")
        self.g = S.weights(self.p)
        self.x = {k: dict(np.load(o / f"parts/{k}.npz")) for k in SETS}
        if not all(np.isfinite(v).all() for x in self.x.values() for k, v in x.items() if k != "checks"):
            raise SystemExit("not finite")

    def r(self, k, n="both kinds", key="all"):
        return self.x[k][key] @ self.g[n]

    def three(self, k, *a, tail="", **b):
        return np.stack([self.r(("d42" if k == "d" else f"{k}{s}") + tail, *a, **b) for s in SEEDS])

    def full(self, x):
        return self.S.ends(x) + [x[:, 0].tolist()]

    def alone(self, x):
        return [float(x[0]), *(float(v) for v in np.percentile(x[1:], [2.5, 97.5]))]

    def rules(self):
        return {"A": self.full(self.three("AE") - self.three("TwoAW")), "B": self.full(self.three("Ours") - self.three("AE"))}


def words(rules):
    import score460 as V

    a, b = rules["A"], rules["B"]
    if V.LINE != LINE_B:
        raise SystemExit("stage 460's line is another one")
    return {"A": "THE AUTOENCODER'S JOIN HOLDS IN NEW PEOPLE" if a[0] >= LINE_A and a[1] > 0 and min(a[3]) > 0 else "NOT SHOWN", "B": V.word(b, b[3])}


def numbers(o, adni):
    v = Numbers(o, adni)
    w = v.g["both kinds"]
    far = {k: abs(float(v.r(k)[0]) - float(np.load(adni / f)["all"][0] @ w)) for k, f in KNOWN.items()}
    if not max(far.values()) <= NEAR:
        raise SystemExit(f"CHECK 1 FAILS: a known reading comes back only within {max(far.values()):.1e} ({max(far, key=far.get)})")
    low, left = min(float(x["checks"][0]) for x in v.x.values()), max(float(x["checks"][1]) for x in v.x.values())
    apart = max(abs(float((x["all"][0] - x["kept_all"][0]) @ w)) for x in v.x.values())
    other = {k: float(v.r(k)[0]) for k in ("XOurs42", "XAE42")}
    bad = ["a denominator is not above 0"] * (not low > 0) + ["study means are left"] * (not left < 1e-9) + ["the two ways are apart"] * (not apart <= .015) + [f"exchanged people read {x:+.3f}, {k}" for k, x in other.items() if not -.05 <= x <= .01]
    rules = v.rules()
    say = {k: "CAN'T TELL (A CHECK FAILED)" for k in rules} if bad else words(rules)
    out = {"checks": {"1, known readings, largest distance": max(far.values()), "2, exchanged people read": other, "2, smallest denominator": low, "2, largest study mean left": left, "2, two ways of choosing the penalty": apart, "bad": bad},
           "readings": {k: float(v.r(k)[0]) for k in SETS if k[0] != "X"}, "rules": rules, "words": say, "plain words": words(rules)}
    (o / "numbers.json").write_text(json.dumps(out, indent=1))
    print("NUMBERS", json.dumps(out["checks"]), flush=True)


f3 = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]" + ("; each " + " ".join(f"{q:+.4f}" for q in x[3]) if len(x) > 3 else "")


def answers(o, adni):
    d, again = json.loads((o / "numbers.json").read_text()), json.loads((o / "again.json").read_text())
    if not again["largest distance"] <= SAME or again["words that differ"]:
        raise SystemExit(f"CHECK 3 FAILS: the second program is {again['largest distance']:.1e} away ({again['where']}), words that differ {again['words that differ']}")
    v = Numbers(o, adni)
    lines = ["CHECKS " + json.dumps(d["checks"] | {"3, second program": again["largest distance"]}), f"RULE A: {d['words']['A']}; {f3(d['rules']['A'])}", f"RULE B: {d['words']['B']}; {f3(d['rules']['B'])}"]
    lines += [f"R2 {k}: {f3(v.full(v.three(k)))}" for k in ("Ours", "AE", "TwoAW", "TwoW", "TwoP", "n", "r", "b")] + [f"R2 {k}: {f3(v.alone(v.r(k)))}" for k in ("d42", "h42")]
    (o / "answers.txt").write_text("\n".join(lines) + "\n")
    print("ANSWERS", json.dumps(d["words"]), flush=True)


def result(o, adni):
    d, v = json.loads((o / "numbers.json").read_text()), Numbers(o, adni)
    S, p = v.S, v.p
    if not (o / "answers.txt").exists():
        raise SystemExit("no answers yet")
    out = {**d, "second program": json.loads((o / "again.json").read_text())["largest distance"]}
    gap = lambda a, b, **k: v.full(v.three(a, **k) - v.three(b, **k))
    pairs = {"ours less the autoencoder's": ("Ours", "AE"), "the autoencoder's join less two AW": ("AE", "TwoAW"), "W less AW": ("n", "b"), "16 parcels less AP": ("r", "d")}
    r = out["readings with intervals"] = {}
    for k in ("Ours", "AE", "TwoAW", "TwoW", "TwoP", "Late", "One", "n", "r", "b"):
        r |= {f"{k}; {n}": v.full(v.three(k, n)) for n in v.g}
    r |= {f"{k}; {n}": v.alone(v.r(k, n)) for k in ("d42", "h42") for n in v.g}
    r |= {f"{k}; {t} alone": v.full(v.three(k, tail=f"_{t}")) for k in ("Ours", "AE", "n", "r", "b") for t in VIEWS} | {f"d42; {t} alone": v.alone(v.r(f"d42_{t}")) for t in VIEWS}
    r |= {f"{k}; {S.STUDIES[s]}": v.full(v.three(k, key=f"study{s}")) for k in ("Ours", "AE", "n", "r", "b") for s in np.unique(p.study)}
    e = out["differences"] = {f"{q}; {n}": gap(a, b, n=n) for q, (a, b) in pairs.items() for n in v.g}
    e |= {f"{q}; {t} alone": gap(a, b, tail=f"_{t}") for q, (a, b) in pairs.items() if "Two" not in b for t in VIEWS}
    e |= {f"{q}; {S.STUDIES[s]}": gap(a, b, key=f"study{s}") for q, (a, b) in pairs.items() for s in np.unique(p.study)}
    e |= {"P'(42) for all s, less the autoencoder's": gap("One", "AE"), "AP at step 20,000 in the join less AP at its step": gap("Late", "AE"), "ours less the autoencoder's with AP at step 20,000": gap("Ours", "Late")}
    e |= {f"one copy: P'({s}) less AP": v.alone(v.r(f"r{s}") - v.r("d42")) for s in SEEDS} | {f"one copy: P'({s}) less P'({NEXT[s]})": v.alone(v.r(f"r{s}") - v.r(f"r{NEXT[s]}")) for s in SEEDS} | {"one copy: AP at step 20,000 less AP": v.alone(v.r("h42") - v.r("d42"))}
    w, new, old = v.g["both kinds"], {k: dict(np.load(o / f"bias/{k}.npz")) for k in NEWBIAS}, {k: dict(np.load(adni / f)) for k, f in OLDBIAS.items()}
    none, hows = new["AE42"]["nothing"], ("gentler", "usual")
    off = max(float(np.abs((new[k][h] - old[k][h]) @ w).max()) for k in ("Ours42", "n42") for h in hows)
    met = max(float(np.abs(x["nothing"] - none).max()) for x in (*new.values(), *old.values()))
    fine = all(np.isfinite(x[h]).all() for x in (*new.values(), *old.values()) for h in hows)
    out["checks"] |= {"4, bias to the saved ones": off, "4, made-up studies": met}
    if off <= 5e-4 and met <= 1e-9 and fine:
        b = old | {k: x for k, x in new.items() if k not in old}
        left = lambda k, h, n="both kinds": np.stack([b["d42" if k == "d" else f"{k}{s}"][h] @ v.g[n] for s in SEEDS])
        half = lambda k: int((b[k]["gentler"][0] <= none[0] / 2).sum())
        out["bias left"] = {"nothing adjusted": float(none[0] @ w)} | {f"{SAY[k]}; {h}": v.full(left(k, h)) if k != "d" else v.alone(left(k, h)[0]) for h in hows for k in SAY}
        out["bias, the second less the first"] = {f"{q}; {h}; {n}": v.full(left(y, h, n) - left(x, h, n)) for h in hows for q, (x, y) in pairs.items() if "Two" not in y for n in ("both kinds", *S.GROUPS)}
        out["bias at least halved, gentler"] = {"of": len(p.names)} | {SAY[k]: [half("d42")] if k == "d" else [half(f"{k}{s}") for s in SEEDS] for k in SAY}
    else:
        out["bias left"] = "WITHHELD: check 4 fails"
    (o / "result.json").write_text(json.dumps(out, indent=1))
    lines = (o / "answers.txt").read_text().splitlines() + ["CHECK 4 " + json.dumps({k: x for k, x in out["checks"].items() if k[0] == "4"})]
    for part in ("differences", "bias, the second less the first", "bias left", "bias at least halved, gentler", "readings with intervals"):
        x = out.get(part, {})
        lines += [part] + ([f"  {k}: {f3(y) if isinstance(y, list) and isinstance(y[0], float) else y}" for k, y in x.items()] if isinstance(x, dict) else [f"  {x}"])
    (o / "rule.txt").write_text("\n".join(lines) + "\n")
    print("RESULT", json.dumps(out["words"]), json.dumps({k: x for k, x in out["checks"].items() if k[0] == "4"}), flush=True)


if __name__ == "__main__":
    import score472 as me

    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("read", "numbers", "answers", "bias", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("adni", type=Path)
    q.add_argument("--jobs", type=int, default=1)
    a = q.parse_args()
    if a.what == "read":
        me.run(a.o, a.adni, a.jobs, "parts", me.SETS)
    elif a.what == "bias":
        me.run(a.o, a.adni, a.jobs, "bias", me.NEWBIAS)
    else:
        getattr(me, a.what)(a.o, a.adni)
