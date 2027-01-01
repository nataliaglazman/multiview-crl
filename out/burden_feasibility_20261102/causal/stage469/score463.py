"""The job without a graphics card of stages 463 and 464 (rules: their NOTES.md): the networks of netlist.py read in stage 425's people. Nothing is trained. Stage 460's program with another list, any number of copies and stage 460's readings as the known ones.

  python score463.py read O --adni A --jobs J         # first the saved networks (check C1), then all others -> O/parts; O/way.json
  python score463.py result O --adni A                # result.json, rule.txt, measures.csv, draws.npz: group results only
  python score463.py bias O --adni A --jobs J         # bias left, the new networks -> O/bias (stage 460's saved bias for the others)
  python score463.py biasresult O --adni A            # bias.json, bias.txt

People, volumes, folds, draws, shares and grid are stage 425's (score425.py, imported); the reader's straight line is stage 431's third version (score431.py, imported): each study's mean is taken
out of the numbers as the very last step, and the penalty is chosen by the exact left-out formula that counts those means. Every reading is also made with the penalty chosen on people kept apart.
A set is named NET[_T1|_FLAIR|_other]; "_other": the same code with the people of each study exchanged. Files with one row a person stay in O on the cluster.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import netlist as N
import score425 as S
import score431 as M

put, WAYS, LOAD = S.put, M.WAYS, S.load  # S.load itself is exchanged while the bias runs
LINE, KNOWN_TOL, MIXED, MIXED_LOW, APART, BIAS_SAME = .015, 1e-3, .01, -.05, .015, 1e-9
ORDER = tuple(N.NAME)
KNOWN = [f"{k}{s}" for k in N.SAVED for s in N.COPIES[k]]
OTHERS = list(N.OTHERS)
SETS = KNOWN + OTHERS + list(N.NET) + [f"{k}{s}_{v}" for k in ORDER for s in N.COPIES[k] for v in ("T1", "FLAIR")]


def biased(O):
    """Whose bias is counted here, and all of them: stage 460 counted the known ones with the left-out formula, so they are counted again only if this stage uses the other way."""
    every = [f"{k}{s}" for k in ORDER for s in N.COPIES[k]]
    return list(N.NET) if json.loads((O / "way.json").read_text())["way"] == "left out" else every, every


def load(O, A, name):
    """The code (2, people, 512) of a set for the people of people.npz, in their order."""
    net, *tail = name.split("_")
    x = LOAD((A / N.SAVED[net[0]]).parent if net[0] in N.SAVED else O, net)
    p = S.People(O)
    if x.shape != (2, len(p.study), 512) or not np.isfinite(x).all() or np.array_equal(x[0], x[1]):
        raise SystemExit(f"C0 FAILS: {name} is {x.shape}, not finite, or the same for both scans")
    if tail == ["other"]:
        r, order = np.random.default_rng([425, 2]), np.arange(x.shape[1])  # the people stage 425 exchanged
        for k in np.unique(p.study):
            i = np.flatnonzero(p.study == k)
            order[i] = r.permutation(i)
        x = x[:, order]
    return x


def product(p, x, fit, whole):
    """Products between people of one scan's numbers, scaled on the fitting people, each study's mean out last of all; the largest study mean left. whole: a study is judged as a whole, so its mean comes from its own people."""
    over = np.arange(len(x)) if whole else fit
    z = S.without(p.where, x.astype(np.float64), over)
    z = S.without(p.where, z / (z[fit].std(0) + 1e-12), over)
    left = float(np.abs(p.where[fit].T @ z[fit] / np.maximum(p.where[fit].sum(0), 1)[:, None]).max())
    return z @ z.T, left


def kernels(p, x, views=(0, 1), way="left out", parts=None):
    import read384 as Q
    import score260

    for fit, out in parts or p.folds:
        both = [product(p, x[v], fit, parts is not None) for v in views]
        kern = Q.kernel_of(sum(b[0] for b in both), 512 * len(views), fit, out, score260.GRIDS["wide"])
        yield fit, out, M.ready(kern, p, fit, float(np.max([b[1] for b in both])), way)


def draws_met(p):
    """A mark of the people, folds, draws and volumes a set met."""
    h = hashlib.sha256()
    for x in (p.rows, p.study, p.y, p.head, p.weight, *(y for f in p.folds for y in f)):
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def read(O, A, name):
    """One set, read both ways, over the five folds; the whole codes also with each study read by a reader fitted on the other three."""
    import score260

    path = O / f"parts/{name}.npz"
    if path.exists():
        return
    t0, p, tail, grid = time.time(), S.People(O), name.split("_")[1:], score260.GRIDS["wide"]["ridge"]
    x, studies, checks = load(O, A, name), np.unique(p.study), [np.inf, 0.0]
    own = np.stack([S.without(p.where, v.astype(np.float64), np.arange(len(v))) for v in x])
    keep, views = {"met": draws_met(p), "farthest": float((np.abs(own) / own.std(1, keepdims=True)).max())}, {"T1": (0,), "FLAIR": (1,)}.get(tail[0] if tail else "", (0, 1))
    for label, parts in (("all", None), ("unseen", [(np.flatnonzero(p.study != k), np.flatnonzero(p.study == k)) for k in studies]))[: 1 if tail else 2]:
        y, pred, low = np.zeros(p.y.shape), {w: np.zeros(p.y.shape) for w in WAYS}, {w: [] for w in WAYS}
        for fit, out, kern in kernels(p, x, views, parts=parts):
            t = S.without(p.base, p.y, fit)
            if parts:
                t = S.without(p.where, t, np.arange(len(t)))
            t = t / t[fit].std(0)
            y[out] = t[out]
            for w in WAYS:
                kern.way = w
                pred[w][out], _, first = M.two_steps(kern, t[fit], grid)
                low[w].append([np.isclose(first, grid[0]).mean(), np.isclose(first, grid[-1]).mean()])
            checks = [float(np.minimum(checks[0], kern.low)), float(np.maximum(checks[1], kern.left))]  # numpy's, which keep a NaN
        for w, c in WAYS.items():
            if parts:
                keep |= {f"{c}unseen{k}": 1 - S.share(p, y, pred[w], k) for k in studies}
            else:
                keep |= {f"{c}all": 1 - S.share(p, y, pred[w]), f"{c}ends": np.mean(low[w], 0), **{f"{c}study{k}": 1 - S.share(p, y, pred[w], k) for k in studies}}
    put(path, checks=np.array(checks), **keep)
    print(f"READ {name}: {time.time() - t0:.0f} s", flush=True)


def known(O, A):
    """C1: stage 460's readings of the saved networks come back within .001 (mean over the volumes, every copy), before any other code is read."""
    main, far = S.weights(S.People(O))["both kinds"], {}
    for n in KNOWN:
        with np.load(O / f"parts/{n}.npz") as new, np.load(A / f"stage460/parts/{n}.npz") as old:
            far[n] = float(np.abs((new["all"][0] - old["all"][0]) @ main))
    (O / "known.json").write_text(json.dumps(far))
    if not max(far.values()) <= KNOWN_TOL:
        raise SystemExit(f"C1 FAILS: stage 460's readings come back only within {max(far.values()):.1e}")
    print(f"C1 passes: stage 460's {len(far)} readings come back within {max(far.values()):.1e}", flush=True)


def decide(O):
    """Which way of choosing the straight line's penalty all answers use: the left-out formula, unless a check fails for any set; then people kept apart, for all sets alike (stage 431's rule)."""
    main, bad, lines, mixed = S.weights(S.People(O))["both kinds"], [], [], {w: {} for w in WAYS}
    for n in SETS:
        with np.load(O / f"parts/{n}.npz") as d:
            a, b, (under, mean) = float(d["all"][0] @ main), float(d["kept_all"][0] @ main), d["checks"]
        lines.append(f"{n}: left out {a:+.4f}, kept apart {b:+.4f}; smallest denominator {under:.1e}; largest study mean left {mean:.1e}")
        bad += [f"smallest denominator of {n} is {under:.1e}"] * (not under > 0) + [f"study means are left in {n}: {mean:.1e}"] * (not mean < 1e-9) + [f"the two ways are {abs(a - b):.3f} apart for {n}"] * (not abs(a - b) <= APART)
        if n in OTHERS:
            mixed["left out"][n], mixed["kept apart"][n] = a, b
            bad += [f"exchanged people read {a:+.3f} with {n}"] * (not MIXED_LOW <= a <= MIXED)
    way = "kept apart" if bad else "left out"
    good = all(MIXED_LOW <= x <= MIXED for x in mixed[way].values())
    (O / "way.json").write_text(json.dumps({"way": way, "why": bad, "exchanged people read": mixed[way], "usable": good}, indent=1))
    print("\n".join(lines + bad) + f"\nWAY: {way}", flush=True)


def word(v, pairs, other, levels):
    """The words of NOTES.md for the first network minus the second; other: the words before the size if the second is ahead; levels: the words and lines if the first is, largest first."""
    ahead = v[1] > 0 and min(pairs) > 0
    behind = v[2] < 0 and max(pairs) < 0
    if ahead:
        return next((w for w, line in levels if v[0] >= line), "SMALL LEAD")
    if behind:
        return other + ("LEAD" if -v[0] >= LINE else "SMALL LEAD")
    return "LEVEL" if v[1] <= 0 <= v[2] and -LINE <= v[1] and v[2] <= LINE else "CAN'T TELL"


def result(O, A):
    p, ends = S.People(O), S.ends
    g, say = S.weights(p), json.loads((O / "way.json").read_text())
    main, pre = g["both kinds"], WAYS[say["way"]]
    raw = {n: dict(np.load(O / f"parts/{n}.npz")) for n in SETS}
    if len({str(x["met"]) for x in raw.values()}) != 1 or str(raw[KNOWN[0]]["met"]) != draws_met(p):
        raise SystemExit("C2 FAILS: the codes met other people, folds, draws or volumes")
    if not all(np.isfinite(v).all() for x in raw.values() for k, v in x.items() if k != "met"):
        raise SystemExit("C3 FAILS: not finite")
    r = lambda k, w=main, key="all", tail="": np.stack([raw[f"{k}{s}{tail}"][pre + key] @ w for s in N.COPIES[k]])
    full = lambda x: ends(x) + [x[:, 0].tolist()]
    f3 = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]" + ("; copies " + " ".join(f"{q:+.4f}" for q in x[3]) if len(x) > 3 else "")
    gaps = {q: full(r(one) - r(two)) for q, (one, two, *_) in N.QUESTIONS.items()}
    words = {q: word(v, v[3], *N.QUESTIONS[q][2:]) if say["usable"] else "CAN'T TELL (exchanged people do not read about 0)" for q, v in gaps.items()}
    last = N.last_word(words)
    out = {"people": len(p.study), "measures": len(p.names), "answers": words, "last word": last, "gaps": gaps, "penalty chosen": say, "stage 460's readings come back within": max(json.loads((O / "known.json").read_text()).values())}
    out["readings"] = {f"{N.NAME[k]}; {n}": full(r(k, w)) for k in ORDER for n, w in g.items()}
    out["readings"] |= {f"{N.NAME[k]}; {t} alone": full(r(k, tail=f"_{t}")) for k in ORDER for t in ("T1", "FLAIR")}
    out["readings, by study"] = {f"{N.NAME[k]}; {S.STUDIES[s]}": full(r(k, key=f"study{s}")) for k in ORDER for s in np.unique(p.study)}
    out["readings, fitted on the other three studies"] = {f"{N.NAME[k]}; {S.STUDIES[s]}": full(r(k, key=f"unseen{s}")) for k in ORDER for s in np.unique(p.study)}
    pairs = {q: v[:2] for q, v in N.QUESTIONS.items()}
    out["differences"] = {f"{q}; {n}": full(r(a, w) - r(b, w)) for q, (a, b) in pairs.items() for n, w in g.items()}
    out["differences"] |= {f"{q}; {t} alone": full(r(a, tail=f"_{t}") - r(b, tail=f"_{t}")) for q, (a, b) in pairs.items() for t in ("T1", "FLAIR")}
    out["differences, copies apart"] = {f"{q}; {n}{t and '; ' + t + ' alone'}": full((r(a, tail=t and f"_{t}") - r(b, tail=t and f"_{t}"))[list(at)]) for q, (a, b) in pairs.items() for n, at in N.PARTS.items() for t in ("", "T1", "FLAIR")}
    out["differences, by study"] = {f"{q}; {S.STUDIES[s]}": full(r(a, key=f"study{s}") - r(b, key=f"study{s}")) for q, (a, b) in pairs.items() for s in np.unique(p.study)}
    out["differences, fitted on the other three studies"] = {f"{q}; {S.STUDIES[s]}": full(r(a, key=f"unseen{s}") - r(b, key=f"unseen{s}")) for q, (a, b) in pairs.items() for s in np.unique(p.study)}
    out["farthest value of a number, in spreads (told only; as in stage 425 the reader cuts nothing)"] = {N.NAME[k]: round(max(float(raw[f"{k}{s}"]["farthest"]) for s in N.COPIES[k]), 1) for k in ORDER}
    out["penalty at the smallest, largest of its grid"] = {N.NAME[k]: np.mean([raw[f"{k}{s}"][pre + "ends"] for s in N.COPIES[k]], 0).round(4).tolist() for k in ORDER}
    how = "left-out formula" if say["way"] == "left out" else "THE LEFT-OUT FORMULA FAILED A CHECK, ALL ANSWERS READ WITH PENALTIES CHOSEN ON PEOPLE KEPT APART: " + "; ".join(say["why"])[:600]
    lines = [f"penalties: {how}"] + [f"{q}: {words[q]}; {f3(v)}" for q, v in gaps.items()] + [last]
    lines += [f"people {out['people']}, volumes {out['measures']}; stage 460's readings come back within {out['stage 460' + chr(39) + 's readings come back within']:.1e}; exchanged people read " + " ".join(f"{x:+.4f}" for x in say["exchanged people read"].values())]
    for part in ("readings", "differences", "differences, copies apart", "differences, by study", "differences, fitted on the other three studies", "readings, by study", "readings, fitted on the other three studies"):
        lines += [f"{part}; {k}: {f3(x)}" for k, x in out[part].items()]
    lines += [f"penalty at the smallest, largest of its grid; {k}: {x[0]:.3f}, {x[1]:.3f}" for k, x in out["penalty at the smallest, largest of its grid"].items()]
    lines += [f"farthest value of a number, in spreads; {k}: {x}" for k, x in out["farthest value of a number, in spreads (told only; as in stage 425 the reader cuts nothing)"].items()]
    cols = [np.mean([raw[f"{k}{s}"][pre + "all"][0] for s in N.COPIES[k]], 0) for k in ORDER]
    with open(O / "measures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["GIF volume", "kind", *(N.NAME[k] for k in ORDER)])
        w.writerows([n, k, *(f"{c[i]:.4f}" for c in cols)] for i, (n, k) in enumerate(zip(p.names, p.kind)))
    put(O / "draws.npz", **{k: r(k) for k in ORDER}, **{f"{k}_{t}": r(k, tail=f"_{t}") for k in ORDER for t in ("T1", "FLAIR")}, **{f"{k}_unseen{s}": r(k, key=f"unseen{s}") for k in ORDER for s in np.unique(p.study)})  # means over the volumes; no person
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[: len(words) + 3]) + "\nRESULT DONE", flush=True)
    return out


def bias(O, A, name):
    """score425.bias as it is, with this reader and the way of choosing the penalty that the answers use."""
    import score260

    way = json.loads((O / "way.json").read_text())["way"]
    k_of, l_of, steps = S.kernels, S.load, score260.kprime_columns
    score260.kprime_columns = M.two_steps  # fold_fits reads it from there; the grid stays stage 425's
    S.kernels, S.load = lambda p, x, parts=None: kernels(p, x, way=way), lambda _, n: load(O, A, n)
    try:
        S.bias(O, name)
    finally:
        S.kernels, S.load, score260.kprime_columns = k_of, l_of, steps


def bias_result(O, A):
    main, way, (here, every) = S.weights(S.People(O))["both kinds"], json.loads((O / "way.json").read_text())["way"], biased(O)
    left, old = {n: np.load((O if n in here else A / "stage460") / f"bias/{n}.npz") for n in every}, {n: np.load(A / f"stage460/bias/{n}.npz") for n in KNOWN}
    if not all(np.isfinite(x[k]).all() for x in left.values() for k in x.files):
        raise SystemExit("C3 FAILS: not finite")
    if max(np.abs(x["nothing"] - old[KNOWN[0]]["nothing"]).max() for x in left.values()) > BIAS_SAME or len({int(x["studies"]) for x in (*left.values(), *old.values())}) != 1:
        raise SystemExit("C2 FAILS: the codes met other made-up studies than stage 460's")
    b = lambda k, how: np.stack([left[f"{k}{s}"][how] @ main for s in N.COPIES[k]])
    full = lambda x: S.ends(x) + [x[:, 0].tolist()]
    hows, none = ("gentler", "usual"), left[KNOWN[0]]["nothing"][0]
    half = lambda x: int((x <= none / 2).sum())
    out = {"penalty chosen": way, "nothing adjusted": float(none @ main), "bias": {f"{how}; {N.NAME[k]}": full(b(k, how)) for how in hows for k in ORDER},
           "less bias": {f"{how}; {q}": full(b(two, how) - b(one, how)) for how in hows for q, (one, two, *_) in N.QUESTIONS.items()},
           "at least halved, gentler": {N.NAME[k]: {"middle of the copies": half(np.median([left[f"{k}{s}"]["gentler"][0] for s in N.COPIES[k]], 0)), "each copy": [half(left[f"{k}{s}"]["gentler"][0]) for s in N.COPIES[k]]} for k in ORDER},
           "counted here": here, "taken from stage 460": [n for n in every if n not in here]}
    f3 = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]; copies " + " ".join(f"{q:+.4f}" for q in x[3])
    lines = [f"described only, no rule; penalty chosen: {way}; nothing adjusted {out['nothing adjusted']:.4f}; above 0 in 'less bias': contrastive leaves less"] + [f"{part}; {k}: {f3(x)}" for part in ("less bias", "bias") for k, x in out[part].items()]
    lines += [f"halved of {len(none)}, gentler; {k}: {x['middle of the copies']} {x['each copy']}" for k, x in out["at least halved, gentler"].items()] + [f"bias counted here for {len(here)} codes, taken from stage 460 for {len(every) - len(here)}"]
    put(O / "bias_draws.npz", **{f"{how}_{k}": b(k, how) for how in hows for k in ORDER})
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[: 1 + 2 * len(N.QUESTIONS)]) + "\nBIAS DONE", flush=True)


def main():
    import score463 as me  # so that workers load these functions by name
    from joblib import Parallel, delayed

    q = argparse.ArgumentParser()
    q.add_argument("cmd", choices=("read", "result", "bias", "biasresult"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    O, A = a.o, a.adni
    if a.cmd == "result":
        return me.result(O, A)
    if a.cmd == "biasresult":
        return me.bias_result(O, A)
    if a.cmd == "bias":
        Parallel(n_jobs=a.jobs)(delayed(me.bias)(O, A, n) for n in biased(O)[0])
        return print("BIAS READ", flush=True)
    link = O / "people.npz"
    if not link.exists():
        link.symlink_to((A / "stage425/people.npz").resolve())
    Parallel(n_jobs=a.jobs)(delayed(me.read)(O, A, n) for n in KNOWN)
    me.known(O, A)
    Parallel(n_jobs=a.jobs)(delayed(me.read)(O, A, n) for n in SETS)
    me.decide(O)
    print("READ DONE", flush=True)


if __name__ == "__main__":
    main()
