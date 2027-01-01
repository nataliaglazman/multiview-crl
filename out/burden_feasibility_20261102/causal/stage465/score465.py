"""Stage 465, the job without a graphics card (rules: NOTES.md): the inside (8 mm layer) and the codes of fifteen 2 mm networks read in stage 425's people. Nothing is trained.

  python score465.py read O --adni A --jobs J         # first the known readings (checks C1, C2), then all others -> O/parts; O/way.json
  python score465.py result O --adni A                # result.json, rule.txt, measures.csv, draws.npz: group results only
  python score465.py bias O --adni A --jobs J         # bias left -> O/bias
  python score465.py biasresult O --adni A            # bias.json, bias.txt

Reader: stage 431's third version, its functions as they are (score431.py; only its `load` is exchanged). People, volumes, folds, draws, shares: stage 425's.
A set is named FORM_NET[_T1|_FLAIR|_other]: p8 the inside, code the code, one the 1 mm inside of stage 431 (nets c, a, u there); "_other": the people of each study exchanged.
Files with one row a person stay in O on the cluster.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import netlist as N
import score425 as S
import score431 as M

put, WAYS = S.put, M.WAYS
LINE, KNOWN_TOL, BIAS_SAME = .015, 1e-3, 1e-9
FORMS, KINDS, ONE = {"p8": "inside", "code": "code"}, tuple(N.NAME), [f"one_{k}{s}" for k in "cau" for s in N.SEEDS]
OTHERS = ["p8_t42_other", "p8_u42_other", "p8_z42_other", "code_t42_other"]
AGAIN = [f"{k}{s}" for k in "tu" for s in N.SEEDS]  # read once more by stage 460's program
SETS = [f"{f}_{n}{v}" for f in FORMS for n in N.ALL for v in ("", "_T1", "_FLAIR")]
Q1, Q2 = "question 1, inside, tuned contrastive minus tuned autoencoder", "question 2, inside minus code, tuned autoencoder minus tuned contrastive"
MORE = "THE CONTRASTIVE CODE SAYS MORE OF WHAT ITS NETWORK SEES"


def load(O, A, name):
    """The numbers (2, people, columns) of a set for the people of people.npz, in their order."""
    form, net, *tail = name.split("_")
    p, saved = S.People(O), form == "code" and net[0] != "z"
    path, key = {"one": A / f"stage431/layers/{net}.npz", "p8": O / f"layers/{net}.npz", "code": (A / "stage460/codes" if saved else O / "layers") / f"{net}.npz"}[form], "code" if form == "code" else "p8"
    with np.load(path) as d:
        at = {r: i for i, r in enumerate(d["rows"])}
        if str(d["who_file"]) != p.who_file or not set(p.rows) <= set(at):
            raise SystemExit(f"C0 FAILS: {name} and the volumes are not of the same people")
        at = np.array([at[r] for r in p.rows])
        if not np.array_equal(d["study"][at], p.study):
            raise SystemExit(f"C0 FAILS: {name} and the volumes are not of the same studies")
        x = d[key][:, at]
    if x.shape != (2, len(p.study), {"one": 16384, "p8": 8192, "code": 512}[form]) or not np.isfinite(x).all() or np.array_equal(x[0], x[1]):
        raise SystemExit(f"C0 FAILS: {name} is {x.shape}, not finite, or the same for both scans")
    if tail == ["other"]:
        r, order = np.random.default_rng([425, 2]), np.arange(x.shape[1])  # the people stage 425 exchanged
        for k in np.unique(p.study):
            i = np.flatnonzero(p.study == k)
            order[i] = r.permutation(i)
        x = x[:, order]
    return x


M.load = load  # stage 431's read and bias find it there


def again(O, A, net):
    """C1: stage 460's own program reads its codes."""
    import score460 as B

    B.read(O / "again460", A, net)


def known(O, A):
    main, far = S.weights(S.People(O))["both kinds"], {}
    mean = lambda path: float(np.load(path)["all"][0] @ main)
    far |= {f"C1 {n}": abs(mean(O / f"again460/parts/{n}.npz") - mean(A / f"stage460/parts/{n}.npz")) for n in AGAIN}
    far |= {f"C2 {n}": abs(mean(O / f"parts/{n}.npz") - mean(A / f"stage431/parts/p8_{n[4:]}.npz")) for n in ONE}
    (O / "known.json").write_text(json.dumps(far, indent=1))
    for c, what in (("C1", "stage 460's codes"), ("C2", "stage 431's 1 mm layers")):
        worst = max(v for k, v in far.items() if k.startswith(c))
        if not worst <= KNOWN_TOL:
            raise SystemExit(f"{c} FAILS: the readings of {what} come back only within {worst:.1e}")
        print(f"{c} passes: the readings of {what} come back within {worst:.1e}", flush=True)


def decide(O):
    """Which way of choosing the straight line's penalty all answers use (stage 431's rule): the left-out formula, unless a check fails for any set; then people kept apart, for all sets alike."""
    main, bad, lines, mixed = S.weights(S.People(O))["both kinds"], [], [], {w: {} for w in WAYS}
    for n in SETS + OTHERS + ONE:
        with np.load(O / f"parts/{n}.npz") as d:
            a, b, (under, mean), low = float(d["all"][0] @ main), float(d["kept_all"][0] @ main), d["checks"], (float(d["ends"][0]), float(d["kept_ends"][0]))
        lines.append(f"{n}: left out {a:+.4f}, kept apart {b:+.4f}; smallest penalty chosen {low[0]:.3f}, {low[1]:.3f}; smallest denominator {under:.1e}; largest study mean left {mean:.1e}")
        bad += [f"smallest denominator of {n} is {under:.1e}"] * (not under > 0) + [f"study means are left in {n}: {mean:.1e}"] * (not mean < 1e-9) + [f"the two ways are {abs(a - b):.3f} apart for {n}"] * (not abs(a - b) <= M.APART)
        if n in OTHERS:
            mixed["left out"][n], mixed["kept apart"][n] = a, b
            bad += [f"exchanged people read {a:+.3f} with {n}"] * (not M.MIXED_LOW <= a <= M.MIXED)
    way = "kept apart" if bad else "left out"
    good = all(M.MIXED_LOW <= x <= M.MIXED for x in mixed[way].values())
    (O / "way.json").write_text(json.dumps({"way": way, "why": bad, "exchanged people read": mixed[way], "usable": good}, indent=1))
    print("\n".join(lines + bad) + f"\nWAY: {way}", flush=True)


def word(v, copies):
    """Question 1."""
    if v[1] > 0 and min(copies) > 0:
        return "LEAD" if v[0] >= LINE else "SMALL LEAD"
    if v[2] < 0 and max(copies) < 0:
        return "THE AUTOENCODER IS AHEAD: " + ("LEAD" if -v[0] >= LINE else "SMALL LEAD")
    return "LEVEL" if v[1] <= 0 <= v[2] and -LINE <= v[1] and v[2] <= LINE else "CAN'T TELL"


def word2(v, copies):
    return f"HOLDS: {MORE}" if v[0] >= LINE and v[1] > 0 and min(copies) > 0 else "NOT SHOWN"


def result(O, A):
    p, say = S.People(O), json.loads((O / "way.json").read_text())
    g, pre = S.weights(p), WAYS[say["way"]]
    main, raw = g["both kinds"], {n: dict(np.load(O / f"parts/{n}.npz")) for n in SETS}
    if not all(np.isfinite(v).all() for x in raw.values() for v in x.values()):
        raise SystemExit("C3 FAILS: not finite")
    r = lambda f, k, w=main, key="all", tail="": np.stack([raw[f"{f}_{k}{s}{tail}"][pre + key] @ w for s in N.SEEDS])
    gap = lambda k, **o: r("p8", k, **o) - r("code", k, **o)
    full = lambda x: S.ends(x) + [x[:, 0].tolist()]
    f3 = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]; copies " + " ".join(f"{q:+.4f}" for q in x[3])
    gaps = {Q1: full(r("p8", "t") - r("p8", "u")), Q2: full(gap("u") - gap("t"))}
    words = {Q1: word(gaps[Q1], gaps[Q1][3]), Q2: word2(gaps[Q2], gaps[Q2][3])} if say["usable"] else dict.fromkeys(gaps, "CAN'T TELL (exchanged people do not read about 0)")
    views, studies = ("T1", "FLAIR"), np.unique(p.study)
    out = {"people": len(p.study), "measures": len(p.names), "answers": words, "gaps": gaps, "penalty chosen": say, "known readings come back within": json.loads((O / "known.json").read_text())}
    out["readings"] = {f"{FORMS[f]}; {N.NAME[k]}; {n}": full(r(f, k, w)) for f in FORMS for k in KINDS for n, w in g.items()}
    out["readings"] |= {f"{FORMS[f]}; {N.NAME[k]}; {t} alone": full(r(f, k, tail=f"_{t}")) for f in FORMS for k in KINDS for t in views}
    out["readings"] |= {f"{FORMS[f]}; {N.NAME[k]}; {S.STUDIES[s]}": full(r(f, k, key=f"study{s}")) for f in FORMS for k in KINDS for s in studies}
    out["readings"] |= {f"{FORMS[f]}; {N.NAME[k]}; straight line alone": full(r(f, k, key="line")) for f in FORMS for k in KINDS}
    out["inside minus code"] = {f"{N.NAME[k]}; {n}": full(gap(k, w=w)) for k in KINDS for n, w in g.items()} | {f"{N.NAME[k]}; {t} alone": full(gap(k, tail=f"_{t}")) for k in KINDS for t in views} | {f"{N.NAME[k]}; {S.STUDIES[s]}": full(gap(k, key=f"study{s}")) for k in KINDS for s in studies}
    PAIRS = {"tuned contrastive minus tuned autoencoder": "tu", "usual contrastive minus usual autoencoder": "pq", "tuned minus usual contrastive": "tp", "tuned minus usual autoencoder": "uq", **{f"{N.NAME[k]} minus untrained": k + "z" for k in "tupq"}}
    cuts = [(n, {"w": w}) for n, w in g.items()] + [(f"{t} alone", {"tail": f"_{t}"}) for t in views] + [(S.STUDIES[s], {"key": f"study{s}"}) for s in studies]
    out["differences"] = {f"{FORMS[f]}; {q}; {n}": full(r(f, a, **o) - r(f, b, **o)) for f in FORMS for q, (a, b) in PAIRS.items() for n, o in cuts}
    out["difference of the gaps"] = {f"{q}; {n}": full(gap(b, **o) - gap(a, **o)) for q, (a, b) in list(PAIRS.items())[:2] for n, o in cuts}
    out["penalty at the smallest, largest of its grid"] = {f"{FORMS[f]}; {N.NAME[k]}": np.mean([raw[f"{f}_{k}{s}"][pre + "ends"] for s in N.SEEDS], 0).round(4).tolist() for f in FORMS for k in KINDS}
    how = "left-out formula" if say["way"] == "left out" else "THE LEFT-OUT FORMULA FAILED A CHECK, ALL ANSWERS READ WITH PENALTIES CHOSEN ON PEOPLE KEPT APART: " + "; ".join(say["why"])[:600]
    far = {c: max(v for k, v in out["known readings come back within"].items() if k.startswith(c)) for c in ("C1", "C2")}
    lines = [f"penalties: {how}"] + [f"{q}: {words[q]}; {f3(v)}" for q, v in gaps.items()]
    lines += [f"people {out['people']}, volumes {out['measures']}; stage 460's codes read again within {far['C1']:.1e}, stage 431's 1 mm layers within {far['C2']:.1e}; exchanged people read " + " ".join(f"{x:+.4f}" for x in say["exchanged people read"].values())]
    lines += [f"{part}; {k}: {f3(x)}" for part in ("readings", "inside minus code", "differences", "difference of the gaps") for k, x in out[part].items()]
    lines += [f"penalty at the smallest, largest of its grid; {k}: {x[0]:.3f}, {x[1]:.3f}" for k, x in out["penalty at the smallest, largest of its grid"].items()]
    with open(O / "measures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["GIF volume", "kind", *(f"{FORMS[x]}: {N.NAME[k]}" for x in FORMS for k in KINDS)])
        cols = [np.mean([raw[f"{x}_{k}{s}"][pre + "all"][0] for s in N.SEEDS], 0) for x in FORMS for k in KINDS]
        w.writerows([n, k, *(f"{c[i]:.4f}" for c in cols)] for i, (n, k) in enumerate(zip(p.names, p.kind)))
    put(O / "draws.npz", **{f"{f}_{k}{t}": r(f, k, tail=t) for f in FORMS for k in KINDS for t in ("", "_T1", "_FLAIR")})  # means over the volumes; no person
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4]) + "\nRESULT DONE", flush=True)
    return out


def biased(O):
    """Whose bias is counted here: the inside of all, the codes of p and q; those of t and u only if stage 460 chose its penalties another way."""
    return [f"p8_{n}" for n in N.ALL] + [f"code_{k}{s}" for k in ("pq" if json.loads((O / "way.json").read_text())["way"] == "left out" else "pqtu") for s in N.SEEDS]


def bias_result(O, A):
    main, here, p = S.weights(S.People(O))["both kinds"], biased(O), "tupq"
    every = [f"p8_{n}" for n in N.ALL] + [f"code_{k}{s}" for k in p for s in N.SEEDS]
    left, old = {n: np.load(O / f"bias/{n}.npz" if n in here else A / f"stage460/bias/{n[5:]}.npz") for n in every}, np.load(A / "stage460/bias/t42.npz")
    if not all(np.isfinite(x[k]).all() for x in left.values() for k in x.files):
        raise SystemExit("C3 FAILS: not finite")
    if max(np.abs(x["nothing"] - old["nothing"]).max() for x in left.values()) > BIAS_SAME or {int(x["studies"]) for x in left.values()} != {int(old["studies"])}:
        raise SystemExit("C3 FAILS: the sets met other made-up studies than stage 460's")
    b = lambda f, k, how: np.stack([left[f"{f}_{k}{s}"][how] @ main for s in N.SEEDS])
    full, hows, none = lambda x: S.ends(x) + [x[:, 0].tolist()], ("gentler", "usual"), old["nothing"][0]
    of = [(f, k) for f in FORMS for k in (KINDS if f == "p8" else p)]
    out = {"penalty chosen": json.loads((O / "way.json").read_text())["way"], "nothing adjusted": float(none @ main), "bias": {f"{how}; {FORMS[f]}; {N.NAME[k]}": full(b(f, k, how)) for how in hows for f, k in of}}
    out["less bias"] = {f"{how}; {FORMS[f]}; {N.NAME[x]} than {N.NAME[y]}": full(b(f, y, how) - b(f, x, how)) for how in hows for f in FORMS for x, y in (("t", "u"), ("p", "q"), ("t", "p"), ("u", "q"), *((k, "z") for k in p if f == "p8"))}
    out["less bias"] |= {f"{how}; inside than code; {N.NAME[k]}": full(b("code", k, how) - b("p8", k, how)) for how in hows for k in p}
    out["counted here"] = here
    f3 = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]; copies " + " ".join(f"{q:+.4f}" for q in x[3])
    lines = [f"described only, no rule; penalty chosen: {out['penalty chosen']}; nothing adjusted {out['nothing adjusted']:.4f}; above 0 in 'less bias': the first leaves less"] + [f"{part}; {k}: {f3(x)}" for part in ("less bias", "bias") for k, x in out[part].items()]
    put(O / "bias_draws.npz", **{f"{how}_{f}_{k}": b(f, k, how) for how in hows for f, k in of})
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:3]) + "\nBIAS DONE", flush=True)


def main():
    import score465 as me  # so that workers load these functions by name, with this load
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
        Parallel(n_jobs=a.jobs)(delayed(me.bias)(O, A, n) for n in biased(O))
        return print("BIAS READ", flush=True)
    for x in (O, O / "again460"):
        x.mkdir(exist_ok=True)
        if not (x / "people.npz").exists():
            (x / "people.npz").symlink_to((A / "stage425/people.npz").resolve())
    if not (O / "again460/codes").exists():
        (O / "again460/codes").symlink_to((A / "stage460/codes").resolve())
    Parallel(n_jobs=a.jobs)([delayed(me.again)(O, A, n) for n in AGAIN] + [delayed(me.read)(O, A, n) for n in ONE])
    me.known(O, A)
    Parallel(n_jobs=a.jobs)(delayed(me.read)(O, A, n) for n in OTHERS + SETS)
    me.decide(O)
    print("READ DONE", flush=True)


def read(O, A, name):
    M.read(O, A, name)


def bias(O, A, name):
    M.bias(O, A, name)


if __name__ == "__main__":
    main()
