"""Stage 457 (rules: RULES.md): 16 parcels + the whole-brain code with small matches, contrastive against autoencoder. Stage 384's reader and bias, through stage 453's program. Nothing is trained; group results only.

  python read457.py prepare O ADNI --jobs J    gate 1, products between people
  python read457.py arms O --jobs J
  python read457.py bias O --jobs J
  python read457.py result O ADNI              gates 2 to 5, result.json, rule.txt; exit 1 if a gate fails
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import read384 as Q
import read453 as P

SEEDS = P.SEEDS
EACH = {f"{g}e": (f"stage352/exports/adni_n4_192_F16_{g}_codebatch_predict0_c32_20k_j3_aerecon_scanonly_s42_step20000.npz", 32) for g in P.G16}
AUTO = {f"b{s}": (f"stage427/exports/adni_n4_192_codebatch_predict0_own256share_c512_20k_j3_aerecon5_scanonly_s{s}_step20000.npz", 512) for s in SEEDS}
P.WHERE = {**{k: v for k, v in P.WHERE.items() if k[0] in "gn"}, "Ap": ("stage352/joined/Ap_s42.npz", 512), **EACH, **AUTO}
Q.CODES = {k: f for k, (f, _) in P.WHERE.items()}
R = {s: [f"{g}s{s}" for g in P.G16] for s in SEEDS}
JOINS = {
    **{f"R{s}+n{s}": [*R[s], f"n{s}"] for s in SEEDS}, **{f"E+b{s}": [*EACH, f"b{s}"] for s in SEEDS},
    **{f"R{s}": R[s] for s in SEEDS}, **{f"n{s}": [f"n{s}"] for s in SEEDS}, "E": [*EACH], **{f"b{s}": [f"b{s}"] for s in SEEDS},
    "Ap": ["Ap"], **{f"Ap+b{s}": ["Ap", f"b{s}"] for s in SEEDS},
}
Q.ARMS = {k: [v] for k, v in JOINS.items()}
KINDS = {k: [f.format(s) for s in SEEDS] for k, f in {"OURS": "R{0}+n{0}", "AE": "E+b{0}", "our parcels": "R{0}", "our whole brain": "n{0}", "AE parcels": "E", "AE whole brain": "b{0}", "AE, parcels at the partner's step": "Ap+b{0}"}.items()}
BIAS = [(k, h) for h in Q.HOWS[::-1] for k in (*KINDS["OURS"], *KINDS["AE"])] + [(k, "side") for k in ("E", *KINDS["AE whole brain"])]
FROM454 = [k for s in SEEDS for k in (f"R{s}+n{s}", f"R{s}", f"n{s}")]
LINE, LESS, KEEP = .015, .010, 1e-4
WAYS = {"bias": "gentler adjustment", "usual": "usual adjustment"}
SAID = {Q.BOTH: "side", "T1": "T1", "FLAIR": "FLAIR"}
OUT = ("ST147SV", "ST149SV", "ST148SV", "ST154SV", "ST28SA", "ST152SV", "ST153SV", "ST155SV")  # not among stage 395's 245


def one_gram(o, adni, k):
    import read457  # noqa: F401  a worker gets this stage's codes

    Q.gram(o, adni, k)


def prepare(o, adni, jobs):
    from joblib import Parallel, delayed

    (o / "local").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    held, _ = P.held_rows(o)
    _, ids = P.code(adni, P.FIRST, None)
    for k, (f, _) in P.WHERE.items():
        P.code(adni, k, ids)
        if k in EACH or k in AUTO:
            with np.load(adni / f) as d:
                if int(json.loads(str(d["meta"]))["step"]) != 20000:
                    raise SystemExit(f"GATE 1 FAILS, {k}: not step 20,000")
    Parallel(n_jobs=jobs)(delayed(one_gram)(o, adni, k) for k in P.WHERE)
    print(f"PREPARED {len(P.WHERE)} codes, {sum(len(i) for i in ids)} people, {len(held)} scored; gate 1 passes", flush=True)


def one(o, k, how, what):
    import read457

    if what == "bias":
        read457.Q.bias_part(o, k, 0, how)
    else:
        read457.Q.arm_part(o, "all", k, 0, how)


def go(o, jobs, todo, what):
    from joblib import Parallel, delayed

    (o / ("bias" if what == "bias" else "parts")).mkdir(exist_ok=True)
    Parallel(n_jobs=jobs, batch_size=1)(delayed(one)(o, *t, what) for t in todo)
    print(what.upper(), len(todo), flush=True)


def lead(v, pairs, line):
    """1: the first side leads by the line, 0: neither, -1: the second does."""
    for sign in (1, -1):
        if sign * v[0] >= line and min(sign * v[1], sign * v[2]) > 0 and min(sign * x for x in pairs) > 0:
            return sign
    return 0


def reading_word(v, pairs):
    return {1: "OURS LEADS", -1: "AUTOENCODER LEADS"}.get(lead(v, pairs, LINE)) or ("ABOUT THE SAME" if -LINE < v[1] and v[2] < LINE else "CAN'T TELL")


def bias_word(leads):
    ours, theirs = leads.count(1), leads.count(-1)
    if ours and not theirs:
        return "OURS LEAVES LESS" if ours == 2 else "IN PART, OURS"
    if theirs and not ours:
        return "AUTOENCODER LEAVES LESS" if theirs == 2 else "IN PART, AUTOENCODER"
    return "NO CLEAR DIFFERENCE"


def result(o, adni):
    import all371 as M

    g = Q.groups()
    main = next(iter(g))
    raw = {t: dict(np.load(o / "bias/{}_0_{}.npz".format(*t))) for t in BIAS}
    mine = lambda k, h: np.load(Q.file_of(o, "all", k, 0, h))
    apart = lambda a, b: float(np.abs(a - b).max())
    saved = {k: np.load(adni / f"stage454/bias/{k}_0_side.npz") for k in KINDS["OURS"]}
    first = adni / "stage427"
    read = {s: first / f"parts/b{s}.npz" for s in SEEDS}
    biased = {s: first / f"bias_run/bias/b{s}_0_side.npz" for s in SEEDS}
    there = {n: all(f.exists() for f in d.values()) for n, d in (("reading", read), ("bias", biased))}
    gates = {
        "1": "pass (prepare)",
        "2, largest distance to stage 454's readings": max(apart(mine(k, h), np.load(Q.file_of(adni / "stage454", "all", k, 0, h))) for k in FROM454 for h in Q.HOWS),
        "2, to its bias of OURS": max(apart(raw[k, "side"][w], v[w]) for k, v in saved.items() for w in WAYS),
        "2, made-up studies": max(apart(v["price"], next(iter(saved.values()))["price"]) for (_, h), v in raw.items()),
        "3, to stage 384's region autoencoder": max(apart(mine("Ap", h), np.load(Q.file_of(adni / "stage384", "all", "Ra", 0, h))) for h in Q.HOWS),
        "4, to stage 427's readings": max(apart(mine(f"b{s}", h), np.load(f)[h][:, :253]) for s, f in read.items() for h in Q.HOWS) if there["reading"] else "not there yet",
        "4, to its bias": max(apart(raw[f"b{s}", "side"][w], np.load(f)[w]) for s, f in biased.items() for w in WAYS) if there["bias"] else "not there yet",
        "5, readings beside the bias": max(apart(v["unread"], mine(k, h)) for (k, h), v in raw.items()),
    }
    limits = [KEEP, Q.KEEP_BIAS, 1e-9, KEEP, KEEP, Q.KEEP_BIAS, 1e-6]
    gates["pass"] = good = all(isinstance(x, str) or x <= y for x, y in zip(list(gates.values())[1:], limits))
    if not good:
        print("RESULT A GATE FAILS", json.dumps(gates), flush=True)
        return False
    ends = lambda x: Q.ends(x, 95.0)
    read_ = lambda k, h, n: (1 - mine(k, h)) @ g[n]
    left = lambda k, h, n, w: raw[k, h][w] @ g[n]
    mean = lambda f, kind, *a: np.mean([f(k, *a) for k in KINDS[kind]], axis=0)
    pairs = lambda f, a, b, *t: [float(f(x, *t)[0] - f(y, *t)[0]) for x, y in zip(KINDS[a], KINDS[b])]
    price = saved["R42+n42"]["price"][0]
    keep = np.array([i for i, n in enumerate(M.NAMES) if n not in OUT])
    assert len(keep) == 245
    count = lambda x: int((x[keep] <= price[keep] / 2).sum())
    out = {"gates": gates, "nothing adjusted": float(price @ g[main]), "reading, OURS less AE": {}, "bias, AE less OURS": {}, "other readings": {}, "R2": {}, "bias left": {}, "halved, of 245": {}}
    for s, h in SAID.items():
        out["reading, OURS less AE"][s] = {"pairs": pairs(read_, "OURS", "AE", h, main), **{n: ends(mean(read_, "OURS", h, n) - mean(read_, "AE", h, n)) for n in g}}
        for w, said in WAYS.items():
            out["bias, AE less OURS"][f"{s}; {said}"] = {"pairs": pairs(left, "AE", "OURS", h, main, w), **{n: ends(mean(left, "AE", h, n, w) - mean(left, "OURS", h, n, w)) for n in g}}
        for a, b in (("our whole brain", "AE whole brain"), ("our parcels", "AE parcels"), ("OURS", "our whole brain"), ("OURS", "our parcels"), ("AE", "AE whole brain"), ("AE", "AE parcels"), ("OURS", "AE, parcels at the partner's step")):
            out["other readings"][f"{a} less {b}; {s}"] = {"pairs": pairs(read_, a, b, h, main), main: ends(mean(read_, a, h, main) - mean(read_, b, h, main))}
        for k in KINDS:
            out["R2"][f"{k}; {s}"] = {"mean": ends(mean(read_, k, h, main)), "each": [float(read_(c, h, main)[0]) for c in KINDS[k]]}
            if all((c, h) in raw for c in KINDS[k]):
                for w, said in WAYS.items():
                    out["bias left"][f"{k}; {s}; {said}"] = {"mean": ends(mean(left, k, h, main, w)), "each": [float(left(c, h, main, w)[0]) for c in KINDS[k]]}
                each = [raw[c, h]["bias"][0] for c in KINDS[k]]
                out["halved, of 245"][f"{k}; {s}"] = {"middle of the copies": count(np.median(each, 0)), "each": [count(x) for x in each]}
    for w, said in WAYS.items():
        for a, b in (("AE whole brain", "AE"), ("AE parcels", "AE")):
            out["bias, AE less OURS"][f"described: {a} less {b}; {Q.BOTH}; {said}"] = {"pairs": pairs(left, a, b, "side", main, w), main: ends(mean(left, a, "side", main, w) - mean(left, b, "side", main, w))}
    v = out["reading, OURS less AE"][Q.BOTH]
    b = [out["bias, AE less OURS"][f"{Q.BOTH}; {said}"] for said in WAYS.values()]
    out["words"] = {"1": reading_word(v[main], v["pairs"]), "2": bias_word([lead(x[main], x["pairs"], LESS) for x in b])}
    (o / "result.json").write_text(json.dumps(out, indent=1))
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    three = lambda x: " ".join(f"{y:+.4f}" for y in x)
    lines = ["GATES PASS " + json.dumps(gates), f"1, READING: {out['words']['1']}   2, BIAS: {out['words']['2']}"]
    for q in ("reading, OURS less AE", "bias, AE less OURS", "other readings"):
        lines += [q + (" (above 0: ours leaves less)" if q[0] == "b" else "")]
        lines += [f"  {s}; {n}: {f(x)}" + (f"; pairs {three(d['pairs'])}" if n == main else "") for s, d in out[q].items() for n, x in d.items() if n != "pairs"]
    for q in ("R2", "bias left"):
        lines += [q + (f" (nothing adjusted {out['nothing adjusted']:.3f})" if q[0] == "b" else "")] + [f"  {k}: {f(d['mean'])}; each {three(d['each'])}" for k, d in out[q].items()]
    lines += ["halved, of 245"] + [f"  {k}: {d['middle of the copies']} {d['each']}" for k, d in out["halved, of 245"].items()]
    (o / "rule.txt").write_text("\n".join(lines) + "\n")
    print("RESULT the gates pass; " + json.dumps(out["words"]), flush=True)
    return True


if __name__ == "__main__":
    import read457 as me  # one module, also for the workers

    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("prepare", "arms", "bias", "result"))
    p.add_argument("o", type=Path)
    p.add_argument("adni", type=Path, nargs="?")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if a.what == "prepare":
        me.prepare(a.o, a.adni, a.jobs)
    elif a.what == "result":
        raise SystemExit(0 if me.result(a.o, a.adni) else 1)
    else:
        me.go(a.o, a.jobs, [(k, h) for k in me.JOINS for h in Q.HOWS] if a.what == "arms" else me.BIAS, a.what)
