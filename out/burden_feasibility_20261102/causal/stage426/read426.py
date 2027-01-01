"""Stage 426, the reading job (rules: causal/stage426/RULES.md, frozen before any code of this stage): do four parcels read more when small matches (S) or a fine-detail task (T) are added to their training?
From stage 416's read416.py. Stage 384's reader (read384.py), its people, folds and measures. Nothing is trained here; group results only leave the cluster.

  python read426.py join O ADNI          gates G2 and G3 for each run; an arm with a run that fails is not read
  python read426.py prepare O ADNI       stage 384's people, and every code's products between people
  python read426.py arms O --jobs J
  python read426.py own O ADNI --jobs J  own parts (stage 418's table)
  python read426.py bias O --jobs J
  python read426.py memorise O --jobs J
  python read426.py result O ADNI        result.json; exit 1 if stage 384's own reading does not come out again (G6), or a bias rests on other readings
  python read426.py rule O               rule.txt
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

import curve426 as G2
import read384 as Q

REGIONS, UNITS, EVERY, STEPS = ("g03", "g05", "g09", "g10"), 32, 2000, 20000
OLD = "adni_n4_192_F16_{g}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{s}"
RUN = {a: f"adni_n4_192_F16_{{g}}_{n}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42" for a, n in G2.NAMES.items()}
P = {"P20": 42, "P20b": 1, "P20c": 2}
NEW = {"S": "S20", "T": "T20"}
SAME, KEEP = ("Rc0", "Rc", 0), 1e-4  # stage 330's 16 regions, seed 42, read again, beside stage 384's own numbers
WHERE = {**{k: "stage330/exports/" + OLD.format(g="{g}", s=s) + f"_step{STEPS:05d}.npz" for k, s in P.items()}, **{k: f"stage426/exports/{RUN[a]}_step{STEPS:05d}.npz" for a, k in NEW.items()}}
Q.CODES = {"Rc0": Q.CODES["Rc0"], **{k: f"stage426/joined/{k}.npz" for k in WHERE}, **{f"{k}@{g}": f.format(g=g) for k, f in WHERE.items() for g in REGIONS}}
Q.ARMS = {k: [[k]] for k in Q.CODES}
LINE, TOP = .015, 20
SAID = {"S": "small matches", "T": "fine-detail task"}
OWN = ("own parts, families alike", "own parts, faintest third")
PASSES, NOT = "PILOT PASSES", "PILOT DOES NOT PASS"


def there(o):
    """The arms that passed G2 and G3, and their codes."""
    gates = json.loads((o / "gates.json").read_text())
    arms = [a for a in NEW if gates[a]["passes"]]
    return arms, [*P, *(NEW[a] for a in arms)]


def take(path, ids, name):
    """An export, after gate G3: P20's people in P20's order, step 20,000, 32 finite numbers a scan."""
    import score305 as S

    code, who, meta = S.export_of(path)
    if ids is not None and any(not np.array_equal(who[s], ids[s]) for s in S.SPLITS):
        raise SystemExit(f"G3 FAILS, {name}: it does not hold P20's people in P20's order")
    if int(meta["step"]) != STEPS or any(code[s].shape[2] != UNITS or not np.isfinite(code[s]).all() for s in S.SPLITS):
        raise SystemExit(f"G3 FAILS, {name}: step {meta['step']}, {code['train'].shape[2]} numbers, or one is not finite")
    return code, who


def join(o, adni):
    import score305 as S

    (o / "joined").mkdir(exist_ok=True)
    ids, gates, curves = None, {}, {}
    for a in ("P", *NEW):
        try:
            if a != "P":
                for g in REGIONS:
                    run, old = o / "runs" / RUN[a].format(g=g), adni / "runs" / OLD.format(g=g, s=42)
                    if not all(f.exists() for f in (run / "report.json", o / f"logs/{run.name}.log")):
                        raise SystemExit(f"G2 FAILS, {a} {g}: the run is not there")
                    wrong, d = G2.examine(a, g, run / "report.json", o / f"logs/{run.name}.log", STEPS, EVERY, old / "report.json")
                    if wrong:
                        raise SystemExit(f"G2 FAILS, {a} {g}: {wrong}")
                    curves[f"{a} {g}"] = d
            joined = {}
            for k in P if a == "P" else (NEW[a],):
                parts = []
                for g in REGIONS:
                    f = adni / WHERE[k].format(g=g)
                    if not f.exists():
                        raise SystemExit(f"G3 FAILS, {k} {g}: no export")
                    code, who = take(f, ids, f"{k} {g}")
                    ids = ids or who
                    parts.append((f"{k} {g}", code, who))
                joined[k] = S.side_by_side(parts, ids)
            for k, c in joined.items():
                S.save(o / "joined", k, c, ids, {"regions": REGIONS, "step": STEPS})
            gates[a] = {"passes": True, "said": "G2 and G3 pass" if a != "P" else "G3 passes"}
        except (SystemExit, KeyError, ValueError, OSError) as e:
            if a == "P":
                raise
            gates[a] = {"passes": False, "said": str(e) if isinstance(e, SystemExit) else f"FAILS, {a}: {type(e).__name__}"}
    if not any(gates[a]["passes"] for a in NEW):
        raise SystemExit("neither arm can be read: " + "; ".join(gates[a]["said"] for a in NEW))
    (o / "gates.json").write_text(json.dumps(gates, indent=1))
    (o / "curves.json").write_text(json.dumps({k: v for k, v in curves.items() if gates[k[0]]["passes"]}, indent=1))
    print("JOINED", json.dumps({a: gates[a]["said"] for a in NEW}), flush=True)


def blocks(o):
    return ["Rc0"] + [b for k in there(o)[1] for b in (k, *(f"{k}@{g}" for g in REGIONS))]


def prepare(o, adni):
    (o / "local").mkdir(exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    for b in blocks(o):
        Q.gram(o, adni, b)
    print("PREPARED", flush=True)


def part(o, *t):
    import read426  # a worker starts with stage 384's own arms: loading this file gives it this stage's

    read426.Q.arm_part(o, "all", *t)


def arms(o, jobs):
    from joblib import Parallel, delayed

    (o / "parts").mkdir(exist_ok=True)
    todo = [(k, 0, h) for k in blocks(o) for h in (Q.HOWS if "@" not in k else ("side",))]
    Parallel(n_jobs=jobs)(delayed(part)(o, *t) for t in todo)
    print("ARMS", len(todo), flush=True)


def own_part(o, adni, k):
    """Stage 418's read_one: 1 - R2 of the 253 own parts, both scans, (1,001, 253)."""
    import read426  # noqa: F401  this stage's codes, as in `part`
    import bias304 as F
    import score260

    path = o / f"parts/own_{k}.npy"
    if path.exists():
        return
    p, grid = Q.people_of(o, "all"), score260.GRIDS["wide"]
    with np.load(adni / "stage418q/local/own.npz") as d:
        y = d["own"]
    if y.shape != p.y.shape:
        raise SystemExit("the own parts are of other people")
    m = (y - y.mean(0)) / y.std(0)
    ks, wide = Q.joined(o, [k], "side", "all")
    pred = np.zeros(m.shape)
    for f, (fit, out) in enumerate(p.folds):
        pred[out] = score260.kprime_columns(Q.kernel_of(ks[f], wide[f], fit, out, grid), m[fit], grid["ridge"])[0]
    got = F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], pred[p.held])
    if not np.isfinite(got).all():
        raise SystemExit(f"own parts, {k}: not finite")
    new = path.with_name(f".{path.name}.{os.getpid()}.npy")
    np.save(new, got)
    os.replace(new, path)


def own(o, adni, jobs):
    from joblib import Parallel, delayed

    names = there(o)[1]
    Parallel(n_jobs=min(jobs, len(names)))(delayed(own_part)(o, adni, k) for k in names)
    print("OWN PARTS", len(names), flush=True)


def bias_one(o, k):
    import read426

    read426.Q.bias_part(o, k, 0, "side")


def bias(o, jobs):
    from joblib import Parallel, delayed

    (o / "bias").mkdir(exist_ok=True)
    names = there(o)[1]
    Parallel(n_jobs=min(jobs, len(names)))(delayed(bias_one)(o, k) for k in names)
    print("BIAS", len(names), flush=True)


def module(name):
    folder = Path(__file__).resolve().parent.parent / "stage222"
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
    spec = importlib.util.spec_from_file_location(f"{name}_222", folder / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def drop(codes, labels):
    r = module("memorisation").measure(codes, labels)["42"]
    return {"D": r["own"]["drop"], "trained on": r["own"]["train"], "new": r["own"]["new"], "whole code": {k: r["whole"][k] for k in ("train", "new", "drop")}}


def memorise(o, jobs):
    """Stage 391's own-part drop, as in stage 416: the arm's four-region code in place of seed 42, F16's seeds 1 and 2 beside it; 20 patterns."""
    from joblib import Parallel, delayed

    M, S, names = module("memorisation"), module("seed_stability"), there(o)[1]
    top = {}
    for k in names:
        with np.load(o / f"joined/{k}.npz") as d:
            x, n = np.concatenate([d[f"code_{s}"] for s in Q.SPLITS], axis=1).astype(np.float64), d["code_train"].shape[1]
        top[k] = S.reduce(x, np.arange(n), TOP)
    cut = lambda x: (x[:, :n], x[:, n:])
    labels, todo = M.fold_labels(n), [k for k in names if k not in ("P20b", "P20c")]
    got = Parallel(n_jobs=min(jobs, len(todo)))(delayed(drop)({42: cut(top[k]), 1: cut(top["P20b"]), 2: cut(top["P20c"])}, labels) for k in todo)
    (o / "memorise.json").write_text(json.dumps(dict(zip(todo, got)), indent=1, default=float))
    print("MEMORISED", {k: round(v["D"], 3) for k, v in zip(todo, got)}, flush=True)


def word(v, y):
    """RULES.md, Reading."""
    return "HELPS" if v[0] >= LINE and v[1] > 0 and v[0] > y else "no gain worth having" if v[2] < LINE else "can't tell"


def own_weights():
    import all371 as X

    faint = json.loads((Path(__file__).resolve().parent / "groups419.json").read_text())["groups"]["faint"]
    on = np.isin(X.NAMES, faint)
    if on.sum() != len(faint):
        raise SystemExit("the faintest third names other measures")
    return dict(zip(OWN, (X.weights(X.COUNTS), on / len(faint))))


def result(o, adni):
    read, names = there(o)
    g, own_g = Q.groups(), own_weights()
    main = next(iter(g))
    b, k2, r2 = SAME
    far = max(float(np.abs(np.load(Q.file_of(o, "all", b, 0, h)) - np.load(Q.file_of(adni / "stage384", "all", k2, r2, h))).max()) for h in Q.HOWS)
    # values, (1 + resamples,): readings of the whole measures and of own parts, and bias left (above 0 in a difference: less bias)
    line = lambda k, s, n: (1 - np.load(o / f"parts/own_{k}.npy")) @ own_g[n] if n in own_g else Q.reading(o, k, s)[0] @ g[n]
    raw = {k: dict(np.load(o / f"bias/{k}_0_side.npz")) for k in names}
    price = np.load(adni / "stage384/bias/Rc_0_side.npz")["price"]
    beside = max(float(np.abs(raw[k]["unread"] - np.load(Q.file_of(o, "all", k, 0, "side"))).max()) for k in names)
    studies = max(float(np.abs(raw[k]["price"] - price).max()) for k in names)
    good = far <= KEEP and beside <= 1e-9 and studies <= 1e-9
    left = lambda k, key, n=main: raw[k][key] @ g[n]
    ends = lambda x: Q.ends(x, 95.0)
    three = lambda f: np.mean([f(k) for k in P], axis=0)
    p = [float(line(k, Q.BOTH, main)[0]) for k in P]
    y = max(p) - min(p)
    out = {"main": f"{Q.BOTH}; {main}", "checks": {"G6, largest distance to stage 384": far, "readings beside the bias, largest distance": beside, "made studies, largest distance to stage 384": studies, "pass": good}, "Y": y, "asked": {}, "beside": {}, "R2": {}, "regions": {}, "bias left": {}}
    each = [(s, n) for s in (Q.BOTH, "one scan") for n in g] + [(Q.BOTH, n) for n in OWN]
    pairs = {f"{SAID[a]}, {NEW[a]} - P20": (NEW[a], "P20") for a in read}
    for q, (a, c) in pairs.items():
        v = {f"{s}; {n}": ends(line(a, s, n) - line(c, s, n)) for s, n in each}
        out["asked"][q] = {"difference": v, "word": word(v[out["main"]], y),
                           "less the mean of the three saved copies": {f"{s}; {n}": ends(line(a, s, n) - three(lambda k: line(k, s, n))) for s, n in ((Q.BOTH, main), ("one scan", main), *((Q.BOTH, n) for n in OWN))},
                           "less bias than P20 by": {f"{w}; {n}": ends(left(c, key, n) - left(a, key, n)) for key, w in (("usual", "usual adjustment"), ("bias", "gentler adjustment")) for n in g},
                           "less bias than the three copies by": {w: ends(three(lambda k: left(k, key)) - left(a, key)) for key, w in (("usual", "usual adjustment"), ("bias", "gentler adjustment"))}}
    for a in NEW:
        if a not in read:
            out["asked"][f"{SAID[a]}, {NEW[a]} - P20"] = {"word": "not read"}
    for a, c in ((("S20", "T20"),) if len(read) == 2 else ()) + (("P20b", "P20"), ("P20c", "P20"), ("P20c", "P20b")):
        out["beside"][f"{a} - {c}"] = {f"{s}; {n}": ends(line(a, s, n) - line(c, s, n)) for s, n in ((Q.BOTH, main), ("one scan", main), *((Q.BOTH, n) for n in OWN))}
    for k in names:
        out["R2"][k] = {f"{s}; {n}": ends(line(k, s, n)) for s, n in each}
        out["bias left"][k] = {"usual adjustment": ends(left(k, "usual")), "gentler adjustment": ends(left(k, "bias")), "nothing adjusted": float(price[0] @ g[main])}
        at = lambda c, r: line(f"{c}@{r}", Q.BOTH, main)
        out["regions"][k] = {r: {"R2": float(at(k, r)[0]), **({} if k in P else {"less P20": ends(at(k, r) - at("P20", r))})} for r in REGIONS}
    out["memorising"] = json.loads((o / "memorise.json").read_text())
    out["helps"] = [q for q, v in out["asked"].items() if v["word"] == "HELPS"]
    out["last line"] = PASSES if out["helps"] else NOT
    (o / "result.json").write_text(json.dumps(out, indent=1))
    print("RESULT", "the checks pass" if good else "A CHECK FAILS", json.dumps(out["checks"]), flush=True)
    return good


def flat(d, at=""):
    """{name: number} of what a run's addition reported at one step."""
    return {k: v for key, x in d.items() for k, v in (flat(x, f"{at}{key}, ") if isinstance(x, dict) else {f"{at}{key}": x}).items() if isinstance(v, (int, float))}


def rule(o):
    d, gates, curves = (json.loads((o / f"{f}.json").read_text()) for f in ("result", "gates", "curves"))
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    m = d["main"]
    lines = ["G1: checked before the jobs were sent (trainer.log)", f"P: {gates['P']['said']}"] + [f"{a}: {gates[a]['said']}" + ("" if gates[a]["passes"] else ". THIS ARM IS NOT READ") for a in NEW]
    lines += ["Checks: " + "; ".join(f"{k} {v:.1e}" for k, v in d["checks"].items() if k != "pass"), f"MAIN NUMBER: R2, {m}; line {LINE}; Y, the largest difference between two of the three saved copies: {d['Y']:.4f}"]
    if not d["checks"]["pass"]:
        lines = lines[:-1] + ["A CHECK FAILS: NOTHING IS COMPARED"]
        (o / "rule.txt").write_text("\n".join(lines) + "\n")
        print(lines[-1], flush=True)
        return 1
    lines += [f"  {q}: " + (f"{f(v['difference'][m])}: " if "difference" in v else "") + v["word"] + " (four parcels, one copy; one of two chances)" for q, v in d["asked"].items()]
    lines += ["DESCRIBED ONLY"]
    for q, v in d["asked"].items():
        for part_ in ("less the mean of the three saved copies", "less bias than P20 by", "less bias than the three copies by", "difference"):
            lines += [f"  {q}, {part_}, {k}: {f(x)}" for k, x in v.get(part_, {}).items() if part_ != "difference" or k != m]
    lines += [f"  {q}, {k}: {f(x)}" for q, v in d["beside"].items() for k, x in v.items()]
    lines += [f"  R2 of {k}, {s}: {f(x)}" for k, v in d["R2"].items() for s, x in v.items() if s in (m, m.replace("both scans", "one scan")) or s.split("; ")[1] in OWN]
    lines += [f"  bias left by {k}: " + "; ".join(f"{w} {f(x)}" for w, x in v.items() if isinstance(x, list)) + f"; nothing adjusted {v['nothing adjusted']:.3f}" for k, v in d["bias left"].items()]
    lines += [f"  region {r}: " + ", ".join(f"{k} {v[r]['R2']:.4f}" for k, v in d["regions"].items()) for r in REGIONS]
    lines += [f"  region {r}, {k} - P20: {f(v[r]['less P20'])}" for r in REGIONS for k, v in d["regions"].items() if "less P20" in v[r]]
    lines += ["  memorising (compared only inside this pilot), drop on new people: " + ", ".join(f"{k} {v['D']:.3f}" for k, v in d["memorising"].items())]
    keys = ("new people matched", "training people matched", "training loss, usual match", "training loss, addition", "loss on new people", "directions in use")
    mean = lambda rows, k: "-" if any(r.get(k) is None for r in rows) else f"{np.mean([r[k] for r in rows]):.3f}"
    lines += [f"  Mean over the four regions, by step: {'; '.join(keys)}"]
    for i, a in enumerate(a for a in NEW if gates[a]["passes"]):
        c = [curves[f"{a} {r}"] for r in REGIONS]
        for name, key in ((("F16", "F16"),) if i == 0 else ()) + ((a, "curve"),):
            lines += [f"    {name} {rows[0]['step']:5d}: " + "; ".join(mean(rows, k) for k in keys) for rows in zip(*(x[key] for x in c))]
        lines += [f"  How well {a}'s addition is solved, mean over the four regions"]
        for rows in zip(*(x["curve"] for x in c)):
            got = [flat(r["addition"] or {}) for r in rows]
            if got[0]:
                lines.append(f"    {a} {rows[0]['step']:5d}: " + "; ".join(f"{k} {np.mean([x[k] for x in got]):.3f}" for k in got[0]))
        if a == "T":
            lines.append("  patterns used, T1 and FLAIR: " + "; ".join(f"{r} {x['patterns']}" for r, x in zip(REGIONS, c)))
    if not all(gates[a]["passes"] for a in NEW):
        lines.append("One arm was not read (above); the last line rests on the other alone")
    text = "\n".join(lines + [d["last line"]]) + "\n"
    (o / "rule.txt").write_text(text)
    print(text, end="", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("join", "prepare", "arms", "own", "bias", "memorise", "result", "rule"))
    p.add_argument("o", type=Path)
    p.add_argument("adni", type=Path, nargs="?")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    if a.cmd in ("arms", "bias", "memorise"):
        return {"arms": arms, "bias": bias, "memorise": memorise}[a.cmd](a.o, a.jobs)
    if a.cmd == "own":
        return own(a.o, a.adni, a.jobs)
    if a.cmd == "rule":
        return rule(a.o)
    good = {"join": join, "prepare": prepare, "result": result}[a.cmd](a.o, a.adni)
    return 1 if good is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
