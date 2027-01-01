"""Stage 416, the reading job (rules: causal/stage416/RULES.md, frozen before any code of this stage): do four parcels read more after 50,000 steps, or with i-Mix, and does i-Mix memorise less?
Stage 384's reader (read384.py), its people, folds and measures; stage 391's drop. Nothing is trained here; group results only leave the cluster.

  python read416.py join O ADNI          gates G2 and G3 for each run; an arm (L or X) with a run that fails is not read
  python read416.py prepare O ADNI       stage 384's people, and every code's products between people
  python read416.py arms O --jobs J
  python read416.py memorise O ADNI --jobs J
  python read416.py result O ADNI        result.json; exit 1 if stage 384's own reading does not come out again
  python read416.py rule O               rule.txt
"""
import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

import curve416 as G2
import read384 as Q

REGIONS, UNITS, EVERY, F16_END = ("g03", "g05", "g09", "g10"), 32, 2000, 20000
OLD = "adni_n4_192_F16_{g}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{s}"
RUN = {"L": "adni_n4_192_F16_{g}_from20k_codebatch_predict0_c32_30k_j3_aeenc_scanonly_s42", "X": "adni_n4_192_F16_{g}_imix_codebatch_predict0_c32_50k_j3_aeenc_scanonly_s42"}
LENGTH = {"L": 30000, "X": 50000}
P = {"P20": 42, "P20b": 1, "P20c": 2}
KEPT = {"L": {"L30": 10000, "L40": 20000, "L50": 30000}, "X": {"X20": 20000, "X30": 30000, "X40": 40000, "X50": 50000}}  # name -> the run's own step
SAME, KEEP = ("Rc0", "Rc", 0), 1e-4  # stage 330's 16 regions, seed 42, read again, beside stage 384's own numbers
WHERE = {**{k: "stage330/exports/" + OLD.format(g="{g}", s=s) + f"_step{F16_END:05d}.npz" for k, s in P.items()},
         **{k: f"stage416/exports/{RUN[a]}_step{n:05d}.npz" for a, d in KEPT.items() for k, n in d.items()}}
Q.CODES = {"Rc0": Q.CODES["Rc0"], **{k: f"stage416/joined/{k}.npz" for k in WHERE}, **{f"{k}@{g}": f.format(g=g) for k, f in WHERE.items() for g in REGIONS}}
Q.ARMS = {k: [[k]] for k in Q.CODES}
LINE, TOP, NOT_LOWER = .010, 20, -.010
ASK = (("1. longer plain training, L50 - P20", "L50", "LONGER HELPS"), ("2. i-Mix at the same length, X20 - P20", "X20", "I-MIX HELPS"), ("3. i-Mix trained long, X50 - P20", "X50", "I-MIX HELPS"))
BESIDE = (("X50", "L50"), ("L30", "P20"), ("L40", "P20"), ("X30", "P20"), ("X40", "P20"), ("P20b", "P20"), ("P20c", "P20"), ("P20c", "P20b"))
PASSES, NOT = "PILOT PASSES", "PILOT DOES NOT PASS: the parcels stay at 20,000 steps"
arm_of = lambda k: k[0]


def there(o):
    """The arms that passed G2 and G3, and their codes."""
    gates = json.loads((o / "gates.json").read_text())
    arms = [a for a in "LX" if gates[a]["passes"]]
    return arms, [k for k in WHERE if arm_of(k) in ("P", *arms)]


def take(path, step, ids, name):
    """An export, after gate G3: P20's people in P20's order, that step, 32 finite numbers a scan."""
    import score305 as S

    code, who, meta = S.export_of(path)
    if ids is not None and any(not np.array_equal(who[s], ids[s]) for s in S.SPLITS):
        raise SystemExit(f"G3 FAILS, {name}: it does not hold P20's people in P20's order")
    if int(meta["step"]) != step or any(code[s].shape[2] != UNITS or not np.isfinite(code[s]).all() for s in S.SPLITS):
        raise SystemExit(f"G3 FAILS, {name}: step {meta['step']}, {code['train'].shape[2]} numbers, or one is not finite")
    return code, who


def join(o, adni):
    import score305 as S

    (o / "joined").mkdir(exist_ok=True)
    ids, gates, curves = None, {}, {}
    steps = {**{k: F16_END for k in P}, **{k: n for d in KEPT.values() for k, n in d.items()}}
    for a in "PLX":
        try:
            if a != "P":
                for g in REGIONS:
                    run, old, net = o / "runs" / RUN[a].format(g=g), adni / "runs" / OLD.format(g=g, s=42), adni / "runs" / OLD.format(g=g, s=42) / f"model_{F16_END:05d}.pt"
                    if not all(f.exists() for f in (run / "report.json", o / f"logs/{run.name}.log")):
                        raise SystemExit(f"G2 FAILS, {a} {g}: the run is not there")
                    wrong, d = G2.examine(a, g, run / "report.json", o / f"logs/{run.name}.log", LENGTH[a], EVERY, old / "report.json", net, F16_END)
                    if wrong:
                        raise SystemExit(f"G2 FAILS, {a} {g}: {wrong}")
                    curves[f"{a} {g}"] = d
            joined = {}
            for k in (P if a == "P" else KEPT[a]):
                parts = []
                for g in REGIONS:
                    f = adni / WHERE[k].format(g=g)
                    if not f.exists():
                        raise SystemExit(f"G3 FAILS, {k} {g}: no export")
                    code, who = take(f, steps[k], ids, f"{k} {g}")
                    ids = ids or who
                    parts.append((f"{k} {g}", code, who))
                joined[k] = S.side_by_side(parts, ids)
            for k, c in joined.items():
                S.save(o / "joined", k, c, ids, {"regions": REGIONS, "step": steps[k]})
            gates[a] = {"passes": True, "said": "G2 and G3 pass" if a != "P" else "G3 passes"}
        except (SystemExit, KeyError, ValueError, OSError) as e:
            if a == "P":
                raise
            gates[a] = {"passes": False, "said": str(e) if isinstance(e, SystemExit) else f"FAILS, {a}: {type(e).__name__}"}
    if not (gates["L"]["passes"] or gates["X"]["passes"]):
        raise SystemExit(f"neither arm can be read: {gates['L']['said']}; {gates['X']['said']}")
    (o / "gates.json").write_text(json.dumps(gates, indent=1))
    keep = [a for a in "LX" if gates[a]["passes"]]
    (o / "curves.json").write_text(json.dumps({k: v for k, v in curves.items() if k[0] in keep}, indent=1))
    print("JOINED", json.dumps({a: gates[a]["said"] for a in "LX"}), flush=True)


def blocks(o):
    return ["Rc0"] + [b for k in there(o)[1] for b in (k, *(f"{k}@{g}" for g in REGIONS))]


def prepare(o, adni):
    (o / "local").mkdir(exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    for b in blocks(o):
        Q.gram(o, adni, b)
    print("PREPARED", flush=True)


def part(o, *t):
    import read416  # a worker starts with stage 384's own arms: loading this file gives it this stage's

    read416.Q.arm_part(o, "all", *t)


def arms(o, jobs):
    from joblib import Parallel, delayed

    (o / "parts").mkdir(exist_ok=True)
    todo = [(k, 0, h) for k in blocks(o) for h in Q.HOWS]
    Parallel(n_jobs=jobs)(delayed(part)(o, *t) for t in todo)
    print("ARMS", len(todo), flush=True)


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
    """Stage 391's own-part drop: the arm's four-region code in place of seed 42, F16's seeds 1 and 2 at step 20,000 beside it; 20 patterns."""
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


def word(v, y, yes):
    """RULES.md, question 1."""
    return yes if v[0] >= LINE and v[1] > 0 and v[0] > y else "no gain worth having" if v[2] < LINE else "can't tell"


def result(o, adni):
    read, names = there(o)
    g = Q.groups()
    main = next(iter(g))
    b, k2, r2 = SAME
    far = max(float(np.abs(np.load(Q.file_of(o, "all", b, 0, h)) - np.load(Q.file_of(adni / "stage384", "all", k2, r2, h))).max()) for h in Q.HOWS)
    line = lambda k, s, n: Q.reading(o, k, s)[0] @ g[n]  # (1 + resamples,)
    diff = lambda a, b, s, n, at="": Q.ends(line(a + at, s, n) - line(b + at, s, n), 95.0)
    M = {k: float(line(k, Q.BOTH, main)[0]) for k in names}
    p = [M[k] for k in P]
    y = max(p) - min(p)
    out = {"main": f"{Q.BOTH}; {main}", "reader": {"largest distance": far, "passes": far <= KEEP}, "Y": y, "asked": {}, "beside": {}, "R2": {}, "regions": {}}
    for q, k, yes in ASK:
        if arm_of(k) in read:
            v = {f"{s}; {n}": diff(k, "P20", s, n) for s in (Q.BOTH, "one scan") for n in g}
            out["asked"][q] = {"difference": v, "word": word(v[out["main"]], y, yes)}
        else:
            out["asked"][q] = {"word": "not read"}
    for a, b in BESIDE:
        if a in names and b in names:
            out["beside"][f"{a} - {b}"] = {s: diff(a, b, s, main) for s in (Q.BOTH, "one scan")}
    for k in names:
        out["R2"][k] = {s: Q.ends(line(k, s, main), 95.0) for s in (Q.BOTH, "one scan")}
        out["regions"][k] = {r: {"R2": float(line(f"{k}@{r}", Q.BOTH, main)[0]), **({} if k in P else {"less P20": diff(k, "P20", Q.BOTH, main, f"@{r}")})} for r in REGIONS}
    d = {k: v["D"] for k, v in json.loads((o / "memorise.json").read_text()).items()}
    out["memorising"] = {"D": d, "all": json.loads((o / "memorise.json").read_text())}
    if len(read) == 2:
        less = d["X20"] <= d["P20"] / 2 and d["X50"] <= d["L50"] / 2
        out["memorising"]["word"] = "LESS MEMORISING" if less else "not less memorising by the rule"
    else:
        less, out["memorising"]["word"] = False, "not read: it needs both arms"
    if "L" in read:
        out["memorising"]["D(L50) - D(P20)"] = d["L50"] - d["P20"]
    helps = [q for q, v in out["asked"].items() if v["word"].endswith("HELPS")]
    out["helps"] = helps
    out["remedy"] = bool(less and "X" in read and all(M[k] - M["P20"] > NOT_LOWER for k in ("X20", "X50")))
    out["last line"] = PASSES if helps else NOT
    (o / "result.json").write_text(json.dumps(out, indent=1))
    print("RESULT", "stage 384's reading again" if far <= KEEP else "THE READER DOES NOT GIVE STAGE 384'S READING", f"({far:.1e})", flush=True)
    return far <= KEEP


def rule(o):
    d, gates, curves = (json.loads((o / f"{f}.json").read_text()) for f in ("result", "gates", "curves"))
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    m = d["main"]
    lines = ["G1: checked before the jobs were sent (trainer.log)", f"P: {gates['P']['said']}"] + [f"{a}: {gates[a]['said']}" + ("" if gates[a]["passes"] else ". THIS ARM IS NOT READ") for a in "LX"]
    lines += [f"The reader gives stage 384's reading of the 16 regions again within {d['reader']['largest distance']:.1e}",
              f"MAIN NUMBER: R2, {m}; line {LINE}; Y, the largest difference between two of the three plain copies: {d['Y']:.4f}"]
    lines += [f"  {q}: " + (f"{f(v['difference'][m])}: " if "difference" in v else "") + v["word"] for q, v in d["asked"].items()]
    mem = d["memorising"]
    lines += [f"  4. memorising, D: " + ", ".join(f"{k} {v:.3f}" for k, v in mem["D"].items()) + f": {mem['word']}"]
    lines += [f"     D(L50) - D(P20): {mem['D(L50) - D(P20)']:+.3f} (described)"] if "D(L50) - D(P20)" in mem else []
    lines += ["     These D are compared only inside this pilot, never with stage 391's", "DESCRIBED ONLY"]
    lines += [f"  {k}, {s}: {f(x)}" for k, v in d["beside"].items() for s, x in v.items()]
    lines += [f"  {q}, {k}: {f(x)}" for q, v in d["asked"].items() for k, x in v.get("difference", {}).items() if k != m]
    lines += [f"  R2 of {k}, {s}: {f(x)}" for k, v in d["R2"].items() for s, x in v.items()]
    lines += [f"  region {r}: " + ", ".join(f"{k} {v[r]['R2']:.4f}" for k, v in d["regions"].items()) for r in REGIONS]
    lines += [f"  region {r}, {k} - P20: {f(v[r]['less P20'])}" for r in REGIONS for k, v in d["regions"].items() if "less P20" in v[r]]
    keys = ("new people matched", "training people matched", "training loss, clean", "loss on new people", "directions in use")
    mean = lambda rows, k: "-" if any(r[k] is None for r in rows) else f"{np.mean([r[k] for r in rows]):.3f}"
    lines += [f"  Mean over the four regions, by step: {'; '.join(keys)}"]
    for a in [a for a in "LX" if gates[a]["passes"]]:
        c = [curves[f"{a} {r}"]["curve"] for r in REGIONS]
        if a == "L":
            lines += [f"    F16 {rows[0]['step']:5d}: " + "; ".join(mean(rows, k) for k in keys) for rows in zip(*(curves[f"{a} {r}"]["F16"] for r in REGIONS))]
        lines += [f"    {a} {rows[0]['step'] + (F16_END if a == 'L' else 0):5d}: " + "; ".join(mean(rows, k) for k in keys) for rows in zip(*c)]
    if d["remedy"]:
        lines.append("i-Mix memorises less and its readings are not lower than P20 by .010: it is a remedy for memorising" + (", beside the gain above" if any(q[0] in "23" for q in d["helps"]) else ", not a gain"))
    if not all(gates[a]["passes"] for a in "LX"):
        lines.append("One arm was not read (above); the last line rests on the other alone")
    text = "\n".join(lines + [d["last line"]]) + "\n"
    (o / "rule.txt").write_text(text)
    print(text, end="", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("join", "prepare", "arms", "memorise", "result", "rule"))
    p.add_argument("o", type=Path)
    p.add_argument("adni", type=Path, nargs="?")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    if a.cmd in ("arms", "memorise"):
        return {"arms": arms, "memorise": memorise}[a.cmd](a.o, a.jobs)
    if a.cmd == "rule":
        return rule(a.o)
    good = {"join": join, "prepare": prepare, "result": result}[a.cmd](a.o, a.adni)
    return 1 if good is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
