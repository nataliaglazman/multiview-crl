"""Stage 438, the reading job (rules: causal/stage438/RULES.md, frozen before any code of this stage): tuned contrastive (T) against the tuned autoencoder (AE) on stage 418's two new splits of the people.
Stage 384's reader (read384.py) as stage 424 used it, with each split's own people table; own parts with stage 418's reading function through stage 424's add-on (faint424.py). Nothing is trained here;
group results only leave the cluster. A split's files with one row a person stay in O/a and O/b.

  python read438.py join O ADNI                                    the runs that ended, and the people of every code (gate G3 again)
  python read438.py prepare O ADNI                                 every code's products between people
  python read438.py arms|bias O --jobs J
  python read438.py own O ADNI --function levels_real418.py --jobs J    own parts of the 253 measures
  python read438.py result O ADNI                                  gate G5, result.json
  python read438.py rule O                                         rule.txt
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import faint424
import read384 as Q

SPLITS, SEEDS, MAIN = ("a", "b"), (42, 1), ("T", "AE")
FIRST = {"a": 42, "b": 1}  # the seed of stage 418's one copy on each split
BESIDE = {"S": "stage418n2/exports/adni_n4_96_codebatch_predict0_new418{s}_c512_20k_j1p5_aeenc_scanonly_s{i}_step20000.npz",
          "F": "stage418n3/exports/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_new418{s}_c512_20k_j1p5_aeenc_scanonly_s{i}_step20000.npz"}  # F: the fine-detail contrastive network
STEP = {"T": 20000, "AE": 40000, "S": 20000, "F": 20000}
HOW = {"bias": "gentler", "usual": "usual"}  # stage 404's names of the two adjustments
SCANS = {Q.BOTH: ("side",), "one scan": ("T1", "FLAIR")}
SAME, DRAWS, LINE = 5e-4, 1000, .03  # G5; the draws; the rules' line
PEOPLE, NEW = 982, 272
OWN = {"own, faintest third": "own, faint third", "own, all 253": "own"}  # the names in stage 418's saved result


def copies_of(o, s):
    """{model: its copies that ended well on this split}, by the DONE files; None if T or AE has none."""
    got = {m: [i for i in SEEDS if (o / f"DONE_{m}_{s}_s{i}").exists()] for m in MAIN}
    return {**got, "S": [FIRST[s]], "F": [FIRST[s]]} if all(got.values()) else None


def splits(o):
    return [s for s in SPLITS if copies_of(o, s)]


def setup(o, s):
    """Stage 384's reader is given this split's codes: one 'arm' a model, one run a copy."""
    got = copies_of(o, s)
    Q.CODES = {f"{m}{i}": BESIDE[m].format(s=s, i=i) if m in BESIDE else f"stage438/exports/{m}_{s}_s{i}.npz" for m, seeds in got.items() for i in seeds}
    Q.ARMS = {m: [[f"{m}{i}"] for i in seeds] for m, seeds in got.items()}
    return got


def join(o, adni):
    read, info = splits(o), {"copies": {}, "runs": {}}
    if not read:
        raise SystemExit("no split has a copy of both models: nothing is read")
    for s in SPLITS:
        info["copies"][s] = {m: [i for i in SEEDS if (o / f"DONE_{m}_{s}_s{i}").exists()] for m in MAIN}
        for m in MAIN:
            for i in info["copies"][s][m]:
                c = json.loads((o / f"curves/{m}_{s}_s{i}.json").read_text())
                if (c["model"], c["split"], c["seed"]) != (m, s, i) or [r["step"] for r in c["curve"]] != list(range(0, STEP[m] + 1, 2000)):
                    raise SystemExit(f"G2 FAILS: {m}, split {s}, seed {i} is not a whole run")
                info["runs"][f"{m}, split {s}, seed {i}"] = {"training": c["training"], "at the last step": c["curve"][-1]}
    test = {}
    for s in read:
        setup(o, s)
        everyone = np.load(adni / f"stage418n2/{s}/ids.npy").astype(str)
        with np.load(adni / f"stage418n2/{s}/local/people.npz") as d:
            n, held, rows, shape = int(d["n_train"]), d["held"].astype(bool), d["rows"], d["y"].shape
        test[s] = set(everyone[rows[held]])
        if len(test[s]) != NEW or shape != (PEOPLE, 253):
            raise SystemExit(f"split {s}: {len(test[s])} test people, measures {shape}")
        for k, path in Q.CODES.items():
            code, who = Q.code_file(adni / path)
            with np.load(adni / path) as d:
                step = int(json.loads(str(d["meta"]))["step"])
            if not np.array_equal(np.concatenate(who), everyone) or code.shape != (2, len(everyone), 512) or not np.isfinite(code).all():
                raise SystemExit(f"split {s}: the code {k} has other people than the split, or not 512 finite numbers")
            if len(who[0]) != n or set(who[0]) & test[s]:
                raise SystemExit(f"G3 FAILS: split {s}, {k}: {len(set(who[0]) & test[s])} test people among {len(who[0])} training people")
            if step != STEP[k.rstrip("0123456789")]:
                raise SystemExit(f"split {s}: the code {k} is of step {step}")
    if len(test) == 2 and test["a"] & test["b"]:
        raise SystemExit("the two splits share test people")
    info["read"] = read
    if (o / "join.json").exists() and json.loads((o / "join.json").read_text())["copies"] != info["copies"]:  # the pieces are named by the place of a copy in this list
        raise SystemExit("other copies than when this job first started")
    (o / "join.json").write_text(json.dumps(info, indent=1))
    print("JOINED splits", read, "copies", info["copies"], flush=True)


def prepare(o, adni):
    for s in splits(o):
        (o / s / "local").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(adni / f"stage418n2/{s}/local/people.npz", o / s / "local/people.npz")
        setup(o, s)
        for b in Q.CODES:
            Q.gram(o / s, adni, b)
    print("PREPARED", flush=True)


def one(kind, o, s, *t):
    import read438 as R  # a worker starts with stage 384's own arms: this gives it this split's

    R.setup(o, s)
    if kind == "arms":
        R.Q.arm_part(o / s, "all", *t)
    else:
        R.Q.bias_part(o / s, *t)


def parts(o, jobs, kind):
    from joblib import Parallel, delayed

    todo = []
    for s in splits(o):
        (o / s / {"arms": "parts", "bias": "bias"}[kind]).mkdir(exist_ok=True)
        todo += [(s, m, r, h) for h in ("side", "T1", "FLAIR") for m, seeds in setup(o, s).items() for r in range(len(seeds))]
    Parallel(n_jobs=jobs)(delayed(one)(kind, o, *t) for t in todo)
    print(kind.upper(), len(todo), flush=True)


def own(o, adni, function, jobs):
    from joblib import Parallel, delayed

    todo = []
    for s in splits(o):
        (o / s / "reads").mkdir(exist_ok=True)
        link = o / s / "local/own.npz"
        if not link.exists():
            link.symlink_to((adni / "stage418d/local/own.npz").resolve())
        with np.load(o / s / "local/people.npz") as d, np.load(link) as e:
            if d["y"].shape != e["own"].shape:
                raise SystemExit("the own parts and the measures are not of the same people")
        setup(o, s)
        todo += [(o / s, function, k, h) for k in Q.CODES for h in ("T1", "FLAIR", "side")]
    Parallel(n_jobs=jobs)(delayed(faint424.one)(*t) for t in todo)
    print("OWN", len(todo), flush=True)


# --- the numbers -------------------------------------------------------------------------------------------------------


def again(s, n):
    """Which copies count in each draw, (draws, n): the same draw for every model of a split (as stage 344's drawn), another for the other split."""
    return np.random.default_rng([438, SPLITS.index(s)]).integers(0, n, (DRAWS, n))


def mean_of(x, s):
    """(copies, 1 + draws of the people) -> (1 + draws,): the mean over the copies; in each draw the people and the copies are drawn again."""
    if x.shape[1] != DRAWS + 1 or not np.isfinite(x).all():
        raise SystemExit(f"readings of shape {x.shape}, or not finite")
    return np.concatenate([[x[:, 0].mean()], x[again(s, len(x)), np.arange(1, DRAWS + 1)[:, None]].mean(1)])


def answer(read, less, each, whole):
    """The rules' word. read: T - AE pooled; less: {adjustment: how much less bias T leaves, pooled}; each: T - AE by split; whole: both splits were read."""
    good = [k for k, v in less.items() if v[1] > 0]
    if not read[1] > 0 or not good:
        return "NOT CONFIRMED", ""
    alike = len({np.sign(v) for v in each.values()}) == 1
    if read[0] >= LINE and alike and len(good) == 2 and whole:
        return "LEAD CONFIRMED", ""
    lacks = [w for w, yes in (("reads less than .03 more", read[0] < LINE), ("the difference in reading has another sign in one split", not alike), ("only one split was read", not whole)) if yes]
    lacks += [f"the bias left by the {k} adjustment is not clearly less" for k in less if k not in good]
    return "CONFIRMED IN PART", f"holds: T reads more, interval above 0; less bias left by the {' and the '.join(good)} adjustment. Does not hold: {'; '.join(lacks)}"


def result(o, adni):
    import all371 as X

    g, runs = Q.groups(), json.loads((o / "join.json").read_text())
    main, read = next(iter(g)), splits(o)
    if read != runs["read"]:
        raise SystemExit("other runs than when the codes were joined")
    faint = json.loads((Path(faint424.__file__).parent / "groups419.json").read_text())["groups"]["faint"]
    zero, ten = np.zeros(253), np.zeros(10)  # ten: the own sizes of ten structures, never used
    columns = {"own, faintest third": np.r_[zero, np.isin(X.NAMES, faint) / 64, ten], "own, all 253": np.r_[zero, g[main], ten]}
    if len(faint) != 64 or not set(faint) <= set(X.NAMES):
        raise SystemExit("not the list of 64 measures")
    copies, raw = {}, {}  # raw[split, model, what, scans]: (copies, 1 + draws)
    for s in read:
        copies[s] = setup(o, s)
        for m, seeds in copies[s].items():
            for scans, hows in SCANS.items():
                x = Q.reading(o / s, m, scans)
                raw |= {(s, m, f"R2; {n}", scans): x @ w for n, w in g.items()}
                y = {h: 1 - np.stack([np.load(o / s / f"reads/{m}{i}_{h}.npy") for i in seeds]) for h in hows}
                raw |= {(s, m, f"R2; {c}", scans): np.mean([v @ w for v in y.values()], 0) for c, w in columns.items()}
                b = {h: [np.load(o / s / "bias" / f"{m}_{r}_{h}.npz") for r in range(len(seeds))] for h in hows}
                raw |= {(s, m, f"bias; {k}", scans): np.mean([[d[k] @ g[main] for d in v] for v in b.values()], 0) for k in ("price", "bias", "usual")}
    # gate G5: stage 418's saved numbers for S on each split again
    old, off = json.loads((adni / "stage418n2/result.json").read_text())["sets"]["c"], {}
    for s in read:
        for h in Q.HOWS:
            off[f"{s}: R2, {h}"] = abs(float((1 - np.load(Q.file_of(o / s, "all", "S", 0, h)))[0] @ g[main]) - old[s][f"whole, {h}"])
            x = 1 - np.load(o / s / f"reads/S{FIRST[s]}_{h}.npy")[0]
            off |= {f"{s}: {c}, {h}": abs(float(x @ w) - old[s][f"{OWN[c]}, {h}"]) for c, w in columns.items()}
        off |= {f"{s}: bias left, {HOW[k]}": abs(float(raw[s, "S", f"bias; {k}", Q.BOTH][0, 0]) - old[s][f"bias, {k}"]) for k in HOW}
    g5 = {"largest distance": max(off.values()), "at": max(off, key=off.get), "passes": max(off.values()) <= SAME, "each": off}
    (o / "gates.json").write_text(json.dumps(g5, indent=1))
    if not g5["passes"]:
        raise SystemExit(f"G5 FAILS: stage 418's numbers for S do not come out again, no new number is given: {g5['largest distance']:.5f} at {g5['at']}")
    ends = lambda v: Q.ends(v, 95.0)
    line = {k: mean_of(x, k[0]) for k, x in raw.items()}
    whats = list(dict.fromkeys(k[2] for k in raw))
    pool = lambda f: {**{f"split {s}": ends(f(s)) for s in read}, "pooled": ends(np.mean([f(s) for s in read], 0))}
    out = {"main": f"{main}; {Q.BOTH}", "values": {}, "copies": {}, "T against AE": {}, "T against S, same seed and split": {}}
    for scans in SCANS:
        for w in whats:
            for m in ("T", "AE", "S", "F"):
                out["values"][f"{m}; {w}; {scans}"] = pool(lambda s: line[s, m, w, scans])
                out["copies"][f"{m}; {w}; {scans}"] = {f"split {s}": raw[s, m, w, scans][:, 0].tolist() for s in read}
            up = -1 if w.startswith("bias") else 1  # above 0: T is better
            if w != "bias; price":
                out["T against AE"][f"{w}; {scans}"] = pool(lambda s: up * (line[s, "T", w, scans] - line[s, "AE", w, scans]))
                same = [s for s in read if FIRST[s] in copies[s]["T"]]
                got = {s: up * (raw[s, "T", w, scans][copies[s]["T"].index(FIRST[s])] - raw[s, "S", w, scans][0]) for s in same}
                if got:  # one copy each: only the people are drawn again
                    out["T against S, same seed and split"][f"{w}; {scans}"] = {**{f"split {s}": ends(v) for s, v in got.items()}, **({"pooled": ends(np.mean(list(got.values()), 0))} if len(got) == 2 else {})}
    ask = lambda w: out["T against AE"][f"{w}; {Q.BOTH}"]
    r = ask(f"R2; {main}")
    out["word"], out["holds"] = answer(r["pooled"], {v: ask(f"bias; {k}")["pooled"] for k, v in HOW.items()}, {s: r[f"split {s}"][0] for s in read}, len(read) == 2)
    short = [f"split {s}: {m} has {len(runs['copies'][s][m])} of 2 copies" + ("" if s in read else ", so this split is not read") for s in SPLITS for m in MAIN if len(runs["copies"][s][m]) < 2]
    out |= {"missing copies": short, "G5": {k: g5[k] for k in ("largest distance", "at", "passes")}, "runs": runs}
    (o / "result.json").write_text(json.dumps(out, indent=1))
    print("RESULT", out["word"], flush=True)


def rule(o):
    d = json.loads((o / "result.json").read_text())
    main = d["main"].split("; ")[0]
    f = lambda v, sign="+": f"{v[0]:{sign}.4f} [{v[1]:{sign}.4f}, {v[2]:{sign}.4f}]"
    every = lambda v, sign="+": "; ".join(f"{k} {f(x, sign)}" for k, x in reversed(list(v.items())))
    ask = lambda w, s=Q.BOTH: every(d["T against AE"][f"{w}; {s}"])
    lines = [f"G1 to G4 pass, or a job would have stopped; G5 (stage 418's S on each split again) passes: largest distance {d['G5']['largest distance']:.1e}",
             "MISSING COPIES: " + ("; ".join(d["missing copies"]) or "none: two copies of T and of AE on both splits"),
             f"THE QUESTION, T against AE on new people, {d['main']}; the mean of the copies, then of the splits; above 0: T is better", f"  reading: {ask(f'R2; {main}')}",
             f"  less bias left, gentler: {ask('bias; bias')}", f"  less bias left, usual: {ask('bias; usual')}", f"ANSWER: {d['word']}"] + ([f"  {d['holds']}"] if d["holds"] else [])
    lines += ["DESCRIBED ONLY; T: tuned contrastive, AE: tuned autoencoder, S: contrastive before tuning, F: with the fine-detail task (S and F: one copy a split); bias: gentler, usual, price (nothing adjusted)", "T against AE"]
    lines += [f"  {k}: {every(v)}" for k, v in d["T against AE"].items()] + ["T against S, same seed and split (only the people drawn again)"] + [f"  {k}: {every(v)}" for k, v in d["T against S, same seed and split"].items()]
    lines += ["values"] + [f"  {k}: {every(v, '')}; copies {({s: [round(x, 4) for x in c] for s, c in d['copies'][k].items()})}" for k, v in d["values"].items()]
    lines += ["runs"] + [f"  {k}: {json.dumps(v)}" for k, v in d["runs"]["runs"].items()]
    text = "\n".join(lines) + "\n"
    (o / "rule.txt").write_text(text)
    print(text + f"ANSWER {d['word']}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("join", "prepare", "arms", "bias", "own", "result", "rule"))
    p.add_argument("o", type=Path)
    p.add_argument("adni", type=Path, nargs="?")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--function", type=Path)
    a = p.parse_args()
    if a.cmd == "rule":
        rule(a.o)
    elif a.cmd in ("arms", "bias"):
        parts(a.o, a.jobs, a.cmd)
    elif a.cmd == "own":
        own(a.o, a.adni, a.function, a.jobs)
    else:
        {"join": join, "prepare": prepare, "result": result}[a.cmd](a.o, a.adni)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
