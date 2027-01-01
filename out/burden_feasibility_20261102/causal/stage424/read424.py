"""Stage 424, the reading job (rules: causal/stage424/RULES.md, frozen before any code of this stage): tuned contrastive against tuned autoencoder. Stage 384's reader (read384.py), its people, folds and
measures, as stage 404's read404.py used it: three copies each, the middle copy with people and copies drawn again (stage 344's drawn). Nothing is trained here; group results only leave the cluster.
It also runs if no new set-up was chosen (then T2 or AE2 does not exist).

  python read424.py join O ADNI          the final runs, and the people of every code
  python read424.py prepare O ADNI       stage 384's people, and every code's products between people
  python read424.py arms O --jobs J
  python read424.py bias O --jobs J
  python read424.py result O ADNI        gate G5, result.json
  python read424.py rule O               rule.txt
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import fair344
import read384 as Q

SEEDS = (42, 1, 2)
SAVED = {f"T{i}": f"stage404/exports/final_s{s}_20000.npz" for i, s in enumerate(SEEDS)} | {f"S{i}": f"stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{s}_step20000.npz" for i, s in enumerate(SEEDS)}
SAVED |= {f"AE{i}": f"stage353/exports/final_s{s}_40000.npz" for i, s in enumerate(SEEDS)}
RC0 = Q.CODES["Rc0"]
STEP = {"T": 20000, "S": 20000, "AE": 40000, "T2": 20000, "AE2": 40000}
HOW = {"bias": "gentler", "usual": "usual"}  # stage 404's names of the two adjustments
SAME_R2, SAME_BIAS = 1e-4, 5e-4  # G5


def setup(o):
    """The codes to read, from the two choices."""
    c = {m: (Path(o) / f"CHOICE_{m}").read_text().strip() for m in ("contrastive", "autoencoder")}
    if c["contrastive"] not in "DEF" or c["autoencoder"] not in "CH":
        raise SystemExit(f"choices {c}")
    new = {}
    if c["contrastive"] != "D":
        new |= {f"T2{i}": f"stage424/exports/final_{c['contrastive']}_s{s}.npz" for i, s in enumerate(SEEDS)}
    if c["autoencoder"] == "H":
        new |= {f"AE2{i}": f"stage424/exports/final_H_s{s}.npz" for i, s in enumerate(SEEDS)}
    Q.CODES = {"Rc0": RC0} | SAVED | new
    Q.ARMS = {k: [[f"{k}{i}"] for i in range(3)] for k in ("T", "S", "AE", "T2", "AE2") if f"{k}0" in Q.CODES}
    return c, "T2" if "T2" in Q.ARMS else "T", "AE2" if "AE2" in Q.ARMS else "AE"


def join(o, adni):
    import score305 as S

    choice, *_ = setup(o)
    made = json.loads((o / "choice.json").read_text())
    if made["choice"] != choice:
        raise SystemExit("the choice files are not choice.json's")
    ids, info = S.export_of(adni / RC0)[1], {"choice": choice, "final runs": {}}
    for arm, last in ((choice["contrastive"], 20000), (choice["autoencoder"], 40000)):
        for s in SEEDS if arm in "EFH" else ():
            curve = json.loads((o / f"curves/final_{arm}_s{s}.json").read_text())
            if (curve["arm"], curve["seed"], curve["round"]) != (arm, s, "final") or [r["step"] for r in curve["curve"]] != list(range(0, last + 1, 2000)):
                raise SystemExit(f"G2 FAILS: the final run of seed {s} is not a whole run of set-up {arm}")
            info["final runs"][f"{arm}, seed {s}"] = {"start": curve["start"], "training": curve["training"], "at the last step": curve["curve"][-1]}
    for k, path in Q.CODES.items():
        code, who, meta = S.export_of(adni / path)
        if not all(np.array_equal(np.asarray(who[p]).astype(str), np.asarray(ids[p]).astype(str)) for p in ids) or (k != "Rc0" and code["train"].shape[2] != 512):
            raise SystemExit(f"{k} has other people than stage 384's, or not 512 numbers")
        if k != "Rc0" and int(meta["step"]) != STEP[k[:-1]]:
            raise SystemExit(f"the code {k} is of step {meta['step']}")
    info["tuning"] = {k: made[k] for k in ("people", "scans", "score", "saved scores again within")} | {"at the last step": {k: v["curve"][-1] for k, v in made["curves"].items()}}
    info["F"] = "read" if "F" in made["score"] else "dropped: it does not fit the card" if (o / "DROPPED_F").exists() else "not run"
    (o / "join.json").write_text(json.dumps(info, indent=1))
    print("JOINED choices", choice, "codes read", list(Q.ARMS), flush=True)


def prepare(o, adni):
    (o / "local").mkdir(exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    for b in Q.CODES:
        if b != "Rc0":
            Q.gram(o, adni, b)
    print("PREPARED", flush=True)


def part(o, *t):
    import read424  # a worker starts with stage 384's own arms: this gives it this stage's

    read424.setup(o)
    read424.Q.arm_part(o, "all", *t)


def bias_of(o, *t):
    import read424

    read424.setup(o)
    read424.Q.bias_part(o, *t)


def arms(o, jobs):
    from joblib import Parallel, delayed

    (o / "parts").mkdir(exist_ok=True)
    todo = [(k, r, h) for k in Q.ARMS for r in range(3) for h in Q.HOWS]
    Parallel(n_jobs=jobs)(delayed(part)(o, *t) for t in todo)
    print("ARMS", len(todo), flush=True)


def bias(o, jobs):
    from joblib import Parallel, delayed

    (o / "bias").mkdir(exist_ok=True)
    todo = [(k, r, h) for h in ("side", "T1", "FLAIR") for k in Q.ARMS for r in range(3)]
    Parallel(n_jobs=jobs)(delayed(bias_of)(o, *t) for t in todo)
    print("BIAS", len(todo), flush=True)


def helps(v):
    return "YES" if v[0] >= 0.010 and v[1] > 0 else "no gain worth having" if v[2] < 0.010 else "can't tell"


def edge(read, less):
    """Question 3. less: {adjustment: how much less bias C* leaves}."""
    good = [k for k, v in less.items() if v[1] > 0]
    if not read[1] > 0 or not good:  # an interval wholly below 0 is no edge either
        return "no edge", ""
    if read[0] >= 0.03 and len(good) == 2:
        return "EDGE HOLDS", ""
    return "edge in part", f"holds: reads more with the interval above 0{' and by at least .03' if read[0] >= 0.03 else ' but by less than .03'}; leaves less bias by the {' and the '.join(good)} adjustment"


def wider(v):
    return "WIDER" if v[0] >= 0.010 and v[1] > 0 else "narrower" if v[0] <= -0.010 and v[2] < 0 else "the same"


def result(o, adni):
    choice, C, A = setup(o)
    g = Q.groups()
    main = next(iter(g))
    line = lambda k, s, w: fair344.drawn(Q.reading(o, k, s) @ w)  # (1 + draws,): the middle of three copies
    get = lambda k, h, key: np.stack([np.load(o / "bias" / f"{k}_{r}_{h}.npz")[key] for r in range(3)])  # (3, 1 + resamples, 253)
    scans = ((Q.BOTH, ("side",)), ("one scan", ("T1", "FLAIR")))
    out = {"main": f"{Q.BOTH}; {main}", "C*": C, "A*": A, "R2": {}, "copies": {}, "bias": {}, "less bias": {}, "reading": {}}
    for s, hows in scans:
        for k in Q.ARMS:
            out["R2"][f"{k}; {s}"] = Q.ends(line(k, s, g[main]), 95.0)
            out["copies"][f"{k}; {s}"] = (Q.reading(o, k, s)[:, 0] @ g[main]).tolist()
        for key in ("price", "bias", "usual"):
            x = {k: fair344.drawn(np.mean([get(k, h, key) @ g[main] for h in hows], axis=0)) for k in Q.ARMS}
            out["bias"].update({f"{k}; {s}; {key}": Q.ends(v, 95.0) for k, v in x.items()})
            if key != "price":
                pairs = {"C* than A*": (C, A), "T than S": ("T", "S"), "T than AE": ("T", "AE")} | ({"T2 than T": ("T2", "T")} if C == "T2" else {}) | ({"AE2 than AE": ("AE2", "AE")} if A == "AE2" else {})
                out["less bias"].update({f"{n}; {s}; {key}": Q.ends(x[b] - x[a], 95.0) for n, (a, b) in pairs.items()})
        for n, w in g.items():
            x = {k: line(k, s, w) for k in Q.ARMS}
            q = {"T - S": x["T"] - x["S"], "T - AE": x["T"] - x["AE"], "3. C* - A*": x[C] - x[A], "4. W = (C* - A*) - (T - AE)": (x[C] - x[A]) - (x["T"] - x["AE"])}
            q |= {"1. T2 - T": x["T2"] - x["T"]} if C == "T2" else {}
            q |= {"2. AE2 - AE": x["AE2"] - x["AE"]} if A == "AE2" else {}
            out["reading"].update({f"{k}; {s}; {n}": Q.ends(v, 95.0) for k, v in q.items()})
    # gate G5: stage 404's saved numbers for T, S and AE again
    old, off = json.loads((adni / "stage404/result.json").read_text()), {}
    for k in ("T", "S", "AE"):
        for s, _ in scans:
            off[f"R2, {k}; {s}"] = max(abs(a - b) for a, b in zip(out["R2"][f"{k}; {s}"], old["R2"][f"{k}; {s}"]))
            for key in ("price", "bias", "usual"):
                off[f"bias, {k}; {s}; {key}"] = max(abs(a - b) for a, b in zip(out["bias"][f"{k}; {s}; {key}"], old["bias"][f"{k}; {s}; {key}"]))
    far = {p: max(v for k, v in off.items() if k.startswith(p)) for p in ("R2", "bias")}
    out["G5"] = {"largest distance": far, "passes": far["R2"] <= SAME_R2 and far["bias"] <= SAME_BIAS}
    (o / "gates.json").write_text(json.dumps(out["G5"], indent=1))
    if not out["G5"]["passes"]:
        raise SystemExit(f"G5 FAILS: stage 404's numbers do not come out again: {far}")
    r = lambda k: out["reading"][f"{k}; {out['main']}"]
    less = {HOW[k]: out["less bias"][f"C* than A*; {Q.BOTH}; {k}"] for k in HOW}
    word, holds = edge(r("3. C* - A*"), less)
    out["words"] = {"1": helps(r("1. T2 - T")) if C == "T2" else "no: not chosen in the tuning", "2": helps(r("2. AE2 - AE")) if A == "AE2" else "no: not chosen in the tuning", "3": word, "4": wider(r("4. W = (C* - A*) - (T - AE)"))}
    out["holds"] = holds
    out["runs"] = json.loads((o / "join.json").read_text())
    (o / "result.json").write_text(json.dumps(out, indent=1))
    print("RESULT", out["words"], flush=True)


def rule(o):
    d = json.loads((o / "result.json").read_text())
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    m, w, c = d["main"], d["words"], d["runs"]["choice"]
    r = lambda k: f(d["reading"][f"{k}; {m}"])
    both = m.split("; ")[0]
    lines = [f"G1 to G4 pass, or a job would have stopped; G5 (stage 404's T, S and AE again) passes: largest distance R2 {d['G5']['largest distance']['R2']:.1e}, bias {d['G5']['largest distance']['bias']:.1e}",
             f"CHOICES: contrastive {c['contrastive']}, autoencoder {c['autoencoder']}; set-up F: {d['runs']['F']}. C* = {d['C*']}, A* = {d['A*']}", f"MAIN NUMBER: R2, {m}; the middle of three copies"]
    lines += [f"1. Does a bigger batch help contrastive further? T2 - T{': ' + r('1. T2 - T') if d['C*'] == 'T2' else ''}: {w['1']}", f"2. Does a bigger batch help the autoencoder? AE2 - AE{': ' + r('2. AE2 - AE') if d['A*'] == 'AE2' else ''}: {w['2']}"]
    lines += [f"3. THE EDGE, tuned against tuned: {d['C*']} - {d['A*']}: reading {r('3. C* - A*')}; less bias left, gentler {f(d['less bias'][f'C* than A*; {both}; bias'])}, usual {f(d['less bias'][f'C* than A*; {both}; usual'])}: {w['3']}"]
    lines += [f"   {d['holds']}"] if d["holds"] else []
    if (d["C*"], d["A*"]) == ("T", "AE"):
        lines += ["   NO NEW SET-UP WAS CHOSEN: this repeats a comparison that was already seen in stage 404. The autoencoder's bigger batch was tried and lost in the tuning."]
    lines += [f"4. Is the lead wider than before this stage? W {r('4. W = (C* - A*) - (T - AE)')}: {w['4']}", "DESCRIBED ONLY"]
    lines += [f"  R2 of {k}: {v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]; copies {[round(x, 4) for x in d['copies'][k]]}" for k, v in d["R2"].items()]
    lines += [f"  bias left, {k}: {v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]" for k, v in d["bias"].items()] + [f"  less bias left, {k}: {f(v)}" for k, v in d["less bias"].items()]
    lines += [f"  {k}: {f(v)}" for k, v in d["reading"].items()]
    lines += [f"  {k}: {json.dumps(v)}" for k, v in d["runs"].items()]
    text = "\n".join(lines) + "\n"
    (o / "rule.txt").write_text(text)
    print(text + f"WORDS {w}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("join", "prepare", "arms", "bias", "result", "rule"))
    p.add_argument("o", type=Path)
    p.add_argument("adni", type=Path, nargs="?")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    if a.cmd == "rule":
        return rule(a.o)
    setup(a.o)
    if a.cmd in ("arms", "bias"):
        return {"arms": arms, "bias": bias}[a.cmd](a.o, a.jobs)
    {"join": join, "prepare": prepare, "result": result}[a.cmd](a.o, a.adni)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
