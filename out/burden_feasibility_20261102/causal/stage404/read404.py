"""Stage 404, the reading job (rules: causal/stage404/RULES.md, frozen before any code of this stage): does the tuned contrastive model T read more than today's S, and how far is each from the tuned
autoencoder? Stage 384's reader (read384.py), its people, folds and measures; three copies each, the middle copy with people and copies drawn again (stage 344's drawn). Nothing is trained here; group
results only leave the cluster. Run only if the chosen set-up is not A.

  python read404.py join O ADNI          gate G2's last part and the people of every code
  python read404.py prepare O ADNI       stage 384's people, and every code's products between people
  python read404.py arms O --jobs J
  python read404.py bias O --jobs J      described
  python read404.py result O ADNI        result.json
  python read404.py rule O               rule.txt
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import fair344
import read384 as Q

SEEDS = (42, 1, 2)
SAVED = {f"S{i}": f"stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{s}_step20000.npz" for i, s in enumerate(SEEDS)} | {f"AE{i}": f"stage353/exports/final_s{s}_40000.npz" for i, s in enumerate(SEEDS)}
NEW = {f"T{i}": f"stage404/exports/final_s{s}_20000.npz" for i, s in enumerate(SEEDS)}
Q.CODES = {"Rc0": Q.CODES["Rc0"]} | SAVED | NEW
Q.ARMS = {k: [[f"{k}{i}"] for i in range(3)] for k in ("T", "S", "AE")}
LINE = 0.02
ASK = {"1. tuning helps contrastive: T - S": {"T": 1, "S": -1}}
BESIDE = {"2. the lead over the tuned autoencoder, T - AE": {"T": 1, "AE": -1}, "2. the lead over the tuned autoencoder, S - AE": {"S": 1, "AE": -1}}


def join(o, adni):
    import score305 as S

    choice = (o / "CHOICE").read_text().strip()
    if choice not in ("B", "C", "D"):
        raise SystemExit(f"the chosen set-up is {choice}: no final model to read")
    ids, info = S.export_of(adni / Q.CODES["Rc0"])[1], {"choice": choice, "final runs": {}}
    for i, s in enumerate(SEEDS):
        curve = json.loads((o / f"curves/final_s{s}.json").read_text())
        if (curve["arm"], curve["seed"], curve["round"]) != (choice, s, "final") or [r["step"] for r in curve["curve"]] != list(range(0, 20001, 2000)):
            raise SystemExit(f"G2 FAILS: the final run of seed {s} is not a whole run of set-up {choice}")
        info["final runs"][str(s)] = {"start": curve["start"], "training": curve["training"], "at step 20,000": curve["curve"][-1]}
    for k, path in Q.CODES.items():
        code, who, meta = S.export_of(adni / path)
        if not all(np.array_equal(np.asarray(who[p]).astype(str), np.asarray(ids[p]).astype(str)) for p in ids) or (k != "Rc0" and code["train"].shape[2] != 512):
            raise SystemExit(f"{k} has other people than stage 384's, or not 512 numbers")
        if k in NEW and int(meta["step"]) != 20000:
            raise SystemExit(f"the code {k} is not of step 20,000")
    info["tuning"] = {k: v for k, v in json.loads((o / "choice.json").read_text()).items() if k in ("people", "scans", "score", "choice", "new people matched before training")}
    (o / "join.json").write_text(json.dumps(info, indent=1))
    print("JOINED set-up", choice, flush=True)


def prepare(o, adni):
    (o / "local").mkdir(exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    for b in Q.CODES:
        if b != "Rc0":
            Q.gram(o, adni, b)
    print("PREPARED", flush=True)


def part(o, *t):
    import read404  # a worker starts with stage 384's own arms: loading this file gives it this stage's

    read404.Q.arm_part(o, "all", *t)


def bias_of(o, *t):
    import read404

    read404.Q.bias_part(o, *t)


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


def word(v):
    return "TUNING HELPS" if v[0] >= LINE and v[1] > 0 else "no gain worth having" if v[2] < LINE else "can't tell"


def result(o, adni):
    g = Q.groups()
    main = next(iter(g))
    line = lambda k, s, w: fair344.drawn(Q.reading(o, k, s) @ w)  # (1 + draws,): the middle of three copies
    mix = lambda spec, s, w: sum(c * line(k, s, w) for k, c in spec.items())
    out = {"main": f"{Q.BOTH}; {main}", "asked": {}, "words": {}, "beside": {}, "R2": {}, "copies": {}}
    for s in (Q.BOTH, "one scan"):
        for n, w in g.items():
            for q, spec in ASK.items():
                out["asked"][f"{q}; {s}; {n}"] = Q.ends(mix(spec, s, w), 95.0)
            for q, spec in BESIDE.items():
                out["beside"][f"{q}; {s}; {n}"] = Q.ends(mix(spec, s, w), 95.0)
        for k in Q.ARMS:
            out["R2"][f"{k}; {s}"] = Q.ends(line(k, s, g[main]), 95.0)
            out["copies"][f"{k}; {s}"] = (Q.reading(o, k, s)[:, 0] @ g[main]).tolist()
    for q in ASK:
        out["words"][q] = word(out["asked"][f"{q}; {out['main']}"])
    if all((o / "bias" / f"{k}_{r}_{h}.npz").exists() for k in Q.ARMS for r in range(3) for h in Q.HOWS):
        get = lambda k, h, key: np.stack([np.load(o / "bias" / f"{k}_{r}_{h}.npz")[key] for r in range(3)])  # (3, 1 + resamples, 253)
        out["bias"] = {}
        for s, hows in ((Q.BOTH, ("side",)), ("one scan", ("T1", "FLAIR"))):
            for key in ("price", "bias", "usual"):
                x = {k: fair344.drawn(np.mean([get(k, h, key) @ g[main] for h in hows], axis=0)) for k in Q.ARMS}
                for k in Q.ARMS:
                    out["bias"][f"{k}; {s}; {key}"] = Q.ends(x[k], 95.0)
                if key != "price":
                    out["bias"][f"T leaves less than S; {s}; {key}"] = Q.ends(x["S"] - x["T"], 95.0)
                    out["bias"][f"T leaves less than AE; {s}; {key}"] = Q.ends(x["AE"] - x["T"], 95.0)
    out["runs"] = json.loads((o / "join.json").read_text())
    (o / "result.json").write_text(json.dumps(out, indent=1))
    print("RESULT", out["words"], flush=True)


def rule(o):
    d = json.loads((o / "result.json").read_text())
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    m = d["main"]
    lines = [f"G1 to G3 pass, or the jobs before this one would have stopped; chosen set-up: {d['runs']['choice']}", f"MAIN NUMBER: R2, {m}; line {LINE}; the middle of three copies"]
    lines += [f"  {q}: {f(d['asked'][f'{q}; {m}'])}: {w.upper()}" for q, w in d["words"].items()]
    lines += ["GIVEN WITH ITS INTERVAL, NO WORD"] + [f"  {k}: {f(v)}" for k, v in d["beside"].items() if k.endswith(m) or k.endswith(f"one scan; {m.split('; ')[1]}")]
    lines += ["DESCRIBED ONLY"] + [f"  R2 of {k}: {v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]; copies {[round(c, 4) for c in d['copies'][k]]}" for k, v in d["R2"].items()]
    lines += [f"  {k}: {f(v)}" for k, v in {**d["asked"], **d["beside"]}.items() if not k.endswith(m)]
    lines += [f"  bias, {k}: {f(v)}" for k, v in d.get("bias", {}).items()] + [f"  {k}: {json.dumps(v)}" for k, v in d["runs"].items()]
    text = "\n".join(lines) + "\n"
    (o / "rule.txt").write_text(text)
    print(text, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("join", "prepare", "arms", "bias", "result", "rule"))
    p.add_argument("o", type=Path)
    p.add_argument("adni", type=Path, nargs="?")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    if a.cmd in ("arms", "bias"):
        return {"arms": arms, "bias": bias}[a.cmd](a.o, a.jobs)
    if a.cmd == "rule":
        return rule(a.o)
    {"join": join, "prepare": prepare, "result": result}[a.cmd](a.o, a.adni)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
