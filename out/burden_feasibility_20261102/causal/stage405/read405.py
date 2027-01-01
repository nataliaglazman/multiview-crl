"""Stage 405, the reading job (rules: causal/stage405/RULES.md, frozen before any code of this stage): does a finer last layer (12^3 x 8 in place of 6^3 x 64) let the 1 mm whole-brain contrastive network
read more, and does its lead over the autoencoder grow? Stage 384's reader (read384.py), its people, folds and measures. Nothing is trained here; group results only leave the cluster.

  python read405.py join O ADNI          gate G2, F's stopping point, and the four new codes (F and G at F's stop and at step 20,000) under fixed names
  python read405.py prepare O ADNI       stage 384's people, and every code's products between people
  python read405.py arms O --jobs J
  python read405.py bias O --jobs J      described
  python read405.py result O ADNI        gates.json and result.json; exit 1 if a gate fails
  python read405.py rule O               rule.txt
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import read384 as Q

SEED, END, EVERY, UNITS, START = 42, 20000, 2000, 512, 0.002
RUN = "adni_n4_192_codebatch_predict0_c512_20k_j3_{kind}_scanonly_s42"
F_RUN, G_RUN, R1_RUN, P1_RUN = (RUN.format(kind=k) for k in ("aeenc5fine", "aerecon5fine", "aeenc5", "aerecon5"))
SAVED = {"Rs": f"stage290/exports/{R1_RUN}_step16k.npz", "Re": f"stage276/exports/{R1_RUN}_step20k.npz",  # R1 at its stop (16,000: stage 290) and at the end
         "Ps": f"stage313/exports/{P1_RUN}_step16000.npz", "Pe": f"stage344/exports/{P1_RUN}_step20000.npz"}  # P1 at R1's stop ("trained as long") and at the end
NEW = ("Fs", "Fe", "Gs", "Ge")
Q.CODES = {"Rc0": Q.CODES["Rc0"], **SAVED, **{k: f"stage405/chosen/{k}.npz" for k in NEW}}
Q.ARMS = {"C32": [["Rc0"]], "F": [["Fs"]], "G": [["Gs"]], "R1": [["Rs"]], "P1": [["Ps"]], "Fe": [["Fe"]], "Ge": [["Ge"]], "R1e": [["Re"]], "P1e": [["Pe"]]}
SAME = (("C32", 0, "Rc", 0),)  # the reader checked on stage 384's saved reading of the 32-number region codes
LINE, KEEP = 0.02, 1e-4
STEPS = {"the contrastive model's stop, the autoencoder trained as long": ("F", "G", "R1", "P1"), "step 20,000": ("Fe", "Ge", "R1e", "P1e")}
ASK = {"1. the finer layer helps contrastive: F - R1": (1, 0, -1, 0), "2. THE EDGE, contrastive's lead grows: (F - G) - (R1 - P1)": (1, -1, -1, 1), "3. the finer layer helps the autoencoder: G - P1": (0, 1, 0, -1)}
BESIDE = {"the lead with the finer layer, F - G": (1, -1, 0, 0), "the lead today, R1 - P1": (0, 0, 1, -1)}
BIASED = ("F", "G", "R1", "P1")


def join(o, adni):
    if (o / "join.json").exists():
        print("JOINED before this start", flush=True)
        return
    ref = Q.code_file(adni / Q.CODES["Rc0"])[1]
    f, g, r1, p1 = (json.loads((d / "runs" / k / "report.json").read_text()) for d, k in ((o, F_RUN), (o, G_RUN), (adni, R1_RUN), (adni, P1_RUN)))
    steps = list(range(0, END + 1, EVERY))
    for name, r in (("F", f), ("G", g)):
        if [x["step"] for x in r["history"]] != steps or not all(np.isfinite(x["heldout"]["heldout_loss"]) for x in r["history"]):
            raise SystemExit(f"G2 FAILS: {name} has evaluations at {[x['step'] for x in r['history']]}, or a loss that is not finite")
    differ = lambda a, b, own: {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in own and str(a.get(k)) != str(b.get(k))}
    yes = lambda r, k: str(r["args"].get(k)) == "True"
    wrong = differ(f["args"], r1["args"], {"fine_last", "out", "one_scan_type_at_a_time"})
    if wrong or not yes(f, "fine_last") or yes(f, "one_scan_type_at_a_time") or yes(f, "recon_only") or str(f["args"].get("seed")) != str(SEED):
        raise SystemExit(f"G2 FAILS: F's settings differ from R1's in more than the new option: {wrong}")
    wrong = differ(g["args"], f["args"], {"recon_only", "recon_weight", "out", "one_scan_type_at_a_time"})
    start = [r["history"][0]["heldout"]["heldout_loss"] for r in (g, f)]
    if wrong or not yes(g, "recon_only") or not yes(g, "fine_last") or abs(start[0] - start[1]) > START:
        raise SystemExit(f"G2 FAILS: G differs from F in more than the loss ({wrong}), or does not start as the same network (held-out matching loss {start[0]:.4f} and {start[1]:.4f})")
    stop = min((x["heldout"]["heldout_loss"], x["step"]) for x in f["history"] if x["step"] > 0)[1]  # stage 267's rule
    (o / "chosen").mkdir(exist_ok=True)
    for k, run, step in (("Fs", F_RUN, stop), ("Fe", F_RUN, END), ("Gs", G_RUN, stop), ("Ge", G_RUN, END)):
        path = o / "exports" / f"{run}_step{step:05d}.npz"
        with np.load(path) as d:
            meta = json.loads(str(d["meta"]))
            if int(meta["step"]) != step or d["code_train"].shape[2] != UNITS:
                raise SystemExit(f"G2 FAILS: {path.name} is of step {meta['step']}, {d['code_train'].shape[2]} numbers")
        Q.code_file(path, ref)
        shutil.copyfile(path, o / "chosen" / f"{k}.npz")
    for k, path in SAVED.items():
        Q.code_file(adni / path, ref)
    at = lambda r, s: next(x for x in r["history"] if x["step"] == s)
    seen = lambda x: {"new people matched": x["heldout"]["top1"]["mean"], "training people matched": x["heldout"]["train_top1"]["mean"], "held-out loss": x["heldout"]["heldout_loss"],
                      "directions in use": x["heldout"]["effective_rank"]}
    r1_stop = min((x["heldout"]["heldout_loss"], x["step"]) for x in r1["history"] if x["step"] > 0)[1]
    own = lambda r: min((x["heldout_recon"], x["step"]) for x in r["history"] if x["step"] > 0)[1]
    info = {"F's stop": stop, "R1's stop": r1_stop, "contrastive at its stop": {"F": seen(at(f, stop)), "R1": seen(at(r1, r1_stop))}, "contrastive at step 20,000": {"F": seen(at(f, END)), "R1": seen(at(r1, END))},
            "contrastive before training": {"F": seen(at(f, 0)), "R1": seen(at(r1, 0))},
            "F's held-out loss by step": [round(x["heldout"]["heldout_loss"], 4) for x in f["history"]], "R1's held-out loss by step": [round(x["heldout"]["heldout_loss"], 4) for x in r1["history"]],
            "autoencoder, held-out rebuilding error at step 0 and at the end": {"G": [at(g, 0)["heldout_recon"], at(g, END)["heldout_recon"]], "P1": [at(p1, 0)["heldout_recon"], at(p1, END)["heldout_recon"]]},
            "autoencoder's own best step": {"G": own(g), "P1": own(p1)}}
    if r1_stop != 16000:
        raise SystemExit(f"G2 FAILS: R1's stop is {r1_stop}, not the 16,000 of its saved code")
    (o / "join.json").write_text(json.dumps(info, indent=1))
    print("JOINED; F stops at", stop, flush=True)


def prepare(o, adni):
    (o / "local").mkdir(exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    for b in Q.CODES:
        Q.gram(o, adni, b)
    print("PREPARED", flush=True)


def part(o, *t):
    import read405  # a worker starts with stage 384's own arms: loading this file gives it this stage's

    read405.Q.arm_part(o, "all", *t)


def bias_of(o, *t):
    import read405

    read405.Q.bias_part(o, *t)


def arms(o, jobs):
    from joblib import Parallel, delayed

    (o / "parts").mkdir(exist_ok=True)
    todo = [(k, 0, h) for k in Q.ARMS for h in Q.HOWS]
    Parallel(n_jobs=jobs)(delayed(part)(o, *t) for t in todo)
    print("ARMS", len(todo), flush=True)


def bias(o, jobs):
    from joblib import Parallel, delayed

    (o / "bias").mkdir(exist_ok=True)
    todo = [(k, 0, h) for h in ("side", "T1", "FLAIR") for k in BIASED]
    Parallel(n_jobs=jobs)(delayed(bias_of)(o, *t) for t in todo)
    print("BIAS", len(todo), flush=True)


def word(v):
    return "yes" if v[0] >= LINE and v[1] > 0 else "no change worth having" if v[2] < LINE else "can't tell"


def result(o, adni):
    g = Q.groups()
    main, first = next(iter(g)), next(iter(STEPS))
    far = max(float(np.abs(np.load(Q.file_of(o, "all", k, r, h)) - np.load(Q.file_of(adni / "stage384", "all", k2, r2, h))).max()) for k, r, k2, r2 in SAME for h in Q.HOWS)
    gates = {"G3: the reader gives stage 384's reading of the 32-number region codes again": {"largest distance": far, "passes": far <= KEEP}}
    line = lambda k, s, w: Q.reading(o, k, s)[0] @ w  # (1 + resamples,)
    mix = lambda names, c, s, w: sum(x * line(k, s, w) for k, x in zip(names, c) if x)
    out = {"main": f"{Q.BOTH}; {main}", "main step": first, "asked": {}, "words": {}, "beside": {}, "R2": {}}
    for step, names in STEPS.items():
        for s in (Q.BOTH, "one scan"):
            for n, w in g.items():
                for table, key in ((ASK, "asked"), (BESIDE, "beside")):
                    for q, c in table.items():
                        out[key][f"{q}; {step}; {s}; {n}"] = Q.ends(mix(names, c, s, w), 95.0)
            for k in names:
                out["R2"][f"{k}; {s}"] = Q.ends(line(k, s, g[main]), 95.0)
    for q in ASK:
        each = {step: word(out["asked"][f"{q}; {step}; {out['main']}"]) for step in STEPS}
        out["words"][q] = {"by step": each, "word": each[first] if len(set(each.values())) == 1 else "the steps disagree: no claim"}
    if all((o / "bias" / f"{k}_0_{h}.npz").exists() for k in BIASED for h in Q.HOWS):
        get = lambda k, h, key: np.load(o / "bias" / f"{k}_0_{h}.npz")[key]
        out["bias"] = {}
        for s, hows in ((Q.BOTH, ("side",)), ("one scan", ("T1", "FLAIR"))):
            for key in ("price", "bias", "usual"):
                x = {k: np.mean([get(k, h, key) @ g[main] for h in hows], axis=0) for k in BIASED}
                for k in BIASED:
                    out["bias"][f"{k}; {s}; {key}"] = Q.ends(x[k], 95.0)
                if key != "price":
                    for name, a, b in (("less left with the finer layer, contrastive", "R1", "F"), ("less left with the finer layer, autoencoder", "P1", "G"), ("contrastive leaves less than the autoencoder, finer layer", "G", "F")):
                        out["bias"][f"{name}; {s}; {key}"] = Q.ends(x[a] - x[b], 95.0)
    out["curves"] = json.loads((o / "join.json").read_text())
    (o / "gates.json").write_text(json.dumps(gates, indent=1))
    (o / "result.json").write_text(json.dumps(out, indent=1))
    ok = all(v["passes"] for v in gates.values())
    print("RESULT", "gates pass" if ok else "A GATE FAILS", gates, flush=True)
    return ok


def rule(o):
    d, gates = (json.loads((o / f"{f}.json").read_text()) for f in ("result", "gates"))
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = ["G2 (both runs whole; F's settings are R1's but for the new option, G's are F's but for the loss; G starts as F does): passes, or the join would have stopped the job"]
    lines += [f"{k}: {'passes' if v['passes'] else 'FAILS'} ({v['largest distance']:.1e})" for k, v in gates.items()]
    if not all(v["passes"] for v in gates.values()):
        lines.append("A GATE FAILS: NOTHING IS COMPARED")
    else:
        m = d["main"]
        lines.append(f"MAIN NUMBER: R2, {m}; line {LINE}; one copy each; main step: {d['main step']}")
        for q, w in d["words"].items():
            lines.append(f"  {q}: {w['word'].upper()}")
            lines += [f"      {step}: {f(d['asked'][f'{q}; {step}; {m}'])}: {x}" for step, x in w["by step"].items()]
        lines += ["DESCRIBED ONLY"] + [f"  {k}: {f(v)}" for k, v in d["beside"].items() if k.endswith(m)] + [f"  R2 of {k}: {v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]" for k, v in d["R2"].items()]
        lines += [f"  {k}: {f(v)}" for k, v in {**d["asked"], **d["beside"]}.items() if not k.endswith(m)]
        lines += [f"  bias, {k}: {f(v)}" for k, v in d.get("bias", {}).items()] + [f"  {k}: {json.dumps(v)}" for k, v in d["curves"].items()]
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
    good = {"join": join, "prepare": prepare, "result": result}[a.cmd](a.o, a.adni)
    return 1 if good is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
