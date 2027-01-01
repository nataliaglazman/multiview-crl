"""Stage 403, the reading job (rules: causal/stage403/RULES.md, frozen before any code of this stage): do region codes of 64 numbers read more than codes of 32, and does contrastive's lead over the
autoencoder grow? Stage 384's reader (read384.py), its people, folds and measures. Nothing is trained here; group results only leave the cluster.

  python read403.py join O ADNI          gate G1, then the 16 regions' codes side by side: C64 at each region's own stop, A64 at its partner's stop
  python read403.py prepare O ADNI       stage 384's people, and every code's products between people
  python read403.py arms O --jobs J
  python read403.py bias O --jobs J      described
  python read403.py result O ADNI        gates.json and result.json; exit 1 if a gate fails
  python read403.py rule O               rule.txt
"""
import argparse
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np

import read384 as Q

SEED, UNITS, END, EVERY = 42, 64, 20000, 2000
RUN = "adni_n4_192_F16_{g}_codebatch_predict0_c64_20k_j3_{kind}_scanonly_s42"
OLD = "adni_n4_192_F16_{g}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42"  # stage 330's run of the region
Q.CODES = {k: Q.CODES[k] for k in ("Rc0", "Rc1", "Ra")} | {"C64": "stage403/joined/C64_s42.npz", "A64": "stage403/joined/A64_s42.npz"}
Q.ARMS = {"C32": [["Rc0"]], "A32": [["Ra"]], "C64": [["C64"]], "A64": [["A64"]], "C32+C32": [["Rc0", "Rc1"]]}
SAME = (("C32", 0, "Rc", 0), ("A32", 0, "Ra", 0), ("C32+C32", 0, "Rc+Rc", 0))  # this stage's parts and stage 384's
LINE, KEEP = 0.010, 1e-4
ASK = {"1. THE EDGE, contrastive's lead grows: (C64 - A64) - (C32 - A32)": {"C64": 1, "A64": -1, "C32": -1, "A32": 1},
       "2. wider helps contrastive: C64 - C32": {"C64": 1, "C32": -1},
       "3. wider helps the autoencoder: A64 - A32": {"A64": 1, "A32": -1}}
BESIDE = {"the lead at 64, C64 - A64": {"C64": 1, "A64": -1}, "the lead at 32, C32 - A32": {"C32": 1, "A32": -1},
          "one wide network against two narrow ones, C64 - (C32 + C32)": {"C64": 1, "C32+C32": -1}}
BIASED = ("C64", "A64", "C32", "A32")


def join(o, adni):
    import score305 as S

    if (o / "join.json").exists():
        print("JOINED before this start", flush=True)
        return
    spec = importlib.util.spec_from_file_location("curve352", Path(__file__).resolve().parent.parent / "stage352/curve352.py")
    partner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(partner)
    ids, parts, rows = S.export_of(adni / Q.CODES["Rc0"])[1], {"C64": [], "A64": []}, []
    for g in Q.REGIONS:
        new, ae = (o / "runs" / RUN.format(g=g, kind=k) for k in ("aeenc", "aerecon"))
        mine = o / f"curves/F16_{g}_s{SEED}.json"
        curve, old = json.loads(mine.read_text()), json.loads((adni / f"stage330/curves/F16_{g}_s{SEED}.json").read_text())
        a, b = (json.loads((f / "report.json").read_text())["args"] for f in (new, adni / "runs" / OLD.format(g=g)))
        wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in ("content_units", "out") and str(a.get(k)) != str(b.get(k))}
        if wrong or str(a.get("content_units")).removesuffix(".0") != str(UNITS) or (curve["arm"], curve["region"], curve["seed"]) != ("F16", g, SEED) or len(curve["curve"]) != END // EVERY + 1:
            raise SystemExit(f"G1 FAILS, {g}: the contrastive run differs from stage 330's in more than the width: {wrong}, {a.get('content_units')} units, {len(curve['curve'])} evaluations")
        try:  # stage 352's check: the autoencoder is its partner but for the loss, and starts as the same network
            partner.main(str(ae / "report.json"), str(o / "logs" / f"{ae.name}.log"), str(new / "report.json"), str(mine), g, str(SEED), str(END), str(EVERY), str(o / f"curves/A64_{g}_s{SEED}.json"))
        except SystemExit as e:
            raise SystemExit(f"G1 FAILS, {g}: {e}")
        stop, theirs = curve["stop"], json.loads((o / f"curves/A64_{g}_s{SEED}.json").read_text())
        for kind, run in (("C64", new.name), ("A64", ae.name)):
            code, who, meta = S.export_of(o / f"exports/{run}_step{stop:05d}.npz")
            if int(meta["step"]) != stop or code["train"].shape[2] != UNITS or f"_F16_{g}_" not in str(meta.get("run", run)):
                raise SystemExit(f"G1 FAILS, {g}: the export of {kind} is of step {meta['step']}, {code['train'].shape[2]} units")
            parts[kind].append((f"{kind} {g}", code, who))
        at = lambda c: next(r for r in c["curve"] if r["step"] == c["stop"])
        rows.append({"region": g, "stop": stop, "stop at 32": old["stop"], "64": at(curve), "32": at(old), "training loss, contrastive": curve["training_loss"], "autoencoder": theirs})
    (o / "joined").mkdir(exist_ok=True)
    for kind, p in parts.items():
        S.save(o / "joined", f"{kind}_s{SEED}", S.side_by_side(p, ids), ids, {"stops": [r["stop"] for r in rows], "units": UNITS})
    mean = lambda w, k: float(np.mean([r[w][k] for r in rows]))
    rank = lambda r: float(np.mean(list(r["effective_rank"].values())))  # the mean over the two scan types
    ae = [r["autoencoder"] for r in rows]
    info = {"stops, 64": [r["stop"] for r in rows], "stops, 32": [r["stop at 32"] for r in rows],
            "contrastive at its stop, mean over the 16 regions": {w: {"new people matched": mean(w, "top1"), "training people matched": mean(w, "train_top1"), "held-out loss": mean(w, "heldout_loss"),
                                                                    "directions in use": float(np.mean([rank(r[w]) for r in rows]))} for w in ("64", "32")},
            "contrastive, by region": {w: {"new people matched": [round(r[w]["top1"], 3) for r in rows], "held-out loss": [round(r[w]["heldout_loss"], 3) for r in rows],
                                           "directions in use": [round(rank(r[w]), 1) for r in rows]} for w in ("64", "32")},
            "contrastive training loss at step 50 and at the end, mean": [float(np.mean([r["training loss, contrastive"][k] or np.nan for r in rows])) for k in ("first", "last")],
            "contrastive runs whose training loss did not halve": sum(not (r["training loss, contrastive"]["last"] or np.inf) <= (r["training loss, contrastive"]["first"] or 0) / 2 for r in rows),
            "autoencoder, held-out rebuilding error at step 0 and at the end, mean": [float(np.mean([x["curve"][k] for x in ae])) for k in ("0", str(END))],
            "autoencoder, regions still improving at the end": sum(x["own"] == END for x in ae),
            "autoencoder training error at step 50 and at the end, mean": [float(np.mean([x["training"][k] for x in ae])) for k in ("first", "last")]}
    (o / "join.json").write_text(json.dumps(info, indent=1))
    print("JOINED C64 and A64, stops", info["stops, 64"], flush=True)


def prepare(o, adni):
    (o / "local").mkdir(exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    for b in Q.CODES:
        Q.gram(o, adni, b)
    print("PREPARED", flush=True)


def part(o, *t):
    import read403  # a worker starts with stage 384's own arms: loading this file gives it this stage's

    read403.Q.arm_part(o, "all", *t)


def bias_of(o, *t):
    import read403

    read403.Q.bias_part(o, *t)


def arms(o, jobs):
    from joblib import Parallel, delayed

    (o / "parts").mkdir(exist_ok=True)
    todo = [(k, r, h) for k in Q.ARMS for r in range(len(Q.ARMS[k])) for h in Q.HOWS]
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
    main = next(iter(g))
    far = max(float(np.abs(np.load(Q.file_of(o, "all", k, r, h)) - np.load(Q.file_of(adni / "stage384", "all", k2, r2, h))).max()) for k, r, k2, r2 in SAME for h in Q.HOWS)
    gates = {"G2: stage 384's readings of C32, A32 and C32 + its second copy again": {"largest distance": far, "passes": far <= KEEP}}
    line = lambda k, s, w: Q.reading(o, k, s)[0] @ w  # (1 + resamples,)
    mix = lambda spec, s, w: sum(c * line(k, s, w) for k, c in spec.items())
    out = {"main": f"{Q.BOTH}; {main}", "asked": {}, "words": {}, "beside": {}, "R2": {}}
    for s in (Q.BOTH, "one scan"):
        for n, w in g.items():
            for q, spec in ASK.items():
                out["asked"][f"{q}; {s}; {n}"] = Q.ends(mix(spec, s, w), 95.0)
            for q, spec in BESIDE.items():
                out["beside"][f"{q}; {s}; {n}"] = Q.ends(mix(spec, s, w), 95.0)
        for k in Q.ARMS:
            out["R2"][f"{k}; {s}"] = Q.ends(line(k, s, g[main]), 95.0)
    for q in ASK:
        out["words"][q] = word(out["asked"][f"{q}; {out['main']}"])
    if all((o / "bias" / f"{k}_0_{h}.npz").exists() for k in BIASED for h in Q.HOWS):
        get = lambda k, h, key: np.load(o / "bias" / f"{k}_0_{h}.npz")[key]
        out["bias"] = {}
        for s, hows in ((Q.BOTH, ("side",)), ("one scan", ("T1", "FLAIR"))):
            for key in ("price", "bias", "usual"):
                x = {k: np.mean([get(k, h, key) @ g[main] for h in hows], axis=0) for k in BIASED}
                for k in BIASED:
                    out["bias"][f"{k}; {s}; {key}"] = Q.ends(x[k], 95.0)
                if key != "price":
                    for name, a, b in (("less left at 64 than at 32, contrastive", "C32", "C64"), ("less left at 64 than at 32, autoencoder", "A32", "A64"), ("contrastive leaves less than the autoencoder, at 64", "A64", "C64"),
                                       ("contrastive leaves less than the autoencoder, at 32", "A32", "C32")):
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
    lines = ["G1 (the runs are whole; settings as stage 330's but for the width; each autoencoder is its partner but for the loss): passes, or the join would have stopped the job"]
    lines += [f"{k}: {'passes' if v['passes'] else 'FAILS'} ({v['largest distance']:.1e})" for k, v in gates.items()]
    if not all(v["passes"] for v in gates.values()):
        lines.append("A GATE FAILS: NOTHING IS COMPARED")
    else:
        m = d["main"]
        lines += [f"MAIN NUMBER: R2, {m}; line {LINE}; one copy each"] + [f"  {q}: {f(d['asked'][f'{q}; {m}'])}: {w.upper()}" for q, w in d["words"].items()]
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
