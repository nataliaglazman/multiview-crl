"""Stage 430, the job without a graphics card (rules: causal/stage430/NOTES.md). Nothing is trained.

  python read430.py arms O --adni A --jobs J       # gates R1, R2; the readings
  python read430.py result O --adni A              # draws.npz, result.json, rule.txt: the answers
  python read430.py bias O --adni A --jobs J       # described: bias left
  python read430.py biasresult O --adni A          # gate B1; bias_draws.npz, bias.json, bias.txt, plot.json

Reader, folds, people, measures and resamples are stage 406's; one code is read by stage 420's program (read420.py, imported), as in stage 428. 2 mm, 512 numbers, step 20,000.
Names: {arm}x{seed}; one: one match (stage 333), auto: plain autoencoder (344), autosmall: autoencoder with small matches (420), b256: stage 415; b64, b1024, cell, avg: this stage. Files with one row a person stay in O on the cluster.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import read384 as Q
import read406 as X
import read415 as P
import read420 as B

SEEDS, HOWS, MAIN = P.SEEDS, P.HOWS, P.MAIN
WORDS = {"one": "one match", "b64": "64 boxes", "b256": "256 boxes (stage 415)", "b1024": "1,024 boxes", "cell": "every 8 mm cell", "avg": "256 boxes, what all share taken out", "auto": "autoencoder", "autosmall": "autoencoder with own-scan small matches (stage 420)"}
RUN = "stage430/exports/adni_n4_96_codebatch_predict0_small{}w4_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
SETTING = {"b64": "64", "b1024": "1024", "cell": "cell", "avg": "avg"}
THERE = {"b256": "m", "one": "s", "auto": "q"}  # stage 415's letters
OLD = {f"{k}x{s}": P.FILES[f"{o}e{s}"] for k, o in THERE.items() for s in SEEDS} | {f"autosmallx{s}": B.NEW[f"b{s}"] for s in SEEDS}
READ = {f"{k}x{s}": f"stage415/parts/{o}e{s}.npz" for k, o in THERE.items() for s in SEEDS} | {f"autosmallx{s}": f"stage420/parts/b{s}.npz" for s in SEEDS}  # where the older readings stand
NEW = {f"{k}x{s}": RUN.format(name, s) for k, name in SETTING.items() for s in SEEDS}
ARMS = list(WORDS)
MAPPED = {f"{k}x{s}": (("stage420", f"both_m{s}") if k == "b256" else ("stage415", f"{o}e{s}")) for k, o in THERE.items() for s in SEEDS} | {f"autosmallx{s}": ("stage420", f"b{s}") for s in SEEDS}  # where the bias of the older codes stands
LINE, KEEP = .015, 1e-4
f3, over, put = B.f3, B.over, B.put


def arms(a):
    O, A = a.o, a.adni
    B.codes(O, A, {**OLD, **NEW})  # gate R1
    B.go(a, [(B.read, O, [n], HOWS, True) for n in OLD])
    far = max(float(np.abs(np.load(O / f"parts/{n}.npz")[h] - np.load(A / READ[n])[h]).max()) for n in OLD for h in HOWS)
    (O / "gate.json").write_text(json.dumps({"R2, largest distance to stages 415 and 420 of a measure in a resample": far, "passes": far <= KEEP}))
    if not far <= KEEP:
        raise SystemExit(f"R2 FAILS: the readings of stages 415 and 420 do not come out again: {far:.1e}")
    B.go(a, [(B.read, O, [n], HOWS, True) for n in NEW])
    print(f"ARMS {len(OLD) + len(NEW)}, gate R2 {far:.1e}", flush=True)


def word_lead(v, pairs, yes, no):
    """Rules 1 and 3."""
    if v[0] >= LINE and v[1] > 0 and min(pairs) > 0:
        return yes
    return no if v[2] < LINE else "CAN'T TELL"


def word_steps(one, two):
    """Rule 2: both steps up."""
    if one[1] > 0 and two[1] > 0:
        return "THE FINER THE QUESTION, THE MORE THE CODE KEEPS"
    return "NOT SO: A STEP GOES DOWN" if one[2] < 0 or two[2] < 0 else "CAN'T TELL"


def learned(O, A):
    """From the training's own evaluations: right picks among 32 people in a small match, and right partners on the usual match, at step 20,000; means of three copies and each copy."""
    out = {}
    for k in ARMS:
        if k == "auto":
            continue
        rows = []
        for s in SEEDS:
            d = json.loads((O / f"curves/{SETTING[k]}_s{s}.json" if k in SETTING else A / (f"stage420/curves/auto_s{s}.json" if k == "autosmall" else f"stage415/curves/s{s}.json")).read_text())
            r = (d["partner"] if k == "one" else d["curve"])[-1]
            if r["step"] != 20000:
                raise SystemExit(f"R3 FAILS: {k}, seed {s}: the last evaluation is of step {r['step']}")
            rows.append({"right partner, usual match, validation people": r["matched"]} | ({} if k == "one" else {f"right in a small match, {n} people": r["small"][n]["right"] for n in ("training", "validation")}))
        out[k] = {n: [float(np.mean([r[n] for r in rows])), *(r[n] for r in rows)] for n in rows[0]}
    return out


def result(a):
    O, (names, w) = a.o, P.groups_of()
    if not json.loads((O / "gate.json").read_text())["passes"]:
        raise SystemExit("R2 FAILS")
    at = names.index(MAIN)
    arrays = {f"{k}_{how}": B.table(O, [f"{k}x{s}" for s in SEEDS], w, how) for k in ARMS for how in HOWS}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("R3 FAILS")
    many = lambda x: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    pairs = [("b1024", "b256"), ("b64", "one"), ("b256", "b64"), ("avg", "b256"), ("cell", "b256"), ("cell", "b1024")] + [(k, b) for b in ("one", "auto", "autosmall") for k in ("b256", "b1024", "cell", "avg")] + [("b64", "auto")]
    out = {"gate": json.loads((O / "gate.json").read_text()), "gaps": {f"{x} minus {y}": many(arrays[f"{x}_side"] - arrays[f"{y}_side"]) for x, y in pairs}}
    g = out["gaps"]
    out["answers"] = {
        "1": word_lead(g["b1024 minus b256"][MAIN], g["b1024 minus b256"]["pairs"], "SMALLER BOXES HELP", "THEY DON'T"),
        "2": word_steps(g["b64 minus one"][MAIN], g["b256 minus b64"][MAIN]),
        "3": word_lead(g["avg minus b256"][MAIN], g["avg minus b256"]["pairs"], "TAKING OUT WHAT ALL BOXES SHARE HELPS", "IT DOESN'T"),
    }
    out["arms"] = {k: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()} for k, x in arrays.items()}
    out["learned"] = learned(O, a.adni)
    say = lambda k: f"{k} {f3(g[k][MAIN])}, pairs " + " ".join(f"{x:+.4f}" for x in g[k]["pairs"])
    lines = [f"RULE 1: {out['answers']['1']}; {say('b1024 minus b256')}", f"RULE 2: {out['answers']['2']}; {say('b64 minus one')}; {say('b256 minus b64')}", f"RULE 3: {out['answers']['3']}; {say('avg minus b256')}"]
    lines += ["", "ARMS (" + "; ".join(f"{k}: {v}" for k, v in WORDS.items()) + "): " + "; ".join(names)]
    lines += [f"  {k:12s} " + " ".join(f"{v[n][0]:.3f}" for n in names) + "  copies " + " ".join(f"{x:.3f}" for x in v["copies"]) for k, v in out["arms"].items()]
    lines += ["", "GAPS"] + [f"  {k}: " + "; ".join(f"{n} {f3(v[n])}" for n in names) + "; pairs " + " ".join(f"{x:+.4f}" for x in v["pairs"]) for k, v in g.items()]
    lines += ["", "LEARNED (chance 1 in 32; mean, copies)"] + [f"  {k:9s} " + "; ".join(f"{n} " + " ".join(f"{x:.3f}" for x in v) for n, v in d.items()) for k, d in out["learned"].items()]
    np.savez(O / "draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT " + "; ".join(out["answers"].values()), flush=True)


def bias(a):
    (a.o / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    B.go(a, [(X.bias_one, a.o, n) for n in (*OLD, *NEW)])
    print("BIAS", len(OLD) + len(NEW), flush=True)


OUT = ('ST147SV', 'ST149SV', 'ST148SV', 'ST154SV', 'ST28SA', 'ST152SV', 'ST153SV', 'ST155SV')


def halved(raw, arm):
    """Stage 395's count: of 245 measures (the eight of OUT are not in its list), those whose bias left (gentler) is at most half of that with nothing adjusted."""
    import all371 as M

    keep = np.array([i for i, n in enumerate(M.NAMES) if n not in OUT])
    if len(keep) != 245:
        raise SystemExit(f"{len(keep)} measures are counted, not 245")
    x, p = [raw[f"{arm}x{s}"]["bias"][0][keep] for s in SEEDS], raw[f"{arm}x{SEEDS[0]}"]["price"][0][keep]
    return {"middle of the copies": int((np.median(x, 0) <= p / 2).sum()), "each copy": [int((y <= p / 2).sum()) for y in x]}


def biasresult(a):
    O, g = a.o, Q.groups()
    names, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {n: np.load(O / f"bias_run/bias/{n}_0_side.npz") for n in (*OLD, *NEW)}
    for n in raw:
        B.two_scans(O, raw[n], n)  # the bias is from both scans
    first = raw[f"onex{SEEDS[0]}"]
    far = max(float(np.abs(raw[n][k] - np.load(a.adni / f"{st}/bias_run/bias/{b}_0_side.npz")[k]).max()) for n, (st, b) in MAPPED.items() for k in ("bias", "usual"))
    if not far <= Q.KEEP_BIAS or max(np.abs(x["price"] - first["price"]).max() for x in raw.values()) > 1e-9:
        raise SystemExit(f"B1 FAILS: the bias of the older codes does not come out again ({far:.1e}), or the studies differ")
    arrays = {f"{k}_{key}": np.stack([raw[f"{k}x{s}"][key] @ w for s in SEEDS]) for k in ARMS for key in ("bias", "usual")}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("B2 FAILS: not finite")
    np.savez(O / "bias_draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    at = names.index(MAIN)
    many = lambda x: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    out = {"gate B1, largest distance to stages 415 and 420": far, "nothing adjusted": float(first["price"][0] @ w[:, at]), "less bias": {}, "arms": {k: many(x) for k, x in arrays.items()}, "halved, of 245": {k: halved(raw, k) for k in ARMS}}
    lines = [f"nothing adjusted {out['nothing adjusted']:.3f}; gate B1 {far:.1e}; above 0: the first leaves less"]
    for key, label in (("bias", "gentler adjustment"), ("usual", "usual adjustment")):
        pairs = [("b1024", "b256"), ("b64", "one"), ("b256", "b64"), ("avg", "b256"), ("cell", "b256")] + [(k, b) for b in ("one", "auto", "autosmall") for k in ("b256", "b1024", "cell", "avg")] + [("b64", "auto")]
        for one, two in pairs:
            v = out["less bias"][f"{label}; {one} against {two}"] = many(arrays[f"{two}_{key}"] - arrays[f"{one}_{key}"])
            lines.append(f"  {label}; {one} against {two}: {f3(v[MAIN])}; pairs " + " ".join(f"{y:+.4f}" for y in v["pairs"]))
    lines += [f"  {k}: {f3(v[MAIN])}" for k, v in out["arms"].items()] + [f"  halved of 245, {k}: {v['middle of the copies']} {v['each copy']}" for k, v in out["halved, of 245"].items()]
    read = json.loads((O / "result.json").read_text())["arms"]
    plot = [{"arm": WORDS[k], "reading": read[f"{k}_side"][MAIN], "copies": read[f"{k}_side"]["copies"], "lesion load": read[f"{k}_side"].get("lesion load"),
             "bias left, gentler": out["arms"][f"{k}_bias"][MAIN], "bias left, usual": out["arms"][f"{k}_usual"][MAIN], "halved of 245": out["halved, of 245"][k]["middle of the copies"]} for k in ARMS]
    (O / "plot.json").write_text(json.dumps(plot, indent=1))
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBIAS RESULT", flush=True)


if __name__ == "__main__":
    import read430 as me  # so that workers load these functions by name

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("arms", "result", "bias", "biasresult"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    getattr(me, a.cmd)(a)
