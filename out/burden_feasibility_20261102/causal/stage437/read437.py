"""Stage 437, the scoring (rules: causal/stage437/NOTES.md). Nothing is trained. The reader, the people, folds, measures and resamples are stage 432's (read432.py, imported unchanged).

  python read437.py arms O --adni A --jobs J       # gates G1 to G4, then every reading
  python read437.py result O --adni A              # draws.npz, result.json, rule.txt, measures.csv
  python read437.py bias O --adni A --jobs J       # described: bias left with the tuned contrastive networks, and two sets of stage 432 again
  python read437.py biasresult O --adni A          # gate B1; bias.json, bias.txt: all five kinds

O/n{seed}.npz come from export437.py; the other four kinds are stage 432's saved files; x42 is n42 with its people exchanged. The penalty's left-out formula is scikit-learn's: it takes the fitting people's means out of
the numbers as its last step and counts them. recount437.py does the same sums its own way and checks the denominators. Files with one row a person stay in O on the cluster.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

import read384 as Q
import read406 as X
import read415 as P
import read420 as B
import read432 as R

SEEDS, HOWS, MAIN, KINDS, FORMS = P.SEEDS, P.HOWS, P.MAIN, "nstqu", R.FORMS
WORDS = {"n": "tuned contrastive", "s": "usual contrastive", "t": "tuned autoencoder", "q": "plain autoencoder", "u": "untrained"}
KNOWN = {"p8_s": .3091, "p8_t": .3033, "p8_q": .2464, "p8_u": .2561}  # stage 432, 8 mm layer, both scans, mean of three copies
OLD = [f"{f}_{k}{s}" for f in FORMS for k in "stqu" for s in SEEDS]
NEW = [f"{f}_n{s}" for f in FORMS for s in SEEDS]
MIXED = ["p8_x42", "code_x42"]
AGAIN = ["p8_t42", "code_s42"]  # their bias is worked out again: gate B1
AHEAD, SAME, NEAR, KEEP, LOW, HIGH = .03, 1e-4, 5e-4, 1e-4, -.05, .01
ANSWERS = ("STILL AHEAD WHEN BOTH ARE TUNED", "NO CLEAR LEAD INSIDE BETWEEN TUNED NETWORKS", "CAN'T TELL")
PAIRS = ("nt", "st", "ns", "nq", "nu", "tu", "su", "qu")
f3, over, put = B.f3, B.over, B.put


def exchange(O):
    """x42: the tuned contrastive network of seed 42 with the read people's rows dealt out anew, T1 and FLAIR together."""
    path = O / "x42.npz"
    if path.exists():
        return
    rows, at = Q.people_of(O, "all").rows, np.arange(len(np.load(O / "ids.npy")))
    at[rows] = np.random.default_rng(437).permutation(rows)
    with np.load(O / "n42.npz") as d:
        put(path, **{k: d[k][:, at] for k in ("p8", "code")})


def stop(O, gate, said):
    gate["passes"] = False
    (O / "gate.json").write_text(json.dumps(gate, indent=1))
    raise SystemExit(said)


def arms(a):
    O, A, (names, w), gate = a.o, a.adni, P.groups_of(), {}
    for k in "stqu":
        for s in SEEDS:
            if not (O / f"{k}{s}.npz").exists():
                (O / f"{k}{s}.npz").symlink_to(os.path.relpath(A / f"stage432/{k}{s}.npz", O))
    X.people(O, A)  # gate G1: people, measures and order are stage 384's
    (O / "parts").mkdir(exist_ok=True)
    exchange(O)
    B.go(a, [(R.read, O, b) for b in (*MIXED, *OLD, *NEW)])
    got = {b: dict(np.load(O / f"parts/{b}.npz")) for b in (*MIXED, *OLD, *NEW)}
    if not all(np.isfinite(x).all() for d in got.values() for x in d.values()):
        stop(O, gate, "G2 FAILS: a reading is not a number")
    main = w[:, names.index(MAIN)]
    mean = lambda b: float((1 - got[b]["side"][0]) @ main)
    gate["G3, exchanged people read, inside and codes"] = mixed = [mean(b) for b in MIXED]
    if not all(LOW <= x <= HIGH for x in mixed):
        stop(O, gate, f"G3 FAILS: exchanged people read {mixed}")
    gate["G4, largest distance to stage 432's saved readings"] = far = max(float(np.abs(got[b][h] - np.load(A / f"stage432/parts/{b}.npz")[h]).max()) for b in OLD for h in (*HOWS, "wider"))
    gate["G4, 8 mm layer, mean of three copies"] = back = {k: float(np.mean([mean(f"{k}{s}") for s in SEEDS])) for k in KNOWN}
    gate["G4, tuned contrastive codes, largest distance to stage 404's saved readings"] = codes = max(float(np.abs(got[f"code_n{s}"][h][:, :253] - np.load(A / f"stage404/parts/all_T_{i}_{h}.npy")).max()) for i, s in enumerate(SEEDS) for h in HOWS)
    known = max(abs(back[k] - x) for k, x in a.known.items())
    if not (far <= SAME and codes <= KEEP and known <= NEAR):
        stop(O, gate, f"G4 FAILS: older readings do not come out again: stage 432 {far:.1e}, its means {known:.1e}, stage 404's codes {codes:.1e}")
    gate["passes"] = True
    (O / "gate.json").write_text(json.dumps(gate, indent=1))
    for b in (*MIXED, *OLD):  # large files with rows of people that nothing needs any more
        if b not in AGAIN:
            (O / f"bias_run/local/gram_{b}.npz").unlink(missing_ok=True)
    print(f"ARMS {len(got)}, gates pass; exchanged people {mixed[0]:+.4f} {mixed[1]:+.4f}; stage 432 {far:.1e}, stage 404 {codes:.1e}", flush=True)


def word(d, pairs):
    """The rule: d = tuned contrastive minus tuned autoencoder, 8 mm layer, both scans: [mean, low, high]."""
    if d[0] >= AHEAD and d[1] > 0 and min(pairs) > 0:
        return ANSWERS[0]
    return ANSWERS[1] if d[2] < AHEAD else ANSWERS[2]


def result(a):
    O, (names, w) = a.o, P.groups_of()
    gate = json.loads((O / "gate.json").read_text())
    if not gate["passes"]:
        raise SystemExit("a gate failed")
    at, raw = names.index(MAIN), {b: np.load(O / f"parts/{b}.npz") for b in (*OLD, *NEW)}
    arrays = {f"{f}_{k}_{h}": np.stack([(1 - raw[f"{f}_{k}{s}"][h]) @ w for s in SEEDS]) for f in FORMS for k in KINDS for h in (*HOWS, "wider")}
    many = lambda x: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    gaps = {f"{FORMS[f]}, {h}: {WORDS[x]} minus {WORDS[y]}": many(arrays[f"{f}_{x}_{h}"] - arrays[f"{f}_{y}_{h}"]) for f in FORMS for h in (*HOWS, "wider") for x, y in PAIRS}
    d = gaps["8 mm layer, side: tuned contrastive minus tuned autoencoder"]
    hidden = {f"{h}: lead of {WORDS[x]} over {WORDS[y]}, 8 mm layer minus codes": many(arrays[f"p8_{x}_{h}"] - arrays[f"p8_{y}_{h}"] - arrays[f"code_{x}_{h}"] + arrays[f"code_{y}_{h}"]) for h in HOWS for x, y in ("nt", "st")}
    out = {"answer": word(d[MAIN], d["pairs"]), "d": d[MAIN], "pairs": d["pairs"], "gate": gate, "gaps": gaps, "lead inside minus lead of the codes": hidden}
    out["arms"] = {k: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()} for k, x in arrays.items()}
    out["penalty at an end of its grid, smallest and largest"] = {f"{f}_{k}": np.mean([raw[f"{f}_{k}{s}"]["ends"] for s in SEEDS], 0).round(4).tolist() for f in FORMS for k in KINDS}
    show = lambda x: " ".join(f"{v:+.4f}" for v in x)
    lines = [f"ANSWER: {out['answer']}; tuned contrastive minus tuned autoencoder, 8 mm layer, both scans: {f3(d[MAIN])}, pairs {show(d['pairs'])}", f"gates {json.dumps(gate)}", ""]
    lines += ["R2, both scans | T1 alone | FLAIR alone, then the copies with both scans"]
    lines += [f"  {FORMS[f]:11s} {WORDS[k]:18s} " + " | ".join(f"{out['arms'][f'{f}_{k}_{h}'][MAIN][0]:.4f}" for h in ("side", "T1", "FLAIR")) + "   " + " ".join(f"{x:.4f}" for x in out["arms"][f"{f}_{k}_side"]["copies"]) for f in FORMS for k in KINDS]
    lines += ["", "DESCRIBED: GAPS"] + [f"  {k}: {f3(v[MAIN])}; pairs {show(v['pairs'])}" for k, v in {**gaps, **hidden}.items() if ", wider" not in k]
    lines += ["", "BY KIND OF MEASURE: " + "; ".join(names)] + [f"  {k:14s} " + " ".join(f"{v[n][0]:.3f}" for n in names) for k, v in out["arms"].items()]
    lines += ["", "GAPS BY KIND OF MEASURE"] + [f"  {k}: " + "; ".join(f"{n} {f3(v[n])}" for n in names) for k, v in gaps.items() if ", side" in k]
    lines += ["", "penalty at the smallest, largest of its grid: " + "; ".join(f"{k} {x[0]:.3f}, {x[1]:.3f}" for k, x in out["penalty at an end of its grid, smallest and largest"].items())]
    np.savez(O / "draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    import all371 as M

    with open(O / "measures.csv", "w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["ADNI name"] + [f"{'inside' if g == 'p8' else 'code'} {WORDS[k]}" for g in FORMS for k in KINDS])
        cols = [np.mean([1 - raw[f"{g}_{k}{s}"]["side"][0, :253] for s in SEEDS], 0) for g in FORMS for k in KINDS]
        c.writerows([n, *(f"{x[i]:.4f}" for x in cols)] for i, n in enumerate(M.NAMES))
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + f"\nRESULT {out['answer']}", flush=True)


def bias(a):
    (a.o / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    B.go(a, [(X.bias_one, a.o, b) for b in (*NEW, *AGAIN)])
    print("BIAS", len(NEW) + len(AGAIN), flush=True)


def biasresult(a):
    import read430 as H

    O, g, theirs = a.o, Q.groups(), a.adni / "stage432/bias_run/bias"
    names, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {b: np.load(theirs / f"{b}_0_side.npz") for b in OLD} | {b: np.load(O / f"bias_run/bias/{b}_0_side.npz") for b in NEW}
    first = raw["code_s42"]
    far = max(float(np.abs(np.load(O / f"bias_run/bias/{b}_0_side.npz")[x] - raw[b][x]).max()) for b in AGAIN for x in ("price", "bias", "usual"))
    codes = max(float(np.abs(raw[f"code_n{s}"][x] - np.load(a.adni / f"stage404/bias/T_{i}_side.npz")[x]).max()) for i, s in enumerate(SEEDS) for x in ("bias", "usual"))
    if not (far <= Q.KEEP_BIAS and codes <= Q.KEEP_BIAS) or max(np.abs(x["price"] - first["price"]).max() for x in raw.values()) > 1e-9:
        raise SystemExit(f"B1 FAILS: the older bias does not come out again (stage 432 {far:.1e}, stage 404 {codes:.1e}), or the studies differ")
    arrays = {f"{f}_{k}_{x}": np.stack([raw[f"{f}_{k}{s}"][x] @ w for s in SEEDS]) for f in FORMS for k in KINDS for x in ("bias", "usual")}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("B2 FAILS: not finite")
    np.savez(O / "bias_draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    at = names.index(MAIN)
    many = lambda x: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    half = {f"{f}_{k}": H.halved({f"{k}x{s}": raw[f"{f}_{k}{s}"] for s in SEEDS}, k) for f in FORMS for k in KINDS}
    ways = (("bias", "gentler"), ("usual", "usual"))
    out = {"gate B1": [far, codes], "nothing adjusted": float(first["price"][0] @ w[:, at]), "arms": {k: many(x) for k, x in arrays.items()}, "halved, of 245": half,
           "less bias": {f"{FORMS[f]}, {lab}: {WORDS[x]} against {WORDS[y]}": many(arrays[f"{f}_{y}_{key}"] - arrays[f"{f}_{x}_{key}"]) for f in FORMS for key, lab in ways for x, y in PAIRS}}
    show = lambda x: " ".join(f"{v:.4f}" for v in x)
    lines = [f"nothing adjusted {out['nothing adjusted']:.4f}; gate B1 {far:.1e} {codes:.1e}", "BIAS LEFT"]
    lines += [f"  {FORMS[f]:11s} {WORDS[k]:18s} {lab:8s} {f3(out['arms'][f'{f}_{k}_{key}'][MAIN])}; copies {show(out['arms'][f'{f}_{k}_{key}']['pairs'])}" for f in FORMS for key, lab in ways for k in KINDS]
    lines += ["LESS BIAS (above 0: the first leaves less)"] + [f"  {k}: {f3(v[MAIN])}; pairs {show(v['pairs'])}" for k, v in out["less bias"].items()]
    lines += [f"  halved of 245, {k}: {v['middle of the copies']} {v['each copy']}" for k, v in half.items()]
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBIAS RESULT", flush=True)


if __name__ == "__main__":
    import read437 as me  # so that workers load these functions by name

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("arms", "result", "bias", "biasresult"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--known", type=json.loads, default=KNOWN, help="for the rehearsal only: the four means of the made-up networks")
    a = p.parse_args()
    getattr(me, a.cmd)(a)
