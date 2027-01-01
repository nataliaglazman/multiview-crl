"""Stage 432, the scoring (rules: causal/stage432/NOTES.md). Nothing is trained; O/{kind}{seed}.npz come from export432.py.

  python read432.py arms O --adni A --jobs J       # gate R2, then every reading
  python read432.py result O --adni A              # draws.npz, result.json, rule.txt, measures.csv
  python read432.py bias O --adni A --jobs J       # described: bias left; gate B1 in biasresult
  python read432.py biasresult O --adni A          # bias_draws.npz, bias.json, bias.txt

Reader, folds, people, measures and resamples are stage 406's, through stage 420's program (imported). Files with one row a person stay in O on the cluster.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import read384 as Q
import read406 as X
import read415 as P
import read420 as B

SEEDS, HOWS, MAIN, KINDS = P.SEEDS, P.HOWS, P.MAIN, "sqwvtu"
WORDS = {"s": "contrastive", "q": "autoencoder", "w": "paired autoencoder", "v": "paired autoencoder, half the steps", "t": "tuned autoencoder", "u": "untrained"}
FORMS = {"p8": "8 mm layer", "code": "codes"}
BLOCKS = [f"{f}_{k}{s}" for f in FORMS for k in KINDS for s in SEEDS]
MATCHING, PAIRS, RISE, KEEP, NEAR = .03, .015, .01, 1e-4, .002
EIGHT = {"s": "c", "q": "e"}  # stage 418's letters
f3, over, put = B.f3, B.over, B.put


def read(O, block):
    """read420.read for either layer: 1 - R2, (1 + 1,000 resamples, 253 + 12); also with the wider grid, and how often the straight line's penalty is at an end of its grid."""
    import bias304 as F
    import score260

    path = O / f"parts/{block}.npz"
    if path.exists():
        return
    t0, p, grid = time.time(), Q.people_of(O, "all"), score260.GRIDS["wide"]
    m, (k, wide, _) = B.scaled(p), X.products(O, block)
    unread = lambda pred: F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], pred[p.held])
    keep = {how: unread(B.predicted(p, k[i], wide[i], m)) for i, how in enumerate(("T1", "FLAIR"))}
    pred, ends = {"side": np.zeros(m.shape), "wider": np.zeros(m.shape)}, np.zeros(2)
    for f, (fit, out) in enumerate(p.folds):
        kern = Q.kernel_of(k[:, f].sum(0), wide[:, f].sum(), fit, out, grid)
        for how, ridge in (("side", grid["ridge"]), ("wider", X.WIDE)):
            pred[how][out], _, first = score260.kprime_columns(kern, m[fit], ridge)
            if how == "side":
                ends += [np.isclose(first, ridge[0]).mean() / 5, np.isclose(first, ridge[-1]).mean() / 5]
    keep |= {how: unread(x) for how, x in pred.items()}
    put(O / f"bias_run/local/gram_{block}.npz", **{f"all_{v}": k[v] for v in range(2)}, **{f"all_{v}_columns": wide[v] for v in range(2)})
    put(path, **B.finite(block, keep), ends=ends)
    print(f"ARM {block}: {time.time() - t0:.0f} s", flush=True)


def arms(a):
    O, A, (names, w) = a.o, a.adni, P.groups_of()
    X.people(O, A)
    (O / "parts").mkdir(exist_ok=True)
    first = [f"{f}_{k}{s}" for f in FORMS for k in "sq" for s in SEEDS]
    B.go(a, [(read, O, b) for b in first])
    mine = {b: np.load(O / f"parts/{b}.npz") for b in first}
    far = max(float(np.abs(mine[f"code_{k}{s}"][h] - np.load(A / f"stage415/parts/{k}e{s}.npz")[h]).max()) for k in "sq" for s in SEEDS for h in HOWS)
    g = w[:253, names.index(MAIN)]
    near = max(abs(float((mine[f"p8_{k}{s}"]["side"][0, :253] - np.load(A / f"stage418five/reads/{EIGHT[k]}{s}m_side.npy")[0, :253]) @ g)) for k in "sq" for s in SEEDS)
    (O / "gate.json").write_text(json.dumps({"R2, codes, largest distance to stage 415": far, "R2, 8 mm layer, largest distance to stage 418 in the mean": near, "passes": far <= KEEP and near <= NEAR}))
    if not (far <= KEEP and near <= NEAR):
        raise SystemExit(f"R2 FAILS: older readings do not come out again: codes {far:.1e}, 8 mm layer {near:.1e}")
    B.go(a, [(read, O, b) for b in BLOCKS if b not in first])
    print(f"ARMS {len(BLOCKS)}, gate R2 {far:.1e}, {near:.1e}", flush=True)


def word(d, pairs, rise):
    """The rule: d = contrastive minus paired autoencoder, inside the network."""
    if d[0] >= MATCHING and d[1] > 0 and min(pairs) > 0:
        return "IT IS THE MATCHING" + (", after equally long training" if rise >= RISE else "")
    return "IT IS THE PAIRS" if d[2] < PAIRS else "PARTLY"


def result(a):
    O, (names, w) = a.o, P.groups_of()
    gate = json.loads((O / "gate.json").read_text())
    if not gate["passes"]:
        raise SystemExit("R2 FAILS")
    at, raw = names.index(MAIN), {b: np.load(O / f"parts/{b}.npz") for b in BLOCKS}
    arrays = {f"{f}_{k}_{h}": np.stack([(1 - raw[f"{f}_{k}{s}"][h]) @ w for s in SEEDS]) for f in FORMS for k in KINDS for h in (*HOWS, "wider")}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("R3 FAILS")
    many = lambda x: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    out = {"gate": gate, "gaps": {f"{FORMS[f]}, {h}: {WORDS[x]} minus {WORDS[y]}": many(arrays[f"{f}_{x}_{h}"] - arrays[f"{f}_{y}_{h}"]) for f in FORMS for h in (*HOWS, "wider") for x, y in ("sw", "sq", "wq", "wu", "su", "qu", "wv", "tw", "st")}}
    d, up = (out["gaps"][f"8 mm layer, side: {x}"] for x in ("contrastive minus paired autoencoder", "paired autoencoder minus paired autoencoder, half the steps"))
    out["answer"], out["d"], out["pairs"], out["rise from half the steps to the end"] = word(d[MAIN], d["pairs"], up[MAIN][0]), d[MAIN], d["pairs"], up[MAIN]
    out["arms"] = {k: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()} for k, x in arrays.items()}
    out["penalty at an end of its grid, smallest and largest"] = {f"{f}_{k}": np.mean([raw[f"{f}_{k}{s}"]["ends"] for s in SEEDS], 0).round(4).tolist() for f in FORMS for k in KINDS}
    lines = [f"ANSWER: {out['answer']}; contrastive minus paired autoencoder {f3(d[MAIN])}, pairs " + " ".join(f"{x:+.4f}" for x in d["pairs"]), f"paired autoencoder, half the steps to the end: {f3(up[MAIN])}", f"gate R2 {gate}"]
    lines += ["", "ARMS: " + "; ".join(names)] + [f"  {k:14s} " + " ".join(f"{v[n][0]:.3f}" for n in names) + "  copies " + " ".join(f"{x:.3f}" for x in v["copies"]) for k, v in out["arms"].items()]
    lines += ["", "GAPS"] + [f"  {k}: " + "; ".join(f"{n} {f3(v[n])}" for n in names) + "; pairs " + " ".join(f"{x:+.4f}" for x in v["pairs"]) for k, v in out["gaps"].items()]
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
    B.go(a, [(X.bias_one, a.o, b) for b in BLOCKS])
    print("BIAS", len(BLOCKS), flush=True)


def biasresult(a):
    import read430 as H

    O, g = a.o, Q.groups()
    names, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {b: np.load(O / f"bias_run/bias/{b}_0_side.npz") for b in BLOCKS}
    first = raw["code_s42"]
    far = max(float(np.abs(raw[f"code_{k}{s}"][x] - np.load(a.adni / f"stage415/bias_run/bias/{k}e{s}_0_side.npz")[x]).max()) for k in "sq" for s in SEEDS for x in ("bias", "usual"))
    if not far <= Q.KEEP_BIAS or max(np.abs(x["price"] - first["price"]).max() for x in raw.values()) > 1e-9:
        raise SystemExit(f"B1 FAILS: the older codes' bias does not come out again ({far:.1e}), or the studies differ")
    arrays = {f"{f}_{k}_{x}": np.stack([raw[f"{f}_{k}{s}"][x] @ w for s in SEEDS]) for f in FORMS for k in KINDS for x in ("bias", "usual")}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("B2 FAILS: not finite")
    np.savez(O / "bias_draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    at = names.index(MAIN)
    many = lambda x: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    half = {f"{f}_{k}": H.halved({f"{k}x{s}": raw[f"{f}_{k}{s}"] for s in SEEDS}, k) for f in FORMS for k in KINDS}
    out = {"gate B1": far, "nothing adjusted": float(first["price"][0] @ w[:, at]), "arms": {k: many(x) for k, x in arrays.items()}, "halved, of 245": half,
           "less bias": {f"{FORMS[f]}, {lab}: {WORDS[x]} against {WORDS[y]}": many(arrays[f"{f}_{y}_{key}"] - arrays[f"{f}_{x}_{key}"]) for f in FORMS for key, lab in (("bias", "gentler"), ("usual", "usual")) for x, y in ("sw", "sq", "wq", "wu", "st")}}
    lines = [f"nothing adjusted {out['nothing adjusted']:.3f}; gate B1 {far:.1e}; above 0: the first leaves less"] + [f"  {k}: {f3(v[MAIN])}; pairs " + " ".join(f"{x:+.4f}" for x in v["pairs"]) for k, v in out["less bias"].items()]
    lines += [f"  {k}: {f3(v[MAIN])}" for k, v in out["arms"].items()] + [f"  halved of 245, {k}: {v['middle of the copies']} {v['each copy']}" for k, v in half.items()]
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBIAS RESULT", flush=True)


if __name__ == "__main__":
    import read432 as me  # so that workers load these functions by name

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("arms", "result", "bias", "biasresult"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    getattr(me, a.cmd)(a)
