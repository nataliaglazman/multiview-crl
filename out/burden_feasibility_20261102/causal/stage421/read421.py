"""Stage 421, the job without a graphics card (rules: causal/stage421/NOTES.md). Nothing is trained.

  python read421.py arms O --adni A --jobs J       # gates R1, R2; all readings
  python read421.py result O --adni A              # draws.npz, result.json, rule.txt: the answer
  python read421.py bias O --adni A --jobs J       # described: bias left, gate B1
  python read421.py biasresult O --adni A

Reader, folds, people, measures and resamples are stage 406's; the reading of one code and the prediction check are stage 420's program (read420.py, imported). All codes 512 numbers a scan, step 20,000.
Kinds: n many small matches at 1 mm; c one match (stage 276); a autoencoder (stages 313 and 344); r the 16 region networks (stage 330, 16 x 32 numbers, each region at its own stopping step).
Files with one row a person stay in O on the cluster.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import read384 as Q
import read406 as X
import read415 as P
import read420 as B

SEEDS, HOWS, MAIN, OWN = P.SEEDS, P.HOWS, P.MAIN, P.OWN
WORDS = {"n": "many small matches, 1 mm", "c": "one match, 1 mm", "a": "autoencoder, 1 mm", "r": "16 region networks"}
FILES = {f"n{s}": f"stage421/exports/adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s{s}_step20000.npz" for s in SEEDS}
THERE = {f"{k}{s}": f"stage406/{k}e{s}.npz" for k in "ca" for s in SEEDS}
REGIONS = {f"r{s}": Q.CODES[f"Rc{i}"] for i, s in enumerate(SEEDS)}
NAMES = [*FILES, *THERE, *REGIONS]
f3, over, put = B.f3, B.over, B.put


def codes(O, A):
    B.codes(O, A, FILES)
    who = np.load(O / "ids.npy").astype(str)
    if not np.array_equal(np.load(A / "stage406/ids.npy").astype(str), who):
        raise SystemExit("R1 FAILS: stage 406 holds other people, or another order")
    for n, f in THERE.items():
        with np.load(A / f) as d:
            put(O / f"{n}.npz", code=d["code"])
    for n, f in REGIONS.items():
        x, ids = Q.code_file(A / f)
        if x.shape != (2, len(who), 512) or not np.array_equal(np.concatenate(ids), who):
            raise SystemExit(f"R1 FAILS: {n} is not the expected code")
        put(O / f"{n}.npz", code=x)


def arms(a):
    O, A = a.o, a.adni
    codes(O, A)
    B.go(a, [(B.read, O, [n], HOWS, True) for n in THERE])
    far = max(float(np.abs(np.load(O / f"parts/{n}.npz")["side"] - np.load(A / f"stage406/parts/code_{n[0]}e{n[1:]}.npz")["unread"]).max()) for n in THERE)
    (O / "gate.json").write_text(json.dumps({"R2, largest distance to stage 406 of a measure in a resample": far, "passes": far <= X.KEEP}))
    if not far <= X.KEEP:
        raise SystemExit(f"R2 FAILS: stage 406's readings do not come out again: {far:.1e}")
    B.go(a, [(B.read, O, [n], HOWS, True) for n in NAMES if n not in THERE] + [(B.look, O, A, n) for n in NAMES])
    print(f"ARMS {len(NAMES)}, gate R2 {far:.1e}", flush=True)


def result(a):
    O, (names, w) = a.o, P.groups_of()
    if not json.loads((O / "gate.json").read_text())["passes"]:
        raise SystemExit("R2 FAILS")
    at = names.index(MAIN)
    arrays = {f"{k}_{how}": B.table(O, [f"{k}{s}" for s in SEEDS], w, how) for k in WORDS for how in HOWS}
    six = {k: np.stack([(1 - np.load(a.adni / f"stage406/parts/code_{k}e{s}.npz")["unread"]) @ w for s in X.SEEDS]) for k in "ca"}
    out = {"gate": json.loads((O / "gate.json").read_text()), "gaps": {}, "arms": {}, "six copies": {k: {n: over(x[:, :, i]) for i, n in enumerate(names)} for k, x in six.items()}}
    for how in HOWS:
        for k in "acr":
            x = arrays[f"n_{how}"] - arrays[f"{k}_{how}"]
            out["gaps"][f"{how}; many small matches minus {WORDS[k]}"] = {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
        for one, two in ("ca", "rc"):
            x = arrays[f"{one}_{how}"] - arrays[f"{two}_{how}"]
            out["gaps"][f"{how}; {WORDS[one]} minus {WORDS[two]}"] = {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    auto, usual = (out["gaps"][f"side; many small matches minus {WORDS[k]}"] for k in "ac")
    out["answer"] = P.word(auto[MAIN], auto["pairs"], usual[MAIN])
    out["arms"] = {k: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()} for k, x in arrays.items()}
    row = lambda v: " ".join(f"{x:+.4f}" for x in v["pairs"])
    shown = (MAIN, "volumes inside the brain", "cortical area", "cortical volume", "cortical thickness", OWN)
    lines = [f"THE ANSWER: {out['answer']}; minus the autoencoder {f3(auto[MAIN])}, pairs {row(auto)}; minus one match {f3(usual[MAIN])}, pairs {row(usual)}", "", "ARMS (n many small matches, c one match, a autoencoder, r 16 regions): " + "; ".join(names)]
    lines += [f"  {k:8s} " + " ".join(f"{v[n][0]:.3f}" for n in names) + "  copies " + " ".join(f"{x:.3f}" for x in v["copies"]) for k, v in out["arms"].items()]
    lines += [f"  all six copies of {WORDS[k]}: {f3(v[MAIN])}" for k, v in out["six copies"].items()]
    lines += ["", "GAPS"] + [f"  {k}: " + "; ".join(f"{n} {f3(v[n])}" for n in shown) + f"; pairs {row(v)}" for k, v in out["gaps"].items()]
    lines += ["", "PREDICTION CHECK: ratio, other scan / same scan (stage 420's C1)"]
    out["prediction check"], draws = {}, dict(arrays)
    for label in B.FEATURES:
        for k in WORDS:
            d = [np.load(O / f"parts/look_{k}{s}.npz") for s in SEEDS]
            other, same = (np.stack([x[f"{label}|{q}"] for x in d]).mean(1) for q in ("other", "same"))
            draws[f"ratio|{k}|{label}"] = other / same
            out["prediction check"][f"{WORDS[k]}; {label}"] = {"ratio": over(other / same), "other scan": over(other), "same scan": over(same), "copies": (other / same)[:, 0].tolist()}
            lines.append(f"  {WORDS[k]:26s} {label:16s} {f3(over(other / same))}; other {over(other)[0]:.3f}, same {over(same)[0]:.3f}")
    if not all(np.isfinite(x).all() for x in draws.values()):
        raise SystemExit("R3 FAILS")
    np.savez(O / "draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **draws)
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT " + out["answer"], flush=True)


def bias(a):
    (a.o / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    k, wide, _ = X.products(a.adni / "stage406", "code_c42")
    put(a.o / "bias_run/local/gram_again.npz", **{f"all_{v}": k[v] for v in range(2)}, **{f"all_{v}_columns": wide[v] for v in range(2)})
    B.go(a, [(X.bias_one, a.o, n) for n in ("again", *NAMES)])
    print("BIAS", 1 + len(NAMES), flush=True)


def biasresult(a):
    O, g = a.o, Q.groups()
    names, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {n: np.load(O / f"bias_run/bias/{n}_0_side.npz") for n in ("again", *NAMES)}
    for n in NAMES:
        B.two_scans(O, raw[n], n)  # stage 420's check: the bias is from both scans
    far = float(np.abs(raw["again"]["bias"] - np.load(a.adni / "stage406/bias_run/bias/code_c42_0_side.npz")["bias"]).max())
    if not far <= Q.KEEP_BIAS or max(np.abs(x["price"] - raw["again"]["price"]).max() for x in raw.values()) > 1e-9:
        raise SystemExit(f"B1 FAILS: stage 406's bias does not come out again ({far:.1e}), or the studies differ")
    arrays = {f"{k}_{key}": np.stack([raw[f"{k}{s}"][key] @ w for s in SEEDS]) for k in WORDS for key in ("bias", "usual")}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("B2 FAILS: not finite")
    np.savez(O / "bias_draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    at = names.index(MAIN)
    out = {"gate B1, largest distance to stage 406": far, "nothing adjusted": float(raw["again"]["price"][0] @ w[:, at]), "less bias": {}, "arms": {k: {n: over(x[:, :, i]) for i, n in enumerate(names)} for k, x in arrays.items()}}
    lines = [f"nothing adjusted {out['nothing adjusted']:.3f}; gate B1 {far:.1e}; above 0: many small matches leave less"]
    for key, label in (("bias", "gentler adjustment"), ("usual", "usual adjustment")):
        for k in "acr":
            x = arrays[f"{k}_{key}"] - arrays[f"n_{key}"]
            out["less bias"][f"{label}; many small matches against {WORDS[k]}"] = {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
            lines.append(f"  {label}; against {WORDS[k]}: {f3(over(x[:, :, at]))}; pairs " + " ".join(f"{y:+.4f}" for y in x[:, 0, at]))
    lines += [f"  {k}: {f3(v[MAIN])}" for k, v in out["arms"].items()]
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBIAS RESULT", flush=True)


if __name__ == "__main__":
    import read421 as me  # so that workers load these functions by name

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("arms", "result", "bias", "biasresult"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    getattr(me, a.cmd)(a)
