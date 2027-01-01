"""Stage 464 on ADNI, the job without a graphics card (rules: causal/stage464/NOTES.md). Nothing is trained. Stage 427's program with another new network and stage 460's words.

  python read464.py arms O --adni A --jobs J       # gates R1, R2; the readings
  python read464.py result O --adni A              # draws.npz, result.json, rule.txt: the answer
  python read464.py bias O --adni A --jobs J       # described: bias left, gate B1
  python read464.py biasresult O --adni A

Reader, folds, people, measures and resamples are stage 406's; the reading of one code is stage 420's program (read420.py, imported); the codes of the four older kinds and gate R2 come from stage 427.
All codes 512 numbers a scan at 1 mm, step 20,000. Kinds: g contrastive with own-scan small matches (this stage); b autoencoder with own-scan small matches (stage 427); n contrastive with small T1-FLAIR matches (stage 421); c one match; a plain autoencoder.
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
WORDS = {"g": "contrastive with own-scan small matches", "n": "contrastive with small T1-FLAIR matches", "b": "autoencoder with own-scan small matches", "c": "contrastive, one match", "a": "autoencoder"}
FILES = {f"g{s}": f"stage464/exports/adni_n4_192_codebatch_predict0_unmoved256w4_c512_20k_j3_aeenc5_scanonly_s{s}_step20000.npz" for s in SEEDS}
THERE = [f"{k}{s}" for k in "bnca" for s in SEEDS]
NAMES = [*FILES, *THERE]
LINE, KEEP = .015, 1e-4
f3, over, put = B.f3, B.over, B.put


def arms(a):
    O, A = a.o, a.adni
    B.codes(O, A, FILES)
    if not np.array_equal(np.load(A / "stage427/ids.npy").astype(str), np.load(O / "ids.npy").astype(str)):
        raise SystemExit("R1 FAILS: stage 427 holds other people, or another order")
    for n in THERE:
        with np.load(A / f"stage427/{n}.npz") as d:
            put(O / f"{n}.npz", code=d["code"])
    B.go(a, [(B.read, O, [n], HOWS, True) for n in THERE])
    far = max(float(np.abs(np.load(O / f"parts/{n}.npz")[h] - np.load(A / f"stage427/parts/{n}.npz")[h]).max()) for n in THERE for h in HOWS)
    (O / "gate.json").write_text(json.dumps({"R2, largest distance to stage 427 of a measure in a resample": far, "passes": far <= KEEP}))
    if not far <= KEEP:
        raise SystemExit(f"R2 FAILS: stage 427's readings do not come out again: {far:.1e}")
    B.go(a, [(B.read, O, [n], HOWS, True) for n in FILES])
    print(f"ARMS {len(NAMES)}, gate R2 {far:.1e}", flush=True)


def word(v, pairs):
    """Stage 460's words: v = lead, lower and upper end; above 0, the contrastive network is ahead."""
    if v[1] > 0 and min(pairs) > 0:
        return "LEAD" if v[0] >= LINE else "SMALL LEAD"
    if v[2] < 0 and max(pairs) < 0:
        return "THE AUTOENCODER IS AHEAD: " + ("LEAD" if v[0] <= -LINE else "SMALL LEAD")
    return "LEVEL" if v[1] <= 0 <= v[2] and -LINE <= v[1] and v[2] <= LINE else "CAN'T TELL"


def result(a):
    O, (names, w) = a.o, P.groups_of()
    if not json.loads((O / "gate.json").read_text())["passes"]:
        raise SystemExit("R2 FAILS")
    at = names.index(MAIN)
    arrays = {f"{k}_{how}": B.table(O, [f"{k}{s}" for s in SEEDS], w, how) for k in WORDS for how in HOWS}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("R3 FAILS")
    out = {"gate": json.loads((O / "gate.json").read_text()), "gaps": {}, "arms": {}}
    many = lambda x: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    for how in HOWS:
        for one, two in ("gb", "gn", "gc", "ga", "nb", "ba"):
            out["gaps"][f"{how}; {WORDS[one]} minus {WORDS[two]}"] = many(arrays[f"{one}_{how}"] - arrays[f"{two}_{how}"])
        out["gaps"][f"{how}; what small matches add to the contrastive network, minus what they add to the autoencoder"] = many(arrays[f"g_{how}"] - arrays[f"c_{how}"] - arrays[f"b_{how}"] + arrays[f"a_{how}"])
    lead = out["gaps"][f"side; {WORDS['g']} minus {WORDS['b']}"]
    out["answer"] = word(lead[MAIN], lead["pairs"])
    out["arms"] = {k: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()} for k, x in arrays.items()}
    row = lambda v: " ".join(f"{x:+.4f}" for x in v["pairs"])
    lines = [f"THE ANSWER: {out['answer']}; {f3(lead[MAIN])}, pairs {row(lead)}", "", "ARMS (" + ", ".join(f"{k} {v}" for k, v in WORDS.items()) + "): " + "; ".join(names)]
    lines += [f"  {k:8s} " + " ".join(f"{v[n][0]:.3f}" for n in names) + "  copies " + " ".join(f"{x:.3f}" for x in v["copies"]) for k, v in out["arms"].items()]
    lines += ["", "GAPS"] + [f"  {k}: " + "; ".join(f"{n} {f3(v[n])}" for n in names) + f"; pairs {row(v)}" for k, v in out["gaps"].items()]
    np.savez(O / "draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT " + out["answer"], flush=True)


def bias(a):
    (a.o / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    B.go(a, [(X.bias_one, a.o, n) for n in ("b42", *FILES)])
    print("BIAS", 1 + len(FILES), flush=True)


def halved(raw, kinds, seeds=SEEDS):
    """Stage 395's count: of 245 measures (the eight of OUT are not in its list), those whose bias left (gentler) is at most half of that with nothing adjusted."""
    import all371 as M

    keep = np.array([i for i, n in enumerate(M.NAMES) if n not in OUT])
    if len(keep) != 245:
        raise SystemExit(f"{len(keep)} measures are counted, not 245")
    count = lambda x, p: int((x[keep] <= p[keep] / 2).sum())
    return {k: {"middle of the copies": count(np.median([raw[f"{k}{s}"]["bias"][0] for s in seeds], 0), raw[f"{k}{seeds[0]}"]["price"][0]), "each copy": [count(raw[f"{k}{s}"]["bias"][0], raw[f"{k}{s}"]["price"][0]) for s in seeds]} for k in kinds}


OUT = ('ST147SV', 'ST149SV', 'ST148SV', 'ST154SV', 'ST28SA', 'ST152SV', 'ST153SV', 'ST155SV')


def biasresult(a):
    O, g, there = a.o, Q.groups(), lambda n: (O if n in FILES else a.adni / ("stage427" if n[0] == "b" else "stage421")) / "bias_run/bias"
    names, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {n: np.load(there(n) / f"{n}_0_side.npz") for n in NAMES}
    again = np.load(O / "bias_run/bias/b42_0_side.npz")
    for n in NAMES:
        B.two_scans(O, raw[n], n)  # the bias is from both scans
    far = max(float(np.abs(again[k] - raw["b42"][k]).max()) for k in ("bias", "usual"))
    if not far <= Q.KEEP_BIAS or max(np.abs(x["price"] - again["price"]).max() for x in raw.values()) > 1e-9:
        raise SystemExit(f"B1 FAILS: stage 427's bias does not come out again ({far:.1e}), or the studies differ")
    arrays = {f"{k}_{key}": np.stack([raw[f"{k}{s}"][key] @ w for s in SEEDS]) for k in WORDS for key in ("bias", "usual")}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("B2 FAILS: not finite")
    np.savez(O / "bias_draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    at = names.index(MAIN)
    out = {"gate B1, largest distance to stage 427": far, "nothing adjusted": float(again["price"][0] @ w[:, at]), "less bias": {}, "arms": {k: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()} for k, x in arrays.items()}}
    lines = [f"nothing adjusted {out['nothing adjusted']:.3f}; gate B1 {far:.1e}; above 0: the first leaves less"]
    for key, label in (("bias", "gentler adjustment"), ("usual", "usual adjustment")):
        for one, two in ("gb", "gn", "gc", "ga", "nb"):
            x = arrays[f"{two}_{key}"] - arrays[f"{one}_{key}"]
            out["less bias"][f"{label}; {WORDS[one]} against {WORDS[two]}"] = {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
            lines.append(f"  {label}; {WORDS[one]} against {WORDS[two]}: {f3(over(x[:, :, at]))}; pairs " + " ".join(f"{y:+.4f}" for y in x[:, 0, at]))
    out["halved, of 245"] = halved(raw, WORDS)
    lines += [f"  {k}: {f3(v[MAIN])}" for k, v in out["arms"].items()] + [f"  halved of 245, {WORDS[k]}: {v['middle of the copies']} {v['each copy']}" for k, v in out["halved, of 245"].items()]
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBIAS RESULT", flush=True)


if __name__ == "__main__":
    import read464 as me  # so that workers load these functions by name

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("arms", "result", "bias", "biasresult"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    getattr(me, a.cmd)(a)
