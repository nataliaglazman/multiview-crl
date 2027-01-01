"""Stage 418 (rules: RULES_K.md): the scan itself read with labels, and stage 415's codes beside E1 or D2, on the 253 real measures. From levels_real418.py, whose finished folder gives the old sets. Processor only.
  python real_k418.py sets|reads|bias|result O --adni A --old FOLDER_OF_RULES_J [--jobs J]"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import layers409 as L
import levels418 as T
import levels_real418 as J
import look418 as K
import read384 as Q
import read406 as V

H = Path(__file__).resolve().parent
SEEDS, HOWS, NEXT = J.SEEDS, J.HOWS, J.NEXT
SMALL = "stage415/exports/adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
E1 = dict(zip(SEEDS, (1, 2, 3)))
KEPT = ("(a) as they are", "(b) equal spread", "(d) contrastive", "(e) autoencoder", "(d) + (d)", "D1 three levels, loudest", "D2 three levels, predicts", "E1 one layer", "fine level, loudest", "fine level, predicts")
ARMS = {k: J.ARMS[k] for k in KEPT} | {"whole scan, scaled alike": [["scan"]]}
OLD = {"+".join(b) for runs in ARMS.values() for b in runs}
ARMS |= {"whole scan, as they are": [["scanN"]], "whole scan, equal spread": [["scaneqN"]], "whole scan, three levels": [["scanlevN"]],
         "small matches": [[f"w{s}"] for s in SEEDS], "small matches + copy": [[f"w{s}", f"w{NEXT[s]}"] for s in SEEDS], "small matches + E1": [[f"w{s}", f"one{E1[s]}"] for s in SEEDS], "small matches + D2": [[f"w{s}", "d2N"] for s in SEEDS],
         "small matches + D1": [[f"w{s}", "d1N"] for s in SEEDS], "small matches + (a)": [[f"w{s}", "asN"] for s in SEEDS]}
SETS = {"+".join(b): b for runs in ARMS.values() for b in runs}
NEW = [n for n in SETS if n not in OLD]
COPY = "small matches + copy"
ASK = (("small matches + E1", COPY), ("small matches + D2", COPY))
BESIDE = (*ASK, ("small matches + D1", COPY), ("small matches + (a)", COPY), ("small matches + E1", "small matches + (a)"), ("small matches + D2", "small matches + (a)"), (COPY, "small matches"), ("small matches", "(d) contrastive"),
          ("whole scan, equal spread", "whole scan, as they are"), ("whole scan, three levels", "whole scan, as they are"), ("whole scan, as they are", "small matches"), ("whole scan, three levels", "small matches"),
          *((k, "(a) as they are") for k in ("(b) equal spread", "D1 three levels, loudest", "D2 three levels, predicts", "E1 one layer", "fine level, loudest", "fine level, predicts")))
# FreeSurfer's names (stage371/measures371.json)
INSIDE = {"deep grey": "Accumbens Amygdala Hippocampus Thalamus VentralDC Pallidum Putamen Caudate SubcorticalGM".split(), "white matter": "WMHypo CorticalWM CerebellumWM CorpusCallosum".split(), "ventricles and fluid": "Ventricle Csf ChoroidPlexus".split()}


def tissue():
    """Weights of the 253 measures in each group of point 3."""
    import all371 as X

    out = {k: np.array([x["family"] == X.FAMILIES[0] and any(w in x["what"] for w in words) for x in X.LIST], float) for k, words in INSIDE.items()}
    if [int(v.sum()) for v in out.values()] != [17, 11, 9]:
        raise SystemExit(f"the groups hold {[int(v.sum()) for v in out.values()]} measures")
    return {**{k: v / v.sum() for k, v in out.items()}, **{f.replace("cortical", "cortex"): X.weights(f) for f in X.FAMILIES[1:]}}


# --- the sets --------------------------------------------------------------------------------------------------------


def natural(parts, folds):
    """Products of centred voxels, not scaled; a fit person's mean size is 512, as for a code of 512 scaled numbers (look418.plain). parts: people x voxels, side by side."""
    import torch

    k = np.zeros((5, len(parts[0]), len(parts[0])))
    for f, (fit, _) in enumerate(folds):
        total = torch.zeros((len(parts[0]),) * 2, dtype=torch.float64)
        for x in parts:
            for i in range(0, x.shape[1], 32768):
                z = x[:, i:i + 32768].astype(np.float64)
                z = torch.from_numpy(z - z[fit].mean(0))
                total += z @ z.T
        k[f] = total.numpy()
        k[f] *= Q.SHORT / np.diag(k[f])[fit].mean()
    return k, np.full(5, float(Q.SHORT))


def store(O, block, got):
    if not all(np.isfinite(k).all() for k, _ in got):
        raise SystemExit(f"{block} is not finite")
    new = O / f"local/.{block}.npz"
    np.savez(new, **{f"all_{v}": k for v, (k, _) in enumerate(got)}, **{f"all_{v}_columns": w for v, (_, w) in enumerate(got)})
    os.replace(new, O / f"local/gram_{block}.npz")
    L.say(f"products of {block}")


def sets(a):
    O, A = a.o, a.adni
    if not (a.old / "result.json").exists() or not (a.old / "logs/result.done").exists():
        raise SystemExit("the job of RULES_J.md has not ended well")
    for folder in ("local", "reads", "bias"):
        (O / folder).mkdir(exist_ok=True)
        for f in (a.old / folder).iterdir():
            if f.is_file() and not (O / folder / f.name).exists():
                (O / folder / f.name).symlink_to(f.resolve())
    p, everyone = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str)
    K.N_FIT = L.N
    if int(np.load(O / "local/people.npz")["n_train"]) != L.N:
        raise SystemExit("another number of training people")
    for s in SEEDS:
        code, who = Q.code_file(A / SMALL.format(s))
        if not np.array_equal(np.concatenate(who), everyone):
            raise SystemExit("a code of other people")
        J.save(O, f"w{s}", list(code), p)
    x = J.scans(A, "bank_n4_96")
    shape, vox, got = x[0].shape[1:], K.flat(x), {"scanN": [], "scaneqN": [], "scanlevN": []}
    del x
    for at, y in vox:
        got["scanN"].append(natural([y[p.rows]], p.folds))
        got["scaneqN"].append(natural([K.equal(y)[p.rows]], p.folds))
        got["scanlevN"].append(natural([z[p.rows] for z in T.levels(at, y, shape)], p.folds))
    for block, g in got.items():
        store(O, block, g)
    print("SETS", len(NEW), flush=True)


# --- readings and bias -----------------------------------------------------------------------------------------------


def read_one(O, name, how):
    J.SETS[name] = SETS[name]
    J.read_one(O, name, how)


def bias_one(O, name):
    J.SETS[name] = SETS[name]
    J.bias_one(O, name)


def reads(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(read_one)(a.o, n, h) for n in NEW for h in HOWS)
    print("READS", len(NEW) * 3, flush=True)


def bias(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(bias_one)(a.o, n) for n in NEW)
    print("BIAS", len(NEW), flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def adds(v, line=.01):
    return "ADDS" if v[0] >= line and v[1] > 0 else "NO GAIN WORTH HAVING" if v[2] < line else "CAN'T TELL"


def result(a):
    import all371 as X

    O, A = a.o, a.adni
    raw = {n: dict(np.load(O / f"bias/{n}_0_side.npz")) for n in SETS}
    read = {(n, h): 1 - np.load(O / f"reads/{n}_{h}.npy") for n in SETS for h in HOWS}
    far = {"studies": max(float(np.abs(x["price"] - np.load(A / "stage384/bias/Rc_0_side.npz")["price"]).max()) for x in raw.values()), "stage 415, reading": 0.0, "stage 415, bias": 0.0}
    for s in SEEDS:
        with np.load(A / f"stage415/parts/me{s}.npz") as d:
            far["stage 415, reading"] = max(far["stage 415, reading"], *(float(np.abs(1 - d[h][:, :253] - read[f"w{s}", h][:, :253]).max()) for h in HOWS))
        with np.load(A / f"stage415/bias_run/bias/me{s}_0_side.npz") as d:
            far["stage 415, bias"] = max(far["stage 415, bias"], *(float(np.abs(d[k] - np.load(O / f"bias/w{s}_0_T1.npz")[k]).max()) for k in ("bias", "usual")))
    if not (far["studies"] <= 1e-9 and far["stage 415, reading"] <= 1e-4 and far["stage 415, bias"] <= Q.KEEP_BIAS and all(np.isfinite(x).all() for x in read.values()) and all(np.isfinite(x[k]).all() for x in raw.values() for k in ("bias", "usual"))):
        raise SystemExit(f"A CHECK FAILS: {far}")
    groups, main = json.loads((H / "groups419.json").read_text())["groups"], X.weights(X.COUNTS)
    zero, ten = np.zeros(253), np.zeros(10)
    kinds = tissue()
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, np.isin(X.NAMES, groups["faint"]) / len(groups["faint"]), ten], "own size, four ventricles": np.r_[zero, zero, [.25] * 4, [0] * 6], "own size, six grey": np.r_[zero, zero, [0] * 4, [1 / 6] * 6],
               **{f"whole, {k}": np.r_[v, zero, ten] for k, v in kinds.items()}, **{f"own, {k}": np.r_[zero, v, ten] for k, v in kinds.items()}}
    weigh = {"all": main, **kinds}
    left = {(arm, how, g): np.stack([raw["+".join(b)][how] @ w for b in runs]) for arm, runs in ARMS.items() for how in ("usual", "bias") for g, w in weigh.items()}
    seen = {(arm, h, c): np.stack([read["+".join(b), h] @ w for b in runs]) for arm, runs in ARMS.items() for h in HOWS for c, w in columns.items()}
    less = lambda b, c, how="usual", g="all": V.ends(J.drawn(left[c, how, g]) - J.drawn(left[b, how, g]))   # above 0: b leaves less
    more = lambda b, c, col, h="side": V.ends(J.drawn(seen[b, h, col]) - J.drawn(seen[c, h, col]))
    out = {"checks": far, "nothing adjusted": float(raw["asN"]["price"][0] @ main), "questions": {}, "compared": {}, "arms": {}}
    for b, c in ASK:
        v, own, faint = less(b, c), more(b, c, "own"), more(b, c, "own, faint third")
        out["questions"][f"{b} against {c}"] = {"less bias by": v, "word": J.word(v), "gentler": less(b, c, "bias"), "own": own, "own, word": adds(own), "own, faint third": faint, "own, faint third, word": adds(faint)}
    for b, c in BESIDE:
        out["compared"][f"{b} against {c}"] = {"usual": less(b, c), "gentler": less(b, c, "bias"), **{f"usual, {g}": less(b, c, "usual", g) for g in kinds}, **{f"{col}, {h}": more(b, c, col, h) for col in columns for h in HOWS}}
    for arm in ARMS:
        out["arms"][arm] = {"usual": V.ends(J.drawn(left[arm, "usual", "all"])), "gentler": V.ends(J.drawn(left[arm, "bias", "all"])), "copies, usual": left[arm, "usual", "all"][:, 0].tolist(), **{f"usual, {g}": V.ends(J.drawn(left[arm, "usual", g])) for g in kinds},
                            **{f"{col}, {h}": V.ends(J.drawn(seen[arm, h, col])) for col in columns for h in HOWS}}
    (O / "result.json").write_text(json.dumps(out, indent=1))
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines = [json.dumps(far), f"nothing adjusted {out['nothing adjusted']:.3f}"]
    for k, v in out["questions"].items():
        lines += [f"ATTEMPT I, {k}: {v['word']}: {f3(v['less bias by'])}; gentler {f3(v['gentler'])}", f"     own variation: {v['own, word']} {f3(v['own'])}; faint third: {v['own, faint third, word']} {f3(v['own, faint third'])}"]
    five = list(columns)[:5]
    lines += ["", "set | bias left, usual | gentler | " + " | ".join(five) + "   (R2 from T1, FLAIR, both)"]
    lines += [f"{arm} | {v['usual'][0]:.3f} | {v['gentler'][0]:.3f} | " + " | ".join(", ".join(f"{v[f'{c}, {h}'][0]:.3f}" for h in HOWS) for c in five) for arm, v in out["arms"].items()]
    lines += ["", "by tissue, both scans: whole / own variation / bias left   " + " | ".join(kinds)]
    lines += [f"{arm} | " + " | ".join(f"{v[f'whole, {g}, side'][0]:.3f} / {v[f'own, {g}, side'][0]:.3f} / {v[f'usual, {g}'][0]:.3f}" for g in kinds) for arm, v in out["arms"].items()]
    lines += ["", "above 0: the first is better. bias usual; gentler; whole; own; own, faint third (both scans)"]
    lines += [f"{k}: " + "; ".join(f3(v[q]) for q in ("usual", "gentler", "whole, side", "own, side", "own, faint third, side")) for k, v in out["compared"].items()]
    lines += ["", "the same by tissue: whole / own variation / bias   " + " | ".join(kinds)]
    lines += [f"{k}: " + " | ".join(" / ".join(f3(v[q]) for q in (f"whole, {g}, side", f"own, {g}, side", f"usual, {g}")) for g in kinds) for k, v in out["compared"].items()]
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("sets", "reads", "bias", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--old", type=Path)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    K.free()
    a.o.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)


if __name__ == "__main__":
    import real_k418  # so that workers load these functions by name

    real_k418.main()
