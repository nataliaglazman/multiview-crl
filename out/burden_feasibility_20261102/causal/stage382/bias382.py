"""Stage 382 (rules: NOTES.md): the bias left and the reading over the 253 FreeSurfer measures, by stage 371's own code (all371.py, imported and unchanged), for the nine runs on the scans with spots.

  python bias382.py list early|late                                   the parts: TEST KIND HOW CHUNK (early: everything that needs no new run)
  python bias382.py files early|late --adni DIR                       the code files are the named ones, the same people in the same order
  python bias382.py score OUT.npz --test bias --kind K --how H --chunk I INPUT_FLAGS
  python bias382.py rule OUT.json --adni DIR                          gate 6, then questions 2 and 3 on the bias

KIND: W contrastive with swaps, C contrastive, R autoencoder, Se stage 371's own contrastive code (gate 6). HOW: T1, FLAIR, side, average. Seeds 1, 2, 3. Group results only.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import all371 as X
import fair344 as O
import one339 as N

SE = X.FILES["Se"]
SHAS = {"con": ("6d5d958fa49a", "19ba3a1f5af1", "f1b80e058239"), "ae": ("f24fd4523300", "98b806c614cb", "4e5079cdee80")}  # taken 27 Dec 2026, 23:22 GMT, before any read
FILES = {"C": [(f"stage364/exports/con_32_s{s}_step20000.npz", h) for s, h in zip((1, 2, 3), SHAS["con"])], "R": [(f"stage364/exports/ae_32_s{s}_step20000.npz", h) for s, h in zip((1, 2, 3), SHAS["ae"])],
         "Se": SE, "W": [(f"stage382/exports/swap_32_s{s}_step20000.npz", None) for s in (1, 2, 3)]}
KINDS = {"W": "contrastive with swaps", "C": "contrastive", "R": "autoencoder"}
HOWS = {"W": ("T1", "FLAIR", "side", "average"), "C": ("T1", "FLAIR", "side", "average"), "R": ("T1", "FLAIR", "side"), "Se": ("side",)}
ASK = {"QUESTION 2": ("W", "C"), "QUESTION 3": ("W", "R"), "beside": ("C", "R")}
LINE, WORSE, NEAR = 0.02, 0.01, 1e-6
VENTRICLES = ("LeftLateralVentricle", "RightLateralVentricle", "LeftInferiorLateralVentricle", "RightInferiorLateralVentricle", "ThirdVentricle", "FourthVentricle")
DEEP = tuple(f"{side}{x}" for side in ("Left", "Right") for x in ("Thalamus", "Caudate", "Putamen", "Pallidum", "AccumbensArea"))
NAMED = {"the six ventricles": VENTRICLES, "the temporal horns": VENTRICLES[2:4], "the hippocampus": ("LeftHippocampus", "RightHippocampus"), "deep grey matter": DEEP}
GROUPS = (X.COUNTS, *NAMED, "the cortex, families alike", *X.FAMILIES)


def weights(group):
    """One weight a measure, in stage 371's order, adding up to 1."""
    if group == X.COUNTS or group in X.FAMILIES:
        return X.weights(group)
    if group == "the cortex, families alike":
        return sum(X.weights(f) for f in X.FAMILIES if f.startswith("cortical")) / 3
    w = np.array([float(x["what"] in NAMED[group] and x["family"] == X.FAMILIES[0]) for x in X.LIST])
    assert w.sum() == len(NAMED[group]), group
    return w / w.sum()


def listed(when):
    kinds = {"early": ("Se", "C", "R"), "late": ("W",)}[when]
    return [("bias", k, h, str(i)) for k in kinds for h in HOWS[k] for i in range(X.CHUNKS)]


def files_cmd(when, adni):
    ids = None
    for kind in ("C", "R", "Se") + (("W",) if when == "late" else ()):
        for f, sha in FILES[kind]:
            got = hashlib.sha256((adni / f).read_bytes()).hexdigest()
            if sha is None:  # written down by the training job when it made the file
                sha = json.loads((adni / f.replace("exports/", "curves/").replace("_step20000.npz", ".sha.json")).read_text())["sha256"]
            if not got.startswith(sha):
                raise SystemExit(f"GATE 6 FAILS: {f} is {got[:12]}, not {sha[:12]}")
            with np.load(adni / f) as d:
                here = [d[x].astype(str).tolist() for x in ("ids_train", "ids_val", "ids_test")]
                ids = ids or here
                if here != ids or d["code_train"].shape[2] != 512:
                    raise SystemExit(f"GATE 6 FAILS: {f} holds other people, another order or another width")
    print("the code files are the named ones, the same people in the same order", flush=True)


def score_cmd(a):
    X.FILES, X.UNITS = FILES, dict.fromkeys(FILES, 512)
    X.score_cmd(a)


def whole(parts, kind, how):
    X.FILES, X.UNITS = FILES, dict.fromkeys(FILES, 512)
    return X.whole(parts, "bias", kind, how)


def word(v, first, second):
    """Stage 371's words. v: above 0, the first named is better (leaves less bias)."""
    said = X.word(v, LINE)
    return said.replace("first named better", f"{first} leaves less").replace("first named worse", f"{first} leaves more")


def rule(out, adni):
    parts, bad = adni / "stage382/parts", []
    far = max(N.distance(parts / f"bias_Se_side_{i}.npz", adni / f"stage371/parts/bias_Se_side_{i}.npz", X.KEYS) for i in range(X.CHUNKS))
    value = {(k, h): whole(parts, k, h) for k in KINDS for h in HOWS[k]}
    price = whole(parts, "Se", "side")["price"]
    same = max(N.far(v["price"], price) for v in value.values())
    if not far <= NEAR:
        bad.append(f"gate 6: stage 371's contrastive code, both scans, is {far:.1e} away from its saved numbers")
    if not same <= NEAR:
        bad.append(f"gate 6: the bias with nothing adjusted differs between the codes by {same:.1e}")
    result = {"gates": bad, "distance": max(far, same)}
    if not bad:
        result["nothing adjusted"] = {g: float(price[0] @ weights(g)) for g in GROUPS}
        result["codes"] = {f"{k}; {h}; {y}; {g}": {"value": O.ends(O.drawn(v[y] @ weights(g))), "runs": (v[y][:, 0] @ weights(g)).tolist()} for (k, h), v in value.items() for y in ("bias", "reading") for g in GROUPS}
        result["gaps"] = {}
        for q, (p, r) in ASK.items():
            for h in HOWS[r] if q != "QUESTION 2" else HOWS["W"]:
                for y in ("bias", "reading"):
                    for g in GROUPS:
                        x, z = (O.drawn(value[k, h][y] @ weights(g)) for k in (p, r))
                        result["gaps"][f"{q}; {h}; {y}; {g}"] = O.ends((x - z) * (1 if y == "reading" else -1))
        result["words"] = {q: word(result["gaps"][f"{q}; side; bias; {X.COUNTS}"], KINDS[p], KINDS[r]) for q, (p, r) in ASK.items()}
        v = result["gaps"][f"QUESTION 2; side; bias; {X.COUNTS}"]
        result["clearly more bias"] = bool(v[0] <= -WORSE and v[2] < 0)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    show(result)


def show(r):
    print("STAGE 382, THE BIAS LEFT (253 measures, gentler adjustment, mean of the four family means; stage 371's method; middle of three runs)")
    for x in r["gates"]:
        print("GATE FAILS:", x)
    if r["gates"]:
        return print("NOTHING IS READ")
    e = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    c = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    print(f"Gate 6 passes (stage 371's code again within {r['distance']:.1e}).\n")
    for q, (p, s) in ASK.items():
        print(f"{q}, both scans, {KINDS[p]} against {KINDS[s]}: {r['words'][q]}. {e(r['gaps'][f'{q}; side; bias; {X.COUNTS}'])} (above 0: the first leaves less)")
    print(f"The swap leaves clearly more bias (at least {WORSE:.2f} more, interval above 0): {'YES' if r['clearly more bias'] else 'no'}")
    for how, title in (("side", "BOTH SCANS SIDE BY SIDE"), ("T1", "T1 ALONE"), ("FLAIR", "FLAIR ALONE"), ("average", "THE TWO CODES AVERAGED")):
        for y, what in (("bias", "bias left"), ("reading", "reading, R2")):
            print(f"\n{title}, {what}" + (" (described only)" if how != "side" or y == "reading" else "") + "\n  group" + (" | nothing adjusted" if y == "bias" else "") + " | " + " | ".join(KINDS[k] for k in KINDS if how in HOWS[k])
                  + " | swap better than plain by" + ("" if how == "average" else " | swap better than autoencoder by | plain better than autoencoder by"))
            for g in GROUPS:
                cells = [f"{r['nothing adjusted'][g]:.3f}"] * (y == "bias") + [c(r["codes"][f"{k}; {how}; {y}; {g}"]["value"]) for k in KINDS if how in HOWS[k]]
                cells += [e(r["gaps"][f"{q}; {how}; {y}; {g}"]) for q in ASK if f"{q}; {how}; {y}; {g}" in r["gaps"]]
                print(f"  {g} | " + " | ".join(cells))
    print("\nEach run, both scans, bias left: " + "; ".join(f"{KINDS[k]} " + ", ".join(f"{x:.3f}" for x in r["codes"][f"{k}; side; bias; {X.COUNTS}"]["runs"]) for k in KINDS))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").add_argument("when")
    f = sub.add_parser("files")
    f.add_argument("when")
    f.add_argument("--adni", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    for flag in ("--test", "--kind", "--how", "--chunk"):
        s.add_argument(flag, required=True)
    for flag in X.B.FLAGS:
        s.add_argument(flag, required=True)
    r = sub.add_parser("rule")
    r.add_argument("out", type=Path)
    r.add_argument("--adni", type=Path, required=True)
    a = p.parse_args()
    {"list": lambda: print("\n".join(" ".join(x) for x in listed(a.when))), "files": lambda: files_cmd(a.when, a.adni), "score": lambda: score_cmd(a), "rule": lambda: rule(a.out, a.adni)}[a.cmd]()


if __name__ == "__main__":
    main()
