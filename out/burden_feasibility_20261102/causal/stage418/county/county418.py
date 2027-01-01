"""Rules: RULES_Y.md.   python county418.py O --adni A [--jobs J]"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
ARMS = {"regions": [["Rc0"], ["Rc1"], ["Rc2"]], "regions + local 512": [["Rc0", "t512"], ["Rc1", "t512"], ["Rc2", "t512"]], "regions + SimCLR 512": [["Rc0", "S"], ["Rc1", "S"], ["Rc2", "S"]], "SimCLR 512": [["S"]], "SimCLR uncut": [["Sf"]],
        "SimCLR 512 + local 512": [["S", "t512"]], "autoencoder": [["e42"], ["e1"], ["e2"]], "8 mm layer, contrastive 1 mm": [["p842"], ["p81"], ["p82"]]}


def raw(A, block):
    import levels_real418 as J
    import read384 as Q

    if block[:2] == "Rc":
        return Q.code_file(A / Q.CODES[block])[0], False
    if block == "S":
        return np.load(A / "stage384/local/S.npy"), False
    if block == "Sf":
        with np.load(A / "stage384/features_S.npz") as d:
            x = d["features"]
        return x.transpose(0, 2, 1, 3).reshape(2, x.shape[2], -1), True
    if block[0] == "e":
        return Q.code_file(A / J.CODES["e"][0] / "exports" / J.FILE.format(J.CODES["e"][1], block[1:]))[0], False
    with np.load(A / f"stage406/c{block[2:]}.npz") as d:
        return d["p8"], True


def bias_one(O, name, blocks):
    import levels_real418 as J

    if not (O / f"bias/{name}_0_side.npz").exists():
        J.SETS[name] = blocks
        J.bias_one(O, name)


def main():
    import aside418 as S
    import layers409 as L
    import levels_real418 as J
    import read384 as Q
    from joblib import Parallel, delayed

    q = argparse.ArgumentParser()
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    O, A = a.o, a.adni
    for f in ("local", "bias"):
        (O / f).mkdir(parents=True, exist_ok=True)
    if not (O / "local/people.npz").exists():
        (O / "local/people.npz").symlink_to((A / "stage384/local/people.npz").resolve())
    p, ids = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str)
    site = S.info_of(A, ids)["site"]
    if not (O / "local/gram_t512Y.npz").exists():
        (O / "local/gram_t512Y.npz").symlink_to((A / "stage418s2/local/gram_t512Y.npz").resolve())
    here = [b for b in dict.fromkeys(b for runs in ARMS.values() for r in runs for b in r) if b != "t512"]
    for b in here:
        if (O / f"local/gram_{b}Y.npz").exists():
            continue
        x, long = raw(A, b)
        if x.shape[:2] != (2, len(ids)):
            raise SystemExit(f"A CHECK FAILS: {b} has shape {x.shape}")
        if b in ("Rc0", "Sf", "p842") or b[:2] == "p8":
            J.save(O, b, list(x), p, long=long)
        saved = {"Rc0": A / "stage384/local/gram_Rc0.npz", "Sf": A / "stage384/local/gram_Sf.npz", "p842": A / "stage406/bias_run/local/gram_p8_c42.npz"}.get(b)
        if saved:
            with np.load(saved) as d, np.load(O / f"local/gram_{b}.npz") as e:
                far = max(float(np.abs(d[f"all_{v}"] - e[f"all_{v}"]).max() / np.abs(d[f"all_{v}"]).max()) for v in (0, 1))
            print(f"CHECK {b}: products made again, largest gap {far:.1e}", flush=True)
            if not far <= 1e-6:
                raise SystemExit("A CHECK FAILS: products")
        J.save(O, f"{b}Y", [S.average_out(y, site, L.N) for y in x], p, long=long)
    todo = {"+".join(f"{b}Y" for b in r): [f"{b}Y" for b in r] for runs in ARMS.values() for r in runs} | {b: [b] for b in ("p842", "p81", "p82")}
    Parallel(n_jobs=a.jobs)(delayed(bias_one)(O, n, b) for n, b in todo.items())
    price = np.load(A / "stage384/bias/Rc_0_side.npz")["price"]
    if max(float(np.abs(np.load(O / f"bias/{n}_0_side.npz")["price"] - price).max()) for n in todo) > 1e-9:
        raise SystemExit("A CHECK FAILS: other studies")
    at = lambda n: O / f"bias/{n}_0_side.npz"
    out = {f"{k}, site average out": S.halved(O, A, [at("+".join(f"{b}Y" for b in r)) for r in runs]) for k, runs in ARMS.items()}
    out["8 mm layer, contrastive 1 mm, as it is"] = S.halved(O, A, [at(b) for b in ("p842", "p81", "p82")])
    lines = [f"{k}: {v[0]}" + (f" ({', '.join(map(str, v[1:]))})" if len(v) > 1 else "") for k, v in out.items()]
    (O / "result.json").write_text(json.dumps(out))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    import county418   # so that workers load these functions by name

    county418.main()
