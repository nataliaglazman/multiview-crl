"""Rules: RULES.md.   python three418.py O --adni A [--jobs J]      does what can be done now; with all twelve codes it gives the answer"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS, HOWS = (42, 1, 2), ("T1", "FLAIR", "side")
NAMES = {"c": "contrastive", "q": "contrastive + task", "e": "autoencoder", "r": "autoencoder + task"}


def one(O, name, how, bias):
    import os

    import levels_real418 as J
    import local418 as D
    import read384 as Q

    if not bias:
        D.SETS[name] = [name]
        return D.read_one(O, name, how)
    os.sched_setaffinity(0, range(os.cpu_count()))
    Q.ARMS[name] = [[name]]
    Q.bias_part(O, name, 0, how)


def main():
    import all371 as X
    import aside418 as S
    import levels_real418 as J
    import local418 as D
    import read384 as Q
    import read406 as V
    import score418p as P
    import score418u as U
    from joblib import Parallel, delayed

    q = argparse.ArgumentParser()
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=12)
    a = q.parse_args()
    O, A = a.o, a.adni
    O.mkdir(parents=True, exist_ok=True)
    P.link(A / "stage418u", O)
    p, ids, files = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str), U.found(A)
    for s in SEEDS:
        if f"r{s}" in files and not (O / f"local/gram_r{s}.npz").exists():
            code, who = Q.code_file(files[f"r{s}"])
            if not np.array_equal(np.concatenate(who), ids) or code.shape != (2, len(ids), 512):
                raise SystemExit("A CHECK FAILS: a code of other people")
            J.save(O, f"r{s}", list(code), p)
    nets = [f"{k}{s}" for k in NAMES for s in SEEDS if (O / f"local/gram_{k}{s}.npz").exists()]
    Parallel(n_jobs=a.jobs)(delayed(one)(O, n, h, b) for b in (False, True) for n in nets for h in HOWS)
    if len(nets) < 12:
        print("PART DONE", nets, flush=True)
        return
    main_ = X.weights(X.COUNTS)
    faint = np.isin(X.NAMES, json.loads((Path(S.__file__).parent / "groups419.json").read_text())["groups"]["faint"])
    zero, ten, price = np.zeros(253), np.zeros(10), np.load(A / "stage384/bias/Rc_0_side.npz")["price"]
    w = {"R2": np.r_[main_, zero, ten], "own": np.r_[zero, main_, ten], "faint": np.r_[zero, faint / faint.sum(), ten], "lesion": np.r_[(np.array(X.NAMES) == D.LESION).astype(float), zero, ten]}
    got = {}
    for n in nets:
        for h in HOWS:
            x = 1 - np.load(O / f"reads/{n}_{h}.npy")
            d = np.load(O / f"bias/{n}_0_{h}.npz")
            if np.abs(d["price"] - price).max() > 1e-9 or not np.isfinite(x).all():
                raise SystemExit(f"A CHECK FAILS: {n} {h}")
            got[n, h] = {c: x @ v for c, v in w.items()} | {"bias": d["usual"] @ main_, "gentler": d["bias"] @ main_}
        got[n, "one"] = {c: (got[n, "T1"][c] + got[n, "FLAIR"][c]) / 2 for c in got[n, "T1"]}
    show = {"T1": "T1 alone", "FLAIR": "FLAIR alone", "one": "mean of one scan", "side": "both scans"}
    cols, f3 = list(got["c42", "side"]), lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    out, lines = {}, ["scans | network | " + " | ".join(cols) + " (mean of three; R2 of each copy)"]
    for h, t in show.items():
        for k, name in NAMES.items():
            v = {c: [float(got[f"{k}{s}", h][c][0]) for s in SEEDS] for c in cols}
            out[f"{t}, {name}"] = v
            lines.append(f"{t} | {name} | " + " | ".join(f"{np.mean(v[c]):.3f}" for c in cols) + f" ({', '.join(f'{x:.3f}' for x in v['R2'])})")
    for h, t in show.items():
        for x, y in (("q", "r"), ("c", "e"), ("q", "c"), ("r", "e")):
            v = {c: V.ends(J.drawn(np.stack([got[f"{x}{s}", h][c] - got[f"{y}{s}", h][c] for s in SEEDS]))) for c in cols}
            r = v["R2"]
            word = f": {NAMES[x]} LEADS" if r[0] >= .015 and r[1] > 0 else f": {NAMES[y]} LEADS" if r[0] <= -.015 and r[2] < 0 else ": ABOUT THE SAME"
            out[f"{t}, {NAMES[x]} minus {NAMES[y]}"] = v | {"word": word[2:]}
            lines.append(f"{t}, {NAMES[x]} minus {NAMES[y]}{word}; " + "; ".join(f"{c} {f3(q)}" for c, q in v.items()))
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    import three418   # so that workers load these functions by name

    three418.main()
