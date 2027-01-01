"""Stage 408 (rules in causal/stage408/rules_frozen.md): bias left when adjusting with the region networks' 8 mm averages, against their own codes and against untrained networks. Nothing is trained.

  python bias408.py start O --adni A [--jobs J]     # gate R1 (people); links to the products saved by stages 384 and 400; the six whole-brain starts' products from stage 406's averages
  python bias408.py bias O --adni A [--jobs J]      # 18 sets, stage 384's bias_part (as stage 406)
  python bias408.py result O --adni A               # gates B1, B2; bias_draws.npz, bias.json, bias.txt

Files with one row a person stay in O on the cluster; the draws file holds means over groups of measures per network and resample of the 272 people.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import read384 as Q
import read406 as V

SIX = (42, 1, 2, 3, 4, 5)
ARMS = {"regions 8 mm": ["p8c0", "p8c1", "p8c2"], "regions codes": ["Rc0", "Rc1", "Rc2"], "regions autoencoder 8 mm": ["p8a"], "regions autoencoder codes": ["Ra"],
        "regions untrained 8 mm": ["p8u0", "p8u1", "p8u2"], "whole brain untrained 8 mm": [f"start{s}" for s in SIX], "SimCLR": ["Sf"]}
WHOLE = "whole brain 8 mm"  # stage 406's six pieces, not made again
SETS = [b for a in ("regions codes", "regions 8 mm", "regions untrained 8 mm", "whole brain untrained 8 mm", "regions autoencoder 8 mm", "regions autoencoder codes", "SimCLR") for b in ARMS[a]]
MAIN = V.MAIN
# which copies are drawn together: the same number, the same draw
DRAW = {"regions 8 mm": 1, "regions codes": 1, "regions untrained 8 mm": 2, WHOLE: 3, "whole brain untrained 8 mm": 3}


def start_one(O, A, b):
    out = O / f"local/gram_{b}.npz"
    if out.exists():
        return
    t0 = time.time()
    k, wide, real = V.products(A / "stage406", f"p8_u{b[5:]}")
    if not np.isfinite(k).all():
        raise SystemExit(f"R1 FAILS: {b} is not finite")
    new = O / f"local/.{b}.{os.getpid()}.npz"
    np.savez(new, **{f"all_{v}": k[v] for v in range(2)}, **{f"all_{v}_columns": wide[v] for v in range(2)})
    os.replace(new, out)
    print(f"PRODUCTS {b}: {time.time() - t0:.0f} s, {real.mean():.0f} columns a scan", flush=True)


def start(a):
    from joblib import Parallel, delayed

    O, A = a.o, a.adni
    who = [np.load(A / f"{s}/ids.npy").astype(str) for s in ("stage384", "stage400", "stage406")]
    with np.load(A / "stage384/local/people.npz") as d, np.load(A / "stage400/local/people.npz") as e:
        same = np.array_equal(d["rows"], e["rows"]) and np.array_equal(d["held"], e["held"]) and np.array_equal(d["y"], e["y"][:, :253])
    if not (same and all(np.array_equal(who[0], w) for w in who)):
        raise SystemExit("R1 FAILS: the saved products are of other people or measures, or in another order")
    (O / "local").mkdir(parents=True, exist_ok=True)
    links = {"people": A / "stage384/local/people.npz"} | {f"gram_{b}": A / ("stage400" if b[:2] == "p8" else "stage384") / f"local/gram_{b}.npz" for b in SETS if b[:5] != "start"}
    for name, f in links.items():
        link = O / f"local/{name}.npz"
        if not link.exists():
            link.symlink_to(f.resolve())
    Parallel(n_jobs=a.jobs)(delayed(start_one)(O, A, b) for b in SETS if b[:5] == "start")
    print("STARTED", len(SETS), flush=True)


def one(O, block):
    Q.ARMS[block] = [[block]]
    Q.bias_part(O, block, 0, "side")


def bias(a):
    from joblib import Parallel, delayed

    (a.o / "bias").mkdir(exist_ok=True)
    Parallel(n_jobs=a.jobs)(delayed(one)(a.o, b) for b in SETS)
    print("BIAS", len(SETS), flush=True)


def drawn(x, tag):
    """(copies, 1 + 1000) -> (1 + 1000,): the mean of the copies; in each draw the people and the copies are drawn again; arms with the same tag get the same copies."""
    n = len(x)
    if n == 1:
        return x[0]
    pick = np.random.default_rng([408, tag, n]).integers(0, n, (x.shape[1] - 1, n))
    return np.r_[x[:, 0].mean(), x[pick, np.arange(1, x.shape[1])[:, None]].mean(1)]


def result(a):
    O, A, g = a.o, a.adni, Q.groups()
    names, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {b: dict(np.load(O / f"bias/{b}_0_side.npz")) for b in SETS}
    old = [np.load(A / f"stage384/bias/Rc_{r}_side.npz") for r in range(3)]
    gap = np.abs(np.stack([raw[f"Rc{r}"]["bias"] - old[r]["bias"] for r in range(3)]))
    whole = [dict(np.load(A / f"stage406/bias_run/bias/p8_c{s}_0_side.npz")) for s in SIX]
    was = json.loads((A / "stage406/bias.json").read_text())
    price = np.stack([x["price"] for x in [*raw.values(), *old, *whole]])
    arrays = {f"{arm}; {key}": np.stack([raw[b][key] @ w for b in blocks]) for arm, blocks in ARMS.items() for key in ("bias", "usual")} | {f"{WHOLE}; {key}": np.stack([x[key] @ w for x in whole]) for key in ("bias", "usual")}
    back = max(abs(p - q) for key in ("bias", "usual") for p, q in zip(arrays[f"{WHOLE}; {key}"][:, 0, names.index(MAIN)], was["arms"][f"p8_c_{key}"]["copies"]))
    gates = {"B1 region codes against stage 384, all the new people (decides)": float(gap[:, 0].max()), "B1 in every resample (for the record)": float(gap.max()), "B1 line": Q.KEEP_BIAS,
             "B2 stage 406's six contrastive networks from their pieces": back, "B2 line": 1e-9, "the same studies, largest distance": float(np.abs(price - price[0]).max())}
    (O / "gates.json").write_text(json.dumps(gates, indent=1))
    if not (gap[:, 0].max() <= Q.KEEP_BIAS and back <= 1e-9 and gates["the same studies, largest distance"] <= 1e-9):
        raise SystemExit(f"A GATE FAILS: {gates}")
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("A GATE FAILS: not finite")
    np.savez(O / "bias_draws.npz", groups=np.array(names), **arrays)
    at = names.index(MAIN)
    out = {"gates": gates, "nothing adjusted": float(price[0, 0] @ w[:, at]), "questions": {}, "described": {}, "arms": {}}

    def less(new, old, key, i, one=False):
        """Bias of old minus bias of new: above 0, new leaves less."""
        x, y = (arrays[f"{k}; {key}"][: 1 if one else None, :, i] for k in (new, old))
        return V.ends(drawn(y, DRAW.get(old, 0)) - drawn(x, DRAW.get(new, 0)))

    for key, label in (("bias", "gentler"), ("usual", "usual")):
        for q, new, old, one_only in (("1 regions: 8 mm against own codes", "regions 8 mm", "regions codes", False), ("2a regions: contrastive against untrained, 8 mm", "regions 8 mm", "regions untrained 8 mm", False),
                                      ("2b whole brain: contrastive against own starts, 8 mm", WHOLE, "whole brain untrained 8 mm", False), ("regions against whole brain, 8 mm", "regions 8 mm", WHOLE, False),
                                      ("regions: contrastive against autoencoder, 8 mm, seed 42", "regions 8 mm", "regions autoencoder 8 mm", True), ("regions: contrastive against autoencoder, codes, seed 42", "regions codes", "regions autoencoder codes", True),
                                      ("regions autoencoder: 8 mm against own codes, seed 42", "regions autoencoder 8 mm", "regions autoencoder codes", True), ("SimCLR against regions 8 mm", "SimCLR", "regions 8 mm", False),
                                      ("regions untrained 8 mm against contrastive codes", "regions untrained 8 mm", "regions codes", False)):
            v = less(new, old, key, at, one_only)
            x, y = (arrays[f"{k}; {key}"][:, 0, at] for k in (new, old))
            entry = {"less by": v, "copies": (y - x).tolist() if len(x) == len(y) and DRAW.get(new) == DRAW.get(old) and not one_only else None, "groups": {n: less(new, old, key, i, one_only) for i, n in enumerate(names)}}
            if q[0] in "12":
                out["questions"][f"{q}; {label}"] = entry | {"word": V.word3(v)}
            else:
                out["described"][f"{q}; {label}"] = entry
    for k, x in arrays.items():
        arm = k.split("; ")[0]
        out["arms"][k] = {n: V.ends(drawn(x[:, :, i], DRAW.get(arm, 0))) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()}
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    f3 = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = [json.dumps(gates), f"nothing adjusted {out['nothing adjusted']:.3f}", ""]
    for part in ("questions", "described"):
        for k, v in out[part].items():
            lines += [f"{k}: {v.get('word', '')} less by {f3(v['less by'])}" + (" copies " + " ".join(f"{x:+.4f}" for x in v["copies"]) if v["copies"] else ""), "     " + "; ".join(f"{n} {f3(x)}" for n, x in v["groups"].items() if n != MAIN)]
        lines.append("")
    lines += [f"{k}: {v[MAIN][0]:.3f} [{v[MAIN][1]:.3f}, {v[MAIN][2]:.3f}], {v[MAIN][0] / out['nothing adjusted']:.0%} of nothing adjusted; copies " + " ".join(f"{x:.3f}" for x in v["copies"]) for k, v in out["arms"].items()]
    text = "\n".join(lines) + "\n"
    (O / "bias.txt").write_text(text)
    print(text + "BIAS RESULT", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("start", "bias", "result"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    {"start": start, "bias": bias, "result": result}[a.cmd](a)


if __name__ == "__main__":
    import bias408  # so that workers load these functions by name

    bias408.main()
