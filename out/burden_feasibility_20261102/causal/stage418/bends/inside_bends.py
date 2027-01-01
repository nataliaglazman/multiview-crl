"""Part S (RULES_S.md). Processor only, group numbers only.   python inside_bends.py layer|read|result O --adni A [--jobs J]
O is the folder of the five readings: the products of D (t512N), of the 8 mm layers c42m.. and e42m.., and the readings of this morning are there. New names: u42m.. (untrained), and NAME= (the block at spread 1,024 a person)."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

SEEDS, SIZE, EDGE = (42, 1, 2), 1024.0, 96
NEXT = {42: 1, 1: 2, 2: 42}
WORDS = {"D": "fine detail", "c": "contrastive inside", "e": "autoencoder inside", "u": "untrained inside", "c2": "a second contrastive inside"}


def layer(a):
    """The untrained networks' 8 mm layer, as five418.codes makes the trained ones'; and every block of part S at one total spread."""
    from types import SimpleNamespace

    import torch

    import layers409 as L
    import levels_real418 as J
    import read384 as Q
    import score418u as U
    import warm

    O, A, checks = a.o, a.adni, {}
    p, ids = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str)
    if not np.array_equal(np.concatenate([np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in L.SPLITS]), ids):
        raise SystemExit("A CHECK FAILS: other people")
    sizes = [len(np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True)) for s in L.SPLITS]
    val = slice(sizes[0], sizes[0] + sizes[1])
    labels = np.load(A / "stage212/parcels212.npz")["GEO256"]
    count, m, on, cell = labels.max() + 1, EDGE // 4, labels >= 0, np.arange(EDGE) // 4
    at = (cell[:, None, None] * m + cell[None, :, None]) * m + cell[None, None, :]
    share = np.bincount(labels[on].astype(np.int64) * m**3 + at[on], minlength=count * m**3).reshape(count, -1).astype(np.float64)
    share = torch.as_tensor(share / np.maximum(share.sum(1, keepdims=True), 1), dtype=torch.float32)
    scans = [np.concatenate([np.load(A / f"bank_n4_96/{s}_{v}.npy", mmap_mode="r") for s in L.SPLITS]) for v in L.VIEWS]

    def through(states):
        codes, eights = [], []
        for v in range(2):
            net, code, out = U.network(states[v]), [], []
            with torch.no_grad():
                for i in range(0, len(scans[v]), 16):
                    eight = net[:4](torch.from_numpy(np.asarray(scans[v][i:i + 16], np.float32))[:, None])
                    out.append((eight.flatten(2) @ share.T).transpose(1, 2).flatten(1).numpy())
                    code.append(net[4:](eight).numpy())
            codes.append(np.concatenate(code)), eights.append(np.concatenate(out))
        return codes, eights

    # the program has to give a trained network's saved layer again
    f = U.base_file(A, "c42")
    state = torch.load(A / "runs" / f.stem.rsplit("_step", 1)[0] / "model_20000.pt", map_location="cpu")["model"]
    _, eights = through([{k.removeprefix(q): w for k, w in state.items() if k.startswith(q)} for q in ("encoder.net.", "encoder_v1.net.")])
    with np.load(O / "local/gram_c42m.npz") as d:
        for v in range(2):
            k, _ = J.product(eights[v][p.rows], p.folds, True)
            checks[f"the saved layer again, scan {v}"] = float(np.abs(k - d[f"all_{v}"]).max() / np.abs(d[f"all_{v}"]).max())
    if not max(checks.values()) <= 1e-4:
        raise SystemExit(f"A CHECK FAILS: {checks}")
    for s in SEEDS:
        model = SimpleNamespace(encoder=None, encoder_v1=None)
        warm.ae_arm(model, s, 2, EDGE, 512)
        warm.cut_residual_channel(model)
        codes, eights = through([q.net.state_dict() for q in (model.encoder, model.encoder_v1)])
        one, two = (x[val].astype(np.float64) for x in codes)
        here = float(np.nanmean(np.abs(((one - one.mean(0)) * (two - two.mean(0))).mean(0) / (one.std(0) * two.std(0)))))
        for k in "ce":
            log = json.loads((A / "runs" / U.base_file(A, f"{k}{s}").stem.rsplit("_step", 1)[0] / "report.json").read_text())["history"][0]
            checks[f"start {s}, distance to what {k} logged"] = abs(here - log["heldout"]["cross_view_code_r"])
            if log["step"] != 0 or not checks[f"start {s}, distance to what {k} logged"] <= 1e-3:
                raise SystemExit(f"A CHECK FAILS: the rebuilt start of seed {s}: {checks}")
        J.save(O, f"u{s}m", eights, p, long=True)
    for b in ("t512N", *(f"{k}{s}m" for k in "ceu" for s in SEEDS)):
        with np.load(O / f"local/gram_{b}.npz") as d:
            k = [d["all_0"], d["all_1"]]
        size = np.array([sum(np.diag(x[i])[fit].mean() for x in k) for i, (fit, _) in enumerate(p.folds)])   # squared length a person, both scans, over the people that the reader is fitted on
        np.savez(O / f"local/gram_{b}=.npz", **{f"all_{v}": k[v] * (SIZE / size)[:, None, None] for v in range(2)}, **{f"all_{v}_columns": np.full(5, SIZE / 2) for v in range(2)})
        checks[f"spread before, {b}"] = float(size.mean())
    (O / "S_checks.json").write_text(json.dumps(checks, indent=1))
    print("LAYER DONE", flush=True)


def sets():
    out = {"t512N": ["t512N"], "t512N=": ["t512N="]}
    for s in SEEDS:
        c, e, u = (f"{k}{s}m=" for k in "ceu")
        out |= {f"{k}{s}m": [f"{k}{s}m"] for k in "ceu"}
        out |= {"+".join(b): b for b in (["t512N=", c], ["t512N=", e], ["t512N=", u], [c, e], [c, f"c{NEXT[s]}m="])}
    return out


def one(O, name, how):
    import local418 as D

    D.SETS[name] = sets()[name]
    D.bias_one(O, name) if how == "bias" else D.read_one(O, name, how)


def read(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(one)(a.o, n, h) for n in sets() for h in ("side", "bias"))
    print("READ DONE", flush=True)


def result(a):
    import all371 as X
    import levels_real418 as J
    import local418 as D
    import read384 as Q
    import read406 as V
    import score418u as U

    O, A, main, f3 = a.o, a.adni, X.weights(X.COUNTS), lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    faint = np.isin(X.NAMES, json.loads((Path(U.__file__).parent / "groups419.json").read_text())["groups"]["faint"])
    zero, ten = np.zeros(253), np.zeros(10)
    w = {"R2": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "faint": np.r_[zero, faint / faint.sum(), ten], "lesion": np.r_[(np.array(X.NAMES) == D.LESION).astype(float), zero, ten]}
    r = lambda n, c: (1 - np.load(O / f"reads/{n}_side.npy")) @ w[c]
    price = np.load(A / "stage384/bias/Rc_0_side.npz")["price"]

    def b(n, k):
        d = np.load(O / f"bias/{n}_0_side.npz")
        if np.abs(d["price"] - price).max() > 1e-9:
            raise SystemExit("A CHECK FAILS: other studies")
        return d[k] @ main

    checks, lines, js = json.loads((O / "S_checks.json").read_text()), [], {}
    again = {"D": float(r("t512N", "R2")[0]), **{k: float(np.mean([r(f"{k}{s}m", "R2")[0] for s in SEEDS])) for k in "ce"}}
    good = all(abs(again[k] - x) <= .002 for k, x in (("D", .319), ("c", .309), ("e", .246)))
    lines += [f"CHECK FIRST: this morning's numbers again: D {again['D']:.4f} (.319), contrastive inside {again['c']:.4f} (.309), autoencoder inside {again['e']:.4f} (.246): {'PASSES' if good else 'FAILS'}", "checks: " + json.dumps(checks)]
    pair = lambda x, y, s: f"{x}{s}m=+" + (f"{y}{s}m=" if y != "c2" else f"c{NEXT[s]}m=") if x != "D" else f"t512N=+{y}{s}m="
    rows = {"D": lambda s: "t512N", "D, equal spread": lambda s: "t512N=", **{f"{k}": lambda s, k=k: f"{k}{s}m" for k in "ceu"}, **{f"D+{k}": lambda s, k=k: pair("D", k, s) for k in "ceu"}, "c+e": lambda s: pair("c", "e", s), "c+c2": lambda s: pair("c", "c2", s)}
    lines += ["", "row | R2 of 253 measures, both scans (each copy) | own part | faintest third | lesion load | bias, usual | gentler"]
    for n, f in rows.items():
        each = [float(r(f(s), "R2")[0]) for s in SEEDS]
        rest = [float(np.mean([r(f(s), c)[0] for s in SEEDS])) for c in ("own", "faint", "lesion")] + [float(np.mean([b(f(s), k)[0] for s in SEEDS])) for k in ("usual", "bias")]
        js[n] = {"R2": each, "own, faint, lesion, usual bias, gentler": rest}
        lines.append(f"{' + '.join(WORDS.get(q, q) for q in n.split('+'))} | {np.mean(each):.3f} ({', '.join(f'{x:.3f}' for x in each)}) | " + " | ".join(f"{x:.3f}" for x in rest))
    lines.append("")
    held = {}
    for rule, x, y in (("s1", "D+c", "D, equal spread"), ("s2", "D+c", "D+e"), ("s3", "D+c", "D+u"), ("", "D+e", "D, equal spread"), ("", "D+u", "D, equal spread"), ("", "c+e", "c+c2")):
        each = [V.ends(r(rows[x](s), "R2") - r(rows[y](s), "R2")) for s in SEEDS]
        ok = [v[0] >= .015 and v[1] > 0 for v in each]
        if rule:
            held[rule] = all(ok)
        over = lambda f: V.ends(J.drawn(np.stack([f(rows[x](s)) - f(rows[y](s)) for s in SEEDS])))
        more = {c: over(lambda n: r(n, c)) for c in w} | {"less bias": over(lambda n: -b(n, "usual")), "gentler": over(lambda n: -b(n, "bias"))}
        js[f"{x} against {y}"] = {"each": each, "mean": more}
        lines.append(f"{rule + ': ' if rule else ''}{x} against {y}: {'; '.join(map(f3, each))}: {sum(ok)} of 3" + (f" {'HOLDS' if all(ok) else 'FAILS'}" if rule else "") + "\n    mean of the copies: " + "; ".join(f"{c} {f3(v)}" for c, v in more.items()))
    verdict = "contrastive learning sees things in the scan that neither simple filters nor an autoencoder see" if all(held.values()) else "beside simple filters the inside of the network adds nothing worth having" if not held["s1"] else \
        "both networks add to simple filters, contrastive not clearly more" if not held["s2"] else "s3 fails: an untrained network's inside adds as much"
    lines += ["", f"VERDICT: {verdict if good else 'NONE: the check fails'}", "Known limit: the 8 mm layer was picked on these 272 people."]
    (O / "S_result.json").write_text(json.dumps({"held": held, "again": again, **js}, indent=1))
    (O / "S_result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    import inside_bends   # so that workers load these functions by name

    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("layer", "read", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    getattr(inside_bends, a.what)(a)
