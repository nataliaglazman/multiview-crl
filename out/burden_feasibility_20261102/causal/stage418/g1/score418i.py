"""Stage 418, attempt G1 (rules: RULES_I.md): the answer. The codes of the networks on the 253 real measures, with stage 384's reader and bias code by way of levels_real418.py (its finished folder gives the old sets). Processor only.
  python score418i.py untrained O --adni A                         codes of the networks before training (one row a person: they stay on the cluster)
  python score418i.py sets|reads|bias|result O --adni A --old FOLDER_OF_RULES_J [--jobs J]"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

HOWS, STEPS, END = ("T1", "FLAIR", "side"), (2000, 4000, 8000, 20000), 20000
WHAT = {"a": "three levels turned up, moved apart", "b": "as they are, no moves", "c": "three levels turned up, no moves", "d": "three levels, not turned up, no moves", "e": "as c, people mixed", "s": "three levels turned up, moved together"}
TAGS = {("lev", "", "j1p5"): "a", ("raw", "", "j0"): "b", ("lev", "", "j0"): "c", ("pla", "", "j0"): "d", ("lev", "mix", "j0"): "e", ("lev", "", "j1p5same"): "s"}
BASE = "w42"   # stage 415's own seed 42; w is its letter here
KEPT = {"D1 three levels, loudest": "d1N", "(a) patterns, as they are": "asN", "(d) one match, seed 42": "c42", "(d) one match, seed 1": "c1", "(d) one match, seed 2": "c2"}


def found(A):
    """{name: file} of every exported code: g<arm><seed>_<step>, w for stage 415's; and the untrained ones."""
    out = {}
    for f in sorted((A / "stage418i/exports").glob("*.npz")) + sorted((A / "stage418i/before").glob("*.npz")):
        m = re.search(r"_(lev|pla|raw)418(mix)?_small256w4_c512_20k_(j1p5same|j1p5|j0)_aeenc_scanonly_s(\d+)_step(\d+)$", f.stem)
        out[f"g{TAGS[m[1], m[2] or '', m[3]]}{m[4]}_{int(m[5])}" if m else f.stem] = f   # g: the KEPT codes have names like c42 too
    for f in [*sorted((A / "stage415/exports").glob("*_step20000.npz")), *sorted((A / "stage418i/exports415").glob("*.npz"))]:
        m = re.search(r"predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s(\d+)_step(\d+)$", f.stem)
        out[f"w{m[1]}_{int(m[2])}"] = f
    return out


def untrained(a):
    """The start of seed 42's networks with one and with three channels, on the scans that each of them sees."""
    import torch

    import run418   # with stage 418i's folder first on the path, so warm is the trainer's
    import warm

    A, bank = a.adni, str(a.adni / "bank_n4_96")
    (A / "stage418i/before").mkdir(exist_ok=True)
    for name, folder in (("before_raw", "asis"), ("before_lev", "input"), ("before_pla", "input_plain")):
        out = A / f"stage418i/before/{name}.npz"
        if out.exists():
            continue
        base = warm.Bank if folder == "asis" else run418.input_bank(warm.Bank, A / "stage418i" / folder)
        torch.manual_seed(42)
        model = warm.T.build_encoder(warm.run_args())
        pool = warm.ae_arm(model, 42, 2, a.edge, 512)
        warm.cut_residual_channel(model)
        if folder != "asis":
            run418.wider(model, 3, 42)
        model.eval(), pool.eval()
        got = {}
        for s in ("train", "val", "test"):
            with torch.no_grad():
                got[f"code_{s}"] = np.stack(warm.features(model, base(bank, s, "t1", None, False, real=True), "cpu", pool=pool)["code"]).astype(np.float32)
            got[f"ids_{s}"] = np.load(f"{bank}/{s}_ids.npy", allow_pickle=True).astype(str)
        np.savez(out.with_name(f".{name}.npz"), **got)
        out.with_name(f".{name}.npz").rename(out)
    print("UNTRAINED", flush=True)


def sets(a):
    import levels_real418 as J
    import read384 as Q

    O, A = a.o, a.adni
    if not (a.old / "result.json").exists() or not (a.old / "logs/result.done").exists():
        raise SystemExit("the job of RULES_J.md has not ended well")
    for folder in ("local", "reads", "bias"):
        (O / folder).mkdir(exist_ok=True)
        for f in (a.old / folder).iterdir():
            if f.is_file() and not (O / folder / f.name).exists():
                (O / folder / f.name).symlink_to(f.resolve())
    p, everyone, new = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str), found(A)
    for name, f in new.items():
        if (O / f"local/gram_{name}.npz").exists():
            continue
        code, who = Q.code_file(f)
        if not np.array_equal(np.concatenate(who), everyone) or code.shape != (2, len(everyone), 512):
            raise SystemExit(f"{name}: a code of other people, or another size")
        J.save(O, name, list(code), p)
    (O / "names.json").write_text(json.dumps(sorted(new)))
    print("SETS", len(new), flush=True)


def read_one(O, name, how):
    import levels_real418 as J

    J.SETS[name] = [name]
    J.read_one(O, name, how)


def bias_one(O, name):
    import levels_real418 as J

    J.SETS[name] = [name]
    J.bias_one(O, name)


def names_of(O):
    return json.loads((O / "names.json").read_text())


def last(names):
    return [n for n in names if n.endswith(f"_{END}")]


def reads(a):
    from joblib import Parallel, delayed

    names = names_of(a.o)
    Parallel(n_jobs=a.jobs)(delayed(read_one)(a.o, n, h) for n in names for h in HOWS)
    print("READS", len(names) * 3, flush=True)


def bias(a):
    from joblib import Parallel, delayed

    names = last(names_of(a.o))
    Parallel(n_jobs=a.jobs)(delayed(bias_one)(a.o, n) for n in names)
    print("BIAS", len(names), flush=True)


def word(v, line):
    return "HELPS" if v[0] >= line and v[1] > 0 else "DOES NOT HELP" if v[0] < line else "CAN'T TELL"


def result(a):
    import all371 as X
    import levels_real418 as J
    import read384 as Q
    import read406 as V

    O, A, names = a.o, a.adni, names_of(a.o)
    have = {n.rsplit("_", 1)[0] for n in last(names)}
    read = {(n, h): 1 - np.load(O / f"reads/{n}_{h}.npy") for n in [*names, *KEPT.values()] for h in HOWS}
    raw = {n: dict(np.load(O / f"bias/{n}_0_side.npz")) for n in [*last(names), *KEPT.values()]}
    far = {"studies": max(float(np.abs(x["price"] - np.load(A / "stage384/bias/Rc_0_side.npz")["price"]).max()) for x in raw.values()), "stage 415, reading": 0.0, "stage 415, bias": 0.0}
    for s in (42, 1, 2):
        with np.load(A / f"stage415/parts/me{s}.npz") as d:
            far["stage 415, reading"] = max(far["stage 415, reading"], *(float(np.abs(1 - d[h][:, :253] - read[f"w{s}_{END}", h][:, :253]).max()) for h in HOWS))
        with np.load(A / f"stage415/bias_run/bias/me{s}_0_side.npz") as d:
            far["stage 415, bias"] = max(far["stage 415, bias"], *(float(np.abs(d[k] - np.load(A / f"stage418k/bias/w{s}_0_T1.npz")[k]).max()) for k in ("bias", "usual")))
    if not (far["studies"] <= 1e-9 and far["stage 415, reading"] <= 1e-4 and far["stage 415, bias"] <= Q.KEEP_BIAS and all(np.isfinite(x).all() for x in read.values()) and all(np.isfinite(x[k]).all() for x in raw.values() for k in ("bias", "usual"))):
        raise SystemExit(f"A CHECK FAILS: {far}")
    groups, main = json.loads((Path(__file__).resolve().parent / "groups419.json").read_text())["groups"], X.weights(X.COUNTS)
    zero, ten = np.zeros(253), np.zeros(10)
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, np.isin(X.NAMES, groups["faint"]) / len(groups["faint"]), ten], "own size, four ventricles": np.r_[zero, zero, [.25] * 4, [0] * 6], "own size, six grey": np.r_[zero, zero, [0] * 4, [1 / 6] * 6]}
    if set(KEPT.values()) & have:
        raise SystemExit("two codes have one name")
    r = lambda n, c="whole", h="side": read[n if "_" in n or n in KEPT.values() else f"{n}_{END}", h] @ columns[c]
    b = lambda n, how="usual": raw[n if n in KEPT.values() else f"{n}_{END}"][how] @ main
    out = {"checks": far, "ruled": {}, "against stage 415's seed 42": {}, "described": {}, "networks": {}}
    two = lambda f, plus, minus: V.ends(np.mean([f(n) for n in plus], 0) - np.mean([f(n) for n in minus], 0))
    if {"ga42", "gb42", "gc42"} <= have:
        for q, plus, minus in (("INPUT", ("ga42", "gc42"), (BASE, "gb42")), ("MOVES (above 0: none is better)", ("gb42", "gc42"), (BASE, "ga42"))):
            v, own, less = two(r, plus, minus), two(lambda n: r(n, "own"), plus, minus), two(b, minus, plus)
            out["ruled"][q] = {"R2 of the 253": v, "word": word(v, .015), "own variation": own, "own variation, word": word(own, .015), "less bias by": less, "bias, word": word(less, .02), "own, faint third": two(lambda n: r(n, "own, faint third"), plus, minus),
                               "gentler": two(lambda n: b(n, "bias"), minus, plus), **{f"R2, {h}": two(lambda n: r(n, "whole", h), plus, minus) for h in HOWS[:2]}}
        out["described"]["INPUT and MOVES together: c - a - b + stage 415's"] = V.ends(r("gc42") - r("ga42") - r("gb42") + r(BASE))
    for x, y in (("gd42", "gc42"), ("ge42", "gc42"), ("gs42", "gc42")):
        if {x, y} <= have:
            out["described"][f"{x} minus {y}, whole; own; less bias by"] = [V.ends(r(x) - r(y)), V.ends(r(x, "own") - r(y, "own")), V.ends(b(y) - b(x))]
    for n in sorted(h for h in have if h[0] != "w" and h.endswith("42")):
        v = V.ends(r(n) - r(BASE))
        out["against stage 415's seed 42"][n] = {"what": WHAT[n[1]], "R2 of the 253": v, "goes on": bool(v[0] >= .015 and v[1] > 0), "own variation": V.ends(r(n, "own") - r(BASE, "own")), "less bias by": V.ends(b(BASE) - b(n))}
    three = [k for k in WHAT if {f"g{k}{s}" for s in (42, 1, 2)} <= have]
    for k in three:
        pair = lambda f: V.ends(J.drawn(np.stack([f(f"g{k}{s}") for s in (42, 1, 2)]) - np.stack([f(f"w{s}") for s in (42, 1, 2)])))
        v, own, less = pair(r), pair(lambda n: r(n, "own")), [-x for x in pair(b)]
        less = [less[0], less[2], less[1]]
        out["ruled"][f"MAIN CHECK, three seeds of {k} ({WHAT[k]})"] = {"R2 of the 253": v, "word": word(v, .015), "own variation": own, "own variation, word": word(own, .015), "less bias by": less, "bias, word": word(less, .02), "each pair": [float((r(f"g{k}{s}") - r(f"w{s}"))[0]) for s in (42, 1, 2)]}
    for n in [*names, *KEPT.values()]:
        out["networks"][n] = {**{f"{c}, {h}": float(r(n, c, h)[0]) for c in columns for h in HOWS}, **({"bias, usual": float(b(n.rsplit("_", 1)[0] if n not in KEPT.values() else n)[0]), "bias, gentler": float(b(n.rsplit("_", 1)[0] if n not in KEPT.values() else n, "bias")[0])} if n in raw else {})}
    heart = {}
    for f in sorted((A / "stage418i/curves").glob("*.json")):
        d = json.loads(f.read_text())
        pick = lambda curve: {x["step"]: {"new people": x["small"]["validation"]["right"], "training people": x["small"]["training"]["right"], "whole match, new": x["matched"]} for x in curve if x["step"] in STEPS}
        heart[f"g{f.stem}"] = pick(d["curve"])
        heart[f"w{f.stem[1:]}"] = pick(d["partner"])
    out["small matches right"] = heart
    (O / "result.json").write_text(json.dumps(out, indent=1))
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines = [json.dumps(far)]
    for q, v in out["ruled"].items():
        lines += [f"{q}: {v['word']}: {f3(v['R2 of the 253'])}; own variation {v['own variation, word']} {f3(v['own variation'])}; less bias by {v['bias, word']} {f3(v['less bias by'])}" + ("; pairs " + " ".join(f"{x:+.3f}" for x in v["each pair"]) if "each pair" in v else "")]
    lines += [f"{n} ({v['what']}) against stage 415's seed 42: {f3(v['R2 of the 253'])}{' GOES ON' if v['goes on'] else ''}; own {f3(v['own variation'])}; less bias by {f3(v['less bias by'])}" for n, v in out["against stage 415's seed 42"].items()]
    lines += [f"{k}: " + ("; ".join(map(f3, v)) if isinstance(v[0], list) or isinstance(v[0], tuple) or isinstance(v[0], np.ndarray) else f3(v)) for k, v in out["described"].items()]
    lines += ["", "code_step | " + " | ".join(columns) + " (R2 from T1, FLAIR, both) | bias usual | gentler"]
    lines += [f"{n} | " + " | ".join(", ".join(f"{v[f'{c}, {h}']:.3f}" for h in HOWS) for c in columns) + (f" | {v['bias, usual']:.3f} | {v['bias, gentler']:.3f}" if "bias, usual" in v else "") for n, v in out["networks"].items()]
    lines += ["", "small matches right among 32: training people / new people / whole match, new people; steps " + ", ".join(map(str, STEPS))]
    lines += [f"{n}: " + "  ".join(f"{x['training people']:.2f}/{x['new people']:.2f}/{x['whole match, new']:.2f}" for x in v.values()) for n, v in heart.items()]
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("untrained", "sets", "reads", "bias", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--old", type=Path)
    q.add_argument("--jobs", type=int, default=8)
    q.add_argument("--edge", type=int, default=96)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)


if __name__ == "__main__":
    import score418i  # so that workers load these functions by name

    score418i.main()
