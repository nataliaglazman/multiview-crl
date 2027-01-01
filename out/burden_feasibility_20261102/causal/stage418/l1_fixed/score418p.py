"""Stage 418, attempt L (rules: RULES_L.md): the answer. The networks' codes on the 253 real measures, with the reader and bias code of RULES_LOCAL.md's job, whose finished folder gives the old sets. Processor only.
  python score418p.py sets|reads|bias|scanner|result O --adni A --old FOLDER_OF_RULES_LOCAL [--jobs J]"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

import layers409 as L
import levels_real418 as J
import local418 as D
import read384 as Q
import read406 as V
import real_k418 as R

H, HOWS, SEEDS = Path(__file__).resolve().parent, J.HOWS, J.SEEDS
END, MATCH_TAU, SHUFFLES = 20000, .1, 20
ARMS = {("both", "4"): 1, ("both", "0"): 2, ("plain", "4"): 3, ("other", "4"): 5}
WHAT = {1: "match, small matches and aim", 2: "one match and aim", 3: "as 1, plain patterns as targets", 5: "as 1, only the other scan's numbers"}
BASE = {1: "w", 2: "c", 3: "w", 5: "w"}
BESIDE, STOP = ("t128N", "as128N"), {42: 14000, 1: 12000, 2: 6000}


def found(A):
    """{name: file}: p<arm>_<seed>_<step>."""
    out = {}
    for f in sorted((A / "stage418p/exports").glob("*.npz")):
        m = re.search(r"_aim(both|plain|other)418_small256w([04])_c512_20k_j1p5_aeenc_scanonly_s(\d+)_step(\d+)$", f.stem)
        out[f"p{ARMS[m[1], m[2]]}_{m[3]}_{int(m[4])}"] = f
    return out


def names_of(O):
    return json.loads((O / "names.json").read_text())


def last(names):
    return [n for n in names if n.endswith(f"_{END}")]


def counts(O):
    """{"p1_42": the name of the step that counts}: the lowest held-out loss (RULES_L.md's amendment)."""
    return {k: v["counts"] for k, v in json.loads((O / "steps.json").read_text()).items()}


def losses(code, numbers, say, batches):
    """The match loss (both directions added) and the aim's two errors on batches of 32 people, everything standardised over the batch as in training."""
    import torch
    from torch.nn import functional as F

    code, out, right = torch.as_tensor(code, dtype=torch.float32), [], torch.arange(32)
    for who in batches:
        z = code[:, who]
        z = (z - z.mean(1, keepdim=True)) / (z.std(1, keepdim=True) + 1e-6)
        s = F.normalize(z[0], dim=-1) @ F.normalize(z[1], dim=-1).T / MATCH_TAU
        y = numbers[who]
        out.append([float(F.cross_entropy(s, right) + F.cross_entropy(s.T, right)), *(float(((z[v] @ say[v][0].T + say[v][1] - y[:, say[v][2]]) ** 2).mean()) for v in range(2))])
    return np.mean(out, 0)


def choose(a, new, loaded, p):
    """For every network, the held-out losses at each saved step, on the 431 minus the 272 people whose measures are read; no moves, no label. The match loss on the trainer's own batches must be the trainer's."""
    import torch

    A, out, mine = a.adni, {}, np.setdiff1d(np.arange(L.N, len(next(iter(loaded.values()))[0])), p.rows[p.held])
    rng = np.random.default_rng(418)
    batches = [order[i:i + 32] for order in (rng.permutation(mine) for _ in range(SHUFFLES)) for i in range(0, len(mine) - 31, 32)]
    for name, f in sorted(new.items(), key=lambda x: (x[0].rsplit("_", 1)[0], int(x[0].rsplit("_", 1)[1]))):
        run, step = f.stem.rsplit("_step", 1)
        arm = int(name[1])
        with np.load(A / f"stage418p/targets_{'plain' if arm == 3 else 'local'}.npz") as d:
            numbers = torch.as_tensor(np.concatenate([d["train"], d["rest"]]), dtype=torch.float32)
        half = numbers.shape[1] // 2
        kept = torch.load(A / "runs" / run / f"model_{step}.pt", map_location="cpu")["small"]
        columns = [slice(None)] * 2 if arm != 5 else [slice(half, None), slice(half)]
        say = [(kept[f"say.{v}.weight"], kept[f"say.{v}.bias"], columns[v]) for v in range(2)]
        report = json.loads((A / "runs" / run / "report.json").read_text())
        if str(report["args"].get("tau")) not in ("None", str(MATCH_TAU)):
            raise SystemExit(f"{name}: another temperature")
        n_val = int(next(r for r in report["history"] if r["step"] == int(step))["heldout"]["subjects"])
        theirs = next(r for r in report["history"] if r["step"] == int(step))["heldout"]["heldout_loss"]
        same = losses(loaded[name], numbers, say, [np.arange(L.N + i, L.N + i + 32) for i in range(0, n_val - 31, 32)])[0]
        if abs(same - theirs) > .002:
            raise SystemExit(f"{name}: the held-out match loss is {same:.4f}, the trainer's {theirs:.4f}")
        match, t1, flair = losses(loaded[name], numbers, say, batches)
        out.setdefault(name.rsplit("_", 1)[0], {"people": len(mine), "steps": {}})["steps"][int(step)] = {"match": float(match), "aim T1": float(t1), "aim FLAIR": float(flair), "sum": float(match + 4 * (t1 + flair)), "match, the trainer's": theirs}
    for k, v in out.items():
        v["step"] = min(v["steps"], key=lambda s: v["steps"][s]["sum"])
        v["counts"] = f"{k}_{v['step']}"
    (a.o / "steps.json").write_text(json.dumps(out, indent=1))
    print("STEPS " + "; ".join(f"{k}: {v['step']}" for k, v in out.items()), flush=True)


def link(old, O):
    for folder in ("local", "reads", "bias"):
        (O / folder).mkdir(exist_ok=True)
        for f in (old / folder).iterdir():
            if f.is_file() and not (O / folder / f.name).exists():
                (O / folder / f.name).symlink_to(f.resolve())


def sets(a):
    O, A = a.o, a.adni
    if not (a.old / "result.json").exists() or not (a.old / "logs/result.done").exists():
        raise SystemExit("the job of RULES_LOCAL.md has not ended well")
    (O / "local").mkdir(exist_ok=True)
    everyone, new, keep, new_base = np.load(A / "stage384/ids.npy").astype(str), found(A), {}, {}
    codes = dict(new)
    for s in SEEDS:
        if any(n.endswith(f"_{s}_{END}") for n in new):
            codes[f"w{s}"] = A / R.SMALL.format(s)
            codes[f"c{s}"] = A / J.CODES["c"][0] / "exports" / J.FILE.format(J.CODES["c"][1], s)
            for b in "wc":   # the bases where stage 333's runs had their lowest held-out loss (saved by stages 333 and 415)
                f = str(codes[f"{b}{s}"]).replace("_step20000", f"_step{STOP[s]:05d}")
                new_base[f"{b}{s}early"] = Path(f)
    codes |= new_base
    loaded = {}
    for name, f in codes.items():
        code, who = Q.code_file(f)
        if not np.array_equal(np.concatenate(who), everyone) or code.shape != (2, len(everyone), 512) or not np.isfinite(code).all():
            raise SystemExit(f"{name}: a code of other people, another size, or not finite")
        loaded[name] = code
        if name in new or name[0] in "wc":
            keep |= {f"{name}_{v}": code[v][L.N:] for v in range(2)}
    pre = Q.people_of(a.old, "all")
    choose(a, new, {k: loaded[k] for k in new}, pre)
    np.savez(O / "local/new_people.npz", **keep)   # before the old folder is linked: the scanner check reads these codes. One row a person: stays on the cluster
    link(a.old, O)
    p = Q.people_of(O, "all")
    for name in [*new, *new_base]:
        J.save(O, name, list(loaded[name]), p)
    (O / "names.json").write_text(json.dumps(sorted(new, key=lambda n: (n.rsplit("_", 1)[0], int(n.rsplit("_", 1)[1]))) + sorted(new_base)))
    print("SETS", len(new) + len(new_base), "; ".join(f"{k} counts at step {v.rsplit('_', 1)[1]}" for k, v in counts(O).items()), flush=True)


def read_one(O, name, how):
    D.SETS[name] = [name]
    D.read_one(O, name, how)


def lesion_one(O, name, how):
    D.SETS[name] = [name]
    D.lesion_one(O, name, how)


def bias_one(O, name):
    D.SETS[name] = [name]
    D.bias_one(O, name)


def reads(a):
    from joblib import Parallel, delayed

    names = names_of(a.o)
    Parallel(n_jobs=a.jobs)(delayed(f)(a.o, n, h) for f in (read_one, lesion_one) for n in names for h in HOWS)
    print("READS", 2 * len(names) * 3, flush=True)


def bias(a):
    from joblib import Parallel, delayed

    names = sorted({*last(names_of(a.o)), *counts(a.o).values(), *(n for n in names_of(a.o) if n.endswith("early"))})
    Parallel(n_jobs=a.jobs)(delayed(bias_one)(a.o, n) for n in names)
    print("BIAS", len(names), flush=True)


def scanner(a):
    D.scanner(a)


def word(v, line):
    return "HELPS" if v[0] >= line and v[1] > 0 else "DOES NOT HELP" if v[0] < line else "CAN'T TELL"


def result(a):
    import all371 as X

    O, A, names = a.o, a.adni, names_of(a.o)
    ends = {(int(k[1]), int(k.split("_")[1])): n for k, n in counts(O).items()}
    done = {key: f"p{key[0]}_{key[1]}_{END}" for key in ends}
    seeds = sorted({s for _, s in ends}, key=SEEDS.index)
    olds = [f"{b}{s}" for s in seeds for b in "wc"] + [f"{b}{s}+{x}" for s in seeds for b in "wc" for x in BESIDE]
    read = {(n, h): 1 - np.load(O / f"reads/{n}_{h}.npy") for n in [*names, *olds] for h in HOWS}
    flair = {(n, h): 1 - np.load(O / f"reads/wmh_{n}_{h}.npy")[:, 0] for n in [*names, *olds] for h in HOWS}
    raw = {n: dict(np.load(O / f"bias/{n}_0_side.npz")) for n in {*ends.values(), *done.values(), *olds, *(n for n in names if n.endswith("early"))}}
    far = {"studies": max(float(np.abs(x["price"] - np.load(A / "stage384/bias/Rc_0_side.npz")["price"]).max()) for x in raw.values()),
           "stage 415, reading": max(float(np.abs(1 - np.load(A / f"stage415/parts/me{s}.npz")[h][:, :253] - read[f"w{s}", h][:, :253]).max()) for s in seeds for h in HOWS)}
    if not (far["studies"] <= 1e-9 and far["stage 415, reading"] <= 1e-4 and all(np.isfinite(x).all() for x in (*read.values(), *flair.values())) and all(np.isfinite(x[k]).all() for x in raw.values() for k in ("bias", "usual"))):
        raise SystemExit(f"A CHECK FAILS: {far}")
    groups, main, lesion = json.loads((H / "groups419.json").read_text())["groups"], X.weights(X.COUNTS), (np.array(X.NAMES) == D.LESION).astype(float)
    zero, ten, kinds = np.zeros(253), np.zeros(10), R.tissue()
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, np.isin(X.NAMES, groups["faint"]) / len(groups["faint"]), ten], "lesion load, T1": np.r_[lesion, zero, ten],
               "own size, four ventricles": np.r_[zero, zero, [.25] * 4, [0] * 6], "own size, six grey": np.r_[zero, zero, [0] * 4, [1 / 6] * 6], **{f"whole, {k}": np.r_[v, zero, ten] for k, v in kinds.items()}, **{f"own, {k}": np.r_[zero, v, ten] for k, v in kinds.items()}}
    r = lambda n, c="whole", h="side": flair[n, h] if c == "lesion volume, FLAIR" else read[n, h] @ columns[c]
    b = lambda n, how="usual": raw[n][how] @ main
    cols, f3 = [*columns, "lesion volume, FLAIR"], lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    out, lines = {"checks": far, "ruled": {}, "beside": {}, "networks": {}, "training": {}}, [json.dumps(far)]
    for (arm, s), n in sorted(ends.items()):
        base = f"{BASE[arm]}{s}"
        for other in (base, *(f"{base}+{x}" for x in BESIDE), f"{base}early", *([done[arm, s]] if done[arm, s] != n else []), *(m for (k, t), m in ends.items() if t == s and k != arm)):
            v = {c: V.ends(r(n, c) - r(other, c)) for c in cols} | {f"whole, {h}": V.ends(r(n, "whole", h) - r(other, "whole", h)) for h in HOWS[:2]} | {"less bias by": V.ends(b(other) - b(n)), "gentler": V.ends(b(other, "bias") - b(n, "bias"))}
            out["ruled" if other == base else "beside"][f"L{arm} seed {s} against {other}"] = v
            if other == base:
                v["word"], v["bias, word"] = word(v["whole"], .015), J.word(v["less bias by"])
                v["step"] = int(n.rsplit("_", 1)[1])
                lines.append(f"L{arm} ({WHAT[arm]}), seed {s}, step {v['step']} (lowest held-out loss), against its base {base}: {v['word']}: {f3(v['whole'])}; bias {v['bias, word']}: {f3(v['less bias by'])}")
    for (arm, s), n in sorted(done.items()):   # the last step, described
        base = f"{BASE[arm]}{s}"
        out["beside"][f"L{arm} seed {s}, last step, against {base}"] = {c: V.ends(r(n, c) - r(base, c)) for c in cols} | {f"whole, {h}": V.ends(r(n, "whole", h) - r(base, "whole", h)) for h in HOWS[:2]} | {"less bias by": V.ends(b(base) - b(n)), "gentler": V.ends(b(base, "bias") - b(n, "bias"))}
    for arm in WHAT:
        if all((arm, s) in ends for s in SEEDS):
            for which in (SEEDS, SEEDS[1:]):
                pair = lambda f: V.ends(J.drawn(np.stack([f(ends[arm, s]) - f(f"{BASE[arm]}{s}") for s in which])))
                v, less = pair(r), [-x for x in pair(b)]
                less = [less[0], less[2], less[1]]
                out["ruled"][f"L{arm}, seeds {which}"] = {"whole": v, "word": word(v, .015), "own": pair(lambda n: r(n, "own")), "less bias by": less, "bias, word": J.word(less), "each pair": [float((r(ends[arm, s]) - r(f"{BASE[arm]}{s}"))[0]) for s in which]}
                lines.append(f"L{arm}, seeds {which}: {word(v, .015)}: {f3(v)}; bias {J.word(less)}: {f3(less)}")
    for n in [*names, *olds]:
        out["networks"][n] = {f"{c}, {h}": float(r(n, c, h)[0]) for c in cols for h in HOWS} | ({"bias, usual": float(b(n)[0]), "bias, gentler": float(b(n, "bias")[0])} if n in raw else {})
    show = ["whole", "own", "own, faint third", "lesion load, T1", "lesion volume, FLAIR", "own size, four ventricles", "own size, six grey"]
    lines += ["", "above 0: the first is better; both scans. less bias by; gentler; " + "; ".join(show)] + [f"{k}: " + "; ".join(f3(v[c]) for c in ("less bias by", "gentler", *show)) for q in ("ruled", "beside") for k, v in out[q].items() if "gentler" in v]
    lines += ["", "by tissue: whole / own variation   " + " | ".join(kinds)] + [f"{k}: " + " | ".join(f"{f3(v[f'whole, {g}'])} / {f3(v[f'own, {g}'])}" for g in kinds) for q in ("ruled", "beside") for k, v in out[q].items() if "gentler" in v]
    lines += ["", "code | bias usual | gentler | " + " | ".join(show) + "   (R2 from T1, FLAIR, both)"]
    lines += [f"{n} | " + (f"{v['bias, usual']:.3f} | {v['bias, gentler']:.3f}" if "bias, usual" in v else "- | -") + " | " + " | ".join(", ".join(f"{v[f'{c}, {h}']:.3f}" for h in HOWS) for c in show) for n, v in out["networks"].items()]
    for f in sorted((A / "stage418p/curves").glob("*.json")):
        d = json.loads(f.read_text())
        out["training"][f.stem] = {k: d[k] for k in ("small matches, aim T1, aim FLAIR",)} | {q: {x["step"]: x["matched"] for x in d[c]} for q, c in (("matched, new people", "curve"), ("matched, new people, base", "partner"))}
        lines += ["", f"training of L{f.stem}: {json.dumps(out['training'][f.stem])}"]
        lines.append("    base, held-out match loss: " + "; ".join(f"{x['step']}: {x['heldout_loss']:.3f}" for x in d["partner"] if x["step"] and "heldout_loss" in x))
    out["held-out"] = json.loads((O / "steps.json").read_text())
    for k, v in out["held-out"].items():
        lines += ["", f"held-out losses of {k}, {v['people']} people who are not read, no moves; the step that counts: {v['step']}", "    step: sum = match + 4 x (aim T1 + aim FLAIR)"] + [f"    {s}: {x['sum']:.3f} = {x['match']:.3f} + 4 x ({x['aim T1']:.3f} + {x['aim FLAIR']:.3f})" for s, x in v["steps"].items()]
    out["scanner"] = json.loads((O / "scanner.json").read_text())
    lines += ["", "how well the scanner can be told, new people, balanced accuracy: T1, FLAIR, both (highest of 20 shuffles, both)"]
    lines += [f"{k}, {v['classes']} classes, {v['people']} people, chance {v['chance']:.2f}: " + "; ".join(f"{n} " + ", ".join(f"{w[h]:.2f}" for h in HOWS) + f" ({w['highest of 20 shuffles, both']:.2f})" for n, w in v["sets"].items()) for k, v in out["scanner"].items()]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("sets", "reads", "bias", "scanner", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--old", type=Path)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    D.K.free()
    a.o.mkdir(parents=True, exist_ok=True)
    import score418p  # so that workers load these functions by name

    getattr(score418p, a.what)(a)
