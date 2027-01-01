"""Stage 418 (rules: RULES_J.md): the three levels of detail and the 253 real measures. From real418.py; its finished folder gives the old sets. Processor only.
  python levels_real418.py sets|reads|bias|result O --adni A --old FOLDER_OF_RULES_D2 [--jobs J]"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import layers409 as L
import levels418 as T
import look418 as K
import one418 as E
import predict418 as P
import read384 as Q
import read406 as V

H = Path(__file__).resolve().parent
SEEDS, HOWS = (42, 1, 2), ("T1", "FLAIR", "side")
NEXT = {42: 1, 1: 2, 2: 42}
CODES = {"c": ("stage333", "aeenc", "Se"), "e": ("stage344", "aerecon", "Qe")}
FILE = "adni_n4_96_codebatch_predict0_c512_20k_j1p5_{}_scanonly_s{}_step20000.npz"
ARMS = {"(a) as they are": [["asN"]], "(b) equal spread": [["eqN"]], "(c) predicts the other scan": [["prN"]], "(d) contrastive": [[f"c{s}"] for s in SEEDS], "(e) autoencoder": [[f"e{s}"] for s in SEEDS],
        "(d) + (a)": [[f"c{s}", "asN"] for s in SEEDS], "(d) + (b)": [[f"c{s}", "eqN"] for s in SEEDS], "(d) + (d)": [[f"c{s}", f"c{NEXT[s]}"] for s in SEEDS]}
OLD = {"+".join(b) for runs in ARMS.values() for b in runs}
ARMS |= {"D1 three levels, loudest": [["d1N"]], "D2 three levels, predicts": [["d2N"]], "E1 one layer": [[f"one{s}"] for s in E.STARTS], "(d) + D1": [[f"c{s}", "d1N"] for s in SEEDS], "(d) + D2": [[f"c{s}", "d2N"] for s in SEEDS],
         "fine level, loudest": [["fineN"]], "fine level, predicts": [["finepN"]],
         "D1, aligned": [["d1A"]], "D2, aligned": [["d2A"]], "E1, aligned": [[f"oneA{s}"] for s in E.STARTS]}
SETS = {"+".join(b): b for runs in ARMS.values() for b in runs}
NEW = [n for n in SETS if n not in OLD]
D1, D2 = "D1 three levels, loudest", "D2 three levels, predicts"
ASK = ((D1, "(a) as they are"), (D2, "(d) contrastive"), ("(d) + D2", "(d) + (a)"))
BESIDE = (*ASK, (D1, "(b) equal spread"), (D2, "(c) predicts the other scan"), (D1, "(d) contrastive"), (D2, "(a) as they are"), (D2, "(e) autoencoder"), ("E1 one layer", "(d) contrastive"), ("E1 one layer", D1), ("(d) + D1", "(d) + (a)"),
          ("(d) + D2", "(d) + (b)"), ("(d) + D2", "(d) contrastive"), ("(d) + D2", "(d) + (d)"), ("fine level, loudest", D1), ("fine level, predicts", D2), ("(d) contrastive", "(e) autoencoder"), ("D1, aligned", D1), ("D2, aligned", D2), ("E1, aligned", "E1 one layer"))
ALIGNED = ((D2, "D2, aligned"), ("E1 one layer", "E1, aligned"))


def scans(A, folder):
    return [np.concatenate([np.load(A / folder / f"{s}_{v}.npy", mmap_mode="r") for s in L.SPLITS]) for v in L.VIEWS]


# --- the sets --------------------------------------------------------------------------------------------------------


def product(x, folds, long):
    """read406.products for one scan: (5, n, n), (5,)."""
    import torch

    k, wide = np.zeros((5, len(x), len(x))), np.zeros(5)
    for f, (fit, _) in enumerate(folds):
        total = torch.zeros((len(x),) * 2, dtype=torch.float64)
        for i in range(0, x.shape[1], 32768):
            z = x[:, i:i + 32768].astype(np.float64)
            if long:
                sd = z[fit].std(0)
                on = sd > Q.FLAT
                z = Q.tidy((z[:, on] - z[fit][:, on].mean(0)) / sd[on])
            z = (z - z[fit].mean(0)) / (z[fit].std(0) + 1e-12)
            z = torch.from_numpy(Q.tidy(z) if long else z)
            total += z @ z.T
            wide[f] += z.shape[1]
        k[f] = total.numpy()
        if wide[f] > Q.LONG:
            k[f] *= Q.SHORT / wide[f]
            wide[f] = Q.SHORT
    return k, wide


def save(O, block, both, p, long=False):
    if not all(np.isfinite(x).all() for x in both):
        raise SystemExit(f"{block} is not finite")
    got = [product(x[p.rows], p.folds, long) for x in both]
    new = O / f"local/.{block}.npz"
    np.savez(new, **{f"all_{v}": k for v, (k, _) in enumerate(got)}, **{f"all_{v}_columns": w for v, (_, w) in enumerate(got)})
    os.replace(new, O / f"local/gram_{block}.npz")
    L.say(f"products of {block}")


def aligned(A):
    """FLAIR of the aligned bank in the old bank's order; people whom it leaves out keep their old FLAIR."""
    out, note, far = [], {"people": 0, "kept their old FLAIR": 0}, 0.0
    for s in L.SPLITS:
        old, new = (np.load(A / f"{b}/{s}_ids.npy", allow_pickle=True).astype(str) for b in ("bank_n4_96", "bank_n4_96_coreg"))
        at = {q: i for i, q in enumerate(new)}
        if len(at) != len(new) or not set(new) <= set(old):
            raise SystemExit(f"A CHECK FAILS: the aligned bank's {s} holds other people")
        x, y = (np.load(A / f"{b}/{s}_flair.npy", mmap_mode="r") for b in ("bank_n4_96", "bank_n4_96_coreg"))
        t, u = (np.load(A / f"{b}/{s}_t1.npy", mmap_mode="r") for b in ("bank_n4_96", "bank_n4_96_coreg"))
        z = np.array(x)
        for i, q in enumerate(old):
            if q in at:
                z[i] = y[at[q]]
                if i % 40 == 0:
                    far = max(far, float(np.abs(t[i].astype(np.float32) - u[at[q]]).max()))
        note["people"] += len(old)
        note["kept their old FLAIR"] += len(old) - len(new)
        out.append(z)
    note["T1 of both banks, largest gap (every 40th person)"] = far
    if not far <= 1e-3:
        raise SystemExit(f"A CHECK FAILS: the T1 scans differ by {far}")
    return np.concatenate(out), note


def three(O, vox, shape, p, n, tag):
    """The sets of the three levels; tag A: with the aligned FLAIR."""
    lev = [T.levels(at, y, shape) for at, y in vox]
    both = lambda s: [(s[v] @ P.learn(s[v][:n], s[1 - v][:n], n)[0][:, :512]).numpy() for v in (0, 1)]
    if not tag:
        s = [T.scores(y[0]) for y in lev]
        save(O, "fineN", L.turned([y[:, :512].numpy() for y in s]), p)
        save(O, "finepN", L.turned(both(s)), p)
    s = [T.scores(np.concatenate(y, axis=1)) for y in lev]
    del lev
    save(O, f"d1{tag or 'N'}", L.turned([y[:, :512].numpy() for y in s]), p)
    save(O, f"d2{tag or 'N'}", L.turned(both(s)), p)
    s = [E.scaled(y, n) for y in s]
    for start in E.STARTS:
        _, w, note = E.train(s, n, start, True)
        L.say("one layer", tag, start, json.dumps(note))
        save(O, f"one{tag}{start}", [(y @ m).numpy().astype(np.float64) for y, m in zip(s, w)], p)


def sets(a):
    O, A = a.o, a.adni
    if not (a.old / "result.json").exists() or not (a.old / "logs/result.done").exists():
        raise SystemExit("the job of RULES_D2.md has not ended well")
    for folder in ("local", "reads", "bias"):
        (O / folder).mkdir(exist_ok=True)
        for f in (a.old / folder).iterdir():
            if f.is_file() and not (O / folder / f.name).exists():
                (O / folder / f.name).symlink_to(f.resolve())
    p = Q.people_of(O, "all")
    n = K.N_FIT = L.N
    if int(np.load(O / "local/people.npz")["n_train"]) != n:
        raise SystemExit("another number of training people")
    x = scans(A, "bank_n4_96")
    shape, vox = x[0].shape[1:], K.flat(x)
    del x
    again = L.turned([K.patterns(y)["numbers"].double().numpy()[:, :512] for _, y in vox])
    with np.load(a.old / "local/gram_asN.npz") as d:
        far = max(float(np.abs(product(y[p.rows], p.folds, False)[0] - d[f"all_{v}"]).max() / np.abs(d[f"all_{v}"]).max()) for v, y in enumerate(again))
    (O / "gate.json").write_text(json.dumps({"set (a) again, largest gap": far}))
    if not far <= 1e-6:
        raise SystemExit(f"A CHECK FAILS: set (a) comes out {far:.1e} away")
    three(O, vox, shape, p, n, "")
    y, note = aligned(A)
    vox[1] = K.flat([y])[0]
    (O / "aligned.json").write_text(json.dumps(note))
    L.say("aligned FLAIR", json.dumps(note))
    three(O, vox, shape, p, n, "A")
    print("SETS", len(NEW), flush=True)


# --- readings and bias -----------------------------------------------------------------------------------------------


def read_one(O, name, how):
    """read384.read_one with own variation and own sizes beside the whole measures: 1 - R2, (1,001, 253 + 253 + 10)."""
    import bias304 as F
    import score260

    path = O / f"reads/{name}_{how}.npy"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p, grid = Q.people_of(O, "all"), score260.GRIDS["wide"]
    with np.load(O / "local/own.npz") as d:
        y = np.hstack([p.y, d["own"], d["size"]])
    m = (y - y.mean(0)) / y.std(0)
    k, wide = Q.joined(O, SETS[name], how, "all")
    pred = np.zeros(m.shape)
    for f, (fit, out) in enumerate(p.folds):
        pred[out] = score260.kprime_columns(Q.kernel_of(k[f], wide[f], fit, out, grid), m[fit], grid["ridge"])[0]
    got = F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], pred[p.held])
    np.save(path.with_name(f".{path.name}"), got)
    os.replace(path.with_name(f".{path.name}"), path)
    print(f"READ {name} {how}", flush=True)


def reads(a):
    from joblib import Parallel, delayed

    (a.o / "reads").mkdir(exist_ok=True)
    Parallel(n_jobs=a.jobs)(delayed(read_one)(a.o, n, h) for n in NEW for h in HOWS)
    print("READS", len(NEW) * 3, flush=True)


def bias_one(O, name):
    os.sched_setaffinity(0, range(os.cpu_count()))
    Q.ARMS[name] = [SETS[name]]
    Q.bias_part(O, name, 0, "side")


def bias(a):
    from joblib import Parallel, delayed

    (a.o / "bias").mkdir(exist_ok=True)
    Parallel(n_jobs=a.jobs)(delayed(bias_one)(a.o, n) for n in NEW)
    print("BIAS", len(NEW), flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def drawn(x):
    """(runs, 1 + 1000) -> (1 + 1000,): the mean of the runs; in each draw the runs are drawn again too, the same ones in every set of three."""
    if len(x) == 1:
        return x[0]
    pick = np.random.default_rng([418, len(x)]).integers(0, len(x), (x.shape[1] - 1, len(x)))
    return np.r_[x[:, 0].mean(), x[pick, np.arange(1, x.shape[1])[:, None]].mean(1)]


def word(v):
    return "MORE BIAS" if v[2] < 0 else V.word3(v)


def result(a):
    import all371 as X

    O, g = a.o, Q.groups()
    names, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {n: dict(np.load(O / f"bias/{n}_0_side.npz")) for n in SETS}
    price = np.stack([x["price"] for x in raw.values()])
    old = np.load(a.adni / "stage384/bias/Rc_0_side.npz")["price"]
    far = {**json.loads((O / "gate.json").read_text()), "studies": float(np.abs(price - old).max())}
    if not far["studies"] <= 1e-9:
        raise SystemExit(f"A CHECK FAILS: {far}")
    left = {(arm, key): np.stack([raw["+".join(b)][key] @ w for b in runs]) for arm, runs in ARMS.items() for key in ("usual", "bias")}
    groups = json.loads((H / "groups419.json").read_text())["groups"]
    faint = lambda names_: np.isin(X.NAMES, names_) / len(names_)
    own = {"own, families alike": w[:, names.index(V.MAIN)], "own, 192": faint(sum(groups.values(), [])), "own, faint third": faint(groups["faint"])}
    zero, ten = np.zeros(253), np.zeros(10)
    columns = {"whole, families alike": np.r_[w[:, names.index(V.MAIN)], zero, ten], **{k: np.r_[zero, v, ten] for k, v in own.items()}, "own size, four ventricles": np.r_[zero, zero, [.25] * 4, [0] * 6], "own size, six grey": np.r_[zero, zero, [0] * 4, [1 / 6] * 6]}
    z = np.stack(list(columns.values()), axis=1)
    read = {(arm, how): np.stack([(1 - np.load(O / f"reads/{'+'.join(b)}_{how}.npy")) @ z for b in runs]) for arm, runs in ARMS.items() for how in HOWS}
    if not all(np.isfinite(v).all() for v in (*left.values(), *read.values())):
        raise SystemExit("A CHECK FAILS: not finite")
    at = names.index(V.MAIN)
    less = lambda b, c, key, i=at: V.ends(drawn(left[c, key][:, :, i]) - drawn(left[b, key][:, :, i]))   # above 0: b leaves less
    more = lambda b, c, how, i: V.ends(drawn(read[b, how][:, :, i]) - drawn(read[c, how][:, :, i]))
    out = {"checks": far, "nothing adjusted": float(old[0] @ w[:, at]), "questions": {}, "compared": {}, "arms": {}}
    for i, (b, c) in enumerate(ASK):
        v = less(b, c, "usual")
        out["questions"][f"{i + 1}: {b} against {c}"] = {"less bias by": v, "word": word(v), "gentler": less(b, c, "bias"), "groups": {n: less(b, c, "usual", j) for j, n in enumerate(names)}}
    for b, c in BESIDE:
        out["compared"][f"{b} against {c}"] = {"usual": less(b, c, "usual"), "gentler": less(b, c, "bias"), **{f"{n}, {h}": more(b, c, h, i) for i, n in enumerate(columns) for h in HOWS}}
    for arm in ARMS:
        out["arms"][arm] = {"usual": V.ends(drawn(left[arm, "usual"][:, :, at])), "gentler": V.ends(drawn(left[arm, "bias"][:, :, at])), "copies, usual": left[arm, "usual"][:, 0, at].tolist(), **{f"{n}, {h}": V.ends(drawn(read[arm, h][:, :, i])) for i, n in enumerate(columns) for h in HOWS}}
    out["aligned"] = {**json.loads((O / "aligned.json").read_text()), "answers": {}}
    for old_, new_ in ALIGNED:
        v = more(new_, old_, "side", list(columns).index("own, families alike"))
        out["aligned"]["answers"][new_] = {"own, families alike, both scans": v, "word": "ALIGNING HELPS" if v[0] >= .01 and v[1] > 0 else "NO GAIN WORTH HAVING" if v[2] < .01 else "CAN'T TELL"}
    each = {arm: np.mean([1 - np.load(O / f"reads/{'+'.join(b)}_side.npy")[0, 506:] for b in runs], 0).round(3).tolist() for arm, runs in ARMS.items()}
    with np.load(O / "local/own.npz") as d:
        out["own sizes, both scans"] = {"structures": d["structures"].astype(str).tolist(), **each}
    (O / "result.json").write_text(json.dumps(out, indent=1))
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines = [json.dumps(far), f"nothing adjusted {out['nothing adjusted']:.3f}"]
    for k, v in out["questions"].items():
        lines += [f"QUESTION {k}: {v['word']}: {f3(v['less bias by'])}; gentler {f3(v['gentler'])}", "     by group: " + "; ".join(f"{n} {f3(x)}" for n, x in v["groups"].items())]
    lines += [f"ATTEMPT H, {k}: {v['word']}: {f3(v['own, families alike, both scans'])}" for k, v in out["aligned"]["answers"].items()] + [json.dumps({k: v for k, v in out["aligned"].items() if k != "answers"})]
    lines += ["", "set | bias left, usual | gentler | " + " | ".join(columns) + "   (R2 from T1, FLAIR, both)"]
    lines += [f"{arm} | {v['usual'][0]:.3f} | {v['gentler'][0]:.3f} | " + " | ".join(", ".join(f"{v[f'{n}, {h}'][0]:.3f}" for h in HOWS) for n in columns) for arm, v in out["arms"].items()]
    lines += ["", "above 0: the first is better. bias usual; gentler; whole, both; own families, both; own faint third, both"]
    lines += [f"{k}: " + "; ".join(f3(v[q]) for q in ("usual", "gentler", "whole, families alike, side", "own, families alike, side", "own, faint third, side")) for k, v in out["compared"].items()]
    lines += ["", "own sizes, both scans: " + json.dumps(out["own sizes, both scans"])]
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
    import levels_real418  # so that workers load these functions by name

    levels_real418.main()
