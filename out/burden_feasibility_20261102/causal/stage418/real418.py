"""Stage 418, attempt D (rules: RULES_D2.md): equal-spread patterns and the 253 real measures. Nothing is trained; processor only.
  python real418.py tables O --adni A FLAGS          own variation and own sizes; the table's check (one row a person: stays in O on the cluster)
  python real418.py sets|spots|reads|bias|result O --adni A [--jobs J]"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import layers409 as L
import look418 as K
import predict418 as P
import read384 as Q
import read406 as V

H = Path(__file__).resolve().parent
SEEDS, HOWS = (42, 1, 2), ("T1", "FLAIR", "side")
NEXT = {42: 1, 1: 2, 2: 42}
CODES = {"c": ("stage333", "aeenc", "Se"), "e": ("stage344", "aerecon", "Qe")}
FILE = "adni_n4_96_codebatch_predict0_c512_20k_j1p5_{}_scanonly_s{}_step20000.npz"
ARMS = {"(a) as they are": [["asN"]], "(b) equal spread": [["eqN"]], "(c) predicts the other scan": [["prN"]], "(d) contrastive": [[f"c{s}"] for s in SEEDS], "(e) autoencoder": [[f"e{s}"] for s in SEEDS],
        "(d) + (b)": [[f"c{s}", "eqN"] for s in SEEDS], "(d) + (a)": [[f"c{s}", "asN"] for s in SEEDS], "(d) + (d)": [[f"c{s}", f"c{NEXT[s]}"] for s in SEEDS],
        "as they are, 1,024": [["asN1024"]], "equal spread, 1,024": [["eqN1024"]], "(a), scaled alike": [["asW"]], "(b), scaled alike": [["eqW"]], "whole scan, scaled alike": [["scan"]]}
SETS = {"+".join(b): b for runs in ARMS.values() for b in runs}
SINGLE = sorted({b for bs in SETS.values() for b in bs})
ASK = (("(b) equal spread", "(a) as they are"), ("(b) equal spread", "(d) contrastive"), ("(d) + (b)", "(d) + (a)"))
BESIDE = (*ASK, ("(b) equal spread", "(e) autoencoder"), ("(a) as they are", "(d) contrastive"), ("(c) predicts the other scan", "(a) as they are"), ("(c) predicts the other scan", "(d) contrastive"), ("(d) contrastive", "(e) autoencoder"),
          ("(d) + (b)", "(d) contrastive"), ("(d) + (b)", "(d) + (d)"), ("equal spread, 1,024", "as they are, 1,024"), ("equal spread, 1,024", "(b) equal spread"), ("(b), scaled alike", "(a), scaled alike"), ("whole scan, scaled alike", "(d) contrastive"), ("whole scan, scaled alike", "(b) equal spread"))
SPOTS = {"as drawn patterns512 natural": ("as", 512, True), "equal patterns512 natural": ("eq", 512, True), "equal patterns1024 natural": ("eq", 1024, True), "equal patterns1024": ("eq", 1024, False)}


def scans(A, folder):
    return [np.concatenate([np.load(A / folder / f"{s}_{v}.npy", mmap_mode="r") for s in L.SPLITS]) for v in L.VIEWS]


# --- the measures ----------------------------------------------------------------------------------------------------


def tables(a):
    import all371 as X
    import both304 as B

    O, A = a.o, a.adni
    with np.load(A / "stage384/local/people.npz") as d:
        old = {k: d[k] for k in d.files}
    ids = [np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in L.SPLITS]
    people = [ids[0], np.concatenate(ids[1:])]
    out = {}
    for table in ("whole", "own"):
        names, rows, y, _, _ = B.table(table, people, a)
        if not np.array_equal(rows, old["rows"]):
            raise SystemExit("the table has other people than stage 384")
        out[table] = y[:, [list(names).index(n) for n in X.NAMES]]
    if not np.abs(out["whole"] - old["y"]).max() <= 1e-9:
        raise SystemExit("the whole measures are not stage 384's")
    import adni410 as S

    z = S.Sizes(A / "stage384/local/people.npz", a.measures, a.anchors, a.freesurfer, np.concatenate(ids))
    size = np.zeros((len(z.rows), S.TEN))
    size[~z.held], size[z.held] = z.own_fit[:, :S.TEN], z.own_held()[:, :S.TEN]
    np.savez(O / "local/own.npz", own=out["own"], size=size, structures=np.array(S.NAMES[:S.TEN]))
    print("TABLES", out["own"].shape, size.shape, flush=True)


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


def sets(a):
    O, A = a.o, a.adni
    everyone = np.concatenate([np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in L.SPLITS])
    if not np.array_equal(everyone, np.load(A / "stage384/ids.npy").astype(str)):
        raise SystemExit("the scans hold other people than stage 384, or another order")
    p = Q.people_of(O, "all")
    if int(np.load(O / "local/people.npz")["n_train"]) != L.N:
        raise SystemExit("another number of training people")
    K.N_FIT = L.N
    for k, (stage, word, _) in CODES.items():
        for s in SEEDS:
            code, who = Q.code_file(A / stage / "exports" / FILE.format(word, s))
            if not np.array_equal(np.concatenate(who), everyone):
                raise SystemExit("a code of other people")
            save(O, f"{k}{s}", list(code), p)
    vox = [x for _, x in K.flat(scans(A, "bank_n4_96"))]
    save(O, "scan", vox, p, long=True)
    for k in ("as", "eq"):
        n = [K.patterns(x if k == "as" else K.equal(x))["numbers"].double() for x in vox]
        x = [y.numpy()[:, :1024] for y in n]
        save(O, f"{k}W", [y[:, :512] for y in x], p)
        save(O, f"{k}N", L.turned([y[:, :512] for y in x]), p)
        save(O, f"{k}N1024", L.turned(x), p)
    save(O, "prN", L.turned([(n[v] @ P.learn(n[v][:L.N], n[1 - v][:L.N], L.N)[0][:, :512]).numpy() for v in (0, 1)]), p)
    print("SETS", len(SINGLE), flush=True)


def spots(a):
    """The drawn spots: 1,024 patterns, and the natural-size forms; attempt A's reader and scans."""
    volume, own, _ = L.people(a.adni)
    K.N_FIT = L.N
    r = K.Reader(a.o, volume, own, L.N)
    vox = [x for _, x in K.flat(scans(a.adni, "stage355/bank_spots32"))]
    n = {k: [K.loud(x if k == "as" else K.equal(x), 1024) for x in vox] for k in ("as", "eq")}
    del vox
    for name, (k, many, natural) in SPOTS.items():
        x = [y[:, :many] for y in n[k]]
        r.add(name, L.turned(x) if natural else x)
    r.wait("the spots")
    out = {}
    for name in SPOTS:
        for v in L.VIEWS:
            with np.load(a.o / f"arms/{name.replace(' ', '_')}_{v}.npz") as z:
                out[f"{name}, {v}"] = float(L.r2(own[L.N:], z["folds"][L.N:, 0]))
    (a.o / "spots.json").write_text(json.dumps(out, indent=1))
    print("SPOTS", flush=True)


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
    Parallel(n_jobs=a.jobs)(delayed(read_one)(a.o, n, h) for n in SETS for h in HOWS)
    print("READS", len(SETS) * 3, flush=True)


def bias_one(O, name):
    os.sched_setaffinity(0, range(os.cpu_count()))
    Q.ARMS[name] = [SETS[name]]
    Q.bias_part(O, name, 0, "side")


def bias(a):
    from joblib import Parallel, delayed

    (a.o / "bias").mkdir(exist_ok=True)
    Parallel(n_jobs=a.jobs)(delayed(bias_one)(a.o, n) for n in SETS)
    print("BIAS", len(SETS), flush=True)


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
    V.GATE = {k: x[2] for k, x in CODES.items()}
    far = {}
    for k in CODES:
        mine = [raw[f"{k}{s}"] for s in SEEDS]
        far[f"{k}, reading"] = float(np.abs(np.stack([x["unread"][0] for x in mine]) - V.before(a.adni, k, "unread")[:, 0]).max())
        far[f"{k}, bias"] = float(np.abs(np.stack([x["bias"][0] for x in mine]) - V.before(a.adni, k, "bias")[:, 0]).max())
    price = np.stack([x["price"] for x in raw.values()])
    old = np.load(a.adni / "stage384/bias/Rc_0_side.npz")["price"]
    far["studies"] = float(np.abs(price - old).max())
    if not (max(v for k, v in far.items() if "reading" in k) <= 1e-4 and max(v for k, v in far.items() if "bias" in k) <= Q.KEEP_BIAS and far["studies"] <= 1e-9):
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
    out = {"checks": far, "nothing adjusted": float(old[0] @ w[:, at]), "questions": {}, "compared": {}, "arms": {}, "spots": json.loads((O / "spots.json").read_text())}
    for i, (b, c) in enumerate(ASK):
        v = less(b, c, "usual")
        out["questions"][f"{i + 1}: {b} against {c}"] = {"less bias by": v, "word": word(v), "gentler": less(b, c, "bias"), "groups": {n: less(b, c, "usual", j) for j, n in enumerate(names)}}
    for b, c in BESIDE:
        out["compared"][f"{b} against {c}"] = {"usual": less(b, c, "usual"), "gentler": less(b, c, "bias"), **{f"{n}, {h}": more(b, c, h, i) for i, n in enumerate(columns) for h in HOWS}}
    for arm in ARMS:
        out["arms"][arm] = {"usual": V.ends(drawn(left[arm, "usual"][:, :, at])), "gentler": V.ends(drawn(left[arm, "bias"][:, :, at])), "copies, usual": left[arm, "usual"][:, 0, at].tolist(), **{f"{n}, {h}": V.ends(drawn(read[arm, h][:, :, i])) for i, n in enumerate(columns) for h in HOWS}}
    each = {arm: np.mean([1 - np.load(O / f"reads/{'+'.join(b)}_side.npy")[0, 506:] for b in runs], 0).round(3).tolist() for arm, runs in ARMS.items()}
    with np.load(O / "local/own.npz") as d:
        out["own sizes, both scans"] = {"structures": d["structures"].astype(str).tolist(), **each}
    (O / "result.json").write_text(json.dumps(out, indent=1))
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines = [json.dumps(far), f"nothing adjusted {out['nothing adjusted']:.3f}"]
    for k, v in out["questions"].items():
        lines += [f"QUESTION {k}: {v['word']}: {f3(v['less bias by'])}; gentler {f3(v['gentler'])}", "     by group: " + "; ".join(f"{n} {f3(x)}" for n, x in v["groups"].items())]
    lines += ["", "set | bias left, usual | gentler | " + " | ".join(columns) + "   (R2 from T1, FLAIR, both)"]
    lines += [f"{arm} | {v['usual'][0]:.3f} | {v['gentler'][0]:.3f} | " + " | ".join(", ".join(f"{v[f'{n}, {h}'][0]:.3f}" for h in HOWS) for n in columns) for arm, v in out["arms"].items()]
    lines += ["", "above 0: the first is better. bias usual; gentler; whole, both; own families, both; own faint third, both"]
    lines += [f"{k}: " + "; ".join(f3(v[q]) for q in ("usual", "gentler", "whole, families alike, side", "own, families alike, side", "own, faint third, side")) for k, v in out["compared"].items()]
    lines += ["", "own sizes, both scans: " + json.dumps(out["own sizes, both scans"]), "", "drawn spots: " + ", ".join(f"{k} {v:.3f}" for k, v in out["spots"].items())]
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("tables", "sets", "spots", "reads", "bias", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    for f in ("--manifest", "--anchors", "--freesurfer", "--measures"):
        q.add_argument(f)
    a = q.parse_args()
    K.free()
    (a.o / "arms").mkdir(parents=True, exist_ok=True)
    (a.o / "local").mkdir(exist_ok=True)
    link = a.o / "local/people.npz"
    if not link.exists():
        link.symlink_to((a.adni / "stage384/local/people.npz").resolve())
    globals()[a.what](a)


if __name__ == "__main__":
    import real418  # so that workers load these functions by name

    real418.main()
