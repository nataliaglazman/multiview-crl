"""Stage 418, target check (rules: RULES_T.md): local detail, three levels, and both side by side, 256 patterns of each a scan type. Described only; nothing is trained. Processor only.
  python both418.py spots|sets|reads|bias|result O --adni A --old FOLDER_OF_RULES_LOCAL [--jobs J]     the drawn ADNI spots (first draw), and the 253 measures
  python both418.py brains O --set SCANS_OF_SET_1                                                     the simulated brains (on the lab machine)"""
import argparse
import json
from pathlib import Path

import numpy as np

import levels418 as T
import local418 as D
import look418 as K

HOWS, SIDE, WIDE = ("T1", "FLAIR", "side"), 256, 512
SETS = {}
for kind in ("S", "N"):   # S: each number at spread 1, as the networks' targets; N: at their own sizes, as in the earlier tables (local 512 and three levels 512)
    SETS |= {f"a{kind}": [f"t{SIDE}{kind}q"], f"b{kind}": [f"d{SIDE}{kind}q"], f"c{kind}": [f"t{SIDE}{kind}q", f"d{SIDE}{kind}q"]}
SETS |= {"local512S": ["t512Sq"], "three512S": ["d512Sq"]}
OLD = {"local512N": "t512N", "three512N": "d1N"}
WHAT = {"a": "a, 256 local detail", "b": "b, 256 three levels", "c": "c, both, 512", "local512": "512 local detail", "three512": "512 three levels"}


def numbers(at, x, shape, k=WIDE):
    """The k loudest patterns of the seven local maps, and of the three levels, of one scan type; loudest first."""
    return D.numbers(D.seven(at, x, shape, own=False), k), T.scores(np.concatenate(T.levels(at, x, shape), axis=1)).numpy()[:, :k]


def five(t, d):
    """What the reader gets for one scan type; it puts every number at spread 1 itself."""
    return {"a": t[:, :SIDE], "b": d[:, :SIDE], "c": np.hstack([t[:, :SIDE], d[:, :SIDE]]), "local512": t, "three512": d}


# --- the drawn spots, first draw -------------------------------------------------------------------------------------


def spots(a):
    import layers409 as L

    volume, own, _ = L.people(a.adni)
    n = K.N_FIT = L.N
    r = K.Reader(a.o, volume, own, n)
    scans = L.bank(a.adni, "32")
    shape, got = scans[0].shape[1:], []
    for at, x in K.flat(scans):
        got.append(five(*numbers(at, x, shape)))
        L.say("numbers of one scan type made")
    for name in WHAT:
        r.add(name, [y[name] for y in got])
    r.wait("spots")
    y, _, r2, fake = T.table(a.o, own)
    out = {"people": [n, len(y)], "r2": r2, "shuffled, highest": fake}
    before = json.loads((a.adni / "stage418e/result.json").read_text())["reads"]
    out["three levels again, largest gap"] = max(abs(p - q) for m, k in (("three512", 512), ("b", 256)) for p, q in zip(r2[m], before[f"{T.NAMES['D1']} {k}"]))
    (a.o / "spots.json").write_text(json.dumps(out, indent=1))
    if not out["three levels again, largest gap"] <= .001 or not max(fake.values()) < .05:
        raise SystemExit(f"A CHECK FAILS: {out}")
    print("SPOTS DONE", flush=True)


# --- the 253 measures ------------------------------------------------------------------------------------------------


def sets(a):
    import layers409 as L
    import levels_real418 as J
    import read384 as Q
    import score418p as P

    P.link(a.old, a.o)
    p, n = Q.people_of(a.o, "all"), L.N
    K.N_FIT = n
    x = J.scans(a.adni, "bank_n4_96")
    shape, vox = x[0].shape[1:], K.flat(x)
    del x
    both = [numbers(at, y, shape) for at, y in vox]
    local, three = ([b[i] for b in both] for i in (0, 1))
    far = {}
    for name, got in (("t512N", local), ("d1N", three)):
        with np.load(a.o / f"local/gram_{name}.npz") as d:
            far[name] = max(float(np.abs(J.product(y[p.rows], p.folds, False)[0] - d[f"all_{v}"]).max() / np.abs(d[f"all_{v}"]).max()) for v, y in enumerate(L.turned(got)))
    (a.o / "gate.json").write_text(json.dumps(far))
    if not max(far.values()) <= 1e-5:
        raise SystemExit(f"A CHECK FAILS: the 512 numbers come out {far} away")
    spread = lambda b: [y / y[:n].std(0) for y in b]
    for tag, b in (("t", local), ("d", three)):
        J.save(a.o, f"{tag}{SIDE}Sq", spread([y[:, :SIDE] for y in b]), p)
        J.save(a.o, f"{tag}{SIDE}Nq", L.turned([y[:, :SIDE] for y in b]), p)
        J.save(a.o, f"{tag}512Sq", spread(b), p)
    print("SETS", len(SETS), flush=True)


def part(O, name, how):
    """how: a scan type or both; "lesion ..." the lesion volume; "bias" the studies."""
    D.SETS[name] = SETS.get(name, [name])
    if how == "bias":
        D.bias_one(O, name)
    elif how.startswith("lesion "):
        D.lesion_one(O, name, how[7:])
    else:
        D.read_one(O, name, how)


def reads(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(part)(a.o, n, h) for n in SETS for h in (*HOWS, *(f"lesion {h}" for h in HOWS)))
    Parallel(n_jobs=3)(delayed(part)(a.o, "d1N", f"lesion {h}") for h in HOWS)   # not read before
    print("READS", 6 * len(SETS), flush=True)


def bias(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(part)(a.o, n, "bias") for n in SETS)
    print("BIAS", len(SETS), flush=True)


def result(a):
    import all371 as X
    import read406 as V

    O, main = a.o, X.weights(X.COUNTS)
    names = {**{n: n for n in SETS}, **OLD, "contrastive 42": "c42"}
    read = {(n, h): 1 - np.load(O / f"reads/{f}_{h}.npy") for n, f in names.items() for h in HOWS}
    volume = {(n, h): 1 - np.load(O / f"reads/wmh_{f}_{h}.npy")[:, 0] for n, f in names.items() for h in HOWS}
    raw = {n: dict(np.load(O / f"bias/{f}_0_side.npz")) for n, f in names.items()}
    far = max(float(np.abs(x["price"] - np.load(a.adni / "stage384/bias/Rc_0_side.npz")["price"]).max()) for x in raw.values())
    if not far <= 1e-9 or not all(np.isfinite(x).all() for x in (*read.values(), *volume.values())) or not all(np.isfinite(x[k]).all() for x in raw.values() for k in ("bias", "usual")):
        raise SystemExit(f"A CHECK FAILS: the studies are {far} away, or a reading is not finite")
    faint = json.loads((Path(__file__).resolve().parent / "groups419.json").read_text())["groups"]["faint"]
    lesion, zero, ten = (np.array(X.NAMES) == D.LESION).astype(float), np.zeros(253), np.zeros(10)
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, np.isin(X.NAMES, faint) / len(faint), ten], "lesion load, T1": np.r_[lesion, zero, ten]}
    value = lambda n, c, h: volume[n, h] if c == "lesion volume, FLAIR" else read[n, h] @ columns[c]
    price = {n: {k: raw[n][w] @ main for k, w in (("bias, usual", "usual"), ("bias, gentler", "bias"))} for n in names}
    cols, f3 = [*columns, "lesion volume, FLAIR"], lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    spot = json.loads((O / "spots.json").read_text())
    out = {"spots": spot, "gate": json.loads((O / "gate.json").read_text()), "studies": far, "sets": {n: {f"{c}, {h}": float(value(n, c, h)[0]) for c in cols for h in HOWS} | {k: float(v[0]) for k, v in price[n].items()} for n in names}, "apart": {}}
    lines = [json.dumps({k: out[k] for k in ("gate", "studies")}), "", "the 253 measures; S: every number at spread 1; N: numbers at their own sizes. R2 from T1, FLAIR, both", "set | bias usual | gentler | " + " | ".join(cols)]
    lines += [f"{n} | {x['bias, usual']:.3f} | {x['bias, gentler']:.3f} | " + " | ".join(", ".join(f"{x[f'{c}, {h}']:.3f}" for h in HOWS) for c in cols) for n, x in out["sets"].items()]
    for one, other in [p for k in "SN" for p in ((f"c{k}", f"a{k}"), (f"c{k}", f"b{k}"), (f"c{k}", f"local512{k}"), (f"c{k}", f"three512{k}"))]:
        v = {c: V.ends(value(one, c, "side") - value(other, c, "side")) for c in cols} | {f"less {k}": V.ends(price[other][k] - price[one][k]) for k in price[one]}
        out["apart"][f"{one} - {other}"] = v
    lines += ["", "both scans, above 0: the first is better"] + [f"{k}: " + "; ".join(f"{c} {f3(x)}" for c, x in v.items()) for k, v in out["apart"].items()]
    lines += ["", f"spots drawn into ADNI scans, first draw, {spot['people'][1]} new people, R2 from T1, FLAIR; shuffled at most {max(spot['shuffled, highest'].values()):.3f}; three levels again within {spot['three levels again, largest gap']:.1e}"]
    lines += [f"{WHAT[n]}: {spot['r2'][n][0]:.3f}, {spot['r2'][n][1]:.3f}" for n in WHAT]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


# --- the simulated brains --------------------------------------------------------------------------------------------


def brains(a):
    import sys

    S = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(S / "sim")]
    import sim418 as F

    M, root, got = F.M, a.set, [None, None]
    K.N_FIT = F.N
    for v, (f, _) in enumerate(M.VIEWS.values()):
        x = np.concatenate([np.asarray(np.load(root / f"{s}_{f}.npy", mmap_mode="r"), np.float32) for s in ("train", "test")])
        shape = x.shape[1:]
        (at, x), = K.flat([x])
        got[v] = five(*numbers(at, x, shape))
        print("numbers of one scan type made", flush=True)
    import torch

    torch.set_num_threads(1)
    names, _, own, _ = M.own_parts(root)
    alike = lambda x: (x[F.N:] - x[:F.N].mean(0)) / x[:F.N].std(0)
    r = M.score({n: {v: [alike(got[i][n])] for i, v in enumerate(M.VIEWS)} for n in WHAT}, own)
    wrong = M.score({"c": {v: [alike(got[i]["c"])] for i, v in enumerate(M.VIEWS)}}, own[np.random.default_rng(418).permutation(len(own))])["c"]
    was = json.loads((S / "sim/set1.json").read_text())["readings"]["three levels, loudest 512"]
    out = {"names": names, "readings": r, "shuffled": wrong, "three levels again, largest gap": max(abs(p - q) for v in M.VIEWS for p, q in zip(r["three512"][v], was[v]))}
    a.o.mkdir(parents=True, exist_ok=True)
    (a.o / "brains.json").write_text(json.dumps(out, indent=1))
    M.show(names, {WHAT[n]: x for n, x in r.items()})
    ok = out["three levels again, largest gap"] <= .001 and max(max(x) for x in wrong.values()) < .05
    print("BRAINS DONE" if ok else "A CHECK FAILS", f"three levels again within {out['three levels again, largest gap']:.1e}; shuffled at most {max(max(x) for x in wrong.values()):.3f}", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("spots", "sets", "reads", "bias", "result", "brains"))
    q.add_argument("o", type=Path)
    for f in ("--adni", "--old", "--set"):
        q.add_argument(f, type=Path)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    K.free()
    for x in ("arms", "logs", "parts") if a.what != "brains" else ():
        (a.o / x).mkdir(parents=True, exist_ok=True)
    import both418   # so that workers load these functions by name

    getattr(both418, a.what)(a)
