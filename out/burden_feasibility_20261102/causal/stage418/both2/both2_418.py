"""Stage 418, target check, part 2 (rules: RULES_T2.md): 128 + 384 patterns, and the part of both kinds that the other scan shows too. Described only; nothing is trained. Processor only.
  python both2_418.py spots|sets|reads|bias|result O --adni A --first FOLDER_OF_RULES_T --old FOLDER_OF_RULES_LOCAL [--jobs J]"""
import argparse
import json
from pathlib import Path

import numpy as np

import levels418 as T
import local418 as D
import look418 as K

HOWS, SIDE, WIDE, SPLIT = ("T1", "FLAIR", "side"), 256, 512, 128
WHAT = {"c": "c, 256 local detail + 256 three levels", "d": "d, 128 local detail + 384 three levels", "e": "e, shared part, from all maps", "f": "f, shared part, from set c"}
SETS = {f"{k}S2": [f"{k}512S2"] for k in "def"}
STEPS = np.logspace(-5, 2, 15)


def scores_and_product(at, x, shape):
    """The 512 loudest numbers of each kind, and the products between people over all maps, each kind with the same total weight, centred on the training people."""
    n, k, out = K.N_FIT, 0.0, []
    for maps in (lambda: D.seven(at, x, shape, own=False), lambda: np.concatenate(T.levels(at, x, shape), axis=1)):
        m = maps()
        out.append(D.numbers(m, WIDE))
        mean, one = m[:n].mean(0, dtype=np.float64).astype(np.float32), 0.0
        for i in range(0, m.shape[1], 32768):
            z = (m[:, i:i + 32768] - mean[i:i + 32768]).astype(np.float64)
            one = one + z @ z.T
        k = k + one / np.diag(one)[:n].mean()
        del m
    return out[0], out[1], k


def line(k, y):
    """Ridge from products: k (everyone, everyone), y (training people, numbers). Everyone's guesses, the leave-one-out share, the step."""
    n, my = len(y), y.mean(0)
    lam, u = np.linalg.eigh(k[:n, :n])
    lam, uy = np.maximum(lam, 0), u.T @ (y - my)
    share = []
    for a in STEPS * lam[-1]:
        h = lam / (lam + a)
        e = (y - my - u @ (h[:, None] * uy)) / (1 - (u**2) @ h - 1 / n)[:, None]
        share.append(1 - float((e**2).sum() / ((y - my) ** 2).sum()))
    i = int(np.argmax(share))
    return k[:, :n] @ (u @ (uy / (lam + STEPS[i] * lam[-1])[:, None])) + my, share[i], i


def four(got):
    """got: per scan type (local numbers, three-level numbers, products). -> {set: [T1's numbers, FLAIR's]}, notes. Every number at spread 1 over the training people."""
    n = K.N_FIT
    one = lambda y: (y - y[:n].mean(0)) / y[:n].std(0)
    c = [one(np.hstack([t[:, :SIDE], d[:, :SIDE]])) for t, d, _ in got]
    out, notes = {"c": c, "d": [one(np.hstack([t[:, :SPLIT], d[:, :WIDE - SPLIT]])) for t, d, _ in got]}, {}
    for name, ks in (("e", [k for _, _, k in got]), ("f", [y @ y.T for y in c])):
        both = []
        for v, way in enumerate(("T1 to FLAIR", "FLAIR to T1")):
            guess, share, step = line(ks[v], c[1 - v][:n])
            new = c[1 - v][n:]
            r2 = 1 - ((new - guess[n:]) ** 2).sum(0) / ((new - new.mean(0)) ** 2).sum(0)
            notes[f"{name}, {way}"] = {"share guessed, training people, left out": share, "new people, all 512": float(r2.mean()), "local detail": float(r2[:SIDE].mean()), "three levels": float(r2[SIDE:].mean()), "step": step, "at an end": step in (0, len(STEPS) - 1)}
            both.append(one(guess))
        out[name] = both
    return out, notes


def spots(a):
    import layers409 as L

    volume, own, _ = L.people(a.adni)
    n = K.N_FIT = L.N
    r, scans = K.Reader(a.o, volume, own, n), L.bank(a.adni, "32")
    shape = scans[0].shape[1:]
    sets_, notes = four([scores_and_product(at, x, shape) for at, x in K.flat(scans)])
    for name, label in WHAT.items():
        r.add(label, sets_[name])
    r.wait("spots")
    y, _, r2, fake = T.table(a.o, own)
    before = json.loads((a.first / "spots.json").read_text())["r2"]["c"]
    out = {"people": [n, len(y)], "r2": {k: r2[w] for k, w in WHAT.items()}, "shuffled, highest": fake, "lines": notes, "c again, largest gap": max(abs(p - q) for p, q in zip(r2[WHAT["c"]], before))}
    (a.o / "spots.json").write_text(json.dumps(out, indent=1))
    if not out["c again, largest gap"] <= .001 or not max(fake.values()) < .05:
        raise SystemExit(f"A CHECK FAILS: {out}")
    print("SPOTS DONE", flush=True)


def sets(a):
    import layers409 as L
    import levels_real418 as J
    import read384 as Q
    import score418p as P

    P.link(a.old, a.o)
    p = Q.people_of(a.o, "all")
    K.N_FIT, x = L.N, J.scans(a.adni, "bank_n4_96")
    shape, vox = x[0].shape[1:], K.flat(x)
    del x
    got, far = [scores_and_product(at, y, shape) for at, y in vox], {}
    for i, name in enumerate(("t512N", "d1N")):
        with np.load(a.o / f"local/gram_{name}.npz") as d:
            far[name] = max(float(np.abs(J.product(y[p.rows], p.folds, False)[0] - d[f"all_{v}"]).max() / np.abs(d[f"all_{v}"]).max()) for v, y in enumerate(L.turned([g[i] for g in got])))
    if not max(far.values()) <= 1e-5:
        raise SystemExit(f"A CHECK FAILS: the 512 numbers come out {far} away")
    out, notes = four(got)
    for k in "def":
        J.save(a.o, f"{k}512S2", out[k], p)
    (a.o / "gate.json").write_text(json.dumps({"products": far, "lines": notes}, indent=1))
    print("SETS", len(SETS), flush=True)


def part(O, name, how):
    """how: a scan type or both; "lesion ..." the lesion volume; "bias" the studies."""
    D.SETS[name] = SETS[name]
    if how == "bias":
        D.bias_one(O, name)
    elif how.startswith("lesion "):
        D.lesion_one(O, name, how[7:])
    else:
        D.read_one(O, name, how)


def reads(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(part)(a.o, n, h) for n in SETS for h in (*HOWS, *(f"lesion {h}" for h in HOWS)))
    print("READS", 6 * len(SETS), flush=True)


def bias(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(part)(a.o, n, "bias") for n in SETS)
    print("BIAS", len(SETS), flush=True)


def result(a):
    import all371 as X
    import read406 as V

    O, main = a.o, X.weights(X.COUNTS)
    names = {"a": (a.first, "aS"), "b": (a.first, "bS"), "c": (a.first, "cS"), **{k: (O, f"{k}S2") for k in "def"}, "contrastive 42": (O, "c42")}
    read = {(n, h): 1 - np.load(o / f"reads/{f}_{h}.npy") for n, (o, f) in names.items() for h in HOWS}
    volume = {(n, h): 1 - np.load(o / f"reads/wmh_{f}_{h}.npy")[:, 0] for n, (o, f) in names.items() for h in HOWS}
    raw = {n: dict(np.load(o / f"bias/{f}_0_side.npz")) for n, (o, f) in names.items()}
    far = max(float(np.abs(x["price"] - np.load(a.adni / "stage384/bias/Rc_0_side.npz")["price"]).max()) for x in raw.values())
    if not far <= 1e-9 or not all(np.isfinite(x).all() for x in (*read.values(), *volume.values())) or not all(np.isfinite(x[k]).all() for x in raw.values() for k in ("bias", "usual")):
        raise SystemExit(f"A CHECK FAILS: the studies are {far} away, or a reading is not finite")
    faint = json.loads((Path(__file__).resolve().parent / "groups419.json").read_text())["groups"]["faint"]
    lesion, zero, ten = (np.array(X.NAMES) == D.LESION).astype(float), np.zeros(253), np.zeros(10)
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, np.isin(X.NAMES, faint) / len(faint), ten], "lesion load, T1": np.r_[lesion, zero, ten]}
    value = lambda n, c, h: volume[n, h] if c == "lesion volume, FLAIR" else read[n, h] @ columns[c]
    price = {n: {k: raw[n][w] @ main for k, w in (("bias, usual", "usual"), ("bias, gentler", "bias"))} for n in names}
    cols, f3 = [*columns, "lesion volume, FLAIR"], lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    spot, gate, first = json.loads((O / "spots.json").read_text()), json.loads((O / "gate.json").read_text()), json.loads((a.first / "spots.json").read_text())["r2"]
    out = {"spots": spot, "gate": gate, "studies": far, "sets": {n: {f"{c}, {h}": float(value(n, c, h)[0]) for c in cols for h in HOWS} | {k: float(v[0]) for k, v in price[n].items()} for n in names}, "apart": {}}
    lines = [json.dumps(gate["products"]), "", "the 253 measures, every number at spread 1. R2 from T1, FLAIR, both", "set | bias usual | gentler | " + " | ".join(cols)]
    lines += [f"{n} | {x['bias, usual']:.3f} | {x['bias, gentler']:.3f} | " + " | ".join(", ".join(f"{x[f'{c}, {h}']:.3f}" for h in HOWS) for c in cols) for n, x in out["sets"].items()]
    for one, other in (("d", "c"), ("e", "c"), ("f", "c"), ("e", "a"), ("e", "f"), ("d", "a")):
        out["apart"][f"{one} - {other}"] = {c: V.ends(value(one, c, "side") - value(other, c, "side")) for c in cols} | {f"less {k}": V.ends(price[other][k] - price[one][k]) for k in price[one]}
    lines += ["", "both scans, above 0: the first is better"] + [f"{k}: " + "; ".join(f"{c} {f3(x)}" for c, x in v.items()) for k, v in out["apart"].items()]
    lines += ["", f"spots drawn into ADNI scans, first draw, {spot['people'][1]} new people, R2 from T1, FLAIR; shuffled at most {max(spot['shuffled, highest'].values()):.3f}; c again within {spot['c again, largest gap']:.1e}"]
    lines += [f"{n}: {first[n][0]:.3f}, {first[n][1]:.3f}" for n in "ab"] + [f"{WHAT[n]}: {spot['r2'][n][0]:.3f}, {spot['r2'][n][1]:.3f}" for n in WHAT]
    lines += ["", "the lines: share of the other scan's set c that is guessed"] + [f"{where}, {k}: " + "; ".join(f"{q} {w:.3f}" if isinstance(w, float) else f"{q} {w}" for q, w in v.items()) for where, notes in (("real scans", gate["lines"]), ("with spots", spot["lines"])) for k, v in notes.items()]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("spots", "sets", "reads", "bias", "result"))
    q.add_argument("o", type=Path)
    for f in ("--adni", "--old", "--first"):
        q.add_argument(f, type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    K.free()
    for x in ("arms", "logs", "parts"):
        (a.o / x).mkdir(parents=True, exist_ok=True)
    import both2_418   # so that workers load these functions by name

    getattr(both2_418, a.what)(a)
