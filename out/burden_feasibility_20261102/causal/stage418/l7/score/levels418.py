"""Stage 418 (rules: RULES_E.md): three levels of detail (D1, D2), and the fresh draws of spots. Nothing is trained; processor only.
  python levels418.py quick|levels --adni A --out O                        attempts D1 and D2 on stage 355's scans
  python levels418.py place|draw|fresh --adni A --out O --which 8|5|10     a new draw: places, balls, readings (one row a person: they stay in O on the cluster)
  python levels418.py rule|rulefresh --adni A --out O --first FOLDER_OF_ATTEMPT_C"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

import layers409 as L
import look418 as K
import predict418 as P
import spots355 as S

VIEWS, KS, SIGMAS = L.VIEWS, (512, 256, 128, 64), (1.0, 2.5)
DRAWS = {"8": (4181, 8.0, 4), "5": (4182, 5.0, 3), "10": (4183, 10.0, 5)}   # seed, width in mm, reach in voxels
NAMES = {"D1": "three levels, loudest", "D2": "three levels, predict other", "A": "equal patterns", "C": "predict other", "0": "as drawn patterns"}


def smooth(z, mask, sigma):
    """People x brain voxels, smoothed inside the brain."""
    norm = gaussian_filter(mask.astype(np.float32), sigma, mode="constant")[mask]

    def one(i):
        v = np.zeros(mask.shape, np.float32)
        v[mask] = z[i]
        return gaussian_filter(v, sigma, mode="constant")[mask] / norm

    with ThreadPoolExecutor(8) as pool:
        return np.stack(list(pool.map(one, range(len(z)))))


def scaled(x):
    n = K.N_FIT
    mean, sd = x[:n].mean(0, dtype=np.float64), x[:n].std(0, dtype=np.float64)
    return ((x - mean) / np.maximum(sd, np.percentile(sd, K.LOW))).astype(np.float32)


def levels(at, x, shape):
    """The three levels of one scan type's equal-spread scans, each at equal spread, side by side: fine first."""
    brain, _, _ = K.spreads(x)
    z = K.equal(x)[:, brain]
    mask = np.zeros(shape, bool)
    mask.ravel()[at[brain]] = True   # both in the order of the flat scan
    g1, g2 = (smooth(z, mask, s) for s in SIGMAS)
    return scaled(z - g1), scaled(g1 - g2), scaled(g2)


def scores(x):
    return K.patterns(x)["numbers"].double()


def arms(r, scans, which, widths, few=False):
    """The candidates' numbers, handed to the reader."""
    vox, k0, n = K.flat(scans), 8 if few else 512, K.N_FIT
    shape = scans[0].shape[1:]

    def two(name, s, loud=True, predict=True):
        for kind, on in (("loudest", loud), ("predict", predict)):
            if not on:
                continue
            both = [y[:, :k0] for y in s] if kind == "loudest" else [s[v] @ P.learn(s[v][:n], s[1 - v][:n], n)[0][:, :k0] for v in (0, 1)]
            for k in widths:
                r.add(f"{name[kind]} {k}", [y[:, :k].numpy() for y in both])

    if "0" in which:
        two({"loudest": NAMES["0"]}, [scores(x) for _, x in vox], predict=False)
    if "scan" in which:
        r.add("scan", [x for _, x in vox])
    if "A" in which or "C" in which:
        two({"loudest": NAMES["A"], "predict": NAMES["C"]}, [scores(K.equal(x)) for _, x in vox], loud="A" in which)
    lev = [levels(at, x, shape) for at, x in vox]
    del vox
    L.say("levels made", [x[0].shape for x in lev])
    if "fine" in which:
        s = [scores(x[0]) for x in lev]
        two({"loudest": "fine alone, loudest", "predict": "fine alone, predict other"}, s)
    lev = [np.concatenate(x, axis=1) for x in lev]
    two({"loudest": NAMES["D1"], "predict": NAMES["D2"]}, [scores(x) for x in lev])


def begin(a, few=False):
    volume, own, _ = L.people(a.adni)
    rows, n = (np.r_[:12, L.N:L.N + 6], 12) if few else (slice(None), L.N)
    K.N_FIT = n
    return K.Reader(a.out / "quick" if few else a.out, volume[rows], own[rows], n, keep=not few)


def quick(a):
    r = begin(a, few=True)
    arms(r, L.bank(a.adni, "32", (12, 6)), ("0", "scan", "A", "C", "fine"), (8, 4), few=True)
    r.wait("quick")
    print("PART DONE", flush=True)


def three(a):
    r = begin(a)
    arms(r, L.bank(a.adni, "32"), ("C", "fine"), KS)
    r.wait("three levels")
    print("PART DONE", flush=True)


# --- the fresh draws -------------------------------------------------------------------------------------------------


def settings(which):
    S.SEED, S.WIDTH, S.REACH = DRAWS[which]


def place(a):
    settings(a.which)
    S.place(a.out / f"place{a.which}.json", a.adni, a.adni / "stage340/place.json", a.procs)


def draw(a):
    settings(a.which)
    S.draw(a.out / f"draw{a.which}", a.adni, a.out / f"place{a.which}.json", a.procs)


def fresh(a):
    settings(a.which)
    spot = json.loads((a.out / f"place{a.which}.json").read_text())
    n, volume, own, amount = S.people_of(a.adni)
    if n != L.N:
        L.stop("another number of training people")
    K.N_FIT = n
    scans, notes = [], {}
    for v in VIEWS:
        s = S.Scans(a.adni, spot, a.out / f"draw{a.which}", v, amount)
        x, spots, change = s.planted(S.MOST)
        notes[v] = {"voxels changed": int(spots.sum()), "largest change": float(np.abs(change).max())}
        scans.append(x)
    L.say("drawn", json.dumps(notes))
    old = np.array(json.loads((a.adni / "stage355/place.json").read_text())["voxels"])
    new = np.array(spot["voxels"])
    notes["new places within 5 mm of an old one"] = int((((new[:, None] - old[None]) ** 2).sum(-1).min(1) <= 25).sum())
    _, _, first, _ = first_people(a.adni)
    notes["old and new amounts, correlation of the own parts"] = float(np.corrcoef(first, own)[0, 1])
    (a.out / f"fresh{a.which}").mkdir(exist_ok=True)
    (a.out / f"fresh{a.which}/arms").mkdir(exist_ok=True)
    (a.out / f"fresh{a.which}/notes.json").write_text(json.dumps(notes))
    r = K.Reader(a.out / f"fresh{a.which}", volume, own, n)
    arms(r, scans, ("0", "scan", "A", "C"), (512, 128))
    r.wait(f"fresh draw, {a.which} mm")
    print("PART DONE", flush=True)


def first_people(adni):
    now = S.SEED
    S.SEED = 355
    got = S.people_of(adni)
    S.SEED = now
    return got[0], got[1], got[2], got[3]


# --- the rules -------------------------------------------------------------------------------------------------------


def table(folder, own):
    y, wrong, pred, r2, fake = own[L.N:], L.shuffled(own)[L.N:], {}, {}, {}
    for f in sorted((folder / "arms").glob("*.npz")):
        name, scan = f.stem.rsplit("_", 1)
        name = name.replace("_", " ")
        with np.load(f) as z:
            pred.setdefault(name, {})[scan] = z["folds"][L.N:]
    for n, d in pred.items():
        r2[n] = [float(L.r2(y, d[v][:, 0])) for v in VIEWS]
        fake[n] = max(float(L.r2(wrong, d[v][:, 1])) for v in VIEWS)
    return y, pred, r2, fake


def word(r):
    return "HOLDS" if min(r) >= .40 else "IN PART" if r[1] >= .40 else "NO"


def between(y, p, q, seed=418):
    """R2 of p minus R2 of q, and its interval."""
    rng = np.random.default_rng(seed)
    who = [rng.integers(len(y), size=len(y)) for _ in range(2000)]
    zero = 0 if q is None else None
    d = lambda w: L.r2(y[w], p[w]) - (zero if q is None else L.r2(y[w], q[w]))
    return [float(d(np.arange(len(y)))), *map(float, np.percentile([d(w) for w in who], [2.5, 97.5]))]


f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


def rule(a):
    _, own, _ = L.people(a.adni)
    y, pred, r2, fake = table(a.out, own)
    _, _, before, _ = table(a.first, own)
    c = NAMES["C"] + " 512"
    gap = max(abs(p - q) for p, q in zip(r2[c], before[c]))
    main = {k: f"{NAMES[k]} 512" for k in ("D1", "D2")}
    bad = [] if gap <= .001 else [f"attempt C reads {gap:.4f} away from its first reading"]
    bad += [f"{k}: shuffled amounts are read" for k, n in main.items() if not fake[n] < .05]
    lines, res = [f"CHECK FAILS {b}" for b in bad] + [f"people {L.N}+{len(y)}; attempt C again, gap {gap:.5f}; shuffled, highest {max(fake.values()):.3f}"], {"checks failed": bad}
    if not bad:
        for k, n in main.items():
            d = {v: between(y, pred[n][v][:, 0], pred[c][v][:, 0]) for v in VIEWS}
            res[k] = {"word": word(r2[n]), "reads": r2[n], "against C": d, "own interval": {v: between(y, pred[n][v][:, 0], None) for v in VIEWS}}
            lines += [f"ATTEMPT {k}: {word(r2[n])}; T1 {r2[n][0]:.3f}, FLAIR {r2[n][1]:.3f}; T1 higher than C? {'YES' if d['t1'][1] > 0 else 'NOT SHOWN'}: {f3(d['t1'])}; FLAIR {f3(d['flair'])}"]
        res["reads"] = r2
        lines += [f"{n}: T1 {x[0]:.3f}, FLAIR {x[1]:.3f}" for n, x in r2.items()]
    finish(a.out, "result", res, lines, bad)


def finish(out, name, res, lines, bad):
    (out / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / f"{name}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + ("\nRULE STOPS" if bad else "\nRULE DONE"), flush=True)


def rulefresh(a):
    lines, res, bad = [], {}, []
    for w, (_, width, _) in DRAWS.items():
        folder = a.out / f"fresh{w}"
        if not (folder / "notes.json").exists():
            lines.append(f"{w} mm: missing")
            continue
        settings(w)
        _, _, own, _ = S.people_of(a.adni)
        y, pred, r2, fake = table(folder, own)
        notes = json.loads((folder / "notes.json").read_text())
        labels, deciding = r2["scan"], w == "8"
        names = {k: f"{NAMES[k]} 512" for k in ("A", "C", "D1", "D2")}
        loud = [k for k, n in names.items() if not fake[n] < .05]
        if loud:
            bad.append(f"{w} mm: shuffled amounts are read by {loud}")
            continue
        d = res[w] = {"notes": notes, "labels": labels, "reads": r2, "candidates": {}}
        lines += [f"{'FRESH DRAW' if deciding else 'described:'} {w} mm balls; with labels T1 {labels[0]:.3f}, FLAIR {labels[1]:.3f}{'' if min(labels) >= .50 else ' -> THIS DRAW CANNOT TELL'}; {json.dumps(notes)}"]
        for k, n in names.items():
            said = "can't tell" if min(labels) < .50 else word(r2[n]) if not deciding else "CONFIRMED" if min(r2[n]) >= .40 else f"NOT CONFIRMED ({word(r2[n])})"
            own_ = {v: between(y, pred[n][v][:, 0], None) for v in VIEWS}
            d["candidates"][k] = {"word": said, "intervals": own_, "against the patterns as they are": {v: between(y, pred[n][v][:, 0], pred[NAMES['0'] + ' 512'][v][:, 0]) for v in VIEWS}}
            lines.append(f"  {k}: {said}; T1 {f3(own_['t1'])}, FLAIR {f3(own_['flair'])}")
        lines += [f"     {n}: T1 {x[0]:.3f}, FLAIR {x[1]:.3f}" for n, x in r2.items()]
    lines = [f"CHECK FAILS {b}" for b in bad] + lines
    finish(a.out, "resultfresh", res, lines, bad)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("quick", "levels", "place", "draw", "fresh", "rule", "rulefresh"))
    for f in ("--adni", "--out", "--first"):
        q.add_argument(f, type=Path)
    q.add_argument("--which", choices=tuple(DRAWS))
    q.add_argument("--procs", type=int, default=16)
    a = q.parse_args()
    K.free()
    for x in ("arms", "logs", "parts", "quick/arms"):
        (a.out / x).mkdir(parents=True, exist_ok=True)
    {"levels": three}.get(a.what, globals().get(a.what))(a)
