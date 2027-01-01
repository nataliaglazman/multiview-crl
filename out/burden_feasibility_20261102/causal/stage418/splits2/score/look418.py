"""Stage 418, attempts A and B (rules: RULES.md): drawn ADNI spots in equal-spread scans, without training. Processor only.
  python look418.py quick|check|a|b0|b1|b2|b3 --adni A --out O      saves each arm's predictions (one row a person, they stay in O on the cluster)
  python look418.py rule --adni A --out O                             result.json, result.txt: group results only"""
import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import layers409 as L

N, VIEWS, SPLITS, SEEDS, KS = L.N, L.VIEWS, L.SPLITS, L.SEEDS, (512, 256, 128, 64)
INPUTS = ("as drawn", "turned up", "equal", "equal turned up")
FLOOR, CUT, LOW, HALF = .01, 5.0, 5, .5
MAIN, OLD = "equal patterns512", "as drawn patterns512"


class Reader(L.Reader):
    """Stage 409's reader, T1 and FLAIR only; workers start fresh and use every processor they are given."""

    def __init__(self, out, volume, own, n, keep=True):
        super().__init__(out, volume, own, n, "cpu", keep)
        self.pool.shutdown()
        self.pool = ProcessPoolExecutor(L.PROCS, mp_context=mp.get_context("spawn"), initializer=free)

    def add(self, name, both, scale=True):
        for scan, x in zip(VIEWS, both):
            file = self.out / f"arms/{name.replace(' ', '_')}_{scan}.npz"
            if self.keep and file.exists():
                continue
            if not np.isfinite(x).all():
                L.stop(f"{name} is not finite")
            ks = L.products(x, self.fits, self.device) if scale else [plain(x, fit) for fit, _ in self.fits]
            self.jobs.append(self.pool.submit(L.read_arm, (file, ks, self.volume, self.y, self.n)))


def free():
    os.sched_setaffinity(0, range(os.cpu_count()))


def plain(x, fit):
    """Products of centred numbers, not standardised; the mean size of a fit person is 512, as for wide standardised arms."""
    k, mean = torch.zeros((len(x),) * 2, dtype=torch.float64), x[fit].mean(0, dtype=np.float64)
    for i in range(0, x.shape[1], 32768):
        z = torch.from_numpy(x[:, i:i + 32768] - mean[i:i + 32768])
        k += z @ z.T
    k = k.numpy()
    return k * (L.SHORT / np.diag(k)[fit].mean()), L.SHORT


def flat(scans):
    """[(which voxels, people x voxels)]: the voxels that vary between training people."""
    out = []
    for x in scans:
        x = x.reshape(len(x), -1)
        at = np.flatnonzero(x[:N_FIT].max(0) != x[:N_FIT].min(0))
        out.append((at, x[:, at].astype(np.float32)))
    return out


def spreads(x):
    """Voxels of the brain, their means and spreads over the training people."""
    brain = np.flatnonzero((x[:N_FIT] != 0).mean(0) >= HALF)
    y = x[:N_FIT][:, brain].astype(np.float64)
    return brain, y.mean(0), y.std(0)


def equal(x, cut=CUT):
    brain, mean, sd = spreads(x)
    out = np.zeros_like(x)
    z = (x[:, brain] - mean) / np.maximum(sd, np.percentile(sd, LOW))
    out[:, brain] = z if cut is None else np.clip(z, -cut, cut)
    return out


def patterns(x):
    """Stage 398's quiet398.learn: mean, patterns (length 1), weights, scale; and everybody's numbers on the patterns."""
    mean = torch.from_numpy(x[:N_FIT].mean(0, dtype=np.float64).astype(np.float32))
    y = torch.from_numpy(x) - mean
    fit = y[:N_FIT]
    lam, u = torch.linalg.eigh((fit @ fit.T).double())
    on = lam > 1e-7 * lam[-1]
    lam, u = lam[on].flip(0), u[:, on].flip(1)
    v = (fit.T @ (u / lam.sqrt()).float()).T
    var = lam / len(fit)
    w = (var + FLOOR * var[0]) ** -.5
    return dict(patterns=v, weights=w, scale=float((var.sum() / (var * w**2).sum()).sqrt()), numbers=y @ v.T)


def turned_up(x):
    p = patterns(x)
    return ((p["numbers"] * (p["scale"] * p["weights"]).float()) @ p["patterns"]).numpy()


def loud(x, k=512):
    return patterns(x)["numbers"][:, :k].double().numpy()


def matched(a, b, k=512):
    """Stage 398's pairs398.pairs: turned-up numbers of the training people, multiplied across the scans, taken apart."""
    a, b = ((p["numbers"].double() * p["weights"]).numpy() for p in (patterns(a), patterns(b)))
    u, _, vt = np.linalg.svd(a[:N_FIT].T @ b[:N_FIT], full_matrices=False)
    return [a @ u[:, :k], b @ vt[:k].T]


def under(adni, drawn):
    """The mean spread of the voxels under the spots over the brain's median spread, before drawing."""
    out = {}
    for v, view in enumerate(VIEWS):
        x = np.concatenate([np.load(adni / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r") for s in SPLITS])
        spots = (x != drawn[v]).any(0).ravel()
        brain, _, sd = spreads(x.reshape(len(x), -1).astype(np.float32))
        at = spots[brain]
        out[view] = {"voxels under spots": int(spots.sum()), "of them brain": int(at.sum()), "brain voxels": len(brain), "mean spread under spots": float(sd[at].mean()), "median spread of the brain": float(np.median(sd)),
                     "ratio": float(sd[at].mean() / np.median(sd)), "share of brain voxels with less spread than the mean under the spots": float((sd < sd[at].mean()).mean())}
    return out


def check():
    """Rule 2: the leave-one-out errors of the first stage against real refits, more numbers than people."""
    import sklearn
    from sklearn.linear_model import Ridge, RidgeCV

    rng, n = np.random.default_rng(0), 120
    x = rng.standard_normal((n, 1000))
    y = x[:, :5].sum(1) + 3 + rng.standard_normal(n)
    x -= x.mean(0)
    lam, u = np.linalg.eigh(x @ x.T)
    on = lam > lam[-1] * 1e-10
    d, al = u[:, on] * np.sqrt(lam[on]), np.array([1e-1, 1e1, 1e3])
    cv = RidgeCV(alphas=al, store_cv_results=True).fit(d, y).cv_results_.reshape(n, len(al))
    far = 0
    for j in range(0, n, 6):
        k = np.delete(np.arange(n), j)
        far = max(far, *(abs((y[j] - Ridge(alpha=a).fit(d[k], y[k]).predict(d[j:j + 1])[0]) ** 2 - cv[j, i]) / y.var() for i, a in enumerate(al)))
    L.say(f"scikit-learn {sklearn.__version__}: leave-one-out against 60 refits, largest gap {far:.1e} of the variance")
    if not far <= 1e-4:
        L.stop("the reader's leave-one-out is not a leave-one-out")


def run(what, adni, out, few=False):
    global N_FIT
    volume, own, everyone = L.people(adni)
    rows, N_FIT = (np.r_[:12, N:N + 6], 12) if few else (slice(None), N)
    r = Reader(out / "quick" if few else out, volume[rows], own[rows], N_FIT, keep=not few)
    scans = L.bank(adni, "32", (12, 6) if few else None)
    vox = flat(scans)
    L.say(f"scans read; voxels that vary {[len(a) for a, _ in vox]}")
    k = 8 if few else 512
    if what == "a" or few:
        same = [equal(x) for _, x in vox]
        r.add(OLD, [loud(x, k) for _, x in vox])
        p = [loud(x, k) for x in same]
        for q in KS:
            r.add(f"equal patterns{q}", [x[:, :q] for x in p])
        L.say("patterns handed over")
        r.add("equal pairs512", matched(*same, k))
        r.add("equal, no cut patterns512", [loud(equal(x, None), k) for _, x in vox])
        r.add("as drawn scan, not standardised", [x for _, x in vox], scale=False)
        if not few:
            (out / "under.json").write_text(json.dumps(under(adni, scans)))
        r.wait("attempt A")
    if what != "a" or few:
        name = "equal turned up" if few else INPUTS[int(what[1])]
        x = [x for _, x in vox]
        x = [equal(y) for y in x] if name.startswith("equal") else x
        x = [turned_up(y) for y in x] if name.endswith("turned up") else x
        full = []
        for (at, _), y in zip(vox, x):
            z = np.zeros((len(y), scans[0][0].size), np.float32)
            z[:, at] = y
            full.append(z.reshape(len(y), *scans[0].shape[1:]))
        if name == "as drawn":   # whole scans, also voxels that are brain in no training person
            full = scans
        for s in SEEDS[:1] if few else SEEDS:
            path, *_ = L.files(adni, "start", "32", s)
            for layer, got in L.layers_of(L.load(path, 0, scans[0].shape[-1], "cpu"), full, "cpu").items():
                r.add(f"{name} start s{s} {layer}", got)
            L.say(f"{name} s{s} handed over")
        r.wait(name)
    L.say("PART DONE")


def rule(adni, out):
    _, own, _ = L.people(adni)
    y, wrong, table, preds, bad = own[N:], L.shuffled(own)[N:], {}, {}, []
    for f in sorted((out / "arms").glob("*.npz")):
        name, scan = f.stem.rsplit("_", 1)
        with np.load(f) as z:
            preds.setdefault(name.replace("_", " "), {})[scan] = z["folds"][N:]
            table.setdefault(name.replace("_", " "), {})[scan] = {"r2": float(L.r2(y, z["folds"][N:, 0])), "training people's fit": float(L.r2(y, z["alone"][:, 0])), "shuffled": float(L.r2(wrong, z["folds"][N:, 1])), "edge": z["edge"].tolist()}
    before = json.loads((adni / "stage409b/result.json").read_text())["arms"]
    pairs = [(OLD, "32 patterns512")] + [(f"as drawn start s{s} {k}", f"32 start s{s} {k}") for s in SEEDS for k in ("c3", "code")]
    gaps = {a: max(abs(table[a][v]["r2"] - before[b][v]["folds"]) for v in VIEWS) for a, b in pairs if a in table}
    if OLD not in gaps or not max(gaps.values()) <= .005:
        bad.append(f"3: {max(gaps, key=gaps.get)} reads {max(gaps.values()):.4f} away from stage 409" if gaps else "3: nothing to compare")
    if not all(table[a][v]["shuffled"] < .05 for a in (MAIN, OLD) for v in VIEWS):
        bad.append("4: shuffled amounts are read")
    loud_ones = [f"{a} {v}" for a, d in table.items() for v in d if d[v]["shuffled"] >= .05]
    res = {"checks failed": bad, "people": [N, len(y)], "largest gap to stage 409": max(gaps.values()), "shuffled .05 or more": loud_ones, "under the spots": json.loads((out / "under.json").read_text())}
    lines = [f"CHECK FAILS {b}" for b in bad] + [f"people {N}+{len(y)}; largest gap to stage 409 {max(gaps.values()):.4f}; shuffled .05 or more: {loud_ones or 'none'}"]
    if not bad:
        t1, flair = (table[MAIN][v]["r2"] for v in VIEWS)
        word = "HOLDS" if min(t1, flair) >= .40 else "IN PART" if flair >= .40 else "NO"
        rng, new, old = np.random.default_rng(418), preds[MAIN], preds[OLD]
        gain, drawn = {}, {v: [] for v in VIEWS}
        for _ in range(2000):
            w = rng.integers(len(y), size=len(y))
            for v in VIEWS:
                drawn[v].append(L.r2(y[w], new[v][w, 0]) - L.r2(y[w], old[v][w, 0]))
        for v in VIEWS:
            gain[v] = [table[MAIN][v]["r2"] - table[OLD][v]["r2"], *map(float, np.percentile(drawn[v], [2.5, 97.5]))]
        helps = gain["t1"][0] >= .10 and gain["t1"][1] > 0
        res.update({"A": word, "helps": bool(helps), "gain": gain, "arms": table})
        g = lambda v: f"{gain[v][0]:+.3f} [{gain[v][1]:+.3f}, {gain[v][2]:+.3f}]"
        lines += [f"ATTEMPT A, 512 loudest patterns of the equal-spread scans: {word}; T1 {t1:.3f}, FLAIR {flair:.3f}", f"HELPS? {'HELPS' if helps else 'NOT SHOWN'}: T1 {g('t1')}; FLAIR (described) {g('flair')}"]
        lines += [f"spread under the spots, {v}: {json.dumps(x)}" for v, x in res["under the spots"].items()]
        lines += [f"B, {i}, {k}: T1 " + " ".join(f"{table[a]['t1']['r2']:.2f}" for a in names) + " | FLAIR " + " ".join(f"{table[a]['flair']['r2']:.2f}" for a in names)
                  + f" | mean {np.mean([table[a][v]['r2'] for a in names for v in VIEWS]):.3f}" for i in INPUTS for k in L.LAYERS for names in [[f"{i} start s{s} {k}" for s in SEEDS]] if all(a in table for a in names)]
        lines += [f"{a}: T1 {d['t1']['r2']:.3f}, FLAIR {d['flair']['r2']:.3f} | training people's fit {d['t1']['training people' + chr(39) + 's fit']:.3f}, {d['flair']['training people' + chr(39) + 's fit']:.3f} | edge {d['t1']['edge']}, {d['flair']['edge']}" for a, d in table.items() if " start s" not in a]
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + ("\nRULE STOPS" if bad else "\nRULE DONE"), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("quick", "check", "a", "b0", "b1", "b2", "b3", "rule"))
    q.add_argument("--adni", type=Path)
    q.add_argument("--out", type=Path)
    a = q.parse_args()
    free()
    if a.what == "check":
        check()
    else:
        for x in ("arms", "logs", "parts", "quick/arms"):
            (a.out / x).mkdir(parents=True, exist_ok=True)
        rule(a.adni, a.out) if a.what == "rule" else run(a.what, a.adni, a.out, a.what == "quick")
