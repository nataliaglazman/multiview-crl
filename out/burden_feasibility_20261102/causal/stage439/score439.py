"""Stages 439 and 442: do codes ignore scanner and movement? (rules: stage439/RULES.md, stage442/RULES.md)

  python score439.py gate                 codes of a few ADNI test people against the cluster's saved ones; only the largest difference comes back
  python score439.py nets [--jobs 5]      every network: codes of ADNI people (in memory only) and public scans, readers, readings of the public scans -> scores/
  python score439.py clean [--jobs 7]     directions of change taken out of the saved codes -> clean/
  python score439.py verdict              F, intervals, the rules' words -> verdict.txt, verdict.json, table.csv
"""
import argparse
import csv
import io
import json
import os
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage442"), str(HERE), str(HERE.parent / "stage432"), str(HERE.parents[1]), str(HERE.parents[3])]
R, N2 = Path(os.environ.get("S439", "/data/natalia/stage439")), Path("/data/natalia/stage442/nets")
L, SEEDS, VIEWS, RIDGE, FOLDS, DRAWS = R / "local", (42, 1, 2), ("t1", "flair"), np.logspace(-3, 5, 17), 10, 2000
SAVED = ("contrastive", "tuned", "plain", "draws", "moderate", "strong", "twin", "untrained", "tunedcon", "visitsF", "visitsS")
NEW = {"CF": (42, 1, 2), "AF": (42, 1, 2), "AP": (42, 1), "CS": (42, 1)}
ALL = [(k, s) for k in SAVED for s in SEEDS] + [(k, s) for k, v in NEW.items() for s in v]
CLEAN, KS, SPLITS = ("contrastive", "tuned", "moderate", "strong"), (0, 1, 2, 4, 8, 16, 32), 5


# ---- scans
def public():
    from prep439 import name_of

    return [r | {"file": f} for r in csv.DictReader(open(R / "scans.csv")) if (f := R / "prep" / f"{name_of(r)}.npz").exists()]


def scans():
    """(rows, view) -> scans: public ones, and the ADNI people of the readers in the order of people.npz."""
    p, use = np.load(L / "people.npz"), np.load(L / "scan_rows.npy")
    at = np.searchsorted(use, p["rows"])
    assert np.array_equal(use[at], p["rows"]) and np.array_equal(use[:200], np.arange(200))
    if not all(np.load(L / f"done_{v}.npy").all() for v in VIEWS):
        raise SystemExit("not every ADNI scan is there yet")
    return p, at, public()


# ---- networks
class Residual:
    """residual_bank.py's second channel, with the ADNI bank's own mask, basis and scale (16 directions)."""

    def __init__(self, view):
        flair, own = (np.load(L / f"scan_{v}.npy", mmap_mode="r")[:200].astype(np.float32) for v in ("flair", view))
        self.mask = (flair != 0).mean(0) >= 0.5
        z = np.load(R / f"nets/basis_{view}.npz")
        self.mean, self.basis = z["mean"], z["basis"][:, :16]
        if self.mask.sum() != len(self.mean):
            raise SystemExit("the residual's mask is not the basis's")
        self.scale = float(np.std([self.left(x) for x in own]))

    def left(self, x):
        brain = x != 0
        d = (x[self.mask] - x[brain].mean()) / x[brain].std() - self.mean
        return d - self.basis @ (self.basis.T @ d)

    def __call__(self, x):
        out = np.zeros_like(x)
        for i, a in enumerate(x):
            out[i][self.mask] = self.left(a) / self.scale
        return out.astype(np.float16).astype(np.float32)


def network(kind, seed, view):
    import torch
    import warm

    if kind == "untrained":
        from types import SimpleNamespace

        m = SimpleNamespace(encoder=None, encoder_v1=None)
        warm.ae_arm(m, seed, 2, 96, 512)
        warm.cut_residual_channel(m)
        return (m.encoder if view == "t1" else m.encoder_v1).net.eval(), None
    s = torch.load(N2 / f"{kind}_s{seed}.pt" if kind in NEW else R / f"nets/{kind}_{seed}.pt", map_location="cpu")["model"]
    p = "encoder.net." if view == "t1" else "encoder_v1.net."
    w = {k.removeprefix(p): v for k, v in s.items() if k.startswith(p)}
    ch = w["0.weight"].shape[1]
    net = warm.FlatEncoder(ch, 96, 512).net.eval()
    net.load_state_dict(w)
    return net, Residual(view) if ch == 2 else None


def encode(net, residual, get, n, shares=None, batch=16):
    """The code of n scans and, with ``shares``, the 8 mm layer averaged in 256 boxes."""
    import torch

    code, eight = [], []
    with torch.no_grad():
        for i in range(0, n, batch):
            x = np.stack([np.asarray(get(j), np.float32) for j in range(i, min(i + batch, n))])
            x = np.stack([x, residual(x)], 1) if residual else x[:, None]
            h = net[:4](torch.from_numpy(x))
            code.append(net[4:](h).numpy())
            if shares is not None:
                eight.append((h.flatten(2) @ shares.T).transpose(1, 2).flatten(1).numpy())
    return np.concatenate(code), np.concatenate(eight) if eight else None


# ---- readers
def reader(x, y, held, new):
    """Ridge per measure, the penalty by ten folds of the training people; readings of the held people and of ``new`` scans."""
    fit = np.flatnonzero(~held)
    x, new = x.astype(np.float64), new.astype(np.float64)

    def solve(a, b, tests, pick=None):
        m, s, c = x[a].mean(0), x[a].std(0) + 1e-9, y[a].mean(0)
        z = (x[a] - m) / s
        e, u = np.linalg.eigh(z @ z.T / z.shape[1])
        e, uy = np.maximum(e, 0), u.T @ (y[a] - c)
        ks = [((t - m) / s) @ z.T / z.shape[1] @ u for t in tests]
        if pick is None:
            return np.stack([ks[0] @ (uy / (e + r)[:, None]) + c for r in RIDGE])
        return [k @ (uy / (e[:, None] + RIDGE[pick][None])) + c for k in ks]

    err = np.zeros((len(RIDGE), y.shape[1]))
    for f in range(FOLDS):
        out = np.arange(len(fit)) % FOLDS == f
        err += ((solve(fit[~out], None, [x[fit[out]]]) - y[fit[out]]) ** 2).sum(1)
    return solve(fit, None, [x[held], new], err.argmin(0))


def read(x, y, held, new):
    """Readings of the new scans in SDs of the reading between held people; R2 in them."""
    p, q = reader(x, y, held, new)
    t = y[held]
    return q / p.std(0), 1 - ((t - p) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0), p


def index(rows, view):
    return {(r["set"], r["subject"], r["condition"], r["repeat"]): i for i, r in enumerate([r for r in rows if r["view"] == view])}


def both(rows):
    """Set A scans with T1 and FLAIR: keys, and their places in each view's list."""
    a, b = (index(rows, v) for v in VIEWS)
    keys = [k for k in a if k[0] == "A" and k in b]
    return keys, np.array([a[k] for k in keys]), np.array([b[k] for k in keys])


def codes_of(kind, seed, layer=True):
    import torch
    from export432 import shares

    torch.set_num_threads(2)
    p, at, rows = scans()
    w = shares(np.load(R / "nets/parcels212.npz")["GEO256"]) if layer else None
    out = {}
    for v in VIEWS:
        net, res = network(kind, seed, v)
        bank, files = np.load(L / f"scan_{v}.npy", mmap_mode="r"), [r["file"] for r in rows if r["view"] == v]
        out["adni", v] = encode(net, res, lambda j: bank[at[j]], len(at), w)
        out["public", v] = encode(net, res, lambda j: np.load(files[j])["x"], len(files), w)
    return p, rows, out


def one(kind, seed):
    path = R / f"scores/{kind}_{seed}.npz"
    if path.exists():
        return
    p, rows, c = codes_of(kind, seed)
    y, held, age = p["y"].astype(np.float64), p["held"], p["age"]
    y = np.column_stack([y, (age - age.mean()) / age.std()])
    keys, i, j = both(rows)
    b = index(rows, "t1")
    bkeys = [k for k in b if k[0] == "B"]
    bi, out = np.array([b[k] for k in bkeys]), {}
    for n, name in ((0, "code"), (1, "eight")):
        t, f = (c["adni", v][n] for v in VIEWS)
        tp, fp = (c["public", v][n] for v in VIEWS)
        for s, x, new in (("B", t, tp[bi]), ("A", np.hstack([t, f]), np.hstack([tp[i], fp[j]]))):
            q, r2, held_p = read(x, y, held, new)
            slope = np.polyfit(age[held], held_p[:, -1], 1)[0]  # what one real year does to the predicted age
            out |= {f"{name}_{s}": q, f"{name}_{s}_r2": r2, f"{name}_{s}_years": np.array(held_p[:, -1].std() / slope)}
    sd = c["adni", "t1"][0][~held].std(0) + 1e-9
    still = {k[1]: b[k] for k in bkeys if k[2] == "standard"}
    pub, who = c["public", "t1"][0] / sd, list(still)
    base = pub[[still[s] for s in who]]
    out["own_first"] = np.array([np.mean([who[int(((base - pub[b[k]]) ** 2).sum(1).argmin())] == k[1] for k in bkeys if k[2] == m]) for m in ("headmotion1", "headmotion2")])
    path.parent.mkdir(exist_ok=True)
    np.savez(R / f"scores/.{kind}_{seed}.npz", keysA=np.array(["|".join(k) for k in keys]), keysB=np.array(["|".join(k) for k in bkeys]), **out)
    os.replace(R / f"scores/.{kind}_{seed}.npz", path)
    print(kind, seed, f"R2 T1 {out['code_B_r2'][:253].mean():.4f} both {out['code_A_r2'][:253].mean():.4f}", flush=True)


# ---- the fake difference
def movement(keys, q, how="headmotion2"):
    """Moving minus still per person (people, measures) and the people."""
    at = {tuple(k.split("|")): i for i, k in enumerate(keys)}
    who = sorted(k[1] for k in at if k[2] == how and ("B", k[1], "standard", k[3]) in at)
    pick = lambda c: np.array([at["B", s, c, "1"] for s in who])
    return who, [(np.arange(len(who)), q[pick(how)] - q[pick("standard")])]


def scanners(keys, q, least=8):
    """Every pair of scanners shared by at least 8 people: (places of the people, differences)."""
    at = {(k[1], k[2]): i for i, k in enumerate(x.split("|") for x in keys) if k[3] == "1"}
    who, sites, out = sorted({s for s, _ in at}), sorted({c for _, c in at}), []
    for a, b in combinations(sites, 2):
        i = [n for n, s in enumerate(who) if (s, a) in at and (s, b) in at]
        if len(i) >= least:
            out.append((np.array(i), q[[at[who[n], b] for n in i]] - q[[at[who[n], a] for n in i]]))
    return who, out


def fake(pairs, w):
    """F for every row of weights ``w`` (draws, people): the root of the mean over measures and pairs of the unbiased squared mean change."""
    got = []
    for i, d in pairs:
        v = w[:, i]
        den = v.sum(1) ** 2 - (v**2).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            got.append(np.where(den > 0, (((v @ d) ** 2) - (v**2) @ d**2).mean(1) / den, np.nan))
    return np.sqrt(np.maximum(np.nanmean(got, axis=0), 0))


def weights(n):
    g = np.random.default_rng(439)
    return np.vstack([np.ones(n), np.stack([np.bincount(g.integers(n, size=n), minlength=n) for _ in range(DRAWS)])]).astype(np.float64)


# ---- can the code be cleaned afterwards?
def changes(rows, c, s, sd, keep):
    """The code's change between two conditions, in units of the spread between ADNI training people, for the people in ``keep``."""
    if s == "B":
        b = index(rows, "t1")
        x = c["public", "t1"][0]
        return np.stack([x[b["B", k, "headmotion2", "1"]] - x[b["B", k, "standard", "1"]] for k in keep if ("B", k, "headmotion2", "1") in b and ("B", k, "standard", "1") in b]) / sd
    keys, i, j = both(rows)
    x = np.hstack([c["public", "t1"][0][i], c["public", "flair"][0][j]])
    at = {k[1:3]: n for n, k in enumerate(keys) if k[3] == "1"}
    sites = sorted({k[1] for k in at})
    return np.stack([x[at[k, b]] - x[at[k, a]] for k in keep for a, b in combinations(sites, 2) if (k, a) in at and (k, b) in at]) / sd


def clean(kind, seed):
    path = R / f"clean/{kind}_{seed}.npz"
    if path.exists():
        return
    p, rows, c = codes_of(kind, seed, layer=False)
    y, held, out = p["y"].astype(np.float64), p["held"], {}
    keys, i, j = both(rows)
    b = index(rows, "t1")
    bkeys = [k for k in b if k[0] == "B"]
    t, f = (c["adni", v][0] for v in VIEWS)
    for s, x, new, names, pairs in (("B", t, c["public", "t1"][0][[b[k] for k in bkeys]], bkeys, movement), ("A", np.hstack([t, f]), np.hstack([c["public", "t1"][0][i], c["public", "flair"][0][j]]), keys, scanners)):
        sd, text = x[~held].std(0) + 1e-9, ["|".join(k) for k in names]
        who = pairs(text, np.zeros((len(text), 1)))[0]
        F, r2 = np.zeros((SPLITS, 2, len(KS))), np.zeros((SPLITS, 2, len(KS)))
        for n in range(SPLITS):
            order = np.random.default_rng([439, n]).permutation(len(who))
            for h, (a, z) in enumerate(((order[::2], order[1::2]), (order[1::2], order[::2]))):
                _, _, v = np.linalg.svd(changes(rows, c, s, sd, [who[m] for m in a]), full_matrices=False)
                for q, k in enumerate(KS):
                    off = lambda e: e / sd - (e / sd @ v[:k].T) @ v[:k]
                    got, score, _ = read(off(x), y, held, off(new))
                    w = np.zeros((1, len(who)))
                    w[0, z] = 1
                    F[n, h, q], r2[n, h, q] = fake(pairs(text, got)[1], w)[0], score.mean()
        out |= {f"{s}_F": F, f"{s}_r2": r2}
    path.parent.mkdir(exist_ok=True)
    np.savez(R / f"clean/.{kind}_{seed}.npz", **out)
    os.replace(R / f"clean/.{kind}_{seed}.npz", path)
    print("cleaned", kind, seed, flush=True)


# ---- against the cluster's saved codes
EXPORTS = {"contrastive": "stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz", "tuned": "stage353/exports/final_s{}_40000.npz",
           "plain": "stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s{}_step20000.npz", "moderate": "stage266/exports/adni_n4_96_codebatch_predict0_c512_20k_aeenc_augmod_s{}.npz",
           "strong": "stage266/exports/adni_n4_96_codebatch_predict0_c512_20k_aeenc_augstr_s{}.npz", "twin": "stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s{}.npz",
           "tunedcon": "stage404/exports/final_s{}_20000.npz", "draws": "stage432/exports/adni_n4_96_codebatch_predict0_drawsother_c512_20k_j1p5_aerecon_scanonly_s{}_step20000.npz", **{k: "stage442/exports/" + k + "_s{}.npz" for k in NEW}}
FAR = r'''
import array, struct, sys, zipfile
out = []
def member(z, name):
    raw = z.read(name + ".npy"); n = struct.unpack("<H", raw[8:10])[0]; head = eval(raw[10:10 + n]); assert not head["fortran_order"]
    a = array.array({"<f4": "f", "<f8": "d"}[head["descr"]]); a.frombytes(raw[10 + n:]); return a, head["shape"]
data = sys.stdin.buffer.read(); at = 0
while at < len(data):
    n, m, k = struct.unpack("<III", data[at:at + 12]); at += 12
    path = data[at:at + n].decode(); at += n
    rows = struct.unpack("<%dI" % m, data[at:at + 4 * m]); at += 4 * m
    mine = array.array("f"); mine.frombytes(data[at:at + 4 * k]); at += 4 * k
    try:
        a, (v, people, units) = member(zipfile.ZipFile(path), "code_test")
    except Exception as e:
        print(path.split("/")[-3], "NOT READ", type(e).__name__); continue
    worst, size, q = 0.0, 0.0, 0
    for view in range(v):
        for r in rows:
            for u in range(units):
                x = a[(view * people + r) * units + u]; worst = max(worst, abs(x - mine[q])); size += abs(x); q += 1
    assert q == k
    print(path.split("/")[0], path.split("/")[-1][-24:], "largest difference %.2e, mean size %.2e" % (worst, size / q))
'''


def gate():
    """The code of five ADNI test people from the rebuilt scans is compared on the cluster, where the saved codes are; one number a network comes back."""
    import struct

    import torch

    torch.set_num_threads(4)
    use = np.load(L / "scan_rows.npy")
    m = [r for r in csv.DictReader(open(L / "manifest.csv")) if r["excluded"] == "0"]
    first = next(i for i, r in enumerate(m) if r["split"] == "test")
    test = [k for k, i in enumerate(use) if i >= first][:5]
    rows, blob = [int(use[k]) - first for k in test], io.BytesIO()
    for kind, seed in ALL:
        if kind not in EXPORTS:
            continue
        c = []
        for v in VIEWS:
            bank = np.load(L / f"scan_{v}.npy", mmap_mode="r")
            c.append(encode(*network(kind, seed, v), lambda j: bank[test[j]], len(test))[0])
        c, path = np.stack(c).astype("<f4").tobytes(), EXPORTS[kind].format(seed).encode()
        blob.write(struct.pack("<III", len(path), len(rows), len(c) // 4) + path + struct.pack(f"<{len(rows)}I", *rows) + c)
    far = "cd /nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni && python3 -c '" + FAR.replace("'", '"') + "'"
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "aicheadnode", far], input=blob.getvalue(), capture_output=True)
    (R / "gate.txt").write_text(r.stdout.decode())
    print(r.stdout.decode(), r.stderr.decode()[-400:])


# ---- the rules
def verdict():
    out, lines, F, r2 = {}, [], {}, {}
    say = lambda t: (lines.append(t), print(t))
    get = {(k, s): np.load(R / f"scores/{k}_{s}.npz") for k, s in ALL if (R / f"scores/{k}_{s}.npz").exists()}
    kinds = {k: [s for q, s in get if q == k] for k, _ in ALL if any(q == k for q, _ in get)}
    where = {"movement": ("B", movement), "slight movement": ("B", lambda a, b: movement(a, b, "headmotion1")), "scanner": ("A", scanners)}
    for layer in ("code", "eight"):
        for q, (s, pairs) in where.items():
            for (k, seed), z in get.items():
                who, d = pairs(z[f"keys{s}"], z[f"{layer}_{s}"][:, :253])
                F[layer, q, k, seed] = fake(d, weights(len(who)))
                r2[layer, q, k, seed] = z[f"{layer}_{s}_r2"][:253].mean()
                out.setdefault("people", {})[q] = [len(who), len(d)]
    mean = lambda layer, q, ks: np.mean([[F[layer, q, k, s] for s in kinds[ks[0]]] for k in ks], axis=0)  # (copies, 1 + draws)
    acc = lambda layer, q, ks: float(np.mean([[r2[layer, q, k, s] for s in kinds[ks[0]]] for k in ks]))

    def against(q, a, b, level, layer="code"):
        x, y = mean(layer, q, a), mean(layer, q, b)
        n = min(len(x), len(y))  # two copies against the same two seeds
        x, y = x[:n], y[:n]
        d, half = x.mean(0) - y.mean(0), (100 - level) / 2
        return {"F": [float(x.mean(0)[0]), float(y.mean(0)[0])], "ratio": float(x.mean(0)[0] / max(y.mean(0)[0], 1e-9)), "difference": [float(d[0]), *np.percentile(d[1:], [half, 100 - half]).tolist()],
                "copies": [int((x[:, 0] < y[:, 0]).sum()), n], "R2": [acc(layer, q, a), acc(layer, q, b)]}

    def won(v, ratio, loss=0.02):
        return v["ratio"] <= ratio and v["difference"][2] < 0 and v["copies"][0] == v["copies"][1] == 3 and v["R2"][0] >= v["R2"][1] - loss

    text = lambda v: f"F {v['F'][0]:.3f} against {v['F'][1]:.3f}, ratio {v['ratio']:.2f}, difference {v['difference'][0]:+.3f} [{v['difference'][1]:+.3f}, {v['difference'][2]:+.3f}], {v['copies'][0]} of {v['copies'][1]} copies lower, ADNI R2 {v['R2'][0]:.3f} against {v['R2'][1]:.3f}"
    say(f"people and pairs: {out['people']}")
    say("STAGE 439 (97.5% intervals)")
    asked = {}
    if {"contrastive", "tuned"} <= set(kinds):
        v = asked["439.1"] = against("movement", ["contrastive"], ["tuned"], 97.5)
        say(f"1. movement, contrastive (333) against the tuned autoencoder: {'YES' if won(v, 0.75) else 'NO'}: {text(v)}")
    if {"moderate", "strong", "twin", "tuned"} <= set(kinds):
        a, b = (asked[f"439.2 {o}"] for o in ("twin", "tuned") if not asked.update({f"439.2 {o}": against("scanner", ["moderate", "strong"], [o], 97.5)}))
        say(f"2. scanner, stage 266's additions: {'YES' if won(a, 0.67) and won(b, 0.67) else 'NO'}: against the twin: {text(a)}; against the tuned autoencoder: {text(b)}")
    say("STAGE 442 (98.75% intervals)")
    if {"CF", "AF", "tunedcon"} <= set(kinds):
        for n, q in ((1, "movement"), (2, "scanner")):
            v = asked[f"442.{n}"] = against(q, ["CF"], ["tunedcon"], 98.75)
            say(f"{n}. told to forget: {q}: {'YES' if won(v, 0.67) else 'NO'}: {text(v)}")
        for n, q in ((3, "movement"), (4, "scanner")):
            v = asked[f"442.{n}"] = against(q, ["CF"], ["AF"], 98.75)
            say(f"{n}. better than an autoencoder given the same help: {q}: {'YES' if won(v, 0.75, 0.0) else 'NO'}: {text(v)}")
    say("DESCRIBED ONLY (95% intervals unless a rule names another)")
    more = [("contrastive", "tuned"), ("contrastive", "plain"), ("contrastive", "untrained"), ("draws", "plain"), ("tunedcon", "tuned"), ("moderate", "twin"), ("strong", "twin"), ("AF", "tuned"), ("AP", "tuned"), ("CF", "AP"), ("AF", "AP"), ("CS", "tunedcon"), ("CF", "tunedcon"), ("CF", "AF")]
    for layer in ("code", "eight"):
        for q in where:
            for a, b in more:
                if a in kinds and b in kinds:
                    v = asked[f"{layer}; {q}; {a} - {b}"] = against(q, [a], [b], 98.75 if a in NEW else 95, layer)
                    say(f"  {layer}; {q}; {a} against {b}: {text(v)}")
    rows = []
    for layer in ("code", "eight"):
        for q in where:
            for k, seeds in kinds.items():
                x = mean(layer, q, [k])
                lo, hi = np.percentile(x.mean(0)[1:], [2.5, 97.5])
                rows.append(dict(layer=layer, change=q, network=k, copies=len(seeds), F=round(float(x.mean(0)[0]), 4), low=round(float(lo), 4), high=round(float(hi), 4), each=" ".join(f"{v:.3f}" for v in x[:, 0]), adni_r2=round(acc(layer, q, [k]), 4)))
    for k, seeds in kinds.items():
        z = [get[k, s] for s in seeds]
        year = {}
        for q, (s, pairs) in where.items():
            d = [pairs(x[f"keys{s}"], x[f"code_{s}"][:, 253:])[1] for x in z]
            year[q] = np.mean([np.mean([np.abs(e.mean()) if s == "A" else e.mean() for _, e in g]) * float(x[f"code_{s}_years"]) for g, x in zip(d, z)])
        say(f"  {k}: predicted age moves by {year['movement']:+.1f} years with strong and {year['slight movement']:+.1f} with slight movement, {year['scanner']:.1f} (size) between scanners; own still scan is the closest one for {np.mean([x['own_first'][0] for x in z]):.0%} slight and {np.mean([x['own_first'][1] for x in z]):.0%} strong scans")
        floor, between = [], []
        for x in z:
            at, p = {tuple(a.split("|"))[1:]: i for i, a in enumerate(x["keysA"])}, x["code_A"][:, :253]
            again = [p[i] - p[at[a[0], a[1], "1"]] for a, i in at.items() if a[2] != "1" and (a[0], a[1], "1") in at]
            floor.append(np.sqrt(np.mean(np.square(again)))), between.append(np.sqrt(np.mean([np.mean(e**2) for _, e in scanners(x["keysA"], p)[1]])))
        say(f"     root mean square change: {np.mean(floor):.3f} between two sessions on one scanner ({len(again)} scan pairs), {np.mean(between):.3f} between scanners")
        wrong, chance = [], []
        for x in z:
            who, d = movement(x["keysB"], x["code_B"][:, :253])
            at = {tuple(a.split("|")): i for i, a in enumerate(x["keysB"])}
            still, moved = (x["code_B"][[at["B", s, c, "1"] for s in who], :253] for c in ("standard", "headmotion2"))
            from scipy.stats import ttest_ind

            for n in range(200):
                o = np.random.default_rng([442, n]).permutation(len(who))
                h = len(who) // 2
                wrong.append((ttest_ind(still[o[:h]], moved[o[h:]], equal_var=False).pvalue < 0.05).sum()), chance.append((ttest_ind(still[o[:h]], still[o[h:]], equal_var=False).pvalue < 0.05).sum())
        say(f"     {h} people lying still against {len(who) - h} others moving a lot: {np.mean(wrong):.0f} of 253 measures wrongly called different; {np.mean(chance):.0f} when all lie still")
    skip = ("000103", "000149")
    for k in ("CF", "AF", "tunedcon"):
        if k in kinds:
            v = []
            for s in kinds[k]:
                who, d = movement(get[k, s]["keysB"], get[k, s]["code_B"][:, :253])
                w = np.array([[not any(x in a for x in skip) for a in who]], float)
                v.append(fake(d, w)[0])
            say(f"  movement without the two people used for the made-up movement ({int(len(who) - w.sum())} left out): {k} F {np.mean(v):.3f}")
    for f in sorted((R / "clean").glob("[!.]*.npz")) if (R / "clean").exists() else []:
        z = np.load(f)
        say(f"  cleaned afterwards, {f.stem}, directions {KS}: " + "; ".join(f"{n} F {np.round(z[f'{s}_F'].mean((0, 1)), 3).tolist()} R2 {np.round(z[f'{s}_r2'].mean((0, 1)), 3).tolist()}" for s, n in (("B", "movement"), ("A", "scanner"))))
    out["asked"], out["table"] = asked, rows
    (R / "verdict.json").write_text(json.dumps(out, indent=1)), (R / "verdict.txt").write_text("\n".join(lines) + "\n")
    with open(R / "table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader(), w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("gate", "nets", "clean", "verdict"))
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    if a.cmd in ("gate", "verdict"):
        return {"gate": gate, "verdict": verdict}[a.cmd]()
    from joblib import Parallel, delayed

    import score439 as me

    do = [(k, s) for k, s in ALL if (k in a.only if a.only else a.cmd == "nets" or k in CLEAN)]
    Parallel(n_jobs=a.jobs)(delayed(me.one if a.cmd == "nets" else me.clean)(k, s) for k, s in do)


if __name__ == "__main__":
    main()
