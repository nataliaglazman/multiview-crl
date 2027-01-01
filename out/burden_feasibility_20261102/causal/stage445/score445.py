"""Stage 445 (rules: RULES.md, RULES_ADD.md): the study with damage, on saved codes. Group results only: no subject ID, no per-person value.

  python score445.py main OUT_FOLDER --adni A ... stage 371's input flags      brain volume, then S and D as they are; writes main.json without a word about them
  python score445.py rest OUT_FOLDER --until SECONDS --adni A ...                the described rows, one after the other, until the time is up
  python score445.py table OUT_FOLDER                                           the checks, the verdict and the one table

The reader is stage 371's (refit371.Reader is the same algebra), written for the graphics card. The settings are picked for the outcome; every penalty is divided by ten."""
import argparse
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import torch

import all371 as X
import both304 as B
import code_to_code as T
import score260

STUDIES, LIGHT, DEVICE, F64 = 100, 0.1, "cuda" if torch.cuda.is_available() else "cpu", torch.float64
SEEDS, KS, LESION, STEP = (1, 2, 3), (1, 4, 16, 64), "ST128SV", int(os.environ.get("S445_STEPS", 20000))
VOLUME, AGREE, ROOM = float(os.environ.get("S445_VOLUME", 0.90)), 0.02, 0.70  # S445_*: only the rehearsal sets one
WAYS = ("gentler, 3 d", "usual, 3 d", "gentler, 1 d", "gentler, 3 d, first half", "gentler, 3 d, second half")
NAMES = {"S": "S, same damage", "D": "D, different damage", "AE": "autoencoder"}


def put(x):
    return torch.as_tensor(np.asarray(x), dtype=F64, device=DEVICE)


# --- the studies -------------------------------------------------------------------------------------------------------------


def chance(m, d, size):
    return 0.1 + 0.8 / (1 + np.exp(-(m + size * d)))


class Studies:
    """Every measure is the confounder in turn, STUDIES studies each; the draws depend on the measure's name alone. m, d: scaled over all people."""

    def __init__(self, y, names, amount, held):
        self.m, self.d, self.held, self.names = (y - y.mean(0)) / y.std(0), (amount - amount.mean()) / amount.std(), held, list(names)
        a, weak, noise = [], [], []
        for j, name in enumerate(self.names):
            r = np.random.default_rng([445, zlib.crc32(name.encode())])
            u = r.random((len(y), STUDIES))
            a.append(u < chance(self.m[:, [j]], self.d[:, None], 3))
            weak.append(u < chance(self.m[:, [j]], self.d[:, None], 1))
            noise.append(r.standard_normal((len(y), STUDIES)))
        self.a, self.weak = put(np.hstack(a)), put(np.hstack(weak))
        self.first = put(np.repeat(self.m, STUDIES, 1) + np.hstack(noise))  # the outcome's part from M and the noise
        order = np.random.default_rng([445, 4]).permutation(int(held.sum()))
        self.halves = [np.sort(order[: len(order) // 2]), np.sort(order[len(order) // 2 :])]
        self.true = {size: self.perfect(size) for size in (3, 1)}

    def perfect(self, size):
        """What perfect adjustment for M gives, per measure: (mean of Cov(d, exposure | M), mean of Var(exposure | M))."""
        out = []
        for j in range(self.m.shape[1]):
            p = chance(self.m[:, [j]], self.d[None], size)
            whole = p.mean(1)
            out.append(((p * self.d[None]).mean(), (whole * (1 - whole)).mean()))  # d has mean 0
        return np.array(out)

    def mean(self, x):
        return x.reshape(len(self.names), STUDIES).mean(1).cpu().numpy()

    def slopes(self, ra, rm, rd, rows):
        """Per measure, averaged over its studies: the confounding part and the damage part of the slope."""
        i = torch.as_tensor(rows, device=DEVICE)
        ra, rm, rd = ra[i], rm[i], rd[i]
        size = (ra * ra).sum(0)
        return np.array([self.mean((ra * rm).sum(0) / size), self.mean((ra * rd).sum(0) / size)])

    def nothing(self, rows, a=None):
        """Nothing adjusted: means taken out only."""
        i = torch.as_tensor(np.flatnonzero(self.held)[rows], device=DEVICE)
        cut = lambda t: t[i] - t[i].mean(0)
        d = put(self.d)[:, None]
        a = cut(self.a if a is None else a)
        size = (a * a).sum(0)
        return np.array([self.mean((a * cut(self.first)).sum(0) / size), self.mean((a * cut(d)).sum(0) / size)])

    def exact(self, size=3):
        """M itself adjusted: what the formulas expect given M is taken out of the exposure and the outcome."""
        a, held = self.a if size == 3 else self.weak, np.flatnonzero(self.held)
        given = np.stack([chance(self.m[:, [j]], self.d[None], size).mean(1) for j in range(self.m.shape[1])], 1)
        ra, rm = a - put(np.repeat(given, STUDIES, 1)), self.first - put(np.repeat(self.m, STUDIES, 1))
        return self.slopes(ra[held], rm[held], put(self.d)[held][:, None], np.arange(len(held)))


# --- the reader --------------------------------------------------------------------------------------------------------------


class Fold:
    """Ridge with an intercept, then kernel ridge on what it leaves; every penalty from leave-one-out errors, per column (score260's wide grids)."""

    def __init__(self, x_fit, x_held):
        g = score260.GRIDS["wide"]
        self.ridge, self.alphas, self.gammas, self.n = put(g["ridge"]), put(g["alphas"]), g["gammas"], len(x_fit)
        mean, sd = x_fit.mean(0), x_fit.std(0, correction=0) + 1e-12
        z, h = (x_fit - mean) / sd, (x_held - mean) / sd
        s, self.u = torch.linalg.eigh(z @ z.T)
        self.s, self.across = s.clamp_min(0), (h @ z.T) @ self.u
        far = lambda a, b: ((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T).clamp_min(0)
        near, held, self.kernels = far(z, z), far(h, z), []
        for w in self.gammas:
            lam, vec = torch.linalg.eigh(torch.exp(-w / z.shape[1] * near))
            self.kernels.append((lam.clamp_min(0), vec, torch.exp(-w / z.shape[1] * held) @ vec))

    def errors(self, t, proj, vec, lam, penalties, level):
        sq, out = vec**2, []
        for a in penalties:
            shrink = lam / (lam + a)
            r = (t - vec @ (shrink[:, None] * proj)) / (1 - level - sq @ shrink)[:, None]
            out.append((r**2).sum(0))
        return torch.stack(out)

    def pick(self, t):
        t = t - t.mean(0)
        proj = self.u.T @ t
        first = self.ridge[self.errors(t, proj, self.u, self.s, self.ridge, 1 / self.n).argmin(0)]
        resid = t - self.u @ (self.s[:, None] / (self.s[:, None] + first) * proj)
        best = torch.cat([self.errors(resid, vec.T @ resid, vec, lam, self.alphas, 0.0) for lam, vec, _ in self.kernels]).argmin(0)
        return first, best // len(self.alphas), self.alphas[best % len(self.alphas)]

    def predict(self, t, picked, light=1.0):
        """Held-out predictions of t's columns with settings picked for as many columns. Linear in t."""
        first, width, penalty = picked
        mean = t.mean(0)
        t = t - mean
        proj, s = self.u.T @ t, self.s[:, None]
        coef = proj / (s + first * light)
        p, resid = mean + self.across @ coef, t - self.u @ (s * coef)
        for i, (lam, vec, held) in enumerate(self.kernels):
            j = torch.nonzero(width == i)[:, 0]
            if len(j):
                p[:, j] += held @ ((vec.T @ resid[:, j]) / (lam[:, None] + penalty[j] * light))
        return p


def r2(y, p):
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def study(x, st):
    """One code: the parts of the slope under every way, and how well the code reads every measure and the amount."""
    x, n = put(x), len(x)
    d, m = put(st.d)[:, None], put(st.m)
    dd, reads = d.expand(n, st.a.shape[1]), torch.cat([m, d], 1)
    left = {w: [t.clone() for t in (a, st.first, dd)] for w, a in (("gentle", st.a), ("usual", st.a), ("weak", st.weak))}
    read = torch.zeros_like(reads)
    for h in T.fold_list(n):
        fit = np.setdiff1d(np.arange(n), h)
        f, h = Fold(x[fit], x[h]), torch.as_tensor(h, device=DEVICE)
        read[h] = f.predict(reads[fit], f.pick(reads[fit]))
        settings = f.pick(st.first[fit] + dd[fit])  # picked for the outcome as it is seen
        parts = [f.predict(t[fit], settings, LIGHT) for t in (st.first, dd)]
        left["gentle"][0][h] -= f.predict(st.a[fit], settings, LIGHT)
        left["weak"][0][h] -= f.predict(st.weak[fit], settings, LIGHT)
        left["usual"][0][h] -= f.predict(st.a[fit], f.pick(st.a[fit]))
        for i, t in enumerate((st.first, dd)):
            left["usual"][i + 1][h] -= f.predict(t[fit], settings)
            for w in ("gentle", "weak"):
                left[w][i + 1][h] -= parts[i]
        del f
    held = np.flatnonzero(st.held)
    left = {w: [t[held] for t in v] for w, v in left.items()}
    every = np.arange(len(held))
    got = [st.slopes(*left[w], rows) for w, rows in (("gentle", every), ("usual", every), ("weak", every), ("gentle", st.halves[0]), ("gentle", st.halves[1]))]
    return dict(zip(WAYS, got)), r2(reads[held], read[held]).cpu().numpy()


def share(got, st, way=WAYS[0]):
    """(left, kept) of one code."""
    w, size = X.weights(X.COUNTS), 1 if way == WAYS[2] else 3
    rows = {WAYS[3]: st.halves[0], WAYS[4]: st.halves[1]}.get(way, np.arange(int(st.held.sum())))
    before = st.nothing(rows, st.weak if size == 1 else None)
    true = st.true[size]
    return float(np.abs(got[0]) @ w / (np.abs(before[0]) @ w)), float((got[1] @ w) / ((true[:, 0] @ w) / (true[:, 1] @ w)))


# --- the codes ---------------------------------------------------------------------------------------------------------------


def saved(a, tag):
    with np.load(a.adni / f"stage445/codes/{tag}.npz") as z:
        return {k: z[k].astype(np.float64) for k in ("study", "other", "one", "two")}


def side(x, rows, how="side"):
    return np.hstack([x[0][rows], x[1][rows]]) if how == "side" else x[("T1", "FLAIR").index(how)][rows]


def cleaned(c, k):
    """The study's codes without the k directions, in each scan, in which the codes of two amounts differ most."""
    out = []
    for v in range(2):
        z = put(c["one"][v] - c["two"][v])
        way = torch.linalg.svd(z, full_matrices=False)[2][:k]
        x = put(c["study"][v])
        out.append((x - (x @ way.T) @ way).cpu().numpy())
    return np.stack(out)


def people(a):
    """The bank's IDs in order, all371's table of the 982, their amounts, and brain volume of everybody."""
    import csv

    import encode445 as E

    ids = [np.load(a.adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")]
    n, every = len(ids[0]), np.concatenate(ids)
    names, rows, y, held, _ = X.table((ids[0], np.concatenate(ids[1:])), a)
    y = y[:, [names.index(x) for x in X.NAMES]]
    volume = {r["subject"]: float(r["mask_ml_t1"]) for r in csv.DictReader(open(a.manifest))}
    amount, other = E.study_amounts(len(every))
    return n, rows, held, Studies(y, X.NAMES, amount[rows], held), np.array([volume[i] for i in every]), amount, other, every


def exported(a, kind, s, every):
    import encode445 as E

    with np.load(a.adni / f"{E.KINDS[kind].format(s)}_step{STEP:05d}.npz") as z:
        if not np.array_equal(np.concatenate([z[f"ids_{x}"] for x in ("train", "val", "test")]).astype(str), every):
            raise SystemExit("CHECK FAILS: the codes are of other people")
        return np.concatenate([z[f"code_{x}"] for x in ("train", "val", "test")], 1).astype(np.float64)


def volume_read(x, volume, n):
    out = []
    for v in range(2):
        c, y = put(x[v]), put(volume)[:, None]
        p = torch.zeros_like(y)
        for h in T.fold_list(len(y)):
            fit = np.setdiff1d(np.arange(len(y)), h)
            f = Fold(c[fit], c[h])
            p[torch.as_tensor(h, device=DEVICE)] = f.predict(y[fit], f.pick(y[fit]))
        out.append(float(r2(y[n:], p[n:])[0]))
    return out


# --- the rows ----------------------------------------------------------------------------------------------------------------


def row(x, st):
    got, read = study(x, st)
    w = X.weights(X.COUNTS)
    return {"ways": {k: share(v, st, k) for k, v in got.items()}, "reads": {"amount": float(read[-1]), "253 measures": float(read[:-1] @ w), "lesion load": float(read[X.NAMES.index(LESION)])}}


def write(file, what):
    tmp = Path(f"{file}.{os.getpid()}")
    tmp.write_text(json.dumps(what))
    os.replace(tmp, file)


def main_cmd(a):
    t0 = time.time()
    n, rows, held, st, volume, _, _, every = people(a)
    d, m = st.d, st.m
    out = {"people": [len(rows), int(held.sum())], "chance correlation of the amount": {"largest with a measure": float(np.abs(m.T @ d / len(d)).max()), "spread": float((m.T @ d / len(d)).std())}, "volume": {}, "rows": {}}
    for s in SEEDS:
        out["volume"][f"D_s{s}"] = volume_read(exported(a, "D", s, every), volume, n)
    one = np.arange(int(held.sum()))
    out["reference"] = {"nothing adjusted": {}, "M itself adjusted": {}}
    for way, size, weak in ((WAYS[0], 3, None), (WAYS[2], 1, st.weak)):
        out["reference"]["nothing adjusted"][way] = share(st.nothing(one, weak), st, way)
        out["reference"]["M itself adjusted"][way] = share(st.exact(size), st, way)
    for s in SEEDS:
        for k in ("S", "D"):
            out["rows"][f"{k}_s{s}"] = row(side(saved(a, f"{k}_s{s}")["study"], rows), st)
            print(f"MAIN {k} seed {s}: done; {time.time() - t0:.0f} s", flush=True)
    write(a.out / "main.json", out)
    print("MAIN DONE", flush=True)


def without_labels(c, n, u, v):
    """The straight-line reader of the amount for both scans together: its R2 on new people, and the limit from the gap between the two scans."""
    from sklearn.linear_model import RidgeCV

    x, new = c["study"][0], c["other"]
    fit = np.vstack([x[:n], new[:n]])
    mean, sd = fit.mean(0), fit.std(0) + 1e-12
    f = RidgeCV(alphas=score260.GRIDS["wide"]["ridge"]).fit((fit - mean) / sd, np.concatenate([u[:n], v[:n]]))
    p, q = (np.asarray(f.predict((z[n:] - mean) / sd)) for z in (x, new))
    both, y = np.concatenate([p, q]), np.concatenate([u[n:], v[n:]])
    return {"r2": float(1 - ((y - both) ** 2).sum() / ((y - y.mean()) ** 2).sum()), "limit": float(((p - q) ** 2).mean() / both.var())}


def rest_cmd(a):
    t0, folder = time.time(), a.out / "rest"
    folder.mkdir(exist_ok=True)
    todo = [("check", k, s, "", 0) for k in ("S", "D", "AE") for s in SEEDS] + [("row", k, s, "side", c) for k in ("S", "D") for c in KS for s in SEEDS] + [("row", "AE", s, "side", 0) for s in SEEDS]
    todo += [("row", k, s, h, 0) for h in ("T1", "FLAIR") for k in ("S", "D") for s in SEEDS] + [("row", "AE", s, "side", c) for c in KS for s in SEEDS] + [("row", "AE", s, h, 0) for h in ("T1", "FLAIR") for s in SEEDS]
    todo = [(folder / f"{what}_{k}_s{s}_{h}_{c}.json", what, k, s, h, c) for what, k, s, h, c in todo]
    todo = [t for t in todo if not t[0].exists()]
    if todo:
        n, rows, held, st, _, u, v, _ = people(a)
    for file, what, k, s, h, c in todo:
        if time.time() - t0 > a.until:
            print("REST: the time is up; the rows that are missing stay out", flush=True)
            break
        x = saved(a, f"{k}_s{s}")
        write(file, without_labels(x, n, u, v) if what == "check" else row(side(cleaned(x, c) if c else x["study"], rows, h), st))
    print(f"REST DONE: {len(list(folder.glob('*.json')))} described rows; {time.time() - t0:.0f} s", flush=True)


# --- the verdict ---------------------------------------------------------------------------------------------------------------


def verdict(s, d):
    """s, d: (left, kept) of the three networks. The lines of RULES.md."""
    (sl, sk), (dl, dk) = np.array(s).T, np.array(d).T
    if sk.mean() > ROOM:
        return "NO ROOM: the test cannot decide"
    if dk.mean() >= 0.80 and dk.min() >= 0.70 and (dk - sk).min() >= 0.25 and dl.mean() - sl.mean() <= 0.05:
        return "PASS"
    if dk.mean() < 0.60 or dk.mean() - sk.mean() < 0.10:
        return "FAIL"
    return "IN PART"


def table_cmd(a):
    r = json.loads((a.out / "main.json").read_text())
    second = json.loads((a.out / "second.json").read_text())
    far = {t: [abs(x - y) for x, y in zip(r["rows"][t]["ways"][WAYS[0]], second[t])] for t in r["rows"]}
    if len([x for x in set((a.out.parent / "codes/checks.txt").read_text().splitlines()) if "gives its saved codes again" in x]) != 9:
        raise SystemExit("not all nine networks were checked")
    worst, low = max(max(v) for v in far.values()), min(np.mean(v) for v in r["volume"].values())
    lines = ["STAGE 445: is a code safe to adjust for when its two training scans showed different damage?", f"{r['people'][0]} people, {r['people'][1]} scored; 253 measures, {STUDIES} studies each; spots at four times real lesions' contrast.", "",
             "CHECKS", *dict.fromkeys((a.out.parent / "codes/checks.txt").read_text().splitlines()),
             "Brain volume from D's codes, R2 (T1, FLAIR): " + "; ".join(f"{t} {v[0]:.3f}, {v[1]:.3f}" for t, v in r["volume"].items()) + f". Lowest mean {low:.3f}, at least {VOLUME:.2f} asked: {'passes' if low >= VOLUME else 'FAILS'}",
             f"The second program: largest distance {worst:.4f}, at most {AGREE} allowed: {'passes' if worst <= AGREE else 'FAILS'}",
             f"The amount's largest chance correlation with a measure: {r['chance correlation of the amount']['largest with a measure']:.3f} (spread {r['chance correlation of the amount']['spread']:.3f})", ""]
    if low < VOLUME or worst > AGREE or len(r["rows"]) != 6:
        lines.append("A CHECK FAILS: NOTHING IS READ")
        (a.out / "result.txt").write_text("\n".join(lines) + "\n")
        print("TABLE: a check fails; no result is written")
        raise SystemExit(1)
    rest = {f.stem: json.loads(f.read_text()) for f in sorted((a.out / "rest").glob("*.json"))}
    at = lambda k, way: [r["rows"][f"{k}_s{s}"]["ways"][way] for s in SEEDS]
    s, d = at("S", WAYS[0]), at("D", WAYS[0])
    word, pc = verdict(s, d), lambda x: f"{100 * x:4.0f}%"
    lines += [f"VERDICT: {word}", "", f"MAIN, gentler adjustment, both scans, 3 d{'':21s} kept (seeds 1, 2, 3)            confounding left (seeds 1, 2, 3)"]

    def show(label, got):
        g = np.array(got)
        each = lambda i: f"{pc(g[:, i].mean())}  ({', '.join(pc(x).strip() for x in g[:, i])})" if len(g) > 1 else pc(g[0, i])
        lines.append(f"  {label:60s} {each(1):30s} {each(0)}")

    for k, x in r["reference"].items():
        show(k, [x[WAYS[0]]])
    show(NAMES["S"], s), show(NAMES["D"], d)
    lines += ["  D minus S, kept, per pair: " + ", ".join(f"{100 * (y[1] - x[1]):+.0f}" for x, y in zip(s, d)) + f" points; confounding left: {100 * (np.mean([y[0] for y in d]) - np.mean([x[0] for x in s])):+.1f} points", "", "DESCRIBED ONLY, NO RULE"]
    got = lambda k, h, c: [rest.get(f"row_{k}_s{x}_{h}_{c}") for x in SEEDS]
    for way in WAYS[1:]:
        for k in ("S", "D", "AE"):
            v = at(k, way) if k != "AE" else [x and x["ways"][way] for x in got("AE", "side", 0)]
            show(f"{NAMES[k]}; {way}", v) if all(v) else lines.append(f"  {NAMES[k]}; {way}: MISSING, the time was up")
        if way == WAYS[2]:
            for k, x in r["reference"].items():
                show(f"{k}; {way}", [x[way]])
    for k in ("S", "D", "AE"):
        todo = [("side", 0, "as it is")] if k == "AE" else []
        for h, c, label in todo + [("side", c, f"{c} direction{'s' * (c > 1)} taken out") for c in KS] + [("T1", 0, "T1 alone"), ("FLAIR", 0, "FLAIR alone")]:
            v = got(k, h, c)
            show(f"{NAMES[k]}; {label}", [x["ways"][WAYS[0]] for x in v]) if all(v) else lines.append(f"  {NAMES[k]}; {label}: MISSING, the time was up")
    lines += ["", "HOW WELL EACH CODE IS READ (R2, mean of seeds; both scans)          amount   253 measures   lesion load"]
    for k in ("S", "D", "AE"):
        for c in (0, *KS):
            v = [r["rows"][f"{k}_s{x}"] for x in SEEDS] if k != "AE" and not c else got(k, "side", c)
            if all(v):
                lines.append(f"  {NAMES[k] + (f', {c} taken out' if c else ''):60s} " + "       ".join(f"{np.mean([x['reads'][w] for x in v]):6.3f}" for w in ("amount", "253 measures", "lesion load")))
    lines += ["", "THE CHECK WITHOUT LABELS: the amount's straight-line R2 (both scans, new people) must stay below the limit from the gap between the two scans"]
    for k in ("S", "D", "AE"):
        v = [rest.get(f"check_{k}_s{x}__0") for x in SEEDS]
        lines.append(f"  {NAMES[k]}: " + ("; ".join(f"R2 {x['r2']:.3f}, limit {x['limit']:.3f}{'' if x['r2'] <= x['limit'] else ' (ABOVE)'}" for x in v) if all(v) else "MISSING, the time was up"))
    (a.out / "result.txt").write_text("\n".join(lines) + "\n")
    write(a.out / "result.json", {"verdict": word, "main": r, "second": second, "rest": rest})
    print("TABLE DONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("main", "rest", "table"))
    p.add_argument("out", type=Path)
    p.add_argument("--until", type=float, default=1e9)
    for flag in B.FLAGS:
        p.add_argument(flag, type=Path if flag == "--adni" else str)
    a = p.parse_args()
    {"main": main_cmd, "rest": rest_cmd, "table": table_cmd}[a.what](a)
