"""Stage 362 (rules: NOTES.md, written before any ADNI result): do two claims of published brain-scan graphs hold on ADNI? Saved codes, nothing trained.

  python graph362.py load WORK --adni DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster: per person, into the job's own temporary folder
  python graph362.py mock WORK true|false      # made-up people for whom the graph is true, or leaves out a route
  python graph362.py run WORK RESULT.json --jobs 16 [--quick]   # the test's own checks first, then the results; numbers over people only
  python graph362.py rule RESULT.json [--out TXT]
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from joblib import Parallel, delayed

SEEDS, SCANS, SPLITS = ("42", "1", "2"), ("T1", "FLAIR"), ("train", "val", "test")
NAME = "adni_n4_96_codebatch_predict0_c512_20k_j1p5_{}_scanonly_s{}_step20000.npz"
FILES = {  # under ADNI, with the first 12 characters of the checksum
    "contrastive": {s: ("stage333/exports/" + NAME.format("aeenc", s), h) for s, h in zip(SEEDS, ("8f8d0ba8fc6c", "f0a165c58f89", "e36dc258eb2e"))},
    "autoencoder": {s: ("stage344/exports/" + NAME.format("aerecon", s), h) for s, h in zip(SEEDS, ("803cb3936fd1", "3fd67c278a25", "09a1c980dd15"))},
}
MAIN, STRICT = ("brain", "ventricle"), ("brain", "ventricle", "icv", "grey")
POINTS, LEVEL, GAP, WITHIN = 0.05, 0.01, 0.10, 0.20
ERROR = 0.05  # the share of a volume's variation that is error, in the worlds where the graph is true
FOLDS, REPEATS, DRAWS, BOOT = 5, 2, 999, 2000
PENALTIES = np.r_[np.logspace(0, 6, 13), np.inf]


def one_scale(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-12)


# --- people ------------------------------------------------------------------------------------------------------------


def born_and_sex(path):
    """subject -> (birth date, male), each from the subject's last valid row (stage 112b's reading, without APOE4 and education)."""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            s = out.setdefault(row["PTID"], {})
            if row["PTGENDER"] in ("1", "2"):
                s["male"] = float(row["PTGENDER"] == "1")
            my = row["PTDOB"].strip().split("/")
            if len(my) == 2 and all(x.isdigit() for x in my):
                s["dob"] = date(int(my[1]), int(my[0]), 15)
    return out


def load(a):
    import adni_anchors as A
    import adni_audit as AU
    import shared_measures as SM

    adni, first, codes = Path(a.adni), None, {}
    for kind in FILES:
        for s in SEEDS:
            path, sha = FILES[kind][s]
            if hashlib.sha256((adni / path).read_bytes()).hexdigest()[:12] != sha:
                raise SystemExit(f"{path} is not the checked {sha}")
            with np.load(adni / path) as d:
                ids = [d[f"ids_{p}"].astype(str) for p in SPLITS]
                codes[kind, s] = np.concatenate([d[f"code_{p}"] for p in SPLITS], axis=1).astype(np.float32)
            first = first or ids
            if not all(np.array_equal(x, y) for x, y in zip(ids, first)):
                raise SystemExit(f"{kind}, run {s}: other people, or another order")
    everyone, n_train = np.concatenate(first), len(first[0])
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    raw, _, _ = SM.raw_measures(a.anchors, a.freesurfer)
    info, _ = AU.subjects(a.manifest, a.anchors)
    person = born_and_sex(adni / "stage112b/demographics.csv")
    with open(a.anchors, newline="") as f:
        scanned = {r["subject"]: r["t1_date"] for r in csv.DictReader(f)}
    at, rows, people = {n: i for i, n in enumerate(A.ANCHORS)}, [], []
    why = dict.fromkeys(("no anchors or other visit", "no volumes", "no age or sex", "no labels"), 0)
    for i, s in enumerate(everyone):
        if s not in values or s not in near:
            why["no anchors or other visit"] += 1
            continue
        v, grey = values[s], raw[s][1].get("ST154SV", np.nan) if s in raw else np.nan
        if not np.isfinite([v[at["icv"]], v[at["brain"]], v[at["ventricle"]], grey]).all():
            why["no volumes"] += 1
            continue
        p = person.get(s, {})
        if not {"dob", "male"} <= set(p) or not scanned.get(s):
            why["no age or sex"] += 1
            continue
        if s not in info:
            why["no labels"] += 1
            continue
        age = (date.fromisoformat(scanned[s][:10]) - p["dob"]).days / 365.25
        rows.append(i)
        people.append((age, p["male"], v[at["brain"]], v[at["ventricle"]], v[at["icv"]], grey, v[at["hippocampus"]], v[at["thickness"]], i < n_train,
                       (info[s]["diagnosis"] or "").upper(), info[s]["t1_protocol"], info[s]["phase"] or "?", info[s]["field_strength"] or "?", info[s]["site"]))
    c = list(zip(*people))
    print("LEFT OUT", why, flush=True)
    save(a.work, dict(zip(("age", "male", "brain", "ventricle", "icv", "grey", "hippocampus", "thickness", "trained"), (np.array(x, float) for x in c[:9]))),
         dict(zip(("diagnosis", "protocol", "phase", "field", "site"), (np.array(x) for x in c[9:]))), {k: v[:, rows] for k, v in codes.items()})


def save(work, numbers, labels, codes):
    Path(work).mkdir(parents=True, exist_ok=True)
    np.savez(Path(work) / "people.npz", **numbers, **{f"label_{k}": v for k, v in labels.items()}, **{f"code_{k}_{v}_{s}": c[j] for (k, s), c in codes.items() for j, v in enumerate(SCANS)})
    kinds, n = np.unique(labels["diagnosis"], return_counts=True)
    print("LOADED", len(numbers["age"]), "people; diagnosis", dict(zip(kinds.tolist(), n.tolist())), "; normal and in no training:", int(((labels["diagnosis"] == "CN") & (numbers["trained"] == 0)).sum()),
          "; ages (5th, 50th, 95th percentile):", np.percentile(numbers["age"], [5, 50, 95]).round(1).tolist(), "; men:", int(numbers["male"].sum()), flush=True)


def mock(a):
    """Made-up people. true: the 2020 graph with head size inside brain volume. false: age also reaches the scan by itself, and sex the ventricles."""
    rng, n, wrong = np.random.default_rng(362), 1390, a.world == "false"
    e = lambda: rng.normal(size=n)  # noqa: E731
    age, male = 73 + 7 * e(), (rng.random(n) < 0.47).astype(float)
    brain = 9.5e5 + 9e4 * (male - 0.5) - 4000 * (age - 73) + 7e4 * e()
    vent = 10.3 + 0.045 * (age - 73) + 1.5e-6 * (brain - 9.5e5) + 0.4 * e() + (0.25 * male if wrong else 0)
    grey, icv = 0.57 * brain + 1.2e4 * e(), 1.45 * brain + 7e4 * e()
    hip = 7000 + 3e-3 * (brain - 9.5e5) + 600 * e() - (40 * (age - 73) if wrong else 0)
    thick = 2.35 + 0.09 * e() - (0.004 * (age - 73) if wrong else 0)
    hidden = one_scale(np.column_stack([brain, vent, grey, icv, hip, thick, rng.normal(size=(n, 30))]))
    codes = {}
    for k in FILES:
        for s in SEEDS:
            mix = rng.normal(size=(hidden.shape[1], 512)) / 6
            codes[k, s] = np.stack([np.tanh(hidden @ mix) + 0.35 * rng.normal(size=(n, 512)) for _ in SCANS]).astype(np.float32)
    phase = rng.choice(["ADNI2", "ADNI3", "ADNI4"], n)
    save(a.work, dict(age=age, male=male, brain=brain, ventricle=vent, icv=icv, grey=grey, hippocampus=np.where(rng.random(n) < 0.05, np.nan, hip), thickness=np.where(rng.random(n) < 0.2, np.nan, thick), trained=(rng.random(n) < 0.71).astype(float)),
         dict(diagnosis=rng.choice(["CN", "MCI", "AD"], n, p=[0.55, 0.36, 0.09]), protocol=phase, phase=phase, field=np.full(n, "3"), site=rng.choice([f"{i:03d}" for i in range(50)], n)), codes)


# --- what is known, and the made-up ages ---------------------------------------------------------------------------------


def spline(x, knots=5):
    """A natural cubic spline of x: a line and knots - 2 curved terms."""
    x = one_scale(x)
    k = np.quantile(x, np.linspace(0.05, 0.95, knots))
    d = lambda j: (np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[-1], 0) ** 3) / (k[-1] - k[j])  # noqa: E731
    return one_scale(np.column_stack([x] + [d(j) - d(knots - 2) for j in range(knots - 2)]))


def dummies(labels, fewest=15, most=8):
    kinds, n = np.unique(labels, return_counts=True)
    kept = [k for k, m in sorted(zip(kinds, n), key=lambda t: -t[1]) if m >= fewest][:most]
    return np.column_stack([np.asarray(labels) == k for k in kept[1:]]).astype(float) if len(kept) > 1 else np.zeros((len(labels), 0))


def scanner(lab, site=False):
    return np.hstack([dummies(lab[k]) for k in ("protocol", "phase", "field")] + ([dummies(lab["site"], 10, 99)] if site else []))


def design(curved, flat, extra):
    """Smooth curves of the curved columns, the flat ones as they are, every product of two, and the scanner columns."""
    cols = [spline(c) for c in curved]
    line = [one_scale(np.asarray(c, float)) for c in list(curved) + list(flat)]
    pairs = [one_scale(line[i] * line[j]) for i in range(len(line)) for j in range(i)]
    return np.column_stack([np.ones(len(line[0]))] + cols + line[len(curved):] + pairs + [extra])


def basis(w):
    u, s, _ = np.linalg.svd(w, full_matrices=False)
    return u[:, s > 1e-8 * s[0]]


class Draws:
    """Values of y as if only what is known (w) mattered: its fitted mean, and its residuals shuffled between people, their spread following what is known."""

    def __init__(self, w, y, spread, mean=None):
        q = basis(w)
        fit = q @ (q.T @ y)
        r = (y - fit) / np.sqrt(np.maximum(1 - (q**2).sum(1), 0.2))
        g = np.column_stack([np.ones(len(y)), spread])
        self.sd = np.exp(np.clip(g @ np.linalg.lstsq(g, np.log(r**2 + 0.05 * r.var()), rcond=None)[0] / 2, -20, 20))
        z = r / self.sd
        self.mean, self.z = fit if mean is None else mean, (z - z.mean())

    def __call__(self, rng, m):
        return self.mean[:, None] + self.sd[:, None] * np.column_stack([rng.permutation(self.z) for _ in range(m)])


def smooth(x, extra, y):
    """Another way to a mean of y given what is known (a kernel fit), for the test's own checks."""
    from sklearn.kernel_ridge import KernelRidge

    q = basis(np.column_stack([np.ones(len(y)), extra]))
    r = y - q @ (q.T @ y)
    return y - r + KernelRidge(kernel="rbf", gamma=0.15, alpha=2.0).fit(x, r).predict(x)


# --- check 1: what a code adds ---------------------------------------------------------------------------------------------


class Reader:
    """Out-of-fold squared errors of y from what is known alone, and with the code beside it (ridge, its strength picked inside each fold)."""

    def __init__(self, w, codes, seed=0, repeats=REPEATS):
        n, self.parts = len(w), []
        for rep in range(repeats):
            fold = np.random.default_rng([362, 9, seed, rep]).permutation(n) % FOLDS
            for f in range(FOLDS):
                tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                u, s, vt = np.linalg.svd(w[tr], full_matrices=False)
                ok = s > 1e-8 * s[0]
                q, out = u[:, ok], w[te] @ (vt[ok].T / s[ok])  # out: maps q'y to the prediction for te
                blocks = []
                for c in codes:
                    b = q.T @ c[tr]
                    x, xt = c[tr] - q @ b, c[te] - out @ b
                    e, v = np.linalg.eigh(x @ x.T)
                    keep = e > 1e-6 * e[-1]
                    e, v = e[keep], v[:, keep]
                    blocks.append((e, v, xt @ (x.T @ v) / e))  # the last: scores of te on the unit patterns v, times 1 / e
                self.parts.append((tr, te, q, out, blocks))
        self.n, self.runs, self.repeats = n, len(codes), repeats

    def errors(self, y):
        """(without, with): n x m arrays, averaged over repeats and, with the code, over runs."""
        a, b = np.zeros((self.n, y.shape[1])), np.zeros((self.n, y.shape[1]))
        for tr, te, q, out, blocks in self.parts:
            qy = q.T @ y[tr]
            r, base = y[tr] - q @ qy, y[te] - out @ qy
            a[te] += base**2 / self.repeats
            total, free = (r**2).sum(0), len(tr) - q.shape[1]
            for e, v, score in blocks:
                vy = v.T @ r
                vy2, best, pick = vy**2, np.full(y.shape[1], np.inf), np.zeros(y.shape[1], int)
                for j, lam in enumerate(PENALTIES):
                    h = e / (e + lam) if np.isfinite(lam) else np.zeros_like(e)
                    g = (total - (2 * h - h**2) @ vy2) / (free - h.sum()) ** 2
                    better = g < best
                    best[better], pick[better] = g[better], j
                lam = PENALTIES[pick]
                shrink = np.where(np.isfinite(lam), e[:, None] / (e[:, None] + np.where(np.isfinite(lam), lam, 1.0)), 0.0)
                b[te] += (base - score @ (shrink * vy)) ** 2 / (self.repeats * self.runs)
        return a, b

    def gain(self, y, chunk=2000):
        """Share of y's variation that the code explains beyond what is known, a value for each column."""
        out = []
        for i in range(0, y.shape[1], chunk):
            part = y[:, i : i + chunk]
            a, b = self.errors(part)
            out.append((a.sum(0) - b.sum(0)) / ((part - part.mean(0)) ** 2).sum(0))
        return np.concatenate(out)


D = {}


def group(name):
    lab = D["label_diagnosis"]
    return {"normal": lab == "CN", "everyone": np.ones(len(lab), bool), "normal, in no training": (lab == "CN") & (D["trained"] == 0)}[name]


def setting(people, known, target="age", site=False, also=()):
    """What check 1 needs for a group of people: y, w, the spread's columns, the scanner columns, the volumes."""
    k = people
    lab = {x: D[f"label_{x}"][k] for x in ("protocol", "phase", "field", "site")}
    vols = [D[c][k] for c in list(known) + list(also)]
    extra = scanner(lab, site)
    other = "male" if target == "age" else "age"
    curved, flat = (vols, [D[other][k]]) if target == "age" else (vols + [D[other][k]], [])
    return D[target][k], design(curved, flat, extra), np.column_stack([one_scale(c) for c in vols + [D[other][k]]]), extra, vols


def codes_of(kind, scan, people):
    return [one_scale(D[f"code_{kind}_{scan}_{s}"][people].astype(float)) for s in SEEDS]


def check1(name, known, kind, scan, target="age", site=False, also=(), draws=DRAWS):
    """One result of check 1."""
    k = group(name).copy()
    if kind == "hippocampus and thickness" or also:
        k &= np.isfinite(D["hippocampus"]) & np.isfinite(D["thickness"])
    y, w, spread, _, _ = setting(k, known, target, site, also)
    if kind == "hippocampus and thickness":
        codes = [np.hstack([spline(D["hippocampus"][k]), spline(D["thickness"][k])])]
    else:
        codes = codes_of(kind, scan, k)
    reader = Reader(w, codes)
    a, b = reader.errors(y[:, None])
    a, b, sst = a[:, 0], b[:, 0], (y - y.mean()) ** 2
    rng = np.random.default_rng([362, 1])
    null = reader.gain(Draws(w, y, spread)(rng, draws))
    gain = (a.sum() - b.sum()) / sst.sum()
    i = rng.integers(0, len(y), (BOOT, len(y)))
    boot = (a[i].sum(1) - b[i].sum(1)) / sst[i].sum(1)
    return dict(check=1, group=name, known=list(known) + list(also), code=kind, scan=scan, target=target, site=site, people=int(len(y)), known_alone=float(1 - a.sum() / sst.sum()), gain=float(gain),
                low=float(np.quantile(boot, 0.025)), high=float(np.quantile(boot, 0.975)), p=float((1 + (null >= gain).sum()) / (1 + draws)), null_mean=float(null.mean()), null_95=float(np.quantile(null, 0.95)))


def made_up(name, known, size, i, datasets, draws):
    """Made-up ages on the real volumes and codes: the graph true (size 0), or a route through the hippocampus worth `size` of the variation in age. The p-values."""
    k = group(name)
    y, w, spread, extra, _ = setting(k, known)
    reader, rng = Reader(w, codes_of("contrastive", "T1", k)), np.random.default_rng([362, 2, i, int(1000 * size)])
    world = Draws(w, y, spread, smooth(spread, extra, y))
    hip = D["hippocampus"][k]
    hip = np.where(np.isfinite(hip), hip, np.nanmean(hip))
    q = basis(w)
    own = one_scale(hip - q @ (q.T @ hip))
    made = world(rng, datasets)
    if size:
        made = made - own[:, None] * np.sqrt(size / (1 - size)) * made.std(0)
    out = []
    for j in range(datasets):
        t = made[:, j]
        g = reader.gain(np.column_stack([t, Draws(w, t, spread)(rng, draws)]))
        out.append(((1 + (g[1:] >= g[0]).sum()) / (1 + draws), g[0]))
    return out


def with_errors(name, known, i, times):
    """The graph true for the volumes, which the code also holds in full; the test only sees volumes with errors. What a code then seems to add."""
    k = group(name)
    y, w, spread, extra, vols = setting(k, known)
    rng, draw, out = np.random.default_rng([362, 3, i]), Draws(w, y, spread), []
    truth = 10 * np.column_stack([one_scale(v) for v in vols])
    for j in range(times):
        seen = [v + rng.normal(size=len(v)) * v.std() * np.sqrt(ERROR / (1 - ERROR)) for v in vols]
        code = np.hstack([codes_of("contrastive", "T1", k)[(i + j) % 3], truth])
        out.append(float(Reader(design(seen, [D["male"][k]], extra), [code], seed=1000 * i + j, repeats=1).gain(draw(rng, 1))[0]))
    return out


# --- check 2: men's and women's ventricles -----------------------------------------------------------------------------------


def gaps(w, male, y):
    """For each column of y: the gap between men and women, others held, in SDs of y, and its standard error (HC3)."""
    q = basis(w)
    s = male - q @ (q.T @ male)
    q1 = np.column_stack([q, s / np.linalg.norm(s)])
    r = y - q1 @ (q1.T @ y)
    lever = np.minimum((q1**2).sum(1), 0.95)
    b = s @ y / (s @ s)
    se = np.sqrt(((s[:, None] * r / (1 - lever)[:, None]) ** 2).sum(0)) / (s @ s)
    return b / y.std(0), se / y.std(0)


def check2(name, head=False, site=False, raw=False, volume_draws=2000):
    k = group(name)
    lab = {x: D[f"label_{x}"][k] for x in ("protocol", "phase", "field", "site")}
    extra, male, y = scanner(lab, site), D["male"][k], D["ventricle"][k]
    y = np.exp(y) if raw else y
    curved = [D["age"][k], D["brain"][k]] + ([D["icv"][k]] if head else [])
    w = design(curved, [], extra)
    gap, se = (float(v[0]) for v in gaps(w, male, y[:, None]))
    out = dict(check=2, group=name, head_size=head, site=site, raw=raw, people=int(len(y)), gap=gap, low=gap - 1.96 * se, high=gap + 1.96 * se)
    rng = np.random.default_rng([362, 4])
    spread = np.column_stack([one_scale(c) for c in curved] + [male])
    draw = Draws(w, y, spread)
    seen = []
    for _ in range(volume_draws):
        noisy = [curved[0]] + [v + rng.normal(size=len(v)) * v.std() * np.sqrt(ERROR / (1 - ERROR)) for v in curved[1:]]
        seen.append(abs(gaps(design(noisy, [], extra), male, draw(rng, 1))[0][0]))
    out["errors_95"] = float(np.quantile(seen, 0.95))
    world = Draws(w, y, spread, smooth(spread[:, :-1], extra, y))(rng, 4000)
    for size in (0.0, GAP, WITHIN):
        g, s = gaps(w, male, world + size * male[:, None] * world.std(0))
        out[f"seen_{size}"] = float((np.abs(g) > 1.96 * s).mean())
    return out


# --- all of it ------------------------------------------------------------------------------------------------------------------


def run(a):
    global D
    with np.load(Path(a.work) / "people.npz") as d:
        D = {k: d[k] for k in d.files}
    q = a.quick
    pool = lambda jobs: Parallel(n_jobs=a.jobs, verbose=0, initializer=start, initargs=(a.work,))(jobs)  # noqa: E731
    sets, per, draws, worlds, each = (3, 10, 199, 4, 5) if q else (40, 10, 199, 40, 5)
    jobs, tags = [], []
    for name, known in ((n, k) for n in ("normal", "everyone") for k in (MAIN, STRICT)):
        for size in (0.0, POINTS, 2 * POINTS):
            for i in range(sets):
                jobs.append(delayed(made_up)(name, known, size, i, per, draws))
                tags.append((name, known, f"made_{size}"))
        for i in range(worlds):
            jobs.append(delayed(with_errors)(name, known, i, each))
            tags.append((name, known, "errors"))
    got, own = pool(jobs), {}
    for t, g in zip(tags, got):
        own.setdefault(t, []).extend(g)
    checks = []
    for name, known in ((n, k) for n in ("normal", "everyone") for k in (MAIN, STRICT)):
        p0, p5, p10 = (np.array(own[name, known, f"made_{s}"]) for s in (0.0, POINTS, 2 * POINTS))
        checks.append(dict(group=name, known=list(known), datasets=len(p0), false_05=float((p0[:, 0] <= 0.05).mean()), false_01=float((p0[:, 0] <= LEVEL).mean()), found_5=float((p5[:, 0] <= LEVEL).mean()), found_10=float((p10[:, 0] <= LEVEL).mean()),
                           read_5=float(p5[:, 1].mean()), read_10=float(p10[:, 1].mean()), errors_mean=float(np.mean(own[name, known, "errors"])), errors_95=float(np.quantile(own[name, known, "errors"], 0.95))))
        print("OWN CHECK", checks[-1], flush=True)
    m, draws = (199 if q else DRAWS), []
    c1 = [(n, k, c, v) for n in ("normal", "everyone") for k in (MAIN, STRICT) for c in FILES for v in SCANS] + [("normal, in no training", k, "contrastive", "T1") for k in (MAIN, STRICT)]
    jobs = [delayed(check1)(*j, draws=m) for j in c1]
    jobs += [delayed(check1)(n, k, "hippocampus and thickness", "-", draws=m) for n in ("normal", "everyone") for k in (MAIN, STRICT)]
    jobs += [delayed(check1)(n, k, "contrastive", "T1", site=True, draws=m) for n in ("normal", "everyone") for k in (MAIN, STRICT)]
    jobs += [delayed(check1)(n, MAIN, "contrastive", "T1", target="male", draws=m) for n in ("normal", "everyone")]
    jobs += [delayed(check1)(n, STRICT, "contrastive", "T1", also=("hippocampus", "thickness"), draws=m) for n in ("normal", "everyone")]
    v = 200 if q else 2000
    jobs += [delayed(check2)(n, head=h, volume_draws=v) for n in ("normal", "everyone", "normal, in no training") for h in (False, True)]
    jobs += [delayed(check2)(n, volume_draws=v, **o) for n in ("normal", "everyone") for o in (dict(site=True), dict(raw=True))]
    results = pool(jobs)
    Path(a.result).write_text(json.dumps(dict(own_checks=checks, results=results), indent=1))
    print("RUN DONE", flush=True)


def start(work):
    global D
    with np.load(Path(work) / "people.npz") as d:
        D = {k: d[k] for k in d.files}


def rule(a):
    d = json.loads(Path(a.result).read_text())
    own = {(c["group"], tuple(c["known"])): c for c in d["own_checks"]}
    lines, pc = [], lambda x: f"{100 * x:.1f}"  # noqa: E731
    one = [r for r in d["results"] if r["check"] == 1]
    lines.append("CHECK 1: does the code still tell age? (points of the variation in age, 95% interval)")
    for name, known in ((n, k) for n in ("normal", "everyone") for k in (MAIN, STRICT)):
        o = own[name, known]
        r = next(r for r in one if r["group"] == name and tuple(r["known"]) == known and r["code"] == "contrastive" and r["scan"] == "T1" and r["target"] == "age" and not r["site"])
        if o["false_05"] > 0.07:
            v = "NO VERDICT (too many false alarms)"
        elif r["gain"] >= POINTS and r["p"] < LEVEL and r["gain"] > o["errors_95"]:
            v = "THE GRAPH LEAVES OUT A ROUTE"
        elif r["high"] < POINTS and o["found_5"] >= 0.8:
            v = "no sign of a missing route"
        else:
            v = "unclear"
        lines += [f"  {name}, known: {', '.join(known)}, sex: {v}", f"    known alone {pc(r['known_alone'])}; the code adds {pc(r['gain'])} [{pc(r['low'])}, {pc(r['high'])}], p {r['p']:.3f}, {r['people']} people; volume errors could give {pc(o['errors_95'])}",
                  f"    the test itself ({o['datasets']} made-up datasets): false alarms {pc(o['false_05'])}% at 5%, {pc(o['false_01'])}% at 1%; finds a 5-point route in {pc(o['found_5'])}%, 10-point in {pc(o['found_10'])}%"]
    lines.append("  Beside:")
    for r in one:
        lines.append(f"    {r['group']} | {', '.join(r['known'])} | {r['code']} {r['scan']}{' | sites known too' if r['site'] else ''} | {r['target']}: {pc(r['gain'])} [{pc(r['low'])}, {pc(r['high'])}], p {r['p']:.3f}, known alone {pc(r['known_alone'])}, {r['people']} people")
    lines.append("CHECK 2: men's minus women's ventricles, age and brain volume known (SD, 95% interval)")
    for r in (r for r in d["results"] if r["check"] == 2):
        if r["seen_0.0"] > 0.07:
            v = "NO VERDICT (too many false alarms)"
        elif abs(r["gap"]) >= GAP and r["low"] * r["high"] > 0 and abs(r["gap"]) > r["errors_95"]:
            v = "THE GRAPH LEAVES OUT A ROUTE"
        elif -WITHIN <= r["low"] and r["high"] <= WITHIN and r[f"seen_{WITHIN}"] >= 0.8:
            v = "no sign of a missing route"
        else:
            v = "unclear"
        lines.append(f"  {r['group']}{', head size known too' if r['head_size'] else ''}{', sites known too' if r['site'] else ''}{', volume not logged' if r['raw'] else ''}: {v}")
        lines.append(f"    {r['gap']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}], {r['people']} people; volume errors could give {r['errors_95']:.2f}; false alarms {pc(r['seen_0.0'])}%, finds .10 in {pc(r['seen_0.1'])}%, .20 in {pc(r['seen_0.2'])}%")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="do", required=True)
    x = s.add_parser("load")
    x.add_argument("work")
    for o in ("--adni", "--anchors", "--freesurfer", "--manifest"):
        x.add_argument(o, required=True)
    x = s.add_parser("mock")
    x.add_argument("work")
    x.add_argument("world", choices=("true", "false"))
    x = s.add_parser("run")
    x.add_argument("work")
    x.add_argument("result")
    x.add_argument("--jobs", type=int, default=16)
    x.add_argument("--quick", action="store_true")
    x = s.add_parser("rule")
    x.add_argument("result")
    x.add_argument("--out")
    a = p.parse_args()
    {"load": load, "mock": mock, "run": run, "rule": rule}[a.do](a)
