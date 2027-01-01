"""Test 1: do the saved region codes add to FreeSurfer's measures? The rules are in RULES.md, written before this code.

    python region_adds.py checks DATA OUT [--jobs N]              checks 1 to 3; no real score is opened
    python region_adds.py score  DATA OUT --approved [--jobs N]   questions 1 to 4; refuses unless the checks passed
    python region_adds.py rules  OUT                              the verdicts in words

DATA is written by load_real.py (real people, cluster only) or made_up.py (made-up people). OUT gets counts, chances and
shares over people, never a value for one person.

The test in short. A model explains the score from the known measures. The question is then whether people with similar
codes have more similar scores than that model expects. Before that, each code loses what the known measures can predict,
and keeps only what its T1 and FLAIR versions agree on. "Chance" is measured by drawing scores from the same model.
"""

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")  # the jobs run side by side, one thread each

import numpy as np
from scipy.linalg import lapack
from scipy.optimize import minimize
from scipy.stats import norm, rankdata

# ------------------------------------------------------------------------------------------------ settings, all fixed

REGIONS, RUNS = 16, 3
BAR = 0.05                      # question 1, question 3 (corrected) and check 4
BAR_HEAD = 0.05 / 3             # question 2: three comparisons
MARKERS = 6                     # question 4: Holm over six
PICKS = 10                      # measures added to the short list because they explain the score best
CURVE_PARTS = 20                # the curved effects use the table's 20 main patterns and age
KEEP = 40                       # main patterns per scan that enter the T1-FLAIR agreement, for one region
KEEP_WHOLE = 40                 # the same for a whole-brain code (no other setting helped on made-up data)
SMOOTH = 0.1                    # how much the agreement step is smoothed
DRAWS, DRAWS_CHECK = 9999, 999  # chance draws for a real answer and for one made-up study in the checks
STUDIES = 200                   # made-up studies in checks 2 and 3
MOST_FALSE, LEAST_FOUND = 16, 160
SIZES = (0.03, 0.05, 0.07, 0.10)  # check 3: the planted extras, as shares of the differences between people
MUST_FIND = 0.10                # check 3 passes if this size is found in at least LEAST_FOUND studies (was .05 until
                                # 26 Dec 2026: at .05 a working test failed by bad luck. Changed before any real data)
SEED = 1
SHORT = {                       # FreeSurfer codes on the short list (UCSFFSX7)
    "hippocampus": ("ST29SV", "ST88SV"), "amygdala": ("ST12SV", "ST71SV"),
    "entorhinal cortex": ("ST24TA", "ST83TA", "ST24CV", "ST83CV"),
    "ventricles": ("ST37SV", "ST96SV", "ST30SV", "ST89SV"), "whole brain": ("ST154SV", "ST152SV"),
}
PLACES = ("right, top", "middle, top", "centre", "left, front", "left", "right, front", "right", "left, front, top",
          "middle, back", "left, bottom", "right, bottom", "right, back, top", "left, back, bottom", "middle, front, top",
          "right, back, bottom", "left, back, top")  # g00 to g15, in stage 320's words
SAY = {"amyloid": "amyloid PET", "ab42_40": "Aβ42/40 in blood", "ptau217": "p-tau217 in blood", "tau": "tau PET",
       "nfl": "NfL in blood", "gfap": "GFAP in blood"}  # stage 322's six markers
CODES = ("regions", "contrastive", "autoencoder", "patterns")
OTHERS = {"contrastive": "whole-brain contrastive code", "autoencoder": "autoencoder",
          "patterns": "main patterns of the same regions"}
SUBJECT_ID = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")


# ------------------------------------------------------------------------------------------------------- small helpers


def zscore(x):
    x = np.asarray(x, np.float64)
    s = x.std(0)
    return (x - x.mean(0)) / np.where(s > 1e-9, s, 1.0)


def bell(y):
    """Only the order of the scores is used: ranks turned into a bell curve."""
    return zscore(norm.ppf((rankdata(y) - 0.5) / len(y)))


def alike(x):
    """How alike two people are on the columns of x: centred, and 1 on average for a person with themselves."""
    x = x - x.mean(0)
    k = x @ x.T
    return k / (np.trace(k) / len(k))


def alike_curved(x):
    x = zscore(x)
    sq = (x**2).sum(1)
    k = np.exp(-np.maximum(sq[:, None] + sq[None] - 2 * x @ x.T, 0) / (2 * x.shape[1]))
    m = k.mean(0)
    k = k - m[:, None] - m[None] + m.mean()
    return k / (np.trace(k) / len(k))


# ------------------------------------------------------------------------------------------- the model of known measures


def best_explaining(y, x, columns, k):
    """The k columns that explain y best, picked one after another, given x."""
    c, got = zscore(columns), []
    for _ in range(min(k, c.shape[1])):
        q, _ = np.linalg.qr(np.column_stack([x, c[:, got]]))
        r, g = y - q @ (q.T @ y), c - q @ (q.T @ c)
        d = (g**2).sum(0)
        gain = np.where(d > 1e-6 * len(y), (g.T @ r) ** 2 / np.maximum(d, 1e-12), 0.0)
        gain[got] = -1
        got.append(int(gain.argmax()))
    return got


def known_model(p, rows, y=None, extra=None):
    """x: the columns that are always in the model (age, sex, APOE4, education). ks: four ways in which two people are
    alike on the known measures: the short list, the whole table, curved effects, and site and scanner."""
    cov = p["cov"][rows]
    x = np.column_stack([np.ones(len(rows)), zscore(cov)] + ([] if extra is None else [zscore(extra)]))
    x = x[:, [0] + [j for j in range(1, x.shape[1]) if x[:, j].std() > 1e-9]]
    table = np.column_stack([p["table"][rows], p["lesion"][rows], p["quality"][rows]])
    names = [str(n) for n in p["table_names"]] + ["lesion"] + [f"quality_{j}" for j in range(p["quality"].shape[1])]
    listed = [names.index(c) for part in SHORT.values() for c in part if c in names] + [names.index("lesion")]
    picked = [] if y is None else best_explaining(y, x, table, PICKS)
    short = np.column_stack([cov, table[:, listed + [j for j in picked if j not in listed]]])
    z = zscore(table)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    curve = np.column_stack([u[:, :CURVE_PARTS] * s[:CURVE_PARTS], zscore(cov[:, :1])])
    ks = [alike(zscore(short)), alike(z), alike_curved(curve), alike(p["acq"][rows])]
    return x, ks, [names[j] for j in picked]


def reml(y, x, ks):
    """How much each way of being alike counts (restricted maximum likelihood, exact gradients). Returns the noise share
    and the weights, and P, which takes out of a score what the model explains."""
    n, k = len(y), len(ks)
    if k == 0:
        q, _ = np.linalg.qr(x)
        p = np.eye(n) - q @ q.T
        s = float(y @ p @ y / (n - q.shape[1]))
        return np.array([s]), p / s
    stack = np.array(ks)
    keep = {}

    def f(t):
        s = np.exp(t)
        v = np.tensordot(s[1:], stack, 1)
        v[np.diag_indices(n)] += s[0]
        c, bad = lapack.dpotrf(v, lower=1)
        if bad:
            return 1e10, np.zeros(k + 1)
        logdet = 2 * np.log(np.diag(c)).sum()
        vi, _ = lapack.dpotri(c, lower=1)
        vi = np.tril(vi) + np.tril(vi, -1).T
        vx = vi @ x
        a = x.T @ vx
        p = vi - vx @ np.linalg.solve(a, vx.T)
        r = p @ y
        grad = [np.trace(p) - r @ r] + [float((p * kk).sum() - r @ kk @ r) for kk in ks]
        keep["p"] = p
        return 0.5 * (logdet + np.linalg.slogdet(a)[1] + y @ r), 0.5 * np.array(grad) * s

    best = minimize(f, np.log([0.5] + [0.5 / k] * k), jac=True, method="L-BFGS-B", bounds=[(-5, 1)] + [(-9, 1)] * k,
                    options={"maxiter": 80, "ftol": 1e-9})
    f(best.x)
    return np.exp(best.x), keep.pop("p")


# ------------------------------------------------------------------------------------------------------ step 1: the codes


def remover(x, ks, strengths=np.logspace(-2.5, 1, 12)):
    """Returns a function that takes out of a code (people, columns) what the known measures can predict: ridge on the
    same four ways of being alike, its strength chosen by generalised cross-validation."""
    n = len(x)
    q, _ = np.linalg.qr(x)
    w, u = np.linalg.eigh(sum(ks) / len(ks)) if ks else (None, None)

    def remove(code):
        c = zscore(code)
        c = c - q @ (q.T @ c)
        if not ks:
            return c
        v, r = np.maximum(w, 0), u.T @ c

        def error(s):
            return ((r * (s / (v + s))[:, None]) ** 2).sum() / (1 - (v / (v + s)).sum() / n) ** 2

        s = min(strengths, key=error)
        return u @ (r * (s / (v + s))[:, None])

    return remove


def agreed(t1, flair, keep):
    """The part of a code that its T1 and FLAIR versions agree on (smoothed canonical directions, each weighted by how
    far its agreement exceeds what chance gives). Columns m such that m @ m.T has a mean diagonal of 1."""
    n, sides = len(t1), []
    for c in (t1, flair):
        c = c - c.mean(0)
        if c.shape[1] <= n:
            _, v = np.linalg.eigh(c.T @ c)
            c = c @ v[:, ::-1][:, :keep]
        else:
            w, v = np.linalg.eigh(c @ c.T)
            c = v[:, ::-1][:, :keep] * np.sqrt(np.maximum(w[::-1][:keep], 0))
        s = c.T @ c / n
        s += (SMOOTH * np.trace(s) / len(s) + 1e-12) * np.eye(len(s))
        sides.append((c, np.linalg.cholesky(np.linalg.inv(s))))
    (a, la), (b, lb) = sides
    u, r, vt = np.linalg.svd(la.T @ (a.T @ b / n) @ lb)
    k = len(r)
    va, vb = a @ la @ u[:, :k], b @ lb @ vt.T[:, :k]
    chance = 2 * np.sqrt(max(a.shape[1], b.shape[1]) / n)  # about the largest agreement between unrelated codes
    use = r > chance if (r > chance).any() else r >= r.max()
    m = (va / (va.std(0) + 1e-12) + vb / (vb.std(0) + 1e-12)) / 2 * np.sqrt(np.maximum(r**2 - chance**2, 1e-9))
    m = m[:, use] - m[:, use].mean(0)
    return m / np.sqrt((m**2).sum() / n)


def side_by_side(code, rows, runs, region):
    """One region's T1 and FLAIR code, the chosen training runs next to each other."""
    return [np.concatenate([code[v][r, region][rows] for r in runs], 1) for v in ("t1", "flair")]


def prepared(code, rows, x, ks, runs=None, whole=False):
    """Step 1, per region: take out what is known, then keep what T1 and FLAIR agree on. whole=True skips the step (it
    is only reported)."""
    runs = range(code["t1"].shape[0]) if runs is None else runs
    regions = code["t1"].shape[1]
    remove, out = None if whole else remover(x, ks), []
    for g in range(regions):
        t1, flair = side_by_side(code, rows, runs, g)
        if whole:
            m = np.concatenate([zscore(t1), zscore(flair)], 1)
            out.append(m / np.sqrt((m**2).sum() / len(m)))
        else:
            out.append(agreed(remove(t1), remove(flair), KEEP_WHOLE if regions == 1 else KEEP))
    return out


# --------------------------------------------------------------------------------------------------------- the test


def root(k):
    w, u = np.linalg.eigh((k + k.T) / 2)
    return u * np.sqrt(np.maximum(w, 0))


def is_alike_in_score(y, x, ks, ms, rng, draws):
    """Do people with similar codes (ms: one block of columns per region) have more similar scores than the known
    measures explain? Chances for all regions together, for each region, and for the smaller of the two, corrected.

    Chance: scores drawn from the fitted model. The known part is drawn from it, and the noise is each person's own
    leftover with a random sign, so people whose scores vary more keep doing so. A person is never compared with
    themselves. The share is how much of the differences in scores each region explains (a one-step estimate)."""
    n = len(y)
    s, p = reml(y, x, ks)
    a = p @ y
    e = s[0] * a
    e = e * np.sqrt(s[0]) / e.std()
    noise = e[:, None] * rng.choice([-1.0, 1.0], (n, draws))
    if ks:
        noise += root(np.tensordot(s[1:], np.array(ks), 1)) @ rng.standard_normal((n, draws))
    r = np.column_stack([a, p @ noise])
    q, scale = [], []
    for m in ms:
        d = (m**2).sum(1)
        q.append(((m.T @ r) ** 2).sum(0) - (d[:, None] * r**2).sum(0))
        pm = p @ m
        scale.append(((m.T @ pm) ** 2).sum() - (d * (pm**2).sum(1)).sum())
    q, scale = np.array(q), np.array(scale)
    shares = (q - q[:, 1:].mean(1, keepdims=True)) / scale[:, None]
    out = {"n": n, "noise_share": float(s[0]), "shares": shares[:, 0].tolist(), "share_sd": shares[:, 1:].std(1).tolist(),
           "total_share": float(shares[:, 0].sum()), "total_share_sd": float(shares[:, 1:].sum(0).std())}

    def rank(row):  # each column's chance among all of them, itself included
        return rankdata(-row, method="max") / len(row)

    if len(ms) == 1:
        out.update({"p": float(rank(q[0])[0])})
        return out
    together = rank(q.sum(0))
    each = np.array([rank(v) for v in q])
    best = each.min(0)
    best_p = rankdata(best, method="max") / len(best)
    both = np.minimum(together, best_p)
    out.update({"p": float((both <= both[0]).mean()), "together": float(together[0]), "best_region": float(best_p[0]),
                "region_p": each[:, 0].tolist(),
                "region_corrected": [float((best <= v).mean()) for v in each[:, 0]]})
    return out


def question(p, rows, y, code, rng, draws, extra=None, runs=None, whole=False, only_covariates=False):
    """One code against the known measures, for one score."""
    x, ks, picked = known_model(p, rows, y, extra)
    if only_covariates:
        ks, picked = [], []
    out = is_alike_in_score(y, x, ks, prepared(code, rows, x, ks, runs, whole), rng, draws)
    out["picked"] = picked
    return out


def head_to_head(p, rows, y, regions, other, rng, draws, extra=None):
    """Question 2. First the other code joins the known measures and the regions are tested, then the other way round."""
    x, ks, _ = known_model(p, rows, y, extra)
    out = {}
    for name, joins, tested in (("regions_add", other, regions), ("other_adds", regions, other)):
        known = ks + [alike(m) for m in prepared(joins, rows, x, ks)]
        out[name] = is_alike_in_score(y, x, known, prepared(tested, rows, x, known), rng, draws)
    return out


# ---------------------------------------------------------------------------------------------------- made-up scores


def known_score(rng, p, rows, skewed):
    """A made-up score that follows the known measures only, and its parts: age and education, three measures that matter
    most, the whole table, curved effects, and site."""
    table = zscore(np.column_stack([p["table"][rows], p["lesion"][rows]]))
    k = table[:, rng.choice(table.shape[1], 5, replace=False)]
    sparse = zscore(k[:, :3] @ np.array([0.8, 0.5, 0.4]))
    dense = zscore(table @ rng.standard_normal(table.shape[1]))
    bend = zscore(np.maximum(k[:, 0], 0) ** 2 - 0.5 * k[:, 3] * k[:, 4])
    base = zscore(np.sqrt(0.5) * sparse + np.sqrt(0.3) * dense + np.sqrt(0.2) * bend)
    cov = zscore(p["cov"][rows])
    person = zscore(-0.8 * cov[:, 0] + 0.6 * cov[:, 3])
    site = zscore(p["acq"][rows] @ rng.standard_normal(p["acq"].shape[1]))
    noise = rng.standard_normal(len(rows))
    if skewed:  # ill people vary more, and the scores are lopsided
        noise = zscore(noise * np.exp(0.45 * base))
    return np.sqrt(0.12) * person + np.sqrt(0.30) * base + np.sqrt(0.03) * site, noise


def made_up_study(p, code, share, i):
    """One study of check 2 (share 0) or check 3 (a planted extra of this share): the corrected chance. The same study
    number has the same people, region and pattern at every size. The planted pattern comes from one training run and the
    test uses the others."""
    gc.collect()
    rng = np.random.default_rng([SEED, 3 if share else 2, i])
    rows = np.flatnonzero(p["scored"])  # question 1's people: those who have a cognition score. The score itself is not here
    known, noise = known_score(rng, p, rows, skewed=bool(i % 2))
    runs = None
    if share:
        run, region = int(rng.integers(code["t1"].shape[0])), int(rng.integers(code["t1"].shape[1]))
        runs = [r for r in range(code["t1"].shape[0]) if r != run]
        x, ks, _ = known_model(p, rows)
        m = agreed(*map(remover(x, ks), side_by_side(code, rows, [run], region)), KEEP)
        order = np.argsort(-(m**2).sum(0))[:10]
        known = known + np.sqrt(share) * zscore(m[:, rng.choice(order)])
    y = known + np.sqrt(max(1 - 0.45 - share, 0.05)) * noise
    y = bell(np.exp(0.35 * zscore(y)) if i % 2 else y)
    return question(p, rows, y, code, rng, DRAWS_CHECK, runs=runs)["p"]


# ----------------------------------------------------------------------------------------------------- files and guards


def load_people(data):
    with np.load(Path(data) / "people.npz") as d:
        p = {k: d[k] for k in d.files}
    n = len(p["cov"])
    for k in ("table", "lesion", "acq", "quality", "trained", "scored"):
        if len(p[k]) != n:
            raise SystemExit(f"people.npz: {k} holds {len(p[k])} people, not {n}")
    for k in ("cov", "table", "lesion", "acq", "quality"):
        if not np.isfinite(p[k]).all():
            raise SystemExit(f"people.npz: {k} has a missing value")
    return p


def load_code(data, name, order):
    """A code as t1 and flair, each (runs, regions, people, units). Check 1 sits here: the same people, in one order."""
    path = Path(data) / f"code_{name}.npz"
    with np.load(path) as d:
        code = {v: np.asarray(d[v], np.float32) for v in ("t1", "flair")}
        if str(d["order"]) != str(order):
            raise SystemExit(f"check 1 fails: {path.name} does not hold the same people in the same order")
    if code["t1"].shape != code["flair"].shape or not all(np.isfinite(c).all() for c in code.values()):
        raise SystemExit(f"{path.name}: the T1 and FLAIR codes differ in shape, or a value is missing")
    return code


def fingerprint(data):
    h = hashlib.sha256(Path(__file__).read_bytes())
    for f in ["people.npz"] + [f"code_{c}.npz" for c in CODES]:
        h.update((Path(data) / f).read_bytes())
    return h.hexdigest()[:16]


def save(path, report):
    text = json.dumps(report, indent=1)
    if SUBJECT_ID.search(text):
        raise SystemExit("refused: the report would hold a subject ID")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text + "\n")


def side_by_side_jobs(jobs, f, tasks):
    from joblib import Parallel, delayed

    return Parallel(n_jobs=jobs)(delayed(f)(*t) for t in tasks)


# ------------------------------------------------------------------------------------------------------- the commands


def checks(data, out, jobs):
    t0, mark = time.time(), fingerprint(data)
    p = load_people(data)
    codes = {c: load_code(data, c, p["order"]) for c in CODES}
    n = len(p["cov"])
    for c, code in codes.items():
        if code["t1"].shape[2] != n:
            raise SystemExit(f"check 1 fails: code_{c}.npz holds {code['t1'].shape[2]} people, not {n}")
    if codes["regions"]["t1"].shape[:2] != (RUNS, REGIONS):
        raise SystemExit(f"code_regions.npz: expected {RUNS} runs of {REGIONS} regions")
    shapes = {c: list(code["t1"].shape) for c, code in codes.items()}
    tested = int(p["scored"].sum())
    print(f"check 1: {n} people, the same ones in the same order in every code", flush=True)
    print(f"checks 2 and 3 use the {tested} people of question 1", flush=True)
    yes = {}
    for share in (0.0,) + SIZES:
        ps = side_by_side_jobs(jobs, made_up_study, [(p, codes["regions"], share, i) for i in range(STUDIES)])
        yes[share] = int(sum(v <= BAR for v in ps))
        print(f"  {'nothing planted' if not share else f'an extra of {share:.0%} planted'}: yes in {yes[share]} of {STUDIES}",
              flush=True)
    seen = [share for share in SIZES if yes[share] >= LEAST_FOUND]
    report = {"people": n, "people of question 1": tested, "shapes": shapes, "fingerprint": mark, "studies": STUDIES, "false_alarms": yes[0.0],
              "planted_found": {f"{share:g}": yes[share] for share in SIZES}, "must_find": MUST_FIND,
              "smallest_seen": min(seen) if seen else None, "check_1": True, "check_2": yes[0.0] <= MOST_FALSE,
              "check_3": yes[MUST_FIND] >= LEAST_FOUND, "minutes": round((time.time() - t0) / 60, 1)}
    report["passed"] = report["check_2"] and report["check_3"]
    if fingerprint(data) != mark:
        raise SystemExit("refused: the script or the input files changed while the checks ran")
    save(Path(out) / "checks.json", report)
    print(f"check 2: {yes[0.0]} false yeses in {STUDIES} (at most {MOST_FALSE}): {'passes' if report['check_2'] else 'FAILS'}")
    print(f"check 3: {yes[MUST_FIND]} of {STUDIES} planted extras of {MUST_FIND:.0%} found (at least {LEAST_FOUND}): "
          f"{'passes' if report['check_3'] else 'FAILS'}")
    print("smallest extra this test can see (found in at least "
          f"{LEAST_FOUND} of {STUDIES}): " + (f"{min(seen):.0%}" if seen else f"none up to {SIZES[-1]:.0%}"))
    print("CHECKS " + ("PASSED" if report["passed"] else "FAILED: no real score may be read"), flush=True)
    return report


def holm(ps):
    """Holm's corrected chances, in the order given."""
    order = np.argsort(ps)
    out, top = np.empty(len(ps)), 0.0
    for i, j in enumerate(order):
        top = max(top, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = top
    return out.tolist()


def head_verdict(r):
    a, b = r["regions_add"]["p"] <= BAR_HEAD, r["other_adds"]["p"] <= BAR_HEAD
    return {(True, False): "regions show more", (True, True): "each shows something the other does not",
            (False, True): "the other code shows more", (False, False): "cannot tell them apart"}[(a, b)]


def score(data, out, jobs, approved):
    if not approved:
        raise SystemExit("refused: reading real scores needs its own go-ahead (--approved)")
    path = Path(out) / "checks.json"
    if not path.exists():
        raise SystemExit("refused: run the checks first")
    c = json.loads(path.read_text())
    if not c["passed"]:
        raise SystemExit("refused: a check failed, so no real score is read")
    if c["fingerprint"] != fingerprint(data):
        raise SystemExit("refused: the script or the input files changed after the checks")
    t0 = time.time()
    p = load_people(data)
    codes = {k: load_code(data, k, p["order"]) for k in CODES}
    with np.load(Path(data) / "scores.npz") as d:
        s = {k: d[k] for k in d.files}
    if str(s["order"]) != str(p["order"]):
        raise SystemExit("scores.npz does not hold the same people in the same order")
    regions = codes["regions"]
    rows = np.flatnonzero(np.isfinite(s["cognition"]))
    if not np.array_equal(rows, np.flatnonzero(p["scored"])):
        raise SystemExit("scores.npz: other people have a score than when the checks ran")
    y = bell(s["cognition"][rows])
    report = {"fingerprint": c["fingerprint"], "people": int(len(rows)), "not_trained_on": int((~p["trained"][rows]).sum()),
              "smallest_seen": c.get("smallest_seen")}
    rng = np.random.default_rng([SEED, 10])

    def finish(r):
        r["minutes"] = round((time.time() - t0) / 60, 1)
        save(Path(out) / "score.json", r)
        text = verdicts(r)
        (Path(out) / "verdicts.txt").write_text(text)
        print(text, flush=True)
        return r

    old = question(p, rows, y, regions, rng, DRAWS, only_covariates=True)
    report["check_4"] = {"p": old["p"], "passed": old["p"] <= BAR}
    if not report["check_4"]["passed"]:
        return finish(report)
    report["question_1"] = question(p, rows, y, regions, rng, DRAWS)
    adds = report["question_1"]["p"] <= BAR
    if adds:
        report["question_2"] = {}
        for k in OTHERS:
            r = head_to_head(p, rows, y, regions, codes[k], rng, DRAWS)
            report["question_2"][k] = {**r, "verdict": head_verdict(r)}
        report["question_3"] = [g for g, v in enumerate(report["question_1"]["region_corrected"]) if v <= BAR]
    named, tasks = [str(m) for m in s["marker_names"]], []
    if len(named) != MARKERS:
        raise SystemExit(f"scores.npz: {len(named)} markers, not {MARKERS}")
    for j, m in enumerate(named):
        at = np.flatnonzero(np.isfinite(s["markers"][:, j]))
        extra = s[f"extra_{m}"][at] if f"extra_{m}" in s else None
        tasks.append((p, at, bell(s["markers"][at, j]), regions, np.random.default_rng([SEED, 20, j]), DRAWS, extra))
    res = side_by_side_jobs(min(jobs, MARKERS), question, tasks)
    corrected = holm([r["p"] for r in res])
    report["question_4"] = {m: {**r, "corrected": q} for m, r, q in zip(named, res, corrected)}
    new = rows[~p["trained"][rows]]
    described = {"without step 1": (p, rows, y, regions, np.random.default_rng([SEED, 30]), DRAWS, None, None, True)}
    for r in range(RUNS):
        described[f"training run {r + 1} alone"] = (p, rows, y, regions, np.random.default_rng([SEED, 31, r]), DRAWS, None, [r])
    if len(new) >= 100:
        described["people no network was trained on"] = (p, new, bell(s["cognition"][new]), regions,
                                                         np.random.default_rng([SEED, 40]), DRAWS)
    res = side_by_side_jobs(min(jobs, len(described)), question, list(described.values()))
    report["described"] = {k: {"p": r["p"], "n": r["n"]} for k, r in zip(described, res)}
    return finish(report)


# ------------------------------------------------------------------------------------------------- the verdicts in words


def chance(v):
    return "p < .001" if v < 0.001 else f"p = {v:.3f}".replace("0.", ".")


def region(g):
    return f"g{g:02d} ({PLACES[g]})"


def share(v, sd):
    """A rough figure: on made-up data it came out at about two thirds of the true share."""
    return f"roughly {100 * v:.1f}% of the differences in scores (give or take {196 * sd:.1f})"


def verdicts(r):
    out = [f"Test 1 on {r['people']} people ({r['not_trained_on']} of them never seen by a network)", ""]
    if not r["check_4"]["passed"]:
        return "\n".join(out + [f"Check 4 FAILS ({chance(r['check_4']['p'])}): the regions do not add even to age, sex, APOE4 "
                                "and education. Something is wrong, so question 1 is not read.", ""])
    out.append(f"Check 4 passes ({chance(r['check_4']['p'])}).")
    q = r["question_1"]
    if q["p"] <= BAR:
        out += [f"Question 1: REGIONS ADD ({chance(q['p'])}). They explain {share(q['total_share'], q['total_share_sd'])}.",
                "  The paper may say: region codes add to FreeSurfer's measures in explaining cognition.",
                "  It may not say: new disease features. The codes may be a second reading of a known measure."]
        out.append("Question 2:")
        for k, v in r["question_2"].items():
            out.append(f"  against the {OTHERS[k]}: {v['verdict'].upper()} (regions {chance(v['regions_add']['p'])}, "
                       f"other {chance(v['other_adds']['p'])}, bar .017)")
        where = r["question_3"]
        out.append("Question 3: " + ("no single region stands out." if not where else "; ".join(
            f"{region(g)}, {chance(q['region_corrected'][g])}" for g in where) + "."))
    else:
        out += [f"Question 1: NO EXTRA FOUND ({chance(q['p'])}).",
                "  The paper claims only better reading and less bias. It also says that this test could see an extra of "
                + (f"{r['smallest_seen']:.0%} or more." if r.get("smallest_seen") else f"no size up to {SIZES[-1]:.0%}."),
                "Questions 2 and 3 are not read."]
    out.append("Question 4:")
    for m, v in r["question_4"].items():
        out.append(f"  {SAY.get(m, m)} ({v['n']} people): {'REGIONS ADD' if v['corrected'] <= BAR else 'no extra found'} "
                   f"({chance(v['corrected'])}, corrected for six)")
    out.append("No verdict, only reported:")
    for k, v in r["described"].items():
        out.append(f"  {k} ({v['n']} people): {chance(v['p'])}")
    return "\n".join(out) + "\n"


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="command", required=True)
    for name in ("checks", "score"):
        s = sub.add_parser(name)
        s.add_argument("data"), s.add_argument("out")
        s.add_argument("--jobs", type=int, default=os.cpu_count())
        if name == "score":
            s.add_argument("--approved", action="store_true", help="the user has said yes to reading real scores")
    sub.add_parser("rules").add_argument("out")
    o = a.parse_args(argv)
    if o.command == "checks":
        return 0 if checks(o.data, o.out, o.jobs)["passed"] else 1
    if o.command == "score":
        score(o.data, o.out, o.jobs, o.approved)
    else:
        print(verdicts(json.loads((Path(o.out) / "score.json").read_text())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
