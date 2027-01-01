"""Stage 325 (rules: NOTES.md): one graph with APOE4, six biomarkers, the brain (the 16 regional codes) and cognition. No training.

    python graph325.py score OUT.json ADNI --anchors CSV --manifest CSV --freesurfer CSV --homes JSON [--jobs 16]
    python graph325.py rules OUT.json --homes JSON [--summary rules.txt]

A link is direct when no set of the other nodes explains it: its p value is the largest over all those sets. Then the same with one region
in the brain's place, one at a time. OUT.json holds p values, shares and counts over people, nothing per person.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import beta, chi2, norm

import graph320 as G
import graph322 as B

SEEDS, REGIONS = G.SEEDS, G.REGIONS
NODES = ("APOE4", *B.MARKERS, "brain", "cognition")
SAY = {"APOE4": "APOE4", **B.MARKERS, "brain": "the brain", "cognition": "cognition"}
KNOWN, MARKS, BRAIN, COG = 7, range(1, 7), 7, 8  # nodes 0-6 may be adjusted for; so may the brain; cognition, a result, never
NEAR = 730  # a biomarker's largest distance from the scan, in days (stage 322: 365)
ALPHA, GONE = 0.01, 0.05  # a link is there below .01 and gone from .05 on
FALSE = 0.03, 0.07  # made-up links without a cause: at most so many below .01 and below .05
WHOLE = 40  # the whole code (16 regions x 10 components) is read with 40 effective numbers and adjusted for with 40 components
SUBSETS, PART = 100, 0.8
PLANTED, DRAWS, REGION_DRAWS = (0.0, 0.05, 0.10, 0.15), 100, 8
VARIANTS = {"T1": ("R", 0), "FLAIR": ("R", 1), "untrained": ("U", 0), "plain components": ("P", 0), "scanner": ("R", 0), "curved": ("R", 0), "body mass": ("R", 0), "one year": ("R", 0)}
CHECKS = {"scanner": "site, scan protocol, phase and field strength", "curved": "curved relations between the nodes", "body mass": "body mass"}
TOLD = {"T1": "trained codes, T1", "FLAIR": "trained codes, FLAIR", "untrained": "the same networks untrained", "plain components": "plain components of the regions",
        **{k: f"T1, {v} also adjusted for" for k, v in CHECKS.items()}, "one year": "T1, only the people whose biomarkers are all within one year", "FreeSurfer": "FreeSurfer's volumes in the codes' place"}


# --- one test ------------------------------------------------------------------------------------------------------------------


def tail(kappa, q, free):
    """P(sum of kappa_i z_i^2 >= q x sum of all ``free`` z_i^2) for independent normal z, one value for each q (saddlepoint)."""
    q = np.clip(q, 1e-9, 1 - 1e-9)[:, None]
    a, many = np.hstack([kappa - q, -q]), np.r_[np.ones(len(kappa)), free - len(kappa)]
    low, high = (1 - 1e-10) / (2 * np.minimum(a.min(1), -1e-12)), (1 - 1e-10) / (2 * np.maximum(a.max(1), 1e-12))
    for _ in range(50):
        t = (low + high) / 2
        up = (many * a / (1 - 2 * t[:, None] * a)).sum(1) > 0
        low, high = np.where(up, low, t), np.where(up, t, high)
    f = 1 - 2 * t[:, None] * a
    w = np.sign(t) * np.sqrt(np.maximum((many * np.log(f)).sum(1), 0))
    v = t * np.sqrt(2 * (many * (a / f) ** 2).sum(1))
    with np.errstate(all="ignore"):
        return np.where(np.abs(w) < 1e-4, 0.5, norm.sf(w + np.log(v / w) / w))


def basis(columns):
    u, s, _ = np.linalg.svd(columns, full_matrices=False)
    return u[:, s > 1e-8 * s[0]]


def without(base, *parts):
    """The parts after a linear fit on ``base`` and an intercept; that fit's leverages and its number of columns."""
    q = basis(np.column_stack([np.ones(len(base)), base]))
    return *(x - q @ (q.T @ x) for x in parts), (q**2).sum(1), q.shape[1]


def beyond(v, s, curved, *parts):
    """The parts after a linear fit on the nodes in the set s (and their squares); all already cleaned of the base."""
    on = [j for j in range(KNOWN) if s >> j & 1]
    if not on:
        return *parts, 0.0, 0
    q = basis(np.column_stack([v[0][:, on]] + ([v[1][:, on]] if curved else [])))
    return *(x - q @ (q.T @ x) for x in parts), (q**2).sum(1), q.shape[1]


def penalty(x, amount):
    """The ridge penalty that leaves the columns of x this many effective numbers."""
    d = np.linalg.eigvalsh(x.T @ x).clip(0)
    low, high = 1e-12 * d[-1], 1e12 * d[-1]
    for _ in range(100):
        mid = np.sqrt(low * high)
        low, high = (mid, high) if (d / (d + mid)).sum() > amount else (low, mid)
    return mid


def code_tests(v, x, base, curved=False, made=(), only=None):
    """Nodes v (people x nodes) against the whole code x, beyond ``base`` and every set of the nodes 0-6: do people with alike codes also
    have alike leftover values (a ridge score test)? Returns p and strength (nodes x sets; nan where the node is in the set), and the p
    values of made-up versions of the nodes (``made``: pairs of a node and its versions, people x versions). Strength: the correlation of
    what is left of a person's value with what the code predicts for them when they are left out of the fit."""
    n, nodes = v.shape
    p, r, extra = np.full((nodes, 1 << KNOWN), np.nan), np.full((nodes, 1 << KNOWN), np.nan), [np.full((y.shape[1], 1 << KNOWN), np.nan) for _, y in made]
    v0, v2, x, *new, own, used = without(base, v, v**2, x, *(y for _, y in made))
    lam = penalty(x, WHOLE)
    for s in range(1 << KNOWN):
        rest = [j for j in (range(nodes) if only is None else only) if not s >> j & 1]
        versions = [i for i, (j, _) in enumerate(made) if not s >> j & 1]
        if not rest and not versions:
            continue
        left, y, more, cols = beyond((v0, v2), s, curved, x, np.column_stack([v0[:, rest]] + [new[i] for i in versions]))
        w, u = np.linalg.eigh(left.T @ left)
        keep = w > 1e-9 * w[-1]
        w, u = w[keep], left @ (u[:, keep] / np.sqrt(w[keep]))
        kappa, z = w / (w + lam), u.T @ y
        got, t = tail(kappa, (kappa @ z**2) / (y**2).sum(0), n - used - cols), len(rest)
        p[rest, s] = got[:t]
        for i, part in zip(versions, np.split(got[t:], np.cumsum([new[i].shape[1] for i in versions])[:-1])):
            extra[i][:, s] = part
        if t:
            lever = (own + more)[:, None] if s else own[:, None]
            alone = y[:, :t] / (1 - lever)
            guess = alone - (y[:, :t] - u @ (kappa[:, None] * z[:, :t])) / (1 - lever - (u**2 @ kappa)[:, None])
            r[rest, s] = ((guess - guess.mean(0)) * (alone - alone.mean(0))).mean(0) / (guess.std(0) * alone.std(0))
    return p, r, extra


def place_tests(v, blocks, base, curved=False, made=(), only=None):
    """The same for each region's few numbers by themselves (an F test): p (nodes x regions x sets), and the made-up versions' p."""
    n, nodes = v.shape
    p, extra = np.full((nodes, len(blocks), 1 << KNOWN), np.nan), [np.full((y.shape[1], len(blocks), 1 << KNOWN), np.nan) for _, y in made]
    v0, v2, *rest_, own, used = without(base, v, v**2, *blocks, *(y for _, y in made))
    blocks, new = rest_[: len(blocks)], rest_[len(blocks) :]
    for s in range(1 << KNOWN):
        rest = [j for j in (range(nodes) if only is None else only) if not s >> j & 1]
        versions = [i for i, (j, _) in enumerate(made) if not s >> j & 1]
        if not rest and not versions:
            continue
        *left, y, _, cols = beyond((v0, v2), s, curved, *blocks, np.column_stack([v0[:, rest]] + [new[i] for i in versions]))
        free, size = n - used - cols, (y**2).sum(0)
        for g, x in enumerate(left):
            if not x.shape[1]:
                continue
            z = x.T @ y
            got = beta.sf((z * np.linalg.solve(x.T @ x, z)).sum(0) / size, x.shape[1] / 2, (free - x.shape[1]) / 2)
            p[rest, g, s] = got[: len(rest)]
            for i, part in zip(versions, np.split(got[len(rest) :], np.cumsum([new[i].shape[1] for i in versions])[:-1])):
                extra[i][:, g, s] = part
    return p, extra


def pair_tests(v, block, base, curved=False):
    """Two nodes against each other, beyond ``base`` and every set of the nodes 0-6, without and with the brain (``block``: a few leading
    components of its code) also adjusted for: {(a, b): p (2 x sets)}, nan where a or b is in the set."""
    n, nodes = v.shape
    out = {(a, b): np.full((2, 1 << KNOWN), np.nan) for a in range(nodes) for b in range(a + 1, nodes)}
    for brain, first in enumerate((base, np.column_stack([base, block]))):
        v0, v2, _, used = without(first, v, v**2)
        for s in range(1 << KNOWN):
            rest = [j for j in range(nodes) if not s >> j & 1]
            y, _, cols = beyond((v0, v2), s, curved, v0[:, rest])
            y = y / np.linalg.norm(y, axis=0)
            p = chi2.sf(-(n - used - cols - 1.5) * np.log1p(-np.clip(np.abs(y.T @ y), 0, 1 - 1e-12) ** 2), 1)
            for i, a in enumerate(rest):
                for j in range(i + 1, len(rest)):
                    out[a, rest[j]][brain, s] = p[i, j]
    return out


# --- the graph ----------------------------------------------------------------------------------------------------------------


def components(x, k):
    x = x - x.mean(0)
    return np.linalg.svd(x, full_matrices=False)[0][:, :k]


def graph(d, x, curved=False):
    """All links of the graph with the code x as its brain: {(a, b): [p alone, largest p, the set (bits, the brain as bit 7)]}; the brain's
    p values and strengths for every set; the other pairs' p values for every set. Links with cognition use the people who have it."""
    who = d.tested
    p, r, _ = code_tests(d.nodes, x, d.base, curved)
    also = np.column_stack([d.nodes[who], d.cognition[who]])
    pc, rc, _ = code_tests(also, x[who], d.base[who], curved, only=[KNOWN])
    links, code = {}, (np.vstack([p, pc[KNOWN]]), np.vstack([r, rc[KNOWN]]))
    for a, line in enumerate(code[0]):
        links[(a, BRAIN) if a < KNOWN else (BRAIN, COG)] = [line[0], np.nanmax(line), int(np.nanargmax(line))]
    two = pair_tests(d.nodes, components(x, WHOLE), d.base, curved)
    two |= {(a, COG): t for (a, b), t in pair_tests(also, components(x[who], WHOLE), d.base[who], curved).items() if b == KNOWN}
    for ends, t in two.items():
        at = int(np.nanargmax(t))
        links[ends] = [t[0, 0], np.nanmax(t), at % t.shape[1] | (at // t.shape[1]) << BRAIN]
    return links, code, two


def places(d, blocks, curved=False):
    """[p alone, largest p] of the nodes 0-6 and cognition (rows) with each region in the brain's place (columns)."""
    who = d.tested
    p = place_tests(d.nodes, blocks, d.base, curved)[0]
    pc = place_tests(np.column_stack([d.nodes[who], d.cognition[who]]), [x[who] for x in blocks], d.base[who], curved, only=[KNOWN])[0]
    p = np.where(np.isnan(p := np.concatenate([p, pc[KNOWN:]])).all(2, keepdims=True), 1.0, p)
    return np.stack([p[:, :, 0], np.nanmax(p, 2)], 2)


def middle(graphs):
    """The networks together: for each link the middle p alone, and the middle of the largest p values with its set."""
    out = {}
    for ends in graphs[0]:
        rows = sorted((g[ends] for g in graphs), key=lambda t: t[1])
        out[ends] = [float(np.median([t[0] for t in rows])), *rows[len(rows) // 2][1:]]
    return out


def imitate(v, x, base, shares, draws, *key):
    """Made-up versions of every marker: its fit on the other nodes, plus leftover of the same size that follows a random direction of the
    code x by each share. Share 0 has no link of its own. Returns [(marker, people x (shares x draws))]."""
    out = []
    for m in MARKS:
        q, rng = basis(np.column_stack([np.ones(len(v)), base, np.delete(v, m, 1)])), np.random.default_rng([325, 3, *key, m])
        fit = q @ (q.T @ v[:, m])
        unit = lambda y: (y := y - q @ (q.T @ y)) / np.linalg.norm(y, axis=0)  # noqa: E731, B023
        left = [np.sqrt(share) * unit(x @ rng.standard_normal((x.shape[1], draws))) + np.sqrt(1 - share) * unit(rng.standard_normal((len(x), draws))) for share in shares]
        out.append((m, fit[:, None] + np.linalg.norm(v[:, m] - fit) * np.column_stack(left)))
    return out


def planted(v, x, base, shares, draws, *key):
    """How often a made-up marker's link to the whole code stays below .01 and below .05 for every set: markers x 2 x shares."""
    p = code_tests(v, x, base, made=imitate(v, x, base, shares, draws, *key), only=[])[2]
    return np.array([[(np.nanmax(t, 1) < level).reshape(len(shares), draws).mean(1) for level in (ALPHA, GONE)] for t in p])


def planted_places(v, blocks, base, shares, draws, g):
    """The same for a link to region g: below .01 in that region, markers x shares."""
    p = place_tests(v, [blocks[g]], base, made=imitate(v, blocks[g], base, shares, draws, 1, g), only=[])[1]
    return np.array([(np.nanmax(t[:, 0], 1) < ALPHA).reshape(len(shares), draws).mean(1) for t in p])


# --- ADNI ---------------------------------------------------------------------------------------------------------------------


COLUMN = {"HIPPOCAMPUS": "HIPPOCAMPUS", "AMYGDALA": "AMYGDALA", "CAUDATE": "CAUDATE", "PUTAMEN": "PUTAMEN", "PALLIDUM": "PALLIDUM", "THALAMUS": "THALAMUS_PROPER", "ACCUMBENSAREA": "ACCUMBENS_AREA", "VENTRALDC": "VENTRALDC",
          "LATERALVENTRICLE": "LATERAL_VENTRICLE", "INFERIORLATERALVENTRICLE": "INF_LAT_VENT", "CEREBELLUMCORTEX": "CEREBELLUM_CORTEX", "CEREBELLUMWM": "CEREBELLUM_WHITE_MATTER"}


def column(structure):
    """The tau PET table's volume column of a structure of the answer key, or None where it has none (the middle ones)."""
    for side, short in (("Left", "LH"), ("Right", "RH")):
        if structure.startswith(side):
            name = structure[len(side):].upper()
            return f"{side.upper()}_{COLUMN[name]}_VOLUME" if name in COLUMN else f"CTX_{short}_{name}_VOLUME"
    return None


def cohort(a, days):
    """Stage 322's people and values, a biomarker at most so many days from the scan."""
    before, B.NEAR = B.NEAR, days
    try:
        return B.cohort(a)
    finally:
        B.NEAR = before


def gather(a):
    """The people with age, sex, APOE4 and all six biomarkers within two years of the scan (``year``: within one)."""
    import biomarker_graph as BG
    import more_labels as ML
    import score232 as S232

    adni, homes, c, close = Path(a.adni), json.loads(Path(a.homes).read_text())["structures"], cohort(a, NEAR), cohort(a, 365)
    six, one_year = np.isfinite(c.markers).all(1), np.isfinite(close.markers).all(1)
    if (one_year & ~six).any() or not np.array_equal(c.markers[one_year], close.markers[one_year]):
        raise SystemExit("a biomarker within one year is not the one found within two")
    ids = np.concatenate([np.load(adni / "bank_n4_96" / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in G.SPLITS])[c.rows][six]
    main, z = BG.main_subjects(a.anchors, a.manifest), c.z[six]
    days = [main[s][0] for s in ids]
    cognition = np.full(len(c.rows), np.nan)
    cognition[c.tested] = S232.composite(c.today[c.tested], names=list(B.SCORES))[0]
    cognition, tested = cognition[six], c.tested[six]
    cognition[tested] = B.normal_scores(cognition[tested])

    names = [(s, column(s)) for s in homes if column(s)]
    def sizes(row):  # noqa: E306
        got = [ML.positive_log(row.get(k)) for _, k in names]
        return got if ML.tau_value("META_TEMPORAL_SUVR")(row) is not None and None not in got else None
    tau, vital = ML.rows_by_subject(adni / "stage146" / "tables" / "tau_pet.csv", ("SCANDATE",)), ML.rows_by_subject(adni / "stage173" / "tables" / "VITALS_10Dec2026.csv", ("VISDATE", "USERDATE"))
    volumes = [B.nearest(tau.get(s, []), t, -NEAR, NEAR, sizes)[0] for s, t in zip(ids, days)]
    def measure(what, unit, factor):  # noqa: E306
        def value(row):
            v = ML.number(row.get(what))
            return None if not v or row.get(unit) not in ("1", "2") else v * (factor if row[unit] == "1" else 1.0)
        return value
    # height is taken once, at a first visit, and later rows leave its unit empty
    kilos = [B.nearest(vital.get(s, []), t, -NEAR, NEAR, measure("VSWEIGHT", "VSWTUNIT", 0.45359237))[0] for s, t in zip(ids, days)]
    metres = [B.nearest(vital.get(s, []), t, -36500, 36500, measure("VSHEIGHT", "VSHTUNIT", 2.54))[0] / 100 for s, t in zip(ids, days)]
    mass = np.array(kilos, float) / np.array(metres, float) ** 2
    age, male = (z[:, 0] - z[:, 0].mean()) / z[:, 0].std(), z[:, 1] - z[:, 1].mean()
    return SimpleNamespace(rows=c.rows[six], nodes=np.column_stack([z[:, 2], *(B.normal_scores(v) for v in c.markers[six].T)]), base=np.column_stack([age, age**2, male, age * male]), cognition=cognition, tested=tested,
                           scanner=c.protocol[six], mass=np.where((mass > 12) & (mass < 70), mass, np.nan), volumes=np.array([v if isinstance(v, list) else [np.nan] * len(names) for v in volumes], float),
                           shares=np.array([homes[s]["share"] for s, _ in names]), trained=c.trained[six], everyone=len(c.rows), year=one_year[six])


def only(d, who, **change):
    out = {k: getattr(d, k)[who] for k in ("nodes", "base", "cognition", "tested")}
    return SimpleNamespace(**(out | {k: v[who] for k, v in change.items()}))


def one(d, x, blocks, curved):
    return *graph(d, x, curved), places(d, blocks, curved)


def subset(d, x, i):
    """The links that are not gone in a random 80% of the people."""
    who = np.sort(np.random.default_rng([325, 1, i]).choice(len(x), round(PART * len(x)), replace=False))
    on = np.zeros((COG + 1, COG + 1))
    for ends, (_, p, _) in graph(only(d, who), x[who])[0].items():
        on[ends] = on[ends[::-1]] = p < GONE
    return on


def score(out, a):
    import score263 as S263
    from joblib import Parallel, delayed

    t0, adni, d = time.time(), Path(a.adni), gather(a)
    volumes, mass = np.isfinite(d.volumes).all(1), np.isfinite(d.mass)
    facts = {"both scans, age, sex and APOE4": d.everyone, "all six biomarkers": len(d.rows), "and cognition": int(d.tested.sum()), "all six within one year": int(d.year.sum()), "trained on": int(d.trained.sum()), "with volumes": int(volumes.sum()), "with body mass": int(mass.sum()),
             "columns for the scanner": basis(d.scanner).shape[1] - 1}
    print(f"PEOPLE {facts} ({time.time() - t0:.0f} s)", flush=True)
    todo, codes = [], {}
    trained = len(np.load(adni / "bank_n4_96" / "train_ids.npy", allow_pickle=True))
    for name, (arm, view) in VARIANTS.items():
        for s in G.CODES[arm][1]:
            if (arm, view, s) not in codes:
                x = G.cut(S263.load_code(adni / G.CODES[arm][0].format(s), adni / "bank_n4_96"), G.K, trained)[0][view][d.rows]
                parts = np.split(x, REGIONS, axis=1)
                codes[arm, view, s] = np.column_stack([part / np.sqrt(part.var(0).mean()) for part in parts])  # every region counts alike
            who = np.flatnonzero({"body mass": mass, "one year": d.year}.get(name, np.ones(len(mass), bool)))
            more = {"scanner": d.scanner, "body mass": np.column_stack([d.mass, d.mass**2])}.get(name)
            use, x = only(d, who, **({"base": np.column_stack([d.base, more])} if more is not None else {})), codes[arm, view, s][who]
            todo.append((name, s, use, x, np.split(x, REGIONS, axis=1), name == "curved"))
    who = np.flatnonzero(volumes)
    sizes = (d.volumes[who] - d.volumes[who].mean(0)) / d.volumes[who].std(0)
    todo.append(("FreeSurfer", 0, only(d, who), sizes, [components(x, G.K) if (x := sizes[:, d.shares[:, g] >= G.RIGHT]).shape[1] else x for g in range(REGIONS)], False))
    first, run = codes["R", 0, SEEDS[0]], Parallel(n_jobs=a.jobs, backend="loky")
    jobs = [delayed(one)(u, x, blocks, c) for _, _, u, x, blocks, c in todo]
    jobs += [delayed(subset)(only(d, np.arange(len(d.rows))), codes["R", 0, SEEDS[i % len(SEEDS)]], i) for i in range(a.subsets)]
    jobs += [delayed(planted)(d.nodes, first, d.base, PLANTED, 10, 0, i) for i in range(a.draws // 10)]
    jobs += [delayed(planted_places)(d.nodes, np.split(first, REGIONS, axis=1), d.base, PLANTED, REGION_DRAWS, g) for g in range(REGIONS)]
    done = run(jobs)
    n, k = len(todo), len(todo) + a.subsets
    print(f"GRAPHS {k} ({time.time() - t0:.0f} s)", flush=True)
    report = {"people": facts, "variants": {}, "subsets": np.mean(done[n:k], 0).round(3).tolist(),
              "planted": {"shares": PLANTED, "brain": np.mean(done[k : k + a.draws // 10], 0).round(3).tolist(), "region": np.mean(done[k + a.draws // 10 :], 0).round(3).tolist()}}
    short = lambda line: [None if np.isnan(q) else float(f"{q:.4g}") for q in line]  # noqa: E731
    for (name, s, *_), (links, code, two, place) in zip(todo, done):
        report["variants"].setdefault(name, []).append({"network": s, "links": {f"{x} {y}": [float(f"{t[0]:.4g}"), float(f"{t[1]:.4g}"), t[2]] for (x, y), t in links.items()},
                                                        "place": [[[float(f"{q:.4g}") for q in cell] for cell in line] for line in place], "p": [short(line) for line in code[0]],
                                                        "strength": [[None if np.isnan(q) else round(float(q), 4) for q in line] for line in code[1]],
                                                        **({"pairs": {f"{x} {y}": [short(line) for line in v] for (x, y), v in two.items()}} if name == "T1" else {})})
    new = Path(f"{out}.new")
    new.write_text(json.dumps(report) + "\n")
    new.replace(out)
    print(f"SCORE {out} ({time.time() - t0:.0f} s)", flush=True)


# --- the rules (NOTES.md) ------------------------------------------------------------------------------------------------------


def read(graphs):
    """The networks' reports of one variant together: links as in middle(), regions' p values, and p and strength for every set."""
    split = lambda links: {tuple(map(int, k.split())): v for k, v in links.items()}  # noqa: E731
    stack = lambda key: np.median(np.array([g[key] for g in graphs], dtype=float), 0)  # noqa: E731
    pairs = {ends: np.median(np.array([g["pairs"][f"{ends[0]} {ends[1]}"] for g in graphs], dtype=float), 0) for ends in split(graphs[0].get("pairs", {}))}
    return SimpleNamespace(links=middle([split(g["links"]) for g in graphs]), place=stack("place"), p=stack("p"), strength=stack("strength"), pairs=pairs, networks=[split(g["links"]) for g in graphs])


def given(g, a, b, s):
    """p of the link a - b beyond the nodes in s (bits, the brain as bit 7), the middle network."""
    a, b = min(a, b), max(a, b)
    return g.p[a, s] if b == BRAIN else g.p[KNOWN, s] if a == BRAIN else g.pairs[a, b][s >> BRAIN & 1, s & 127]


def word(g, a, b):
    """What becomes of a's link to b (the brain or cognition). Direct: below .01 for every set; perhaps direct: below .05. Explained: gone
    beside each of the nodes returned by itself, and they keep their own link beside a. Cannot tell: gone, but the nodes that take it away
    (returned) lose theirs too, or only several together do."""
    alone, most, _ = g.links[min(a, b), max(a, b)]
    if most < GONE or alone >= GONE:
        return ("direct" if most < ALPHA else "perhaps direct" if most < GONE else "no link even alone"), []
    rivals = [j for j in range(b) if j not in (a, b) and given(g, a, b, 1 << j) >= GONE]
    keep = [j for j in rivals if given(g, j, b, 1 << a) < GONE]
    return ("explained", keep) if keep else ("cannot tell", rivals)


def names(bits, sep=" + "):
    return sep.join(SAY[NODES[j]] for j in range(BRAIN + 1) if bits >> j & 1) or "nothing"


def rules(report, place):
    v = {k: read(g) for k, g in report["variants"].items()}
    main, planted, shares = v["T1"], np.array(report["planted"]["brain"]), report["planted"]["shares"]
    lines, words = [f"people: {report['people']}"], {"markers": {}, "regions": {}, "cognition": {}, "caution": {}}
    lines.append(f"made-up markers without a link of their own, below {ALPHA} / {GONE} for every set: " + ", ".join(f"{SAY[NODES[m]]} {planted[m - 1, 0, 0]:.2f}/{planted[m - 1, 1, 0]:.2f}" for m in MARKS)
                 + f"; all {planted[:, 0, 0].mean():.3f}/{planted[:, 1, 0].mean():.3f}")
    if (planted[:, :, 0].mean(0) > FALSE).any():
        return lines + [f"NOT READ: more false links than {FALSE}"], {"read": "no"}
    ends = lambda a, b: (min(a, b), max(a, b))  # noqa: E731
    is_ = lambda g, a, b, p=ALPHA: g.links[ends(a, b)][1] < p  # noqa: E731

    def about(a, b):
        """One link: its word, the numbers behind it, and what it is gone with."""
        (alone, most, by), (say, nodes) = main.links[ends(a, b)], word(main, a, b)
        who = ", ".join(SAY[NODES[j]] for j in nodes)
        if "direct" in say:
            gone = [CHECKS[k] for k in CHECKS if not is_(v[k], a, b, GONE)]
            return say, f"{say.upper()}. p alone {alone:.1e}, largest {most:.1e}" + (f"; CAUTION, gone with {'; '.join(gone)} adjusted for" if gone else ""), gone
        if say == "no link even alone":
            return say, f"NO LINK EVEN ALONE. p {alone:.2g}", []
        say_ = f"EXPLAINED BY {who}" if say == "explained" else f"CANNOT TELL, {who} and it take each other's link away" if who else "CANNOT TELL, only several together take it away"
        return say, f"{say_}. p alone {alone:.1e}, largest {most:.2g} (given {names(by)})", []

    lines.append("1. Which biomarkers link directly to the brain?")
    for m in MARKS:
        every = 127 ^ 1 << m
        say, how, gone = about(m, BRAIN)
        words["markers"][NODES[m]], words["caution"][NODES[m]] = say, gone
        found = " and ".join(f"{share:.0%} {planted[m - 1, 0, i]:.2f}/{planted[m - 1, 1, i]:.2f}" for i, share in enumerate(shares) if i)
        lines.append(f"   {SAY[NODES[m]]}: {how}; the codes predict it with r {main.strength[m, 0]:.2f} alone, {main.strength[m, every]:.2f} given all others; a direct link of so much of what is left would be found (below {ALPHA} / {GONE}): {found}; "
                     f"largest p below {GONE} in {sum(g[m, BRAIN][1] < GONE for g in main.networks)} of 3 T1 networks, {sum(g[m, BRAIN][1] < GONE for g in v['FLAIR'].networks)} of 3 FLAIR, {report['subsets'][m][BRAIN]:.0%} of the subsets")
    lines.append("2. Where? (one region at a time, only for the biomarkers that are direct or perhaps direct in 1)")
    for m in MARKS:
        hit = np.flatnonzero(main.place[m, :, 1] < ALPHA)
        named = "direct" in words["markers"][NODES[m]]
        if named:
            words["regions"][NODES[m]] = hit.tolist()
        lines.append(f"   {SAY[NODES[m]]}: " + ("" if named else "(not read) ") + (", ".join(f"g{g:02d} ({place[g]})" for g in hit) or "no single region") + f"; alone {int((main.place[m, :, 0] < ALPHA).sum())} of {REGIONS} regions")
    lines.append(f"   a direct link of {'/'.join(f'{x:.0%}' for x in shares)} of what is left is found in its region: " + "/".join(f"{x:.2f}" for x in np.mean(report["planted"]["region"], 0)))
    lines.append("3. What links directly to cognition?")
    for a in (*range(KNOWN), BRAIN):
        words["cognition"][NODES[a]], how, _ = about(a, COG)
        lines.append(f"   {SAY[NODES[a]]}: {how}; in {report['subsets'][a][COG]:.0%} of the subsets" + ("; regions " + (", ".join(f"g{g:02d}" for g in np.flatnonzero(main.place[KNOWN, :, 1] < ALPHA)) or "none by itself") if a == BRAIN else ""))
    known = {"amyloid PET and Aβ42/40": is_(main, 1, 2), "amyloid PET and p-tau217": is_(main, 1, 3), "p-tau217 and tau PET": is_(main, 3, 4), "APOE4 and amyloid": is_(main, 0, 1) or is_(main, 0, 2)}
    words["known links"] = sum(known.values())
    lines.append(f"check, links that are known: {words['known links']} of 4 found (" + ", ".join(f"{k} {'yes' if x else 'NO'}" for k, x in known.items()) + ")")
    share = np.array(report["subsets"])
    lines += ["", "all links of the graph (p alone, largest p, middle network; share of 100 random 80% subsets where it is not gone), and pairs whose link is gone, with the set that takes it away most"]
    for (a, b), (alone, most, by) in sorted(main.links.items(), key=lambda t: t[1][1]):
        if alone < GONE or most < GONE:
            lines.append(f"   {SAY[NODES[a]]} - {SAY[NODES[b]]}: " + (f"{'LINK' if most < ALPHA else 'perhaps'}, {alone:.1e}, {most:.1e}" if most < GONE else f"gone given {names(by)}, {alone:.1e}, {most:.2g}") + f", {share[a, b]:.0%}")
    lines += ["", "the biomarkers' links to the brain in every version (p alone / largest p; * below .01, + below .05)"]
    for name, g in v.items():
        lines.append(f"   {TOLD[name]}: " + "; ".join(f"{NODES[m]} {g.links[m, BRAIN][0]:.1e}/{g.links[m, BRAIN][1]:.1e}{' *' if is_(g, m, BRAIN) else ' +' if is_(g, m, BRAIN, GONE) else ''}" for m in MARKS)
                     + "; regions " + "; ".join(f"{NODES[m]} {int((g.place[m, :, 1] < ALPHA).sum())}" for m in MARKS))
    return lines, words


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    s = sub.add_parser("score")
    for name in ("out", "adni", "--anchors", "--manifest", "--freesurfer", "--homes"):
        s.add_argument(name, **({"required": True} if name.startswith("--") else {}))
    s.add_argument("--jobs", type=int, default=16)
    s.add_argument("--subsets", type=int, default=SUBSETS)
    s.add_argument("--draws", type=int, default=DRAWS)
    r = sub.add_parser("rules")
    r.add_argument("report")
    r.add_argument("--homes", required=True)
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.do == "score":
        import graph325  # by its name, so that the workers find these functions

        return graph325.score(a.out, a)
    lines, words = rules(json.loads(Path(a.report).read_text()), json.loads(Path(a.homes).read_text())["place"])
    text = "\n".join([*lines, "", "WORDS " + json.dumps(words)])
    print(text)
    if a.summary:
        Path(a.summary).write_text(text + "\n")


if __name__ == "__main__":
    main()
