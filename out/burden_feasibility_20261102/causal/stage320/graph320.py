"""Stage 320 (rules: NOTES.md): causal discovery on ADNI with the 16 regions' codes as nodes.

    python graph320.py score OUT.json ADNI --homes homes.json [--jobs 16]
    python graph320.py rules OUT.json [--summary rules.txt]

Which regions keep a direct link to an outcome (PC's rule at the outcome), for FreeSurfer measures whose region is known, for
cognition, for shuffled cognition and for planted links. OUT.json holds shares and counts over people, nothing per person.
"""
import argparse
import itertools
import json
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import chi2

SEEDS, REGIONS, SPLITS = (42, 1, 2), 16, ("train", "val", "test")
K, DEPTH, ALPHA = 10, 3, 0.01
DRAWS, PART, BAR = 100, 0.8, 0.70
RIGHT, NEAR = 0.20, 0.05  # the answer key: holds this share of a structure; has less than this share within 1 cm
CODES = {"R": ("stage305/joined/R512_s{}.npz", SEEDS), "U": ("stage305/joined/U512_s{}.npz", SEEDS), "P": ("stage317/codes/P16_s{}.npz", (0,))}
SAY = {"R": "trained regional codes", "U": "the same networks untrained", "P": "regions' plain components", "FLAIR": "trained, FLAIR",
       "k5": "trained, 5 components", "k20": "trained, 20 components", "protocol": "trained, scan protocol also adjusted for"}
VARIANTS = {"R": ("R", 0, K, "clinical"), "U": ("U", 0, K, "clinical"), "P": ("P", 0, K, "clinical"),  # ruled: code, view, components, adjusted
            "FLAIR": ("R", 1, K, "clinical"), "k5": ("R", 0, 5, "clinical"), "k20": ("R", 0, 20, "clinical"), "protocol": ("R", 0, K, "protocol")}
SHUFFLES, NAMED = 100, 5
PLANTED, DIRECTIONS = (0.04, 0.08, 0.16), 3
TRUSTED, UNTRUSTED, FEW = (0.70, 0.15), (0.50, 0.30), 20
HELPS, SAME = 0.05, 0.02


# --- the test and PC's rule --------------------------------------------------------------------------------------------


@lru_cache(None)
def region_sets(regions, most):
    """All sets of up to ``most`` regions, and where each set (as bits) stands in the list."""
    sets = [s for d in range(most + 1) for s in itertools.combinations(range(regions), d)]
    return sets, {sum(1 << r for r in s): i for i, s in enumerate(sets)}


@lru_cache(None)
def outcome_tests(regions):
    """For each d: every region r with every set S of d others: r, the bits of S and r, and the places of S and of S with r."""
    sets, at = region_sets(regions, DEPTH + 1)
    out = []
    for d in range(DEPTH + 1):
        rows = [(r, bits | 1 << r, at[bits], at[bits | 1 << r]) for s in sets if len(s) == d
                for bits in [sum(1 << q for q in s)] for r in range(regions) if r not in s]
        out.append(np.array(rows, dtype=np.int64).reshape(-1, 4).T)
    return out


@lru_cache(None)
def pair_tests(regions):
    """For each d: every pair of regions with every set S of d others: a, b, S's bits, and the places of S, Sa, Sb and Sab."""
    sets, at = region_sets(regions, DEPTH + 2)
    out = []
    for d in range(DEPTH + 1):
        rows = [(a, b, bits, at[bits], at[bits | 1 << a], at[bits | 1 << b], at[bits | 1 << a | 1 << b]) for s in sets if len(s) == d
                for bits in [sum(1 << q for q in s)] for a, b in itertools.combinations([r for r in range(regions) if r not in s], 2)]
        out.append(np.array(rows, dtype=np.int64).reshape(-1, 7).T)
    return out


def residual(x, z):
    """The columns of x after a linear fit on z (with an intercept), each of length 1; and z's rank."""
    n = len(x)
    u, s, _ = np.linalg.svd(np.column_stack([np.ones(n), z]), full_matrices=False)
    u = u[:, s > 1e-8 * s[0]]
    x = x - u @ (u.T @ x)
    return x / np.linalg.norm(x, axis=0), u.shape[1] - 1


def explained(blocks, y, k, most):
    """For every set of up to ``most`` regions: the share of each outcome's variance it leaves, and the log-determinant of its columns'
    correlations. Sets larger than the outcome tests need get no share."""
    regions = blocks.shape[1] // k
    sets, _ = region_sets(regions, most)
    c, b = blocks.T @ blocks, blocks.T @ y
    left, logdet = np.ones((len(region_sets(regions, DEPTH + 1)[0]), y.shape[1])), np.zeros(len(sets))
    for i, s in enumerate(sets[1:], 1):
        ix = np.concatenate([np.arange(r * k, r * k + k) for r in s])
        low = cholesky(c[np.ix_(ix, ix)], lower=True, check_finite=False)
        logdet[i] = 2 * np.log(np.diag(low)).sum()
        if i < len(left):
            left[i] = 1 - (solve_triangular(low, b[ix], lower=True, check_finite=False) ** 2).sum(0)
    return left, logdet


def direct(left, n, adjusted, k, regions):
    """PC's rule at each outcome: the regions (as bits) that keep their link after each d = 0 .. DEPTH, one row a d."""
    linked, crit, out = np.full(left.shape[1], (1 << regions) - 1), chi2.isf(ALPHA, k), []
    for d, (r, need, s, sr) in enumerate(outcome_tests(regions)):
        stat = -(n - 1 - adjusted - k * d - (k + 2) / 2) * np.log(left[sr] / left[s])
        gone = (stat < crit) & ((need[:, None] & ~linked) == 0)
        for q in range(regions):
            linked = np.where(gone[r == q].any(0), linked & ~(1 << q), linked)
        out.append(linked)
    return np.array(out)


def skeleton(logdet, n, adjusted, k, regions):
    """PC's skeleton among the regions, d up to DEPTH: a symmetric matrix of links."""
    links, crit = ~np.eye(regions, dtype=bool), chi2.isf(ALPHA, k * k)
    for d, (a, b, bits, s, sa, sb, sab) in enumerate(pair_tests(regions)):
        around = (links * (1 << np.arange(regions))).sum(1)
        stat = -(n - 1 - adjusted - k * d - (2 * k + 1) / 2) * (logdet[sab] + logdet[s] - logdet[sa] - logdet[sb])
        gone = (stat < crit) & (((bits & ~around[a]) == 0) | ((bits & ~around[b]) == 0))
        links[a[gone], b[gone]] = links[b[gone], a[gone]] = False
    return links


def bits_to_regions(bits, regions=REGIONS):
    return (np.asarray(bits)[..., None] >> np.arange(regions) & 1).astype(bool)


def one(x, y, z, draws, k, graph):
    """Each draw's links after d = 0 and at the end (outcomes x regions), its strongest single region and, if asked, its skeleton. For
    the draw None (everyone): the share of what z leaves of each outcome that each region explains by itself, and all of them together,
    adjusted for the number of columns."""
    regions, out = x.shape[1] // k, []
    for rows in draws:
        if rows is None:
            bx, adjusted = residual(x, z)
            by, _ = residual(y, z)
            free = len(x) - 1 - adjusted
            explains = lambda columns: ((np.linalg.qr(columns)[0].T @ by) ** 2).sum(0)  # noqa: E731
            each, every = np.stack([explains(bx[:, r * k : (r + 1) * k]) for r in range(regions)], axis=1), explains(bx)
            out.append((1 - (1 - each) * free / (free - k), 1 - (1 - every) * free / (free - regions * k)))
            continue
        bx, adjusted = residual(x[rows], z[rows])
        by, _ = residual(y[rows], z[rows])
        left, logdet = explained(bx, by, k, DEPTH + 1 + graph)
        steps = direct(left, len(rows), adjusted, k, regions)
        out.append((bits_to_regions(steps[0], regions), bits_to_regions(steps[-1], regions), left[1 : regions + 1].argmin(0),
                    skeleton(logdet, len(rows), adjusted, k, regions) if graph else None))
    return out


# --- ADNI ----------------------------------------------------------------------------------------------------------------


def cut(code, k, n_train):
    """Each region's units cut to their top k principal components, fitted on the training people: (views, people, regions * k), and the
    share of the training variance they hold (views x regions)."""
    width = code.shape[2] // REGIONS
    out, share = np.zeros((*code.shape[:2], REGIONS * k)), np.zeros((len(code), REGIONS))
    for v, r in itertools.product(range(len(code)), range(REGIONS)):
        x = code[v][:, r * width : (r + 1) * width]
        x = x - x[:n_train].mean(0)
        _, s, vt = np.linalg.svd(x[:n_train], full_matrices=False)
        out[v][:, r * k : (r + 1) * k] = x @ vt[:k].T
        share[v, r] = (s[:k] ** 2).sum() / (s**2).sum()
    return out, share


def cohort(a):
    """The people with the clinical variables and every FreeSurfer measure: their rows in the bank, and what the graph needs of them."""
    import adni_anchors as A
    import own_parts as O
    import region_adni as R
    import score179 as SX
    import score225 as S225
    import score232 as S232
    import shared_measures as SM

    bank = Path(a.adni) / "bank_n4_96"
    ids = {s: np.load(bank / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS}
    train, held = ids["train"], np.concatenate([ids["val"], ids["test"]])
    csvs = {"anchors": a.anchors, "manifest": a.manifest, "freesurfer": a.freesurfer}
    unused = dict.fromkeys(("exports156", "ae96", "ae96_untrained", "floors", "stage150"), "nothing")
    with mock.patch.object(A, "representations", lambda *_: ({}, (train, held))):  # it only lists the people there
        subjects, table, protocol = SX.subjects_156(SimpleNamespace(bank=str(bank), **csvs, **unused))
    then, _, _, inputs = R.load_work(Path(a.adni) / "stage156" / "work")
    if len(subjects) != len(then) or not np.allclose(table, then, atol=1e-9):
        raise SystemExit(f"stage 156's people could not be rebuilt ({len(subjects)} against {len(then)})")
    clinical, complete, _, _ = S225.clinical_table(np.asarray(inputs["labels"], float), list(R.STEP_C_LABELS), np.asarray(inputs["base"], float))
    before = json.loads((Path(a.adni) / "stage225" / "score.json").read_text())["clinical"]
    if list(clinical) != before["kept"] or int(complete.sum()) != before["subjects"]:
        raise SystemExit(f"not stage 225's people: {int(complete.sum())} with {list(clinical)}")

    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, train, held, {s for s in values if s in near})
    at = {r: i for i, r in enumerate(np.concatenate([rows_tr, len(train) + rows_he]).tolist())}
    row = {s: i for i, s in enumerate(np.concatenate([train, held]))}
    use = np.array([i for i, s in enumerate(subjects) if complete[i] and row[s] in at])
    scores = [c for c in clinical if c in S225.TIER2]
    cognition, loadings, share = S232.composite(np.column_stack([clinical[c][use] for c in scores]), names=scores)
    rows = np.array([row[s] for s in subjects[use]])
    return SimpleNamespace(
        rows=rows, n_train=len(train), z=np.column_stack([clinical[c][use] for c in S225.TIER0]), protocol=np.asarray(protocol, float)[use],
        cognition=cognition, measures=np.vstack([x_tr, x_he])[[at[r] for r in rows.tolist()]], names=names,
        facts={"stage 156": len(subjects), "clinical": int(complete.sum()), "used": len(use), "trained on": int((rows < len(train)).sum()),
               "scores": dict(zip(scores, np.round(loadings, 3).tolist())), "composite holds": round(share, 3)})


def outcomes(people, flair, homes, readable):
    """All outcomes side by side, and what each block of columns is. The planted ones come from the FLAIR code's components."""
    structure = [(j, name.split(" ")[0]) for j, name in readable]
    known = [(j, s) for j, s in structure if s in homes]
    left, _ = residual(people.cognition[:, None], people.z)
    n, made = len(left), []
    shuffled = [left[np.random.default_rng([320, 1, i]).permutation(n), 0] for i in range(SHUFFLES)]
    source, _ = residual(flair, people.z)
    for (i, part), r, j in itertools.product(enumerate(PLANTED), range(REGIONS), range(DIRECTIONS)):
        rng = np.random.default_rng([320, 2, i, r, j])
        k = source.shape[1] // REGIONS
        pull, _ = residual((source[:, r * k : (r + 1) * k] @ rng.standard_normal(k))[:, None], people.z)
        noise, _ = residual(rng.standard_normal((n, 1)), people.z)
        made.append((np.sqrt(part) * pull + np.sqrt(1 - part) * noise)[:, 0])
    return known, {"measures": people.measures[:, [j for j, _ in known]], "cognition": people.cognition[:, None],
                   "shuffled": np.column_stack(shuffled), "planted": np.column_stack(made)}


def score(out, a):
    import score263 as S263
    from joblib import Parallel, delayed

    t0 = time.time()
    adni, homes = Path(a.adni), json.loads(Path(a.homes).read_text())
    people = cohort(a)
    print(f"PEOPLE {people.facts} ({time.time() - t0:.0f} s)", flush=True)
    before = json.loads((adni / "stage317" / "score.json").read_text())
    words = json.loads(Path(a.measure_names).read_text())
    asked = [before["names"][j] for j in before["tables"]["whole"]["readable"]]
    readable = [(people.names.index(c), words[c]) for c in asked if c in people.names]
    people.facts["readable measures"] = [len(readable), len(asked)]

    codes, held = {}, {}
    for arm, (path, seeds) in CODES.items():
        for s in seeds:
            code = S263.load_code(adni / path.format(s), adni / "bank_n4_96")
            if code.shape[2] % REGIONS or code.shape[2] // REGIONS < K:
                raise SystemExit(f"{path.format(s)}: {code.shape[2]} units for {REGIONS} regions")
            for k in {k for c, _, k, _ in VARIANTS.values() if c == arm}:
                x, share = cut(code, k, people.n_train)
                codes[arm, s, k], held[f"{arm}_s{s}_k{k}"] = x[:, people.rows], np.round(share, 3).tolist()
    known, y = outcomes(people, codes["R", SEEDS[0], K][1], homes["structures"], readable)
    widths = {name: v.shape[1] for name, v in y.items()}
    base = {"clinical": people.z, "protocol": np.column_stack([people.z, people.protocol])}
    n = len(people.rows)
    draws = [np.sort(np.random.default_rng([320, 0, r]).choice(n, round(PART * n), replace=False)) for r in range(DRAWS)]

    # the test equals stage 263's on these people
    rng, x, worst = np.random.default_rng(320), codes["R", SEEDS[0], K][0][draws[0]], 0.0
    z, cog = people.z[draws[0]], people.cognition[draws[0]][:, None]
    bx, adjusted = residual(x, z)
    left, logdet = explained(bx, residual(cog, z)[0], K, DEPTH + 2)
    at = region_sets(REGIONS, DEPTH + 2)[1]
    for _ in range(25):
        r, q, *rest = rng.permutation(REGIONS)[: 2 + rng.integers(0, DEPTH + 1)]
        s = sum(1 << int(i) for i in rest)
        given = np.column_stack([z, *(x[:, i * K : (i + 1) * K] for i in rest)])
        m, block = len(z) - 1 - adjusted - K * len(rest), lambda i: x[:, i * K : (i + 1) * K]
        p1 = chi2.sf(max(-(m - (K + 2) / 2) * np.log(left[at[s | 1 << int(r)], 0] / left[at[s], 0]), 0), K)
        p2 = chi2.sf(max(-(m - (2 * K + 1) / 2) * (logdet[at[s | 1 << int(r) | 1 << int(q)]] + logdet[at[s]] - logdet[at[s | 1 << int(r)]] - logdet[at[s | 1 << int(q)]]), 0), K * K)
        worst = max(worst, abs(p1 - S263.linear_p(block(r), cog, given)), abs(p2 - S263.linear_p(block(r), block(q), given)))
    print(f"TEST equals stage 263's to {worst:.1e}", flush=True)
    if worst > 1e-9:
        raise SystemExit("the test is not stage 263's")

    todo = []
    for name, (arm, view, k, adjust) in VARIANTS.items():
        some = np.column_stack([y["measures"], y["cognition"]] + ([y["shuffled"], y["planted"]] if name == "R" else []))
        for s in CODES[arm][1]:
            todo += [(name, s, some, codes[arm, s, k][view], base[adjust], draws[i : i + 10], k) for i in range(0, DRAWS, 10)]
            todo += [(name, s, some[:, : widths["measures"] + 1], codes[arm, s, k][view], base[adjust], [None], k)]
    done = Parallel(n_jobs=a.jobs, backend="loky")(delayed(one)(x, some, z, part, k, name in CODES) for name, _, some, x, z, part, k in todo)
    got, whole = {}, {}
    for (name, s, _, _, _, part, _), res in zip(todo, done):
        if part[0] is None:
            whole.setdefault(name, []).append(res[0])
        else:
            got.setdefault(name, {}).setdefault(s, []).extend(res)
    count = sum(len(r) for by_seed in got.values() for r in by_seed.values())
    print(f"GRAPHS {count} ({time.time() - t0:.0f} s)", flush=True)

    m = widths["measures"]
    share = np.array([homes["structures"][s]["share"] for _, s in known])
    right = share >= RIGHT
    wrong = ~right & (np.array([homes["structures"][s]["within_10mm"] for _, s in known]) < NEAR)
    report = {"people": people.facts, "test": worst, "measures": [words[people.names[j]] for j, _ in known], "structures": [s for _, s in known],
              "right": right.astype(int).tolist(), "wrong": wrong.astype(int).tolist(), "components hold": held, "variants": {}}
    for name, by_seed in got.items():
        first, last = (np.array([[d[i] for d in by_seed[s]] for s in by_seed]) for i in (0, 1))  # seeds x draws x outcomes x regions
        strongest = np.array([[np.eye(REGIONS)[d[2]] for d in by_seed[s]] for s in by_seed])
        mine = last[:, :, :m]
        v = {"seeds": list(by_seed), "share": last[:, :, : m + 1].mean(1).round(3).tolist(), "share_alone": first[:, :, : m + 1].mean(1).round(3).tolist(),
             "strongest": strongest[:, :, : m + 1].mean(1).round(3).tolist(),
             "H": (mine & right).any(3).mean((0, 2)).tolist(),
             **{f"{what}_kept": (mine & which).sum(3).mean((0, 2)).tolist() for what, which in (("right", right), ("door", ~right & ~wrong), ("wrong", wrong))},
             "explains": [each.round(4).tolist() for each, _ in whole[name]], "together": [every.round(4).tolist() for _, every in whole[name]]}
        if name == "R":
            v["share_shuffled"] = last[:, :, m + 1 : m + 1 + SHUFFLES].mean(1).round(3).tolist()
            v["share_planted"] = last[:, :, m + 1 + SHUFFLES :].mean(1).round(3).tolist()
        if name in CODES:
            v["skeleton"] = np.array([[d[3] for d in by_seed[s]] for s in by_seed]).mean(1).round(3).tolist()
        report["variants"][name] = v
    new = Path(f"{out}.new")
    new.write_text(json.dumps(report) + "\n")
    new.replace(out)
    print(f"SCORE {out} ({time.time() - t0:.0f} s)", flush=True)


# --- the rules ------------------------------------------------------------------------------------------------------------


def linked(share):
    """Linked: the link is kept in at least 70% of the subsets, in at least two of three seeds (in the one code where there is one)."""
    share = np.asarray(share)
    return (share >= BAR - 1e-9).sum(0) >= min(2, len(share))


def trust(right, door, wrong):
    n = right + door + wrong
    if n < FEW:
        return "too few links"
    if right / n >= TRUSTED[0] and wrong / n <= TRUSTED[1]:
        return "trusted"
    return "not trusted" if right / n < UNTRUSTED[0] or wrong / n > UNTRUSTED[1] else "mixed"


def helps(h, other):
    """H(trained) - H(control), its 95% interval over the subsets, and the word."""
    d = np.asarray(h) - np.asarray(other)
    point, half = float(d.mean()), 1.96 * 2 * float(d.std(ddof=1))
    word = "helps" if point >= HELPS and point - half > 0 else "no help" if point <= SAME and point + half < HELPS else "unclear"
    return {"point": point, "lo": point - half, "hi": point + half, "word": word}


def verdicts(sc):
    right, wrong = (np.array(sc[k], dtype=bool) for k in ("right", "wrong"))
    m = len(right)
    out = {"links": {}, "cognition": {}, "T": {}}
    for name, v in sc["variants"].items():
        for key, kept in (("", linked(v["share"])), (" alone", linked(v["share_alone"]))):
            k = kept[:m]
            out["links"][name + key] = {"right": int((k & right).sum()), "door": int((k & ~right & ~wrong).sum()), "wrong": int((k & wrong).sum()),
                                        "found": int((k & right).any(1).sum()), "missed": int((~k.any(1)).sum()), "of": m}
        out["cognition"][name] = np.flatnonzero(linked(v["share"])[m]).tolist()
    r = sc["variants"]["R"]
    out["G"] = trust(*(out["links"]["R"][k] for k in ("right", "door", "wrong")))
    for other in ("U", "P"):
        out["T"][other] = helps(r["H"], sc["variants"][other]["H"])
    out["N"] = int(linked(r["share_shuffled"]).any(1).sum())
    planted = linked(r["share_planted"]).reshape(len(PLANTED), REGIONS, DIRECTIONS, REGIONS)
    at = np.eye(REGIONS, dtype=bool)[None, :, None]
    out["planted"] = [{"part": p, "found": float((g & at[0]).any(2).mean()), "wrong": float((g & ~at[0]).any(2).mean())} for p, g in zip(PLANTED, planted)]
    if out["N"] > NAMED:
        out["C"] = "not read: shuffled cognition gives links too"
    elif out["G"] in ("not trusted", "too few links"):
        out["C"] = f"only described: the graph is {out['G']}" if out["G"] == "not trusted" else "only described: too few links where the answer is known"
    else:
        caution = "" if out["G"] == "trusted" else " (with caution: the graph is only partly right where the answer is known)"
        out["C"] = ("linked directly to: " + ", ".join(f"g{i:02d}" for i in out["cognition"]["R"]) if out["cognition"]["R"] else "no region keeps a direct link") + caution
    return out


def rules(path, homes, summary=None):
    sc = json.loads(Path(path).read_text())
    v = verdicts(sc)
    key = json.loads(Path(homes).read_text())
    place = [f"g{i:02d} ({w})" for i, w in enumerate(key["place"])]
    m, f = len(sc["measures"]), sc["people"]
    right, wrong = (np.array(sc[k], dtype=bool) for k in ("right", "wrong"))
    kind = np.array([w.split(" ")[1] if " " in w else "deep and fluid" for w in sc["measures"]])
    lines = ["== Stage 320: causal discovery with the 16 regions as nodes",
             f"people: {f['used']} ({f['trained on']} of them trained on), of stage 225's {f['clinical']}; {m} measures of {len(set(sc['structures']))} structures, "
             f"from {f['readable measures'][0]} of {f['readable measures'][1]} readable; the test equals stage 263's to {sc['test']:.0e}",
             f"G (known answers): {v['G'].upper()}"]
    for name in sc["variants"]:
        for step in ("", " alone"):
            c = v["links"][name + step]
            n = max(c["right"] + c["door"] + c["wrong"], 1)
            what = SAY[name] + (", before other regions are adjusted for" if step else "")
            lines.append(f"   {what}: {c['right'] + c['door'] + c['wrong']} links, right {c['right'] / n:.0%}, next door {c['door'] / n:.0%}, wrong {c['wrong'] / n:.0%}; "
                         f"a right region found for {c['found']} of {c['of']} measures, no link at all for {c['missed']}")
    for name in CODES:
        w = sc["variants"][name]
        s, kept = np.array(w["strongest"]).mean(0)[:m], linked(w["share"])[:m]
        parts = np.array([w[f"{x}_kept"] for x in ("right", "door", "wrong")])
        parts = parts / parts.sum(0).clip(1e-12)
        mirror = int((kept & wrong & np.array([right[:, q] for q in key["mirror"]]).T).sum())
        lines.append(f"   {SAY[name]}: a right region found by kind " + ", ".join(f"{k} {(kept & right).any(1)[kind == k].mean():.0%} of {(kind == k).sum()}" for k in sorted(set(kind)))
                     + f"; {mirror} of the {int((kept & wrong).sum())} wrong links are the right region's mirror image; within one subset right {parts[0].mean():.0%} (SD {parts[0].std():.1%}), "
                     f"wrong {parts[2].mean():.0%} (SD {parts[2].std():.1%}); strongest single region right {(s * right).sum(1).mean():.0%}, wrong {(s * wrong).sum(1).mean():.0%}")
    for other, d in v["T"].items():
        mean = {k: np.mean(sc["variants"][k]["H"]) for k in ("R", other)}
        lost = {k: np.mean(sc["variants"][k]["wrong_kept"]) for k in ("R", other)}
        lines.append(f"T (training against {SAY[other]}): {d['word'].upper()}; H {mean['R']:.3f} against {mean[other]:.3f}, difference {d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]; "
                     f"wrong regions a measure {lost['R']:.2f} against {lost[other]:.2f}")
    lines.append(f"N (shuffled cognition): a region is named in {v['N']} of {SHUFFLES} ({'passes' if v['N'] <= NAMED else 'FAILS'})")
    lines.append(f"C (cognition): {v['C']}")
    for name in sc["variants"]:
        s, r2, every = (np.array([x[m] for x in sc["variants"][name][k]]) for k in ("share", "explains", "together"))
        order = [i for i in np.argsort(-np.sort(s, 0)[-min(2, len(s))]) if s[:, i].max() >= 0.3]
        lines.append(f"   {SAY[name]}: linked {', '.join(place[i] for i in v['cognition'][name]) or 'none'}; shares by seed: "
                     + ("; ".join(f"{place[i]} {'/'.join(f'{x:.2f}' for x in s[:, i])}" for i in order) or "all under .30")
                     + f". By itself (share of what age, sex and APOE4 leave, median over seeds): " + ", ".join(f"g{i:02d} {np.median(r2, 0)[i]:.3f}" for i in np.argsort(-np.median(r2, 0))[:5])
                     + f"; all 16 together {np.median(every):.3f}")
    for p in v["planted"]:
        lines.append(f"   planted, {p['part']:.0%} of what age, sex and APOE4 leave: right region found {p['found']:.0%}, a wrong one {p['wrong']:.0%}")
    for name in CODES:
        s = linked(sc["variants"][name]["skeleton"])
        lines.append(f"-- links among the regions, {SAY[name]}: {int(np.triu(s, 1).sum())} of {REGIONS * (REGIONS - 1) // 2}")
    text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    s.add_argument("adni")
    for flag in ("homes", "anchors", "manifest", "freesurfer", "measure-names"):
        s.add_argument(f"--{flag}", required=True)
    s.add_argument("--jobs", type=int, default=16)
    r = sub.add_parser("rules")
    r.add_argument("out")
    r.add_argument("--homes", required=True)
    r.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "score":
        import graph320  # as a module: the worker processes look its functions up by name

        graph320.score(a.out, a)
    else:
        rules(a.out, a.homes, a.summary)


if __name__ == "__main__":
    main()
