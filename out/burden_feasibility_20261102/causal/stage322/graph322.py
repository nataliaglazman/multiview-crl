"""Stage 322 (rules: NOTES.md): stage 320's graph with biomarkers and with later cognition. No training.

    python graph322.py score OUT.json ADNI --anchors CSV --manifest CSV --freesurfer CSV [--jobs 16]
    python graph322.py rules OUT.json --homes ../stage320/homes.json [--summary rules.txt]

A. Each biomarker with everyone who has it: which regions link directly to it; and, with cognition as the outcome, whether the
   biomarker links and whether the left bottom region keeps its link beside it.
B. One number a region (its pattern of poor cognition, learned in the people without a later visit): does it link to cognition after
   the scan, beyond today's scores, in the people who came back?
OUT.json holds shares and counts over people, nothing per person.
"""
import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import chi2, norm, rankdata

import graph320 as G

SEEDS, REGIONS, K, DRAWS, PART = G.SEEDS, G.REGIONS, G.K, G.DRAWS, G.PART
VIEWS, REGION = ("T1", "FLAIR"), 9  # stage 320's link to cognition: the left bottom region
SCORES = ("mmse", "adas13", "cdrsb", "faq", "moca", "ravlt_immediate", "ravlt_delayed", "logical_memory_delayed", "animal_fluency", "trails_b")
WORSE = ("adas13", "cdrsb", "faq", "trails_b")  # higher is worse; the other six are turned round
MARKERS = {"amyloid": "amyloid PET", "ab42_40": "plasma Aβ42/40", "ptau217": "plasma p-tau217", "tau": "tau PET", "nfl": "plasma NfL", "gfap": "plasma GFAP"}
NEAR, TODAY = 365, 180  # a biomarker's and a score's largest distance from the scan, in days
LATER, ENOUGH = (274, 1826), 5  # the last later visit lies this many days after the scan; how many of the ten scores it must have
RELIABLE, FIRM = 0.94, 0.99  # how well today's cognition repeats a year apart; a firm link
SHUFFLES, NAMED = 100, 5
PLANTED, DIRECTIONS, IN = (0.04, 0.08, 0.16), 3, ("amyloid", "tau")  # planted links, in the largest and a smallest group
LATER_PLANTED, COPIES = (0.02, 0.04, 0.08), 33


# --- PC's rule for nodes of any width ------------------------------------------------------------------------------------


def explained(x, columns, y):
    """For every set of up to DEPTH + 1 nodes: the share of each outcome's variance it leaves (x and y from G.residual)."""
    sets, _ = G.region_sets(len(columns), G.DEPTH + 1)
    c, b, left = x.T @ x, x.T @ y, np.ones((len(sets), y.shape[1]))
    for i, s in enumerate(sets[1:], 1):
        ix = np.concatenate([columns[r] for r in s])
        low = cholesky(c[np.ix_(ix, ix)], lower=True, check_finite=False)
        left[i] = 1 - (solve_triangular(low, b[ix], lower=True, check_finite=False) ** 2).sum(0)
    return left


def direct(left, n, adjusted, widths, start=None):
    """The nodes (as bits) that keep their link to each outcome after each d = 0 .. DEPTH; ``start``: the nodes that take part."""
    nodes, widths, out = len(widths), np.asarray(widths), []
    linked = np.full(left.shape[1], (1 << nodes) - 1 if start is None else start)
    for r, need, s, sr in G.outcome_tests(nodes):
        given = ((need[:, None] >> np.arange(nodes)) & 1) @ widths - widths[r]
        stat = -(n - 1 - adjusted - given - (widths[r] + 2) / 2)[:, None] * np.log(left[sr] / left[s])
        gone = (stat < chi2.isf(G.ALPHA, widths[r])[:, None]) & ((need[:, None] & ~linked) == 0)
        for q in range(nodes):
            linked = np.where(gone[r == q].any(0), linked & ~(1 << q), linked)
        out.append(linked)
    return np.array(out)


def graphs(x, y, z, draws, widths, regions=REGIONS):
    """For each draw, the links (outcomes x nodes) before other nodes are adjusted for, at the end, and at the end among the first
    ``regions`` nodes only."""
    columns, out = np.split(np.arange(sum(widths)), np.cumsum(widths)[:-1]), []
    for rows in draws:
        bx, adjusted = G.residual(x[rows], z[rows])
        left = explained(bx, columns, G.residual(y[rows], z[rows])[0])
        steps = direct(left, len(rows), adjusted, widths)
        only = direct(left, len(rows), adjusted, widths, (1 << regions) - 1)[-1] if len(widths) > regions else steps[-1]
        out.append([G.bits_to_regions(b, len(widths)) for b in (steps[0], steps[-1], only)])
    return out


# --- later cognition -----------------------------------------------------------------------------------------------------


def numbers(blocks, z, today, learn, test):
    """One number a region for the test people: today's cognition fitted on the region's components, given z, in the learning people."""
    base = np.column_stack([np.ones(len(z)), z])
    clean = lambda v: v - base @ np.linalg.lstsq(base[learn], v[learn], rcond=None)[0]  # noqa: E731
    y, out = clean(today), []
    for r in range(REGIONS):
        x = clean(blocks[:, r * K : (r + 1) * K])
        out.append(x[test] @ np.linalg.lstsq(x[learn], y[learn], rcond=None)[0])
    return np.column_stack(out)


def noisy_graphs(x, later, z, today, draws, reliability):
    """graphs() for single-number nodes and one outcome, with today's score adjusted for as if it were only this reliable: its noise is
    taken off its own variance (errors in variables)."""
    sets, _ = G.region_sets(x.shape[1], G.DEPTH + 1)
    size, out = np.array([len(s) for s in sets]), []
    for rows in draws:
        q, _ = np.linalg.qr(np.column_stack([np.ones(len(rows)), z[rows]]))
        clean = lambda v: v - q @ (q.T @ v)  # noqa: E731, B023
        t, c = clean(today[rows]), clean(np.column_stack([x[rows], later[rows]]))
        own = t @ t - (1 - reliability) * ((today[rows] - today[rows].mean()) ** 2).sum()
        s = c.T @ c - np.outer(c.T @ t, c.T @ t) / own
        s = s / np.sqrt(np.outer(np.diag(s), np.diag(s)))
        left = np.ones((len(sets), 1))
        for d in range(1, G.DEPTH + 2):
            at = np.flatnonzero(size == d)
            if not len(at):
                break
            ix = np.array([sets[i] for i in at])
            b = s[ix, -1]
            left[at, 0] = 1 - (b * np.linalg.solve(s[ix[:, :, None], ix[:, None, :]], b[:, :, None])[:, :, 0]).sum(1)
        steps = direct(np.clip(left, 1e-12, None), len(rows), z.shape[1] + 1, [1] * x.shape[1])
        out.append([G.bits_to_regions(b, x.shape[1]) for b in (steps[0], steps[-1], steps[-1])])
    return out


# --- the people ------------------------------------------------------------------------------------------------------------


def nearest(visits, t1, lo, hi, value, target=0):
    """(value, days after the scan) of the visit nearest ``target`` days after it, among those lo to hi days after it."""
    best = None
    for when, row in visits:
        days, v = (when - t1).days, value(row)
        if v is not None and lo <= days <= hi and (best is None or abs(days - target) < abs(best[1] - target)):
            best = (v, days)
    return best or (np.nan, np.nan)


def tables(adni, main):
    """Each person's scores today and at the last later visit (value, days) and biomarkers, with the readers of stages 115 and 146."""
    import biomarker_graph as BG
    import more_labels as ML

    t, visit = adni / "stage146" / "tables", ("VISDATE", "USERDATE")
    read = {name: ML.rows_by_subject(path, dates) for name, path, dates in (
        ("mmse", adni / "stage115" / "mmse.csv", visit), ("adas", t / "adas.csv", visit), ("cdr", t / "cdr.csv", visit), ("faq", t / "faq.csv", visit),
        ("moca", t / "moca.csv", visit), ("tests", t / "neurobat.csv", visit), ("plasma", adni / "stage115" / "upenn_plasma.csv", ("EXAMDATE",)),
        ("tau", t / "tau_pet.csv", ("SCANDATE",)), ("amyloid", adni / "stage173" / "tables" / "UCBERKELEY_AMY_6MM_10Dec2026.csv", ("SCANDATE",)))}
    get = lambda c: lambda row: ML.number(row.get(c))  # noqa: E731
    log = lambda c: lambda row: ML.positive_log(row.get(c))  # noqa: E731

    def mmse(row):
        v = BG._mmse_value(row)
        return None if v is None else v[0]

    def centiloids(row):
        try:
            return float(row["CENTILOIDS"]) if row["qc_flag"].strip() == "2" else None
        except ValueError:
            return None

    score = dict(zip(SCORES, (("mmse", mmse), ("adas", get("TOTAL13")), ("cdr", get("CDRSB")), ("faq", get("FAQTOTAL")), ("moca", get("MOCA")), ("tests", ML.ravlt_immediate),
                              ("tests", get("AVDEL30MIN")), ("tests", get("LDELTOTAL")), ("tests", get("CATANIMSC")), ("tests", log("TRABSCOR")))))
    marker = dict(zip(MARKERS, (("amyloid", centiloids), ("plasma", lambda row: ML.number(row.get("AB42_AB40_F")) or None), ("plasma", log("pT217_F")),
                                ("tau", ML.tau_value("META_TEMPORAL_SUVR")), ("plasma", log("NfL_Q")), ("plasma", log("GFAP_Q")))))
    pick = lambda table, lo, hi, target=0: np.array([[nearest(read[f].get(s, []), t1, lo, hi, v, target) for f, v in table.values()] for s, t1 in main])  # noqa: E731
    later = pick(score, *LATER, target=LATER[1])
    return pick(score, -TODAY, TODAY)[:, :, 0], later[:, :, 0], later[:, :, 1], pick(marker, -NEAR, NEAR)[:, :, 0]


def cohort(a):
    """Everyone with both scans on one visit, age, sex and APOE4: the rows in the bank and the tables, nan where missing. Gate: on stage
    320's people age, sex, APOE4 and the cognitive score equal stage 320's."""
    import adni_audit as AU
    import adni_confounding as C
    import biomarker_graph as BG
    import name_content as NC
    import score232 as S232

    adni, old = Path(a.adni), G.cohort(a)
    parts = [np.load(adni / "bank_n4_96" / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in G.SPLITS]
    ids, main = np.concatenate(parts), BG.main_subjects(a.anchors, a.manifest)
    cov = C.covariates_tables(adni / "stage112b" / "demographics.csv", adni / "stage112b" / "apoe.csv", a.anchors)
    rows = np.array([i for i, s in enumerate(ids) if s in main and s in cov])
    z = np.array([cov[s][[0, 1, 3]] for s in ids[rows]], float)
    today, later, days, markers = tables(adni, [(s, main[s][0]) for s in ids[rows]])
    at = {r: i for i, r in enumerate(rows.tolist())}
    same = np.array([at.get(r, -1) for r in old.rows.tolist()])
    if (same < 0).any() or not np.allclose(z[same], old.z, atol=1e-9) or not np.allclose(S232.composite(today[same], names=list(SCORES))[0], old.cognition, atol=1e-9):
        raise SystemExit("people, age, sex, APOE4 or cognition differ from stage 320's")
    tested, labels = np.isfinite(today).all(1), AU.label_codes(AU.subjects(a.manifest, a.anchors)[0], ids[rows])
    protocol = np.concatenate([AU.one_hot(*labels[k]) for k in NC.ACQUISITION], 1)  # site, protocols, phase, field strength
    return SimpleNamespace(rows=rows, z=z, protocol=protocol, today=today, later=later, days=days, markers=markers, tested=tested, back=tested & (np.isfinite(later).sum(1) >= ENOUGH), old=old, same=same,
                           fresh=tested & ~np.isin(np.arange(len(rows)), same), trained=rows < len(parts[0]))


# --- the report ------------------------------------------------------------------------------------------------------------


def subsets(n, *key):
    return [np.sort(np.random.default_rng([*key, r]).choice(n, round(PART * n), replace=False)) for r in range(DRAWS)]


def normal_scores(v):
    return norm.ppf((rankdata(v) - 0.5) / len(v))


def shuffled(y, z, key):
    left = G.residual(y[:, None], z)[0][:, 0]
    return np.column_stack([left[np.random.default_rng([322, key, 1, i]).permutation(len(left))] for i in range(SHUFFLES)])


def planted(source, z, parts, key):
    """Made-up outcomes that follow a random direction of one block of ``source`` (a list of blocks) by each share of what z leaves."""
    out = []
    for i, part in enumerate(parts):
        for j, block in enumerate(source):
            rng = np.random.default_rng([322, key, 2, i, j])
            pull, _ = G.residual((block @ rng.standard_normal(block.shape[1]))[:, None], z)
            noise, _ = G.residual(rng.standard_normal((len(z), 1)), z)
            out.append((math.sqrt(part) * pull + math.sqrt(1 - part) * noise)[:, 0])
    return np.column_stack(out)


def score(out, a):
    import score232 as S232
    import score263 as S263
    from joblib import Parallel, delayed

    t0, adni, p = time.time(), Path(a.adni), cohort(a)
    count = lambda m: int(np.sum(m))  # noqa: E731
    facts = {"both scans, age, sex and APOE4": len(p.rows), "ten scores": count(p.tested), "new to stage 320": count(p.fresh), "later scores": count(p.back), "learned from": count(p.tested & ~p.back),
             "trained on": {"ten scores": count(p.tested & p.trained), "later scores": count(p.back & p.trained)}}
    print(f"PEOPLE {facts} ({time.time() - t0:.0f} s)", flush=True)
    code = {}
    for s in SEEDS:
        x, _ = G.cut(S263.load_code(adni / G.CODES["R"][0].format(s), adni / "bank_n4_96"), K, count(np.load(adni / "bank_n4_96" / "train_ids.npy", allow_pickle=True) != ""))
        code.update({(s, view): x[v][p.rows] for v, view in enumerate(VIEWS)})
    whole = lambda use: S232.composite(p.today[use], names=list(SCORES))[0]  # noqa: E731
    todo, blocks = [], [K] * REGIONS

    def ask(key, view, s, x, y, z, draws, widths):
        todo.extend((key, view, s, graphs, (x, y, z, draws[i : i + 10], widths)) for i in range(0, len(draws), 10))

    for view, s in ((v, s) for v in VIEWS for s in SEEDS):
        x = code[s, view]
        ask("stage 320", view, s, x[p.same], p.old.cognition[:, None], p.old.z, [np.sort(np.random.default_rng([320, 0, r]).choice(len(p.same), round(PART * len(p.same)), replace=False)) for r in range(DRAWS)], blocks)
        ask("cognition", view, s, x[p.tested], whole(p.tested)[:, None], p.z[p.tested], subsets(count(p.tested), 322, 0), blocks)
    wide = np.column_stack([p.z, p.protocol])
    for s in SEEDS:
        ask("cognition, scanner too", "T1", s, code[s, "T1"][p.tested], whole(p.tested)[:, None], wide[p.tested], subsets(count(p.tested), 322, 0), blocks)

    # A: each biomarker as the outcome, then as a node beside the regions with cognition as the outcome
    has = np.isfinite(p.markers)
    people = {name: [count(has[:, j]), count(has[:, j] & p.tested), count(has[:, j] & p.trained)] for j, name in enumerate(MARKERS)}
    for j, name in enumerate(MARKERS):
        use, both = has[:, j], has[:, j] & p.tested
        y = normal_scores(p.markers[use, j])
        made = [y[:, None], shuffled(y, p.z[use], 10 + j)]
        if name in IN:
            flair = code[SEEDS[0], "FLAIR"][use]
            made.append(planted([flair[:, r * K : (r + 1) * K] for r in range(REGIONS) for _ in range(DIRECTIONS)], p.z[use], PLANTED, 10 + j))
        for view, s in ((v, s) for v in VIEWS for s in SEEDS):
            ask(f"to {name}", view, s, code[s, view][use], np.column_stack(made) if view == "T1" else made[0], p.z[use], subsets(count(use), 322, 10 + j), blocks)
            ask(f"beside {name}", view, s, np.column_stack([code[s, view][both], normal_scores(p.markers[both, j])]), whole(both)[:, None], p.z[both], subsets(count(both), 322, 20 + j), blocks + [1])
        for s in SEEDS:
            ask(f"to {name}, scanner too", "T1", s, code[s, "T1"][use], made[0], wide[use], subsets(count(use), 322, 10 + j), blocks)
    every = has.all(1) & p.tested
    people["all"] = count(every)
    for s in SEEDS:
        ask("beside all", "T1", s, np.column_stack([code[s, "T1"][every], *(normal_scores(v) for v in p.markers[every].T)]), whole(every)[:, None], p.z[every], subsets(count(every), 322, 30), blocks + [1] * len(MARKERS))

    # B: one number a region; the change since the scan, given today's scores
    turn = np.array([1.0 if k in WORSE else -1.0 for k in SCORES])
    scale = lambda v: turn * (v - p.today[p.tested].mean(0)) / p.today[p.tested].std(0)  # noqa: E731
    test, learn, fresh = np.flatnonzero(p.back), np.flatnonzero(p.tested & ~p.back), np.flatnonzero(p.fresh)
    now, then, seen = scale(p.today[test]), scale(p.later[test]), np.isfinite(p.later[test])
    change = np.where(seen, then - now, 0).sum(1) / seen.sum(1)
    years = np.where(seen, p.days[test], 0).sum(1) / seen.sum(1) / 365.25
    today = np.where(p.tested, scale(p.today).mean(1), 0.0)
    base, given = np.column_stack([p.z[test], years]), np.column_stack([p.z[test], years, now])
    singles, draws, plain = [1] * REGIONS, subsets(len(test), 322, 40), shuffled(change, given, 40)
    partial = {view: [] for view in VIEWS}
    for view, s in ((v, s) for v in VIEWS for s in SEEDS):
        x = numbers(code[s, view], p.z, today, learn, test)
        made = np.column_stack([change, plain, planted([x[:, [REGION]]] * COPIES, given, LATER_PLANTED, 40)]) if view == "T1" else change[:, None]
        ask("later", view, s, x, made, given, draws, singles)
        ask("today", view, s, x, today[test][:, None], p.z[test], draws, singles)
        if view == "T1":
            ask("later, scanner too", view, s, x, change[:, None], np.column_stack([given, p.protocol[test]]), draws, singles)
        ask("new people", view, s, numbers(code[s, view], p.z, today, p.same, fresh), today[fresh][:, None], p.z[fresh], subsets(len(fresh), 322, 41), singles)
        todo.append(("later, today less reliable", view, s, noisy_graphs, (x, today[test] + change, base, today[test], draws, RELIABLE)))
        partial[view].append((G.residual(x, given)[0].T @ G.residual(change[:, None], given)[0])[:, 0].round(4).tolist())

    done = Parallel(n_jobs=a.jobs, backend="loky")(delayed(f)(*args) for _, _, _, f, args in todo)
    got = {}
    for (key, view, s, *_), res in zip(todo, done):
        got.setdefault(key, {}).setdefault(view, {}).setdefault(s, []).extend(res)
    print(f"GRAPHS {sum(len(r) for r in done)} ({time.time() - t0:.0f} s)", flush=True)
    links = {}
    for key, by_view in got.items():
        for view, by_seed in by_view.items():
            means = [np.array(by_seed[s], dtype=float).mean(0) for s in SEEDS]  # (before, end, end without the extra nodes) x outcomes x nodes
            links.setdefault(key, {})[view] = {what: [m[i].round(3).tolist() for m in means] for i, what in enumerate(("before", "end", "regions only"))}
    ref = json.loads((adni / "stage320" / "score.json").read_text())["variants"]
    worst = max(np.abs(np.array(links["stage 320"][view]["end"])[:, 0] - np.array(ref[name]["share"])[:, -1]).max() for view, name in zip(VIEWS, ("R", "FLAIR")))
    print(f"GATE stage 320's shares for cognition again, largest difference {worst:.4f}", flush=True)
    if worst > 1e-9:
        raise SystemExit("stage 320's links to cognition are not reproduced")
    report = {"people": facts, "markers": people, "links": links, "partial": partial,
              "later": {"years": np.quantile(years, [0, 0.25, 0.5, 0.75, 1]).round(2).tolist(), "change, mean and SD": [round(float(change.mean()), 3), round(float(change.std()), 3)]}}
    new = Path(f"{out}.new")
    new.write_text(json.dumps(report) + "\n")
    new.replace(out)
    print(f"SCORE {out} ({time.time() - t0:.0f} s)", flush=True)


# --- the rules ---------------------------------------------------------------------------------------------------------------


def verdicts(sc):
    """Every reading of the notes, from the saved shares."""
    share = lambda key, view, what, outcome=0: np.array(sc["links"][key][view][what])[:, outcome]  # noqa: E731, seeds x nodes
    named = lambda s: np.flatnonzero(G.linked(s)).tolist()  # noqa: E731
    out = {"markers": {}, "later": {}}

    def firm(key):
        both = np.concatenate([share(key, view, "end")[:, :REGIONS] for view in VIEWS])
        return np.flatnonzero((both >= FIRM - 1e-9).all(0)).tolist()

    def planted_found(key, parts, first, right):
        s = np.array(sc["links"][key]["T1"]["end"])
        found = [[G.linked(s[:, first + i * len(right) + j])[r] for j, r in enumerate(right)] for i in range(len(parts))]
        return dict(zip(parts, np.mean(found, axis=1).round(3).tolist()))

    for j, name in enumerate(MARKERS):
        to, beside = f"to {name}", f"beside {name}"
        s = np.array(sc["links"][to]["T1"]["end"])
        noise = sum(G.linked(s[:, 1 + i]).any() for i in range(SHUFFLES))
        without, with_ = (bool(G.linked(share(beside, "T1", what))[REGION]) for what in ("regions only", "end"))
        out["markers"][name] = {
            "people": sc["markers"][name], "regions": named(share(to, "T1", "end")), "scanner": sorted(set(named(share(to, "T1", "end"))) - set(named(share(f"{to}, scanner too", "T1", "end")))), "FLAIR": named(share(to, "FLAIR", "end")), "firm": firm(to), "shuffled": int(noise), "read": bool(noise <= NAMED),
            "to cognition": bool(G.linked(share(beside, "T1", "end"))[REGIONS]), "marker share": share(beside, "T1", "end")[:, REGIONS].tolist(),
            "region without": share(beside, "T1", "regions only")[:, REGION].tolist(), "region with": share(beside, "T1", "end")[:, REGION].tolist(),
            "region's link": "too few people to tell" if not without else "stays" if with_ else "explained by the marker",
            "planted": planted_found(to, PLANTED, 1 + SHUFFLES, [r for r in range(REGIONS) for _ in range(DIRECTIONS)]) if name in IN else None}
    out["cognition"] = {**{view: named(share("cognition", view, "end")) for view in VIEWS}, "scanner too": named(share("cognition, scanner too", "T1", "end"))}
    out["new people"] = {view: {"before": bool(G.linked(share("new people", view, "before"))[REGION]), "end": named(share("new people", view, "end"))} for view in VIEWS}
    out["beside all"] = {"regions": [r for r in named(share("beside all", "T1", "end")) if r < REGIONS], "markers": [list(MARKERS)[r - REGIONS] for r in named(share("beside all", "T1", "end")) if r >= REGIONS]}

    s = np.array(sc["links"]["later"]["T1"]["end"])
    noise = sum(G.linked(s[:, 1 + i])[REGION] for i in range(SHUFFLES))
    is_linked = lambda key, what, view="T1": bool(G.linked(share(key, view, what))[REGION])  # noqa: E731
    control, before, end = is_linked("today", "before"), is_linked("later", "before"), is_linked("later", "end")
    partial = np.array(sc["partial"]["T1"])[:, REGION]
    worse = bool((partial > 0).sum() >= 2)  # the pattern of poor cognition goes with a worse change
    word = "not read" if not control or noise > NAMED else "no link found" if not before or not worse else "yes, directly" if end else "yes, but no more than other regions"
    out["later"] = {"word": word, "control": control, "shuffled": int(noise), "before": before, "end": end, "worse": worse,
                    "without today's noise": [is_linked("later, today less reliable", what) for what in ("before", "end")],
                    "scanner too": [is_linked("later, scanner too", what) for what in ("before", "end")], "FLAIR": [is_linked("later", "before", "FLAIR"), is_linked("later", "end", "FLAIR")], "regions": named(share("later", "T1", "end")), "before others": named(share("later", "T1", "before")),
                    "partial": partial.tolist(), "planted": planted_found("later", LATER_PLANTED, 1 + SHUFFLES, [REGION] * COPIES)}
    return out


def rules(path, homes, summary=None):
    sc, key = json.loads(Path(path).read_text()), json.loads(Path(homes).read_text())
    v, place = verdicts(sc), [f"g{i:02d} ({w})" for i, w in enumerate(key["place"])]
    say = lambda rs: ", ".join(place[r] for r in rs) or "none"  # noqa: E731
    three = lambda xs: "/".join(f"{x:.2f}" for x in xs)  # noqa: E731
    f = sc["people"]
    lines = ["== Stage 322: biomarkers and later cognition with the 16 regional codes",
             f"people: {f['both scans, age, sex and APOE4']} with both scans, age, sex and APOE4; {f['ten scores']} with the ten scores ({f['trained on']['ten scores']} trained on; {f['new to stage 320']} new to stage 320)",
             f"cognition with everyone: T1 {say(v['cognition']['T1'])}; FLAIR {say(v['cognition']['FLAIR'])}; with the scan protocol also adjusted for {say(v['cognition']['scanner too'])}",
             f"the {f['new to stage 320']} new people, one number a region learned in stage 320's: {place[REGION]} linked before others {v['new people']['T1']['before']}; at the end T1 {say(v['new people']['T1']['end'])}; FLAIR {say(v['new people']['FLAIR']['end'])}",
             "A. biomarkers"]
    for name, m in v["markers"].items():
        lines.append(f"   {MARKERS[name]} ({m['people'][0]} people): " + (f"linked directly to {say(m['regions'])}; firm: {say(m['firm'])}; FLAIR {say(m['FLAIR'])}; gone once the scan protocol is adjusted for (the scanner could explain it): {say(m['scanner'])}" if m["read"] else "NOT READ")
                     + f"; shuffled: a region named in {m['shuffled']} of {SHUFFLES}" + (f"; planted found: {m['planted']}" if m["planted"] else ""))
        lines.append(f"      beside cognition ({m['people'][1]} people): the marker links to cognition: {'YES' if m['to cognition'] else 'no'} ({three(m['marker share'])}); the left bottom region's link: {m['region' + chr(39) + 's link'].upper()} "
                     f"({three(m['region without'])} without the marker, {three(m['region with'])} with it)")
        s = np.array(sc["links"][f"to {name}"]["T1"]["end"])[:, 0]
        lines.append("      shares by seed: " + ("; ".join(f"{place[r]} {three(s[:, r])}" for r in np.argsort(-s.mean(0)) if s[:, r].max() >= 0.3) or "all under .30"))
    lines.append(f"   all six at once ({sc['markers']['all']} people): linked to cognition: regions {say(v['beside all']['regions'])}; markers {', '.join(MARKERS[k] for k in v['beside all']['markers']) or 'none'}")
    b = v["later"]
    lines += [f"B. later cognition ({f['later scores']} people, {f['trained on']['later scores']} trained on; learned from {f['learned from']} others; years later {sc['later']['years']}; change {sc['later']['change, mean and SD']}): {b['word'].upper()}"
             + (" (noise in today's scores could explain it)" if b["word"].startswith("yes") and not b["without today's noise"][0] else ""),
              f"   the left bottom region: today's cognition in the same people (control) {b['control']}; later cognition before other regions {b['before']}, directly {b['end']}; the same with today's scores taken as {RELIABLE:.0%} reliable {b["without today's noise"]}, with the scan protocol also adjusted for {b['scanner too']}; FLAIR {b['FLAIR']}",
              f"   regions linked to later cognition: before others {say(b['before others'])}; directly {say(b['regions'])}; shuffled: the left bottom region named in {b['shuffled']} of {SHUFFLES}; planted found {b['planted']}",
              f"   partial correlation of its number with the change, by seed: {three(b['partial'])}"]
    for what in ("before", "end"):
        s = np.array(sc["links"]["later"]["T1"][what])[:, 0]
        lines.append(f"   shares by seed, {what}: " + ("; ".join(f"{place[r]} {three(s[:, r])}" for r in np.argsort(-s.mean(0)) if s[:, r].max() >= 0.3) or "all under .30"))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    for name in ("out", "adni", "--anchors", "--manifest", "--freesurfer"):
        s.add_argument(name, **({"required": True} if name.startswith("--") else {}))
    s.add_argument("--jobs", type=int, default=16)
    r = sub.add_parser("rules")
    r.add_argument("out")
    r.add_argument("--homes", required=True)
    r.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "score":
        import graph322  # as a module: the worker processes look its functions up by name

        graph322.score(a.out, a)
    else:
        rules(a.out, a.homes, a.summary)


if __name__ == "__main__":
    main()
